"""RAG Evaluation, Custom Datasets, and Historical Benchmark Runs (DB-Persisted)."""

import asyncio
from datetime import datetime, timezone
import logging
import math
import statistics
import time
from typing import Any, Dict, List, Optional
from uuid import uuid4
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_metrics_evaluator
from app.core.security import get_current_user
from app.db.database import SessionLocal, get_db
from app.db.models import EvaluationDatasetRecord, EvaluationRunRecord, User
from app.evaluation.dataset import get_golden_samples
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.metrics import RAGMetricsEvaluator
from app.schemas.evaluation import (
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    GoldenSample,
    MetricScore,
    SampleEvaluationResult,
    StrategyBenchmarkSummary,
)

router = APIRouter(prefix="/evaluation", tags=["Evaluation & Benchmarking"])
logger = logging.getLogger(__name__)


class CustomDatasetItem(BaseModel):
    id: Optional[str] = None
    question: str = Field(..., min_length=3)
    ground_truth: str = Field(..., min_length=1)
    domain: str = Field(default="custom")

    @field_validator("question")
    @classmethod
    def validate_question_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("Question must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("ground_truth")
    @classmethod
    def validate_reference_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Reference answer cannot be blank.")
        return cleaned


class CreateDatasetRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=160)
    description: Optional[str] = Field(default=None, max_length=1000)
    items: List[CustomDatasetItem] = Field(..., min_length=1)

    @field_validator("name")
    @classmethod
    def validate_name_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Dataset name cannot be blank.")
        return cleaned


class EvaluationDatasetOut(BaseModel):
    id: str
    name: str
    description: Optional[str] = None
    items: List[GoldenSample] = Field(default_factory=list)
    created_at: str


class EvaluationRunSummaryOut(BaseModel):
    id: str
    dataset_id: Optional[str] = None
    recommended_strategy: Optional[str] = None
    status: str
    error_details: Optional[str] = None
    strategy_summaries: List[Dict[str, Any]] = Field(default_factory=list)
    configuration: Dict[str, Any] = Field(default_factory=dict)
    progress: Dict[str, Any] = Field(default_factory=dict)
    created_at: str


class EvaluationHistoryStatsOut(BaseModel):
    total_runs: int
    completed_runs: int
    failed_runs: int
    running_runs: int


def _run_report(row: EvaluationRunRecord) -> BenchmarkRunResponse:
    metrics = row.metrics_json or {}
    config = row.configuration_json or {}
    progress = metrics.get("progress") or {}
    completed = metrics.get("detailed_results") or []
    return BenchmarkRunResponse(
        benchmark_id=row.id,
        timestamp=row.created_at.isoformat(),
        total_test_samples=int(config.get("total_samples", 0)),
        strategy_summaries=[StrategyBenchmarkSummary.model_validate(item) for item in (row.summary_json or [])],
        detailed_results=[SampleEvaluationResult.model_validate(item) for item in completed],
        recommended_strategy=row.recommended_strategy or "",
        summary_markdown_table=metrics.get("summary_markdown_table", ""),
        status=row.status,
        failed_cases=metrics.get("failed_cases") or [],
        progress=progress,
        error_details=row.error_details,
    )


async def _execute_evaluation_run(
    run_id: str,
    owner_id: str,
    workspace_id: Optional[str],
    evaluator: RAGEvaluator,
    worker_id: Optional[str] = None,
) -> None:
    """Execute a claimed durable run and persist every case in its own transaction."""
    execution_started = time.monotonic()
    try:
        with SessionLocal() as db:
            row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
            if not row:
                return
            dataset_id = row.dataset_id
            row.status = "running"
            row.worker_id = worker_id
            row.heartbeat_at = datetime.now(timezone.utc)
            state = dict(row.metrics_json or {})
            state["progress"] = {**(state.get("progress") or {}), "stage": "Initializing", "current_case": None}
            row.metrics_json = state
            db.commit()
            configuration = dict(row.configuration_json or {})
            samples = [GoldenSample.model_validate(item) for item in state.get("samples_snapshot", [])]
            existing = {
                f"{item['retrieval_strategy']}:{item['sample_id']}": SampleEvaluationResult.model_validate(item)
                for item in state.get("detailed_results", [])
            }
            request = BenchmarkRunRequest.model_validate(configuration["request"])

        def persist_case(case_key: str, case_status: str, result: Optional[SampleEvaluationResult], error: Optional[str], stage: str) -> None:
            with SessionLocal() as db:
                row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
                if not row:
                    return
                if row.status == "cancelled" and case_status != "cancelled":
                    raise asyncio.CancelledError()
                state = dict(row.metrics_json or {})
                statuses = dict(state.get("case_statuses") or {})
                now = datetime.now(timezone.utc).isoformat()
                previous = dict(statuses.get(case_key) or {})
                starting_attempt = case_status == "running" and stage == "Retrieving and generating answer"
                statuses[case_key] = {
                    **previous,
                    "status": case_status,
                    "error": error,
                    "stage": stage,
                    "started_at": now if starting_attempt else previous.get("started_at", now),
                    "last_heartbeat_at": now if case_status == "running" else previous.get("last_heartbeat_at"),
                    "attempt_count": int(previous.get("attempt_count", 0)) + (1 if starting_attempt else 0),
                    "completed_at": now if case_status in {"completed", "failed", "cancelled"} else None,
                    "updated_at": now,
                }
                state["case_statuses"] = statuses
                results = {f"{item['retrieval_strategy']}:{item['sample_id']}": item for item in (state.get("detailed_results") or [])}
                if result is not None:
                    results[case_key] = result.model_dump(mode="json")
                state["detailed_results"] = list(results.values())
                if case_status == "failed":
                    failures = {f"{item['strategy']}:{item['case_id']}": item for item in (state.get("failed_cases") or [])}
                    strategy, sample_id = case_key.split(":", 1)
                    failures[case_key] = {"case_id": sample_id, "strategy": strategy, "error": error or "Case failed."}
                    state["failed_cases"] = list(failures.values())
                elif case_status == "completed":
                    state["failed_cases"] = [item for item in (state.get("failed_cases") or []) if f"{item['strategy']}:{item['case_id']}" != case_key]
                total = len(samples) * len(request.strategies)
                done = sum(1 for item in statuses.values() if item.get("status") == "completed")
                failed = sum(1 for item in statuses.values() if item.get("status") == "failed")
                running = sum(1 for item in statuses.values() if item.get("status") == "running")
                active = next((key for key, item in statuses.items() if item.get("status") == "running"), None)
                active_strategy, _, active_sample = active.partition(":") if active else (None, None, None)
                strategy_progress = {}
                for strategy in request.strategies:
                    per_strategy = [item for key, item in statuses.items() if key.startswith(f"{strategy}:")]
                    strategy_done = sum(1 for item in per_strategy if item.get("status") == "completed")
                    strategy_failed = sum(1 for item in per_strategy if item.get("status") == "failed")
                    strategy_running = sum(1 for item in per_strategy if item.get("status") == "running")
                    strategy_progress[strategy] = {
                        "total": len(samples),
                        "completed": strategy_done,
                        "failed": strategy_failed,
                        "running": strategy_running,
                        "pending": max(0, len(samples) - strategy_done - strategy_failed - strategy_running),
                    }
                state["progress"] = {
                    "total": total,
                    "completed": done,
                    "failed": failed,
                    "running": running,
                    "pending": max(0, total - done - failed - running),
                    "current_case": active,
                    "current_strategy": active_strategy,
                    "current_case_id": active_sample,
                    "current_attempt": statuses.get(active, {}).get("attempt_count") if active else None,
                    "last_heartbeat_at": now if case_status == "running" else (statuses.get(active, {}).get("last_heartbeat_at") if active else now),
                    "strategy_progress": strategy_progress,
                    "stage": (statuses.get(active, {}).get("stage") if active else stage),
                }
                row.metrics_json = state
                row.heartbeat_at = datetime.now(timezone.utc)
                db.commit()
                if case_status in {"completed", "failed"} or starting_attempt:
                    logger.info(
                        "Evaluation case state changed",
                        extra={
                            "evaluation_run_id": run_id,
                            "case_id": case_key.split(":", 1)[1],
                            "dataset_id": dataset_id,
                            "worker_id": worker_id,
                            "case_status": case_status,
                        },
                    )

        async def on_case_update(case_key: str, case_status: str, result: Optional[SampleEvaluationResult], error: Optional[str], stage: str) -> None:
            persist_case(case_key, case_status, result, error, stage)

        report = await evaluator.run_benchmark(
            request,
            user_id=owner_id,
            workspace_id=workspace_id,
            custom_samples=samples,
            completed_results=existing,
            on_case_update=on_case_update,
        )
        with SessionLocal() as db:
            row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
            if row:
                state = dict(row.metrics_json or {})
                state["detailed_results"] = [item.model_dump(mode="json") for item in report.detailed_results]
                state["failed_cases"] = report.failed_cases
                state["summary_markdown_table"] = report.summary_markdown_table
                case_latencies = sorted(
                    result.latency_ms for result in report.detailed_results if result.latency_ms >= 0
                )
                if case_latencies:
                    state["performance"] = {
                        "execution_duration_ms": round((time.monotonic() - execution_started) * 1000, 2),
                        "average_case_latency_ms": round(sum(case_latencies) / len(case_latencies), 2),
                        "median_case_latency_ms": round(statistics.median(case_latencies), 2),
                        "p95_case_latency_ms": round(case_latencies[max(0, math.ceil(0.95 * len(case_latencies)) - 1)], 2),
                        "completed_case_measurements": len(case_latencies),
                    }
                state["progress"] = {
                    **(state.get("progress") or {}),
                    **report.progress,
                    "performance": state.get("performance", {}),
                    "stage": "Completed" if report.status == "completed" else "Partially completed",
                    "current_case": None,
                    "current_strategy": None,
                    "current_case_id": None,
                    "last_heartbeat_at": datetime.now(timezone.utc).isoformat(),
                }
                row.metrics_json = state
                row.summary_json = [item.model_dump(mode="json") for item in report.strategy_summaries]
                row.recommended_strategy = report.recommended_strategy or None
                row.status = report.status
                row.worker_id = None
                row.heartbeat_at = datetime.now(timezone.utc)
                first_error = report.failed_cases[0].get("error") if report.failed_cases else None
                row.error_details = None if report.status == "completed" else (
                    f"{len(report.failed_cases)} evaluation case(s) failed. {first_error or 'Completed cases are preserved.'} Resume to retry failed cases."
                )
                db.commit()
                logger.info(
                    "Evaluation run finished",
                    extra={
                        "evaluation_run_id": run_id,
                        "dataset_id": dataset_id,
                        "worker_id": worker_id,
                        "run_status": row.status,
                        "execution_duration_ms": round((time.monotonic() - execution_started) * 1000, 2),
                    },
                )
    except asyncio.CancelledError:
        with SessionLocal() as db:
            row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
            if row:
                row.status = "cancelled"
                row.worker_id = None
                row.heartbeat_at = datetime.now(timezone.utc)
                row.error_details = "Run cancelled. Completed cases were saved; resume to continue."
                state = dict(row.metrics_json or {})
                progress = dict(state.get("progress") or {})
                progress["running"] = 0
                progress["pending"] = max(0, int(progress.get("total", 0)) - int(progress.get("completed", 0)) - int(progress.get("failed", 0)))
                state["progress"] = {**progress, "stage": "Cancelled", "current_case": None, "current_strategy": None, "current_case_id": None}
                row.metrics_json = state
                db.commit()
    except Exception:
        logger.exception("Evaluation run %s failed", run_id)
        with SessionLocal() as db:
            row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
            if row:
                row.status = "partially_completed" if (row.metrics_json or {}).get("detailed_results") else "failed"
                row.worker_id = None
                row.heartbeat_at = datetime.now(timezone.utc)
                row.error_details = "Evaluation worker failed. Completed cases were saved; resume to retry remaining cases."
                db.commit()


@router.get("/dataset", response_model=List[GoldenSample], summary="List built-in golden evaluation samples")
async def list_evaluation_dataset(
    domain: Optional[str] = Query(default=None, description="Optional filter by domain"),
    current_user: User = Depends(get_current_user),
) -> List[GoldenSample]:
    samples = get_golden_samples()
    if domain:
        samples = [s for s in samples if s.domain == domain]
    return samples


@router.get("/datasets", response_model=List[EvaluationDatasetOut], summary="List user custom evaluation datasets")
async def list_custom_datasets(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EvaluationDatasetOut]:
    rows = (
        db.query(EvaluationDatasetRecord)
        .filter(EvaluationDatasetRecord.owner_id == current_user.id)
        .order_by(EvaluationDatasetRecord.created_at.desc())
        .all()
    )
    out: List[EvaluationDatasetOut] = []
    for r in rows:
        samples = [GoldenSample(**item) for item in (r.items_json or [])]
        out.append(
            EvaluationDatasetOut(
                id=r.id,
                name=r.name,
                description=r.description,
                items=samples,
                created_at=r.created_at.isoformat(),
            )
        )
    return out


@router.post("/datasets", response_model=EvaluationDatasetOut, status_code=status.HTTP_201_CREATED, summary="Create custom evaluation dataset")
async def create_custom_dataset(
    payload: CreateDatasetRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationDatasetOut:
    samples = [
        GoldenSample(
            id=item.id or f"sample-{str(uuid4())[:8]}",
            question=item.question.strip(),
            ground_truth=item.ground_truth.strip(),
            domain=item.domain.strip() or "custom",
        )
        for item in payload.items
    ]
    if len({sample.id for sample in samples}) != len(samples):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Dataset sample IDs must be unique.")
    row = EvaluationDatasetRecord(
        owner_id=current_user.id,
        name=payload.name.strip(),
        description=payload.description.strip() if payload.description else None,
        items_json=[s.model_dump() for s in samples],
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return EvaluationDatasetOut(
        id=row.id,
        name=row.name,
        description=row.description,
        items=samples,
        created_at=row.created_at.isoformat(),
    )


@router.put("/datasets/{dataset_id}", response_model=EvaluationDatasetOut, summary="Update a custom evaluation dataset")
async def update_custom_dataset(
    dataset_id: str,
    payload: CreateDatasetRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationDatasetOut:
    row = (
        db.query(EvaluationDatasetRecord)
        .filter(EvaluationDatasetRecord.id == dataset_id, EvaluationDatasetRecord.owner_id == current_user.id)
        .first()
    )
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    samples = [
        GoldenSample(
            id=item.id or f"sample-{str(uuid4())[:8]}",
            question=item.question.strip(),
            ground_truth=item.ground_truth.strip(),
            domain=item.domain.strip() or "custom",
        )
        for item in payload.items
    ]
    if len({sample.id for sample in samples}) != len(samples):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Dataset sample IDs must be unique.")
    row.name = payload.name.strip()
    row.description = payload.description.strip() if payload.description else None
    row.items_json = [sample.model_dump() for sample in samples]
    db.commit()
    db.refresh(row)
    return EvaluationDatasetOut(id=row.id, name=row.name, description=row.description, items=samples, created_at=row.created_at.isoformat())


@router.post("/datasets/{dataset_id}/duplicate", response_model=EvaluationDatasetOut, status_code=status.HTTP_201_CREATED, summary="Duplicate a custom evaluation dataset")
async def duplicate_custom_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationDatasetOut:
    source = (
        db.query(EvaluationDatasetRecord)
        .filter(EvaluationDatasetRecord.id == dataset_id, EvaluationDatasetRecord.owner_id == current_user.id)
        .first()
    )
    if not source:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    samples = [
        GoldenSample(**{**item, "id": f"sample-{str(uuid4())[:8]}"})
        for item in (source.items_json or [])
    ]
    duplicate = EvaluationDatasetRecord(
        owner_id=current_user.id,
        name=f"{source.name} copy"[:160],
        description=source.description,
        items_json=[sample.model_dump() for sample in samples],
    )
    db.add(duplicate)
    db.commit()
    db.refresh(duplicate)
    return EvaluationDatasetOut(id=duplicate.id, name=duplicate.name, description=duplicate.description, items=samples, created_at=duplicate.created_at.isoformat())


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_200_OK, summary="Delete custom dataset")
async def delete_custom_dataset(
    dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    row = (
        db.query(EvaluationDatasetRecord)
        .filter(
            EvaluationDatasetRecord.id == dataset_id,
            EvaluationDatasetRecord.owner_id == current_user.id,
        )
        .first()
    )
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    db.delete(row)
    db.commit()
    return {"status": "deleted", "dataset_id": dataset_id}


@router.get("/runs", response_model=List[EvaluationRunSummaryOut], summary="List historical evaluation benchmark runs")
async def list_evaluation_runs(
    limit: int = Query(default=100, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EvaluationRunSummaryOut]:
    rows = (
        db.query(EvaluationRunRecord)
        .filter(EvaluationRunRecord.owner_id == current_user.id)
        .order_by(EvaluationRunRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        EvaluationRunSummaryOut(
            id=r.id,
            dataset_id=r.dataset_id,
            recommended_strategy=r.recommended_strategy,
            status=r.status,
            error_details=r.error_details,
            strategy_summaries=r.summary_json or [],
            configuration=r.configuration_json or {},
            progress=(r.metrics_json or {}).get("progress", {}),
            created_at=r.created_at.isoformat(),
        )
        for r in rows
    ]


@router.get("/stats", response_model=EvaluationHistoryStatsOut, summary="Summarize persisted evaluation run history")
async def evaluation_history_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> EvaluationHistoryStatsOut:
    base = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.owner_id == current_user.id)
    return EvaluationHistoryStatsOut(
        total_runs=base.count(),
        completed_runs=base.filter(EvaluationRunRecord.status == "completed").count(),
        failed_runs=base.filter(EvaluationRunRecord.status.in_(["failed", "partially_completed"])).count(),
        running_runs=base.filter(EvaluationRunRecord.status.in_(["queued", "running"])).count(),
    )


@router.post(
    "/benchmark",
    response_model=BenchmarkRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue an automated RAG evaluation benchmark",
)
async def run_evaluation_benchmark(
    payload: BenchmarkRunRequest,
    dataset_id: Optional[str] = Query(default=None, description="Optional custom dataset ID"),
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    custom_samples: Optional[List[GoldenSample]] = None
    if dataset_id:
        ds = (
            db.query(EvaluationDatasetRecord)
            .filter(
                EvaluationDatasetRecord.id == dataset_id,
                EvaluationDatasetRecord.owner_id == current_user.id,
            )
            .first()
        )
        if not ds:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Custom dataset not found.")
        custom_samples = [GoldenSample(**item) for item in (ds.items_json or [])]
    else:
        custom_samples = get_golden_samples(payload.sample_ids)
    if not custom_samples:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="The selected evaluation dataset contains no cases.")
    active = db.query(EvaluationRunRecord).filter(
        EvaluationRunRecord.owner_id == current_user.id,
        EvaluationRunRecord.status.in_(["queued", "running"]),
    ).first()
    if active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Evaluation run {active.id} is already in progress.")

    run_id = f"bench-{uuid4().hex}"
    run_row = EvaluationRunRecord(
        id=run_id,
        owner_id=current_user.id,
        dataset_id=dataset_id,
        configuration_json={"request": payload.model_dump(), "workspace_id": workspace_id, "total_samples": len(custom_samples)},
        metrics_json={
            "samples_snapshot": [sample.model_dump(mode="json") for sample in custom_samples],
            "case_statuses": {},
            "detailed_results": [],
            "failed_cases": [],
            "progress": {"total": len(custom_samples) * len(payload.strategies), "completed": 0, "failed": 0, "pending": len(custom_samples) * len(payload.strategies), "stage": "Queued", "current_case": None},
        },
        summary_json=[],
        status="queued",
    )
    db.add(run_row)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        active = db.query(EvaluationRunRecord).filter(
            EvaluationRunRecord.owner_id == current_user.id,
            EvaluationRunRecord.status.in_(["queued", "running"]),
        ).first()
        if active:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Evaluation run {active.id} is already in progress.",
            ) from exc
        raise
    return _run_report(run_row)


@router.get("/runs/{run_id}", response_model=BenchmarkRunResponse, summary="Get evaluation run progress and persisted results")
async def get_evaluation_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    row = db.query(EvaluationRunRecord).filter(
        EvaluationRunRecord.id == run_id,
        EvaluationRunRecord.owner_id == current_user.id,
    ).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
    return _run_report(row)


@router.post("/runs/{run_id}/cancel", response_model=BenchmarkRunResponse, summary="Cancel an active evaluation run")
async def cancel_evaluation_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    row = db.query(EvaluationRunRecord).filter(
        EvaluationRunRecord.id == run_id,
        EvaluationRunRecord.owner_id == current_user.id,
    ).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
    if row.status in {"queued", "running"}:
        row.status = "cancelled"
        row.error_details = "Run cancelled. Completed cases were saved."
        db.commit()
    db.refresh(row)
    return _run_report(row)


@router.post("/runs/{run_id}/resume", response_model=BenchmarkRunResponse, status_code=status.HTTP_202_ACCEPTED, summary="Resume failed or interrupted evaluation cases")
async def resume_evaluation_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    row = db.query(EvaluationRunRecord).filter(
        EvaluationRunRecord.id == run_id,
        EvaluationRunRecord.owner_id == current_user.id,
    ).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
    if row.status in {"queued", "running"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This evaluation run is already active.")
    configuration = dict(row.configuration_json or {})
    if not configuration.get("request") or not (row.metrics_json or {}).get("samples_snapshot"):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This run predates resumable case persistence and cannot be resumed.")
    row.status = "queued"
    row.worker_id = None
    row.heartbeat_at = None
    row.error_details = None
    state = dict(row.metrics_json or {})
    state["progress"] = {**(state.get("progress") or {}), "stage": "Queued to resume", "current_case": None}
    row.metrics_json = state
    db.commit()
    return _run_report(row)


@router.post(
    "/score",
    response_model=Dict[str, MetricScore],
    summary="Score a single (question, answer, context, ground_truth) tuple with RAGAS metrics",
)
async def score_single_sample(
    question: str = Query(..., description="User query"),
    answer: str = Query(..., description="Generated answer to evaluate"),
    ground_truth: str = Query(..., description="Ground truth reference answer"),
    contexts: List[str] = Query(default=[], description="Retrieved context passages"),
    current_user: User = Depends(get_current_user),
    metrics: RAGMetricsEvaluator = Depends(get_metrics_evaluator),
) -> Dict[str, MetricScore]:
    try:
        faith = await metrics.evaluate_faithfulness_async(question=question, answer=answer, contexts=contexts)
        relevance = metrics.evaluate_answer_relevance(question=question, answer=answer)
        precision = metrics.evaluate_context_precision(
            question=question, ground_truth=ground_truth, contexts=contexts
        )
        recall = metrics.evaluate_context_recall(ground_truth=ground_truth, contexts=contexts)
        sim = metrics.evaluate_semantic_similarity(generated_answer=answer, ground_truth=ground_truth)

        return {
            "faithfulness": faith,
            "answer_relevance": relevance,
            "context_precision": precision,
            "context_recall": recall,
            "semantic_similarity": sim,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring failed: {str(e)}",
        ) from e
