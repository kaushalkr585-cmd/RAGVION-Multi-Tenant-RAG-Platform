"""RAG Evaluation, Custom Datasets, and Historical Benchmark Runs (DB-Persisted)."""

import asyncio
from datetime import datetime, timezone
import inspect
import json
import logging
import math
import statistics
import time
import threading
from typing import Any, AsyncIterator, Dict, List, Optional, Set
from uuid import uuid4
from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, object_session

from app.api.deps import get_metrics_evaluator
from app.core.config import get_settings
from app.core.security import get_current_user
from app.db.database import SessionLocal, get_db
from app.db.models import EvaluationCaseRecord, EvaluationDatasetRecord, EvaluationRunRecord, User, Workspace
from app.evaluation.dataset import get_golden_samples
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.metrics import RAGMetricsEvaluator
from app.evaluation.progress import (
    ACTIVE_RUN_STATUSES,
    CANCELLABLE_RUN_STATUSES,
    PAUSABLE_RUN_STATUSES,
    RESUMABLE_RUN_STATUSES,
    TERMINAL_RUN_STATUSES,
    aggregate_strategy_summaries,
    build_markdown_summary,
    compute_progress_snapshot,
    run_control,
)
from app.schemas.evaluation import (
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    GoldenSample,
    MetricScore,
    ResumeEvaluationRequest,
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
    is_partial: bool = False
    error_details: Optional[str] = None
    strategy_summaries: List[Dict[str, Any]] = Field(default_factory=list)
    configuration: Dict[str, Any] = Field(default_factory=dict)
    progress: Dict[str, Any] = Field(default_factory=dict)
    started_at: Optional[str] = None
    paused_at: Optional[str] = None
    resumed_at: Optional[str] = None
    active_execution_seconds: float = 0.0
    paused_duration_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    cancel_requested_at: Optional[str] = None
    cancelled_at: Optional[str] = None
    completed_at: Optional[str] = None
    created_at: str


_RUN_LOCKS_GUARD = threading.Lock()
_RUN_MUTATION_LOCKS: Dict[str, threading.Lock] = {}


def _get_run_lock(run_id: str) -> threading.Lock:
    with _RUN_LOCKS_GUARD:
        lock = _RUN_MUTATION_LOCKS.get(run_id)
        if lock is None:
            lock = threading.Lock()
            _RUN_MUTATION_LOCKS[run_id] = lock
        return lock


def _query_run_for_update(
    db: Session,
    run_id: str,
    owner_id: Optional[str] = None,
) -> Optional[EvaluationRunRecord]:
    q = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id)
    if owner_id is not None:
        q = q.filter(EvaluationRunRecord.owner_id == owner_id)
    bind = db.get_bind()
    if bind is not None and bind.dialect.name != "sqlite":
        q = q.with_for_update()
    return q.first()


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _flush_active_slice(row: EvaluationRunRecord, now_dt: datetime) -> None:
    if row.active_started_at is not None:
        delta_ms = max(0.0, (now_dt - _ensure_utc(row.active_started_at)).total_seconds() * 1000.0)
        row.accumulated_active_ms = round(float(row.accumulated_active_ms or 0.0) + delta_ms, 2)
        row.active_started_at = None


def _flush_paused_slice(row: EvaluationRunRecord, now_dt: datetime) -> None:
    if row.paused_at is not None:
        delta_ms = max(0.0, (now_dt - _ensure_utc(row.paused_at)).total_seconds() * 1000.0)
        row.accumulated_paused_ms = round(float(row.accumulated_paused_ms or 0.0) + delta_ms, 2)
        row.paused_at = None


class EvaluationHistoryStatsOut(BaseModel):
    total_runs: int
    completed_runs: int
    failed_runs: int
    running_runs: int
    cancelled_runs: int = 0


def _iso(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()


def _persisted_result_keys(metrics: Dict[str, Any]) -> Set[str]:
    persisted = set()
    for item in (metrics.get("detailed_results") or []):
        if isinstance(item, dict) and item.get("retrieval_strategy") and item.get("sample_id"):
            persisted.add(f"{item['retrieval_strategy']}:{item['sample_id']}")
    return persisted


def _parse_iso_dt(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _ensure_utc(value)
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return _ensure_utc(dt)
        except ValueError:
            return None
    return None


def _sync_evaluation_cases_from_state(
    db: Session,
    run_id: str,
    strategies: List[str],
    sample_ids: List[str],
    statuses: Dict[str, Any],
    worker_id: Optional[str] = None,
) -> None:
    """Synchronize relational EvaluationCaseRecord rows with authoritative run case_statuses."""
    existing_rows = {
        f"{c.strategy_id}:{c.sample_id}": c
        for c in db.query(EvaluationCaseRecord).filter(EvaluationCaseRecord.evaluation_run_id == run_id).all()
    }
    now_dt = datetime.now(timezone.utc)
    for strat in strategies:
        for sid in sample_ids:
            key = f"{strat}:{sid}"
            entry = dict(statuses.get(key) or {})
            st = str(entry.get("status") or "pending")
            started_dt = _parse_iso_dt(entry.get("started_at"))
            comp_dt = _parse_iso_dt(entry.get("completed_at"))
            dur_ms = entry.get("execution_duration_ms")
            attempts = int(entry.get("attempt_count") or 0)
            err = entry.get("error")
            stage = entry.get("stage")
            row = existing_rows.get(key)
            if row is None:
                db.add(
                    EvaluationCaseRecord(
                        id=f"{run_id}:{key}",
                        evaluation_run_id=run_id,
                        strategy_id=strat,
                        sample_id=sid,
                        status=st,
                        started_at=started_dt,
                        completed_at=comp_dt,
                        execution_duration_ms=float(dur_ms) if isinstance(dur_ms, (int, float)) else None,
                        attempt_count=attempts,
                        error_details=str(err)[:2000] if err else None,
                        stage=str(stage)[:255] if stage else None,
                        worker_id=worker_id,
                        updated_at=now_dt,
                    )
                )
            else:
                row.status = st
                if started_dt is not None:
                    row.started_at = started_dt
                row.completed_at = comp_dt
                if isinstance(dur_ms, (int, float)):
                    row.execution_duration_ms = float(dur_ms)
                row.attempt_count = max(int(row.attempt_count or 0), attempts)
                row.error_details = str(err)[:2000] if err else None
                if stage is not None:
                    row.stage = str(stage)[:255]
                if worker_id is not None:
                    row.worker_id = worker_id
                row.updated_at = now_dt


def _upsert_single_evaluation_case(
    db: Session,
    run_id: str,
    case_key: str,
    entry: Dict[str, Any],
    worker_id: Optional[str] = None,
) -> None:
    strat, _, sid = case_key.partition(":")
    if not strat or not sid:
        return
    now_dt = datetime.now(timezone.utc)
    row = (
        db.query(EvaluationCaseRecord)
        .filter(
            EvaluationCaseRecord.evaluation_run_id == run_id,
            EvaluationCaseRecord.strategy_id == strat,
            EvaluationCaseRecord.sample_id == sid,
        )
        .first()
    )
    started_dt = _parse_iso_dt(entry.get("started_at"))
    comp_dt = _parse_iso_dt(entry.get("completed_at"))
    dur_ms = entry.get("execution_duration_ms")
    attempts = int(entry.get("attempt_count") or 0)
    err = entry.get("error")
    stage = entry.get("stage")
    if row is None:
        db.add(
            EvaluationCaseRecord(
                id=f"{run_id}:{case_key}",
                evaluation_run_id=run_id,
                strategy_id=strat,
                sample_id=sid,
                status=str(entry.get("status") or "pending"),
                started_at=started_dt,
                completed_at=comp_dt,
                execution_duration_ms=float(dur_ms) if isinstance(dur_ms, (int, float)) else None,
                attempt_count=attempts,
                error_details=str(err)[:2000] if err else None,
                stage=str(stage)[:255] if stage else None,
                worker_id=worker_id,
                updated_at=now_dt,
            )
        )
    else:
        row.status = str(entry.get("status") or row.status)
        if started_dt is not None:
            row.started_at = started_dt
        row.completed_at = comp_dt
        if isinstance(dur_ms, (int, float)):
            row.execution_duration_ms = float(dur_ms)
        row.attempt_count = max(int(row.attempt_count or 0), attempts)
        row.error_details = str(err)[:2000] if err else None
        if stage is not None:
            row.stage = str(stage)[:255]
        if worker_id is not None:
            row.worker_id = worker_id
        row.updated_at = now_dt


def claim_evaluation_case(
    run_id: str,
    strategy_id: str,
    sample_id: str,
    worker_id: Optional[str] = None,
) -> bool:
    """Atomically claim one evaluation case so duplicate workers cannot execute it concurrently."""
    now_dt = datetime.now(timezone.utc)
    with _get_run_lock(run_id):
        with SessionLocal() as db:
            run_row = db.get(EvaluationRunRecord, run_id)
            if run_row is None or run_row.status in {
                "pausing",
                "paused",
                "cancelling",
                "cancellation_requested",
                "cancelled",
                "completed",
                "failed",
            }:
                return False

            existing = (
                db.query(EvaluationCaseRecord)
                .filter(
                    EvaluationCaseRecord.evaluation_run_id == run_id,
                    EvaluationCaseRecord.strategy_id == strategy_id,
                    EvaluationCaseRecord.sample_id == sample_id,
                )
                .first()
            )
            if existing is None:
                db.add(
                    EvaluationCaseRecord(
                        id=f"{run_id}:{strategy_id}:{sample_id}",
                        evaluation_run_id=run_id,
                        strategy_id=strategy_id,
                        sample_id=sample_id,
                        status="pending",
                        attempt_count=0,
                        updated_at=now_dt,
                    )
                )
                db.flush()

            res = db.execute(
                update(EvaluationCaseRecord)
                .where(
                    EvaluationCaseRecord.evaluation_run_id == run_id,
                    EvaluationCaseRecord.strategy_id == strategy_id,
                    EvaluationCaseRecord.sample_id == sample_id,
                    EvaluationCaseRecord.status.in_(["pending", "failed"]),
                )
                .values(
                    status="running",
                    started_at=now_dt,
                    completed_at=None,
                    worker_id=worker_id,
                    attempt_count=EvaluationCaseRecord.attempt_count + 1,
                    stage="Claimed by worker",
                    updated_at=now_dt,
                )
            )
            if res.rowcount != 1:
                db.rollback()
                return False
            db.commit()
            return True


def _normalized_progress(row: EvaluationRunRecord) -> Dict[str, Any]:
    metrics = row.metrics_json or {}
    config = row.configuration_json or {}
    stored = dict(metrics.get("progress") or {})
    request_data = config.get("request") or {}
    strategies = request_data.get("strategies") or list((stored.get("strategy_progress") or {}).keys())
    samples = metrics.get("samples_snapshot") or []
    sample_ids = [s.get("id") for s in samples if isinstance(s, dict) and s.get("id")]
    if strategies and sample_ids:
        return compute_progress_snapshot(
            run_id=row.id,
            run_status=row.status,
            strategies=strategies,
            sample_ids=sample_ids,
            case_statuses=dict(metrics.get("case_statuses") or {}),
            persisted_result_keys=_persisted_result_keys(metrics),
            started_at=row.started_at,
            active_started_at=getattr(row, "active_started_at", None),
            paused_at=getattr(row, "paused_at", None),
            resumed_at=getattr(row, "resumed_at", None),
            completed_at=row.completed_at,
            cancelled_at=row.cancelled_at,
            accumulated_active_ms=float(getattr(row, "accumulated_active_ms", 0.0) or 0.0),
            accumulated_paused_ms=float(getattr(row, "accumulated_paused_ms", 0.0) or 0.0),
            stage=stored.get("stage"),
            stall_threshold_seconds=float(
                getattr(get_settings(), "EVALUATION_STALL_THRESHOLD_SECONDS", 120.0) or 120.0
            ),
        )
    return {
        "evaluation_run_id": row.id,
        "status": row.status,
        **stored,
    }


def _lightweight_stream_payload(row: EvaluationRunRecord) -> Dict[str, Any]:
    progress = _normalized_progress(row)
    config = row.configuration_json or {}
    metrics = row.metrics_json or {}
    return {
        "evaluation_run_id": row.id,
        "benchmark_id": row.id,
        "status": row.status,
        "is_partial": row.status in {"paused", "pausing", "cancelled", "partially_completed", "running", "resuming", "cancelling", "cancellation_requested"},
        "total_test_samples": int(config.get("total_samples", 0)),
        "recommended_strategy": row.recommended_strategy or "",
        "strategy_summaries": row.summary_json or [],
        "failed_cases": metrics.get("failed_cases") or [],
        "progress": progress,
        "error_details": row.error_details,
        "started_at": _iso(row.started_at),
        "paused_at": _iso(getattr(row, "paused_at", None)),
        "resumed_at": _iso(getattr(row, "resumed_at", None)),
        "active_execution_seconds": float(progress.get("active_execution_seconds") or 0.0),
        "paused_duration_seconds": float(progress.get("paused_duration_seconds") or 0.0),
        "wall_clock_seconds": float(progress.get("wall_clock_seconds") or 0.0),
        "cancel_requested_at": _iso(row.cancel_requested_at),
        "cancelled_at": _iso(row.cancelled_at),
        "completed_at": _iso(row.completed_at),
        "last_updated": progress.get("last_updated") or _iso(getattr(row, "updated_at", None)) or _iso(row.created_at),
    }


def _finalize_paused_row(
    row: EvaluationRunRecord,
    *,
    error_message: str = "Evaluation paused at checkpoint. Completed cases and metrics are preserved.",
) -> None:
    """Persist durable PAUSED checkpoint cleanly while freezing active execution time."""
    if row.status in TERMINAL_RUN_STATUSES or row.status == "paused":
        return

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    _flush_active_slice(row, now_dt)
    row.paused_at = now_dt

    state = dict(row.metrics_json or {})
    config = dict(row.configuration_json or {})
    statuses = dict(state.get("case_statuses") or {})
    samples_raw = state.get("samples_snapshot") or []
    request_raw = config.get("request") or {}
    strategies = list(request_raw.get("strategies") or [])
    sample_ids = [s.get("id") for s in samples_raw if isinstance(s, dict) and s.get("id")]

    completed_raw = list(state.get("detailed_results") or [])
    dedup_results: Dict[str, SampleEvaluationResult] = {}
    for item in completed_raw:
        try:
            parsed = SampleEvaluationResult.model_validate(item)
            dedup_results[f"{parsed.retrieval_strategy}:{parsed.sample_id}"] = parsed
        except Exception:
            continue
    state["detailed_results"] = [r.model_dump(mode="json") for r in dedup_results.values()]

    for key, entry in list(statuses.items()):
        if isinstance(entry, dict):
            if key in dedup_results:
                statuses[key] = {**entry, "status": "completed", "stage": "Completed"}
            elif entry.get("status") == "running":
                statuses[key] = {
                    **entry,
                    "status": "pending",
                    "stage": "Paused at checkpoint",
                    "updated_at": now_iso,
                }
    state["case_statuses"] = statuses

    row.status = "paused"
    row.worker_id = None
    row.heartbeat_at = now_dt
    row.error_details = error_message

    progress = compute_progress_snapshot(
        run_id=row.id,
        run_status="paused",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses,
        persisted_result_keys=set(dedup_results.keys()),
        started_at=row.started_at,
        active_started_at=row.active_started_at,
        paused_at=row.paused_at,
        resumed_at=row.resumed_at,
        accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
        accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
        stage="Paused at checkpoint",
        now=now_dt,
    )
    state["progress"] = progress

    if strategies and request_raw and dedup_results:
        try:
            req_model = BenchmarkRunRequest.model_validate(request_raw)
            partial_summaries = aggregate_strategy_summaries(
                strategies,
                list(dedup_results.values()),
                req_model,
                strategy_progress=progress.get("strategy_progress"),
                is_partial=True,
            )
            row.summary_json = [s.model_dump(mode="json") for s in partial_summaries]
            row.recommended_strategy = partial_summaries[0].strategy_name if partial_summaries else None
            state["summary_markdown_table"] = build_markdown_summary(partial_summaries)
        except Exception:
            pass

    row.metrics_json = state
    sess = object_session(row)
    if sess is not None and strategies and sample_ids:
        _sync_evaluation_cases_from_state(sess, row.id, strategies, sample_ids, statuses)
    logger.info(
        "Evaluation pause confirmed",
        extra={
            "evaluation_run_id": row.id,
            "completed_cases": progress.get("completed_cases", 0),
            "pending_cases": progress.get("pending_cases", 0),
            "timestamp": now_iso,
        },
    )


def _finalize_cancelled_row(
    row: EvaluationRunRecord,
    *,
    error_message: str = "Evaluation cancelled. Completed cases were preserved.",
) -> None:
    """Persist terminal cancelled state cleanly without overwriting completed results."""
    if row.status in {"completed", "failed"}:
        return

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    _flush_active_slice(row, now_dt)
    _flush_paused_slice(row, now_dt)

    state = dict(row.metrics_json or {})
    config = dict(row.configuration_json or {})
    statuses = dict(state.get("case_statuses") or {})
    samples_raw = state.get("samples_snapshot") or []
    request_raw = config.get("request") or {}
    strategies = list(request_raw.get("strategies") or [])
    sample_ids = [s.get("id") for s in samples_raw if isinstance(s, dict) and s.get("id")]

    for strat in strategies:
        for sid in sample_ids:
            key = f"{strat}:{sid}"
            existing_entry = dict(statuses.get(key) or {})
            if existing_entry.get("status") not in {"completed", "failed", "skipped"}:
                statuses[key] = {
                    **existing_entry,
                    "status": "cancelled",
                    "error": existing_entry.get("error") or "Cancelled",
                    "stage": "Cancelled",
                    "completed_at": existing_entry.get("completed_at") or now_iso,
                    "updated_at": now_iso,
                }
    for key, entry in list(statuses.items()):
        if isinstance(entry, dict) and entry.get("status") == "running":
            statuses[key] = {
                **entry,
                "status": "cancelled",
                "error": "Cancelled",
                "stage": "Cancelled",
                "completed_at": now_iso,
                "updated_at": now_iso,
            }

    state["case_statuses"] = statuses
    completed_raw = list(state.get("detailed_results") or [])
    parsed_results: List[SampleEvaluationResult] = []
    seen_res: Set[str] = set()
    for item in completed_raw:
        try:
            parsed = SampleEvaluationResult.model_validate(item)
            k = f"{parsed.retrieval_strategy}:{parsed.sample_id}"
            if k not in seen_res:
                seen_res.add(k)
                parsed_results.append(parsed)
        except Exception:
            continue
    state["detailed_results"] = [r.model_dump(mode="json") for r in parsed_results]

    row.status = "cancelled"
    row.worker_id = None
    row.heartbeat_at = now_dt
    row.cancelled_at = row.cancelled_at or now_dt
    row.completed_at = row.completed_at or now_dt
    row.cancel_requested_at = row.cancel_requested_at or now_dt
    row.error_details = error_message

    progress = compute_progress_snapshot(
        run_id=row.id,
        run_status="cancelled",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses,
        persisted_result_keys=seen_res,
        started_at=row.started_at,
        active_started_at=row.active_started_at,
        paused_at=row.paused_at,
        resumed_at=row.resumed_at,
        completed_at=row.completed_at,
        cancelled_at=row.cancelled_at,
        accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
        accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
        stage="Cancelled",
        now=now_dt,
    )
    state["progress"] = progress

    if strategies and request_raw and parsed_results:
        try:
            req_model = BenchmarkRunRequest.model_validate(request_raw)
            partial_summaries = aggregate_strategy_summaries(
                strategies,
                parsed_results,
                req_model,
                strategy_progress=progress.get("strategy_progress"),
                is_partial=True,
            )
            row.summary_json = [s.model_dump(mode="json") for s in partial_summaries]
            row.recommended_strategy = partial_summaries[0].strategy_name if partial_summaries else None
            state["summary_markdown_table"] = build_markdown_summary(partial_summaries)
        except Exception:
            pass

    row.metrics_json = state
    sess = object_session(row)
    if sess is not None and strategies and sample_ids:
        _sync_evaluation_cases_from_state(sess, row.id, strategies, sample_ids, statuses)
    logger.info(
        "Evaluation cancellation confirmed",
        extra={
            "evaluation_run_id": row.id,
            "completed_cases": progress.get("completed_cases", 0),
            "cancelled_cases": progress.get("cancelled_cases", 0),
            "timestamp": now_iso,
        },
    )


def _run_report(row: EvaluationRunRecord) -> BenchmarkRunResponse:
    metrics = row.metrics_json or {}
    config = row.configuration_json or {}
    progress = _normalized_progress(row)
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
        is_partial=row.status in {"paused", "pausing", "cancelled", "partially_completed", "running", "resuming", "cancelling", "cancellation_requested"},
        started_at=_iso(row.started_at),
        paused_at=_iso(getattr(row, "paused_at", None)),
        resumed_at=_iso(getattr(row, "resumed_at", None)),
        active_execution_seconds=float(progress.get("active_execution_seconds") or 0.0),
        paused_duration_seconds=float(progress.get("paused_duration_seconds") or 0.0),
        wall_clock_seconds=float(progress.get("wall_clock_seconds") or 0.0),
        cancel_requested_at=_iso(row.cancel_requested_at),
        cancelled_at=_iso(row.cancelled_at),
        completed_at=_iso(row.completed_at),
        last_updated=progress.get("last_updated") or _iso(getattr(row, "updated_at", None)) or row.created_at.isoformat(),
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
    cancel_event = run_control.register_run(run_id)
    pause_event = run_control.register_pause(run_id)
    current_task = asyncio.current_task()
    if current_task is not None:
        run_control.attach_task(run_id, current_task)
    control_watcher_task: Optional[asyncio.Task[None]] = None

    async def _watch_db_control() -> None:
        while not cancel_event.is_set():
            try:
                await asyncio.sleep(0.30)
                with SessionLocal() as check_db:
                    status_val = (
                        check_db.query(EvaluationRunRecord.status)
                        .filter(EvaluationRunRecord.id == run_id)
                        .scalar()
                    )
                    if status_val in {"cancelling", "cancellation_requested", "cancelled"}:
                        cancel_event.set()
                        run_control.request_cancel(run_id)
                        return
                    if status_val in {"pausing", "paused"}:
                        pause_event.set()
                        run_control.request_pause(run_id)
                    if status_val in {"completed", "failed", "partially_completed", None}:
                        return
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    try:
        with _get_run_lock(run_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, run_id)
                if not row:
                    return
                if row.status in {"cancelling", "cancellation_requested", "cancelled"}:
                    cancel_event.set()
                    _finalize_cancelled_row(row)
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
                    return
                if row.status in {"pausing", "paused"}:
                    pause_event.set()
                    _finalize_paused_row(row)
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
                    return
                if row.status in TERMINAL_RUN_STATUSES:
                    return

                now_dt = datetime.now(timezone.utc)
                dataset_id = row.dataset_id
                was_resuming = row.status == "resuming" or getattr(row, "paused_at", None) is not None
                _flush_paused_slice(row, now_dt)
                row.status = "running"
                row.worker_id = worker_id
                row.started_at = row.started_at or now_dt
                row.active_started_at = row.active_started_at or now_dt
                if was_resuming:
                    row.resumed_at = row.resumed_at or now_dt
                row.heartbeat_at = now_dt
                configuration = dict(row.configuration_json or {})
                state = dict(row.metrics_json or {})
                samples = [GoldenSample.model_validate(item) for item in state.get("samples_snapshot", [])]
                existing = {
                    f"{item['retrieval_strategy']}:{item['sample_id']}": SampleEvaluationResult.model_validate(item)
                    for item in state.get("detailed_results", [])
                }
                request = BenchmarkRunRequest.model_validate(configuration["request"])
                sample_ids = [s.id for s in samples]
                state["progress"] = compute_progress_snapshot(
                    run_id=run_id,
                    run_status="running",
                    strategies=request.strategies,
                    sample_ids=sample_ids,
                    case_statuses=dict(state.get("case_statuses") or {}),
                    persisted_result_keys=set(existing.keys()),
                    started_at=row.started_at,
                    active_started_at=row.active_started_at,
                    paused_at=row.paused_at,
                    resumed_at=row.resumed_at,
                    accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                    accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                    stage="Resuming execution" if was_resuming else "Initializing",
                    now=now_dt,
                )
                row.metrics_json = state
                db.commit()
                run_control.publish(run_id, _lightweight_stream_payload(row))

        control_watcher_task = asyncio.create_task(_watch_db_control())

        def persist_case(case_key: str, case_status: str, result: Optional[SampleEvaluationResult], error: Optional[str], stage: str) -> None:
            with _get_run_lock(run_id):
                with SessionLocal() as db:
                    row = _query_run_for_update(db, run_id)
                    if not row:
                        return
                    if row.status in {"completed", "failed", "cancelled"}:
                        if row.status == "cancelled" and case_status != "cancelled":
                            cancel_event.set()
                            raise asyncio.CancelledError()
                        return
                    if row.status in {"cancelling", "cancellation_requested"} and case_status != "cancelled":
                        cancel_event.set()
                        raise asyncio.CancelledError()

                    state = dict(row.metrics_json or {})
                    statuses = dict(state.get("case_statuses") or {})
                    now_dt = datetime.now(timezone.utc)
                    now = now_dt.isoformat()
                    previous = dict(statuses.get(case_key) or {})
                    starting_attempt = case_status == "running" and stage.startswith("Retrieving and generating answer")

                    # Prevent starting new cases once pause was requested, while letting in-flight completions persist
                    if row.status in {"pausing", "paused"} and case_status == "running":
                        pause_event.set()
                        if starting_attempt:
                            return

                    # Never downgrade or overwrite already completed case
                    if previous.get("status") == "completed" and case_status != "completed":
                        return

                    active_ms_now = float(row.accumulated_active_ms or 0.0)
                    if row.active_started_at is not None:
                        active_ms_now += max(0.0, (now_dt - _ensure_utc(row.active_started_at)).total_seconds() * 1000.0)

                    started_iso = now if starting_attempt else previous.get("started_at", now)
                    exec_duration_ms = previous.get("execution_duration_ms")
                    if case_status in {"completed", "failed"}:
                        if result is not None and result.latency_ms >= 0:
                            exec_duration_ms = float(result.latency_ms)
                        elif started_iso:
                            parsed_start = _parse_iso_dt(started_iso)
                            if parsed_start is not None:
                                exec_duration_ms = round(max(0.0, (now_dt - parsed_start).total_seconds() * 1000.0), 2)

                    statuses[case_key] = {
                        **previous,
                        "status": case_status,
                        "error": error,
                        "stage": stage,
                        "started_at": started_iso,
                        "last_heartbeat_at": now if case_status == "running" else previous.get("last_heartbeat_at"),
                        "attempt_count": int(previous.get("attempt_count", 0)) + (1 if starting_attempt else 0),
                        "completed_at": now if case_status in {"completed", "failed", "skipped", "cancelled"} else None,
                        "execution_duration_ms": exec_duration_ms,
                        "completed_active_ms": round(active_ms_now, 2) if case_status == "completed" else previous.get("completed_active_ms"),
                        "updated_at": now,
                    }
                    state["case_statuses"] = statuses
                    _upsert_single_evaluation_case(db, run_id, case_key, statuses[case_key], worker_id)
                    results = {f"{item['retrieval_strategy']}:{item['sample_id']}": item for item in (state.get("detailed_results") or [])}
                    if result is not None and case_status == "completed":
                        results[case_key] = result.model_dump(mode="json")
                    state["detailed_results"] = list(results.values())
                    if case_status == "failed":
                        failures = {f"{item['strategy']}:{item['case_id']}": item for item in (state.get("failed_cases") or [])}
                        strategy, sample_id = case_key.split(":", 1)
                        failures[case_key] = {"case_id": sample_id, "strategy": strategy, "error": error or "Case failed."}
                        state["failed_cases"] = list(failures.values())
                    elif case_status == "completed":
                        state["failed_cases"] = [item for item in (state.get("failed_cases") or []) if f"{item['strategy']}:{item['case_id']}" != case_key]

                    progress = compute_progress_snapshot(
                        run_id=run_id,
                        run_status=row.status,
                        strategies=request.strategies,
                        sample_ids=sample_ids,
                        case_statuses=statuses,
                        persisted_result_keys=set(results.keys()),
                        started_at=row.started_at,
                        active_started_at=row.active_started_at,
                        paused_at=row.paused_at,
                        resumed_at=row.resumed_at,
                        accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                        accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                        stall_threshold_seconds=float(
                            getattr(get_settings(), "EVALUATION_STALL_THRESHOLD_SECONDS", 120.0) or 120.0
                        ),
                        now=now_dt,
                    )
                    state["progress"] = progress

                    if case_status in {"completed", "failed"} and results:
                        parsed_res = []
                        for item in results.values():
                            try:
                                parsed_res.append(SampleEvaluationResult.model_validate(item))
                            except Exception:
                                continue
                        if parsed_res:
                            partial_summaries = aggregate_strategy_summaries(
                                request.strategies,
                                parsed_res,
                                request,
                                strategy_progress=progress.get("strategy_progress"),
                                is_partial=True,
                            )
                            row.summary_json = [s.model_dump(mode="json") for s in partial_summaries]
                            row.recommended_strategy = partial_summaries[0].strategy_name if partial_summaries else None

                    row.metrics_json = state
                    row.heartbeat_at = now_dt
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
                    if case_status in {"completed", "failed", "cancelled"} or starting_attempt:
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

        async def on_case_claim(_case_key: str, strat: str, sid: str) -> bool:
            return await asyncio.to_thread(claim_evaluation_case, run_id, strat, sid, worker_id)

        run_sig = inspect.signature(evaluator.run_benchmark)
        extra_kwargs: Dict[str, Any] = {}
        if "cancel_event" in run_sig.parameters:
            extra_kwargs["cancel_event"] = cancel_event
        if "pause_event" in run_sig.parameters:
            extra_kwargs["pause_event"] = pause_event
        if "run_id" in run_sig.parameters:
            extra_kwargs["run_id"] = run_id
        if "on_case_claim" in run_sig.parameters:
            extra_kwargs["on_case_claim"] = on_case_claim

        report = await evaluator.run_benchmark(
            request,
            user_id=owner_id,
            workspace_id=workspace_id,
            custom_samples=samples,
            completed_results=existing,
            on_case_update=on_case_update,
            **extra_kwargs,
        )
        with _get_run_lock(run_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, run_id)
                if row:
                    if row.status in {"cancelling", "cancellation_requested", "cancelled"} or cancel_event.is_set():
                        # Merge any newly finished completed cases before finalizing cancellation
                        state = dict(row.metrics_json or {})
                        existing_map = {f"{item['retrieval_strategy']}:{item['sample_id']}": item for item in (state.get("detailed_results") or [])}
                        for item in report.detailed_results:
                            existing_map[f"{item.retrieval_strategy}:{item.sample_id}"] = item.model_dump(mode="json")
                        state["detailed_results"] = list(existing_map.values())
                        row.metrics_json = state
                        _finalize_cancelled_row(row)
                        db.commit()
                        run_control.publish(run_id, _lightweight_stream_payload(row))
                        return

                    if row.status in {"pausing", "paused"} or pause_event.is_set() or report.status == "paused":
                        state = dict(row.metrics_json or {})
                        existing_map = {f"{item['retrieval_strategy']}:{item['sample_id']}": item for item in (state.get("detailed_results") or [])}
                        for item in report.detailed_results:
                            existing_map[f"{item.retrieval_strategy}:{item.sample_id}"] = item.model_dump(mode="json")
                        state["detailed_results"] = list(existing_map.values())
                        row.metrics_json = state
                        _finalize_paused_row(row)
                        db.commit()
                        run_control.publish(run_id, _lightweight_stream_payload(row))
                        return

                    if row.status in TERMINAL_RUN_STATUSES:
                        return

                    now_dt = datetime.now(timezone.utc)
                    _flush_active_slice(row, now_dt)
                    state = dict(row.metrics_json or {})
                    statuses = dict(state.get("case_statuses") or {})
                    dedup_report = {
                        f"{item.retrieval_strategy}:{item.sample_id}": item
                        for item in report.detailed_results
                    }
                    for k, item in dedup_report.items():
                        if (statuses.get(k) or {}).get("status") != "completed":
                            statuses[k] = {
                                **(statuses.get(k) or {}),
                                "status": "completed",
                                "stage": "Completed",
                                "completed_at": now_dt.isoformat(),
                                "updated_at": now_dt.isoformat(),
                            }
                    state["case_statuses"] = statuses
                    state["detailed_results"] = [item.model_dump(mode="json") for item in dedup_report.values()]
                    failures_map = {
                        f"{item['strategy']}:{item['case_id']}": item
                        for item in (state.get("failed_cases") or [])
                        if isinstance(item, dict) and "strategy" in item and "case_id" in item
                    }
                    for item in report.failed_cases:
                        failures_map[f"{item['strategy']}:{item['case_id']}"] = item
                    for k in dedup_report.keys():
                        failures_map.pop(k, None)
                    state["failed_cases"] = list(failures_map.values())
                    state["summary_markdown_table"] = report.summary_markdown_table

                    case_latencies = sorted(
                        result.latency_ms for result in dedup_report.values() if result.latency_ms >= 0
                    )
                    if case_latencies:
                        state["performance"] = {
                            "execution_duration_ms": round(float(row.accumulated_active_ms or 0.0), 2),
                            "average_case_latency_ms": round(sum(case_latencies) / len(case_latencies), 2),
                            "median_case_latency_ms": round(statistics.median(case_latencies), 2),
                            "p95_case_latency_ms": round(case_latencies[max(0, math.ceil(0.95 * len(case_latencies)) - 1)], 2),
                            "completed_case_measurements": len(case_latencies),
                        }
                    row.completed_at = now_dt
                    row.status = report.status
                    row.worker_id = None
                    row.heartbeat_at = now_dt
                    progress = compute_progress_snapshot(
                        run_id=run_id,
                        run_status=report.status,
                        strategies=request.strategies,
                        sample_ids=sample_ids,
                        case_statuses=statuses,
                        persisted_result_keys=set(dedup_report.keys()),
                        started_at=row.started_at,
                        active_started_at=row.active_started_at,
                        paused_at=row.paused_at,
                        resumed_at=row.resumed_at,
                        completed_at=now_dt,
                        accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                        accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                        stage=("Completed" if report.status == "completed" else ("Failed" if report.status == "failed" else "Partially completed")),
                        stall_threshold_seconds=float(
                            getattr(get_settings(), "EVALUATION_STALL_THRESHOLD_SECONDS", 120.0) or 120.0
                        ),
                        now=now_dt,
                    )
                    progress["performance"] = state.get("performance", {})
                    state["progress"] = progress
                    row.metrics_json = state
                    _sync_evaluation_cases_from_state(db, run_id, request.strategies, sample_ids, statuses, worker_id)
                    is_partial = report.status != "completed"
                    summaries = aggregate_strategy_summaries(
                        request.strategies,
                        list(dedup_report.values()),
                        request,
                        strategy_progress=progress.get("strategy_progress"),
                        is_partial=is_partial,
                    )
                    row.summary_json = [item.model_dump(mode="json") for item in summaries]
                    row.recommended_strategy = (summaries[0].strategy_name if summaries else report.recommended_strategy) or None
                    first_error = state["failed_cases"][0].get("error") if state["failed_cases"] else None
                    row.error_details = None if report.status == "completed" else (
                        f"{len(state['failed_cases'])} evaluation case(s) failed. {first_error or 'Completed cases are preserved.'} Resume to retry failed cases."
                    )
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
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
        with _get_run_lock(run_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, run_id)
                if row and row.status not in {"completed", "failed"}:
                    if row.status in {"pausing", "paused"} or (pause_event.is_set() and not cancel_event.is_set()):
                        _finalize_paused_row(row)
                    else:
                        _finalize_cancelled_row(row)
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
    except Exception:
        logger.exception("Evaluation run %s failed", run_id)
        with _get_run_lock(run_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, run_id)
                if row and row.status not in TERMINAL_RUN_STATUSES:
                    if row.status in {"cancelling", "cancellation_requested"} or cancel_event.is_set():
                        _finalize_cancelled_row(row)
                    elif row.status in {"pausing", "paused"} or pause_event.is_set():
                        _finalize_paused_row(row)
                    else:
                        now_dt = datetime.now(timezone.utc)
                        _flush_active_slice(row, now_dt)
                        row.status = "partially_completed" if (row.metrics_json or {}).get("detailed_results") else "failed"
                        row.worker_id = None
                        row.heartbeat_at = now_dt
                        row.completed_at = now_dt
                        row.error_details = "Evaluation worker failed. Completed cases were saved; resume to retry remaining cases."
                        state = dict(row.metrics_json or {})
                        config = dict(row.configuration_json or {})
                        req_raw = config.get("request") or {}
                        strats = list(req_raw.get("strategies") or [])
                        s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]
                        if strats and s_ids:
                            progress = compute_progress_snapshot(
                                run_id=row.id,
                                run_status=row.status,
                                strategies=strats,
                                sample_ids=s_ids,
                                case_statuses=dict(state.get("case_statuses") or {}),
                                persisted_result_keys=_persisted_result_keys(state),
                                started_at=row.started_at,
                                active_started_at=row.active_started_at,
                                paused_at=row.paused_at,
                                resumed_at=row.resumed_at,
                                completed_at=now_dt,
                                accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                                accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                                stage=("Partially completed" if row.status == "partially_completed" else "Failed"),
                                now=now_dt,
                            )
                            state["progress"] = progress
                            row.metrics_json = state
                            if row.status == "partially_completed" and state.get("detailed_results"):
                                parsed_res = [
                                    SampleEvaluationResult.model_validate(item)
                                    for item in state.get("detailed_results", [])
                                ]
                                partial_sums = aggregate_strategy_summaries(
                                    strats,
                                    parsed_res,
                                    BenchmarkRunRequest.model_validate(req_raw),
                                    strategy_progress=progress.get("strategy_progress"),
                                    is_partial=True,
                                )
                                row.summary_json = [s.model_dump(mode="json") for s in partial_sums]
                                row.recommended_strategy = partial_sums[0].strategy_name if partial_sums else None
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
    finally:
        if control_watcher_task is not None:
            control_watcher_task.cancel()
            await asyncio.gather(control_watcher_task, return_exceptions=True)
        if current_task is not None:
            run_control.detach_task(run_id, current_task)
        run_control.cleanup_run(run_id)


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
    out: List[EvaluationRunSummaryOut] = []
    for r in rows:
        prog = _normalized_progress(r)
        out.append(
            EvaluationRunSummaryOut(
                id=r.id,
                dataset_id=r.dataset_id,
                recommended_strategy=r.recommended_strategy,
                status=r.status,
                is_partial=r.status in {"paused", "pausing", "cancelled", "partially_completed", "running", "resuming", "cancelling", "cancellation_requested"},
                error_details=r.error_details,
                strategy_summaries=r.summary_json or [],
                configuration=r.configuration_json or {},
                progress=prog,
                started_at=_iso(r.started_at),
                paused_at=_iso(getattr(r, "paused_at", None)),
                resumed_at=_iso(getattr(r, "resumed_at", None)),
                active_execution_seconds=float(prog.get("active_execution_seconds") or 0.0),
                paused_duration_seconds=float(prog.get("paused_duration_seconds") or 0.0),
                wall_clock_seconds=float(prog.get("wall_clock_seconds") or 0.0),
                cancel_requested_at=_iso(r.cancel_requested_at),
                cancelled_at=_iso(r.cancelled_at),
                completed_at=_iso(r.completed_at),
                created_at=r.created_at.isoformat(),
            )
        )
    return out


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
        running_runs=base.filter(EvaluationRunRecord.status.in_(list(ACTIVE_RUN_STATUSES))).count(),
        cancelled_runs=base.filter(EvaluationRunRecord.status == "cancelled").count(),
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
    if workspace_id is not None:
        ws = (
            db.query(Workspace)
            .filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id)
            .first()
        )
        if not ws:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found.")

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
        EvaluationRunRecord.status.in_(list(ACTIVE_RUN_STATUSES)),
    ).first()
    if active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Evaluation run {active.id} is already in progress.")

    run_id = f"bench-{uuid4().hex}"
    sample_ids = [s.id for s in custom_samples]
    initial_progress = compute_progress_snapshot(
        run_id=run_id,
        run_status="queued",
        strategies=payload.strategies,
        sample_ids=sample_ids,
        case_statuses={},
        stage="Queued",
    )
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
            "progress": initial_progress,
        },
        summary_json=[],
        status="queued",
    )
    db.add(run_row)
    db.flush()
    _sync_evaluation_cases_from_state(db, run_id, payload.strategies, sample_ids, {})
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        active = db.query(EvaluationRunRecord).filter(
            EvaluationRunRecord.owner_id == current_user.id,
            EvaluationRunRecord.status.in_(list(ACTIVE_RUN_STATUSES)),
        ).first()
        if active:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Evaluation run {active.id} is already in progress.",
            ) from exc
        raise
    logger.info(
        "Evaluation run created",
        extra={
            "evaluation_run_id": run_id,
            "dataset_id": dataset_id,
            "total_cases": len(payload.strategies) * len(sample_ids),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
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


@router.get("/runs/{run_id}/stream", summary="Stream real-time evaluation progress via Server-Sent Events")
async def stream_evaluation_run(
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    row = db.query(EvaluationRunRecord).filter(
        EvaluationRunRecord.id == run_id,
        EvaluationRunRecord.owner_id == current_user.id,
    ).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")

    initial_payload = _lightweight_stream_payload(row)
    owner_id = current_user.id

    async def event_stream() -> AsyncIterator[str]:
        queue = run_control.subscribe(run_id)
        try:
            def _format_evt(event_name: str, data: Dict[str, Any]) -> str:
                return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"

            last_sig: Optional[str] = None
            first_status = str(initial_payload.get("status") or "")
            yield _format_evt("progress", initial_payload)
            if first_status in TERMINAL_RUN_STATUSES or first_status == "paused":
                term_evt = (
                    "paused"
                    if first_status == "paused"
                    else ("cancelled" if first_status == "cancelled" else ("failed" if first_status == "failed" else "complete"))
                )
                yield _format_evt(term_evt, initial_payload)
                return

            last_sig = json.dumps(initial_payload, sort_keys=True)
            last_keepalive = time.monotonic()

            while True:
                pushed: Optional[Dict[str, Any]] = None
                try:
                    pushed = await asyncio.wait_for(queue.get(), timeout=0.65)
                except asyncio.TimeoutError:
                    pushed = None

                if pushed is None:
                    with SessionLocal() as poll_db:
                        latest = (
                            poll_db.query(EvaluationRunRecord)
                            .filter(
                                EvaluationRunRecord.id == run_id,
                                EvaluationRunRecord.owner_id == owner_id,
                            )
                            .first()
                        )
                        if not latest:
                            return
                        pushed = _lightweight_stream_payload(latest)

                sig = json.dumps(pushed, sort_keys=True)
                st = str(pushed.get("status") or "")
                if sig != last_sig:
                    last_sig = sig
                    yield _format_evt("progress", pushed)
                    last_keepalive = time.monotonic()
                elif time.monotonic() - last_keepalive >= 10.0:
                    yield ": keepalive\n\n"
                    last_keepalive = time.monotonic()

                if st in TERMINAL_RUN_STATUSES or st == "paused":
                    term_evt = (
                        "paused"
                        if st == "paused"
                        else ("cancelled" if st == "cancelled" else ("failed" if st == "failed" else "complete"))
                    )
                    yield _format_evt(term_evt, pushed)
                    return
        finally:
            run_control.unsubscribe(run_id, queue)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/runs/{run_id}/pause", response_model=BenchmarkRunResponse, summary="Pause an active evaluation run at a durable checkpoint")
async def pause_evaluation_run(
    run_id: str,
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    with _get_run_lock(run_id):
        row = _query_run_for_update(db, run_id, owner_id=current_user.id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")

        run_workspace = (row.configuration_json or {}).get("workspace_id")
        if workspace_id is not None:
            ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
            if not ws or (run_workspace is not None and run_workspace != workspace_id):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found for this evaluation run.")

        if row.status in TERMINAL_RUN_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Evaluation run has already finished with status '{row.status}' and cannot be paused.",
            )
        if row.status in {"cancelling", "cancellation_requested"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Evaluation run is currently cancelling and cannot be paused.",
            )
        if row.status in {"paused", "pausing"}:
            run_control.request_pause(run_id)
            return _run_report(row)

        now_dt = datetime.now(timezone.utc)
        logger.info(
            "Evaluation pause requested",
            extra={
                "evaluation_run_id": run_id,
                "previous_status": row.status,
                "timestamp": now_dt.isoformat(),
            },
        )
        if row.status == "queued":
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(EvaluationRunRecord.id == run_id, EvaluationRunRecord.status == "queued")
                .values(status="paused", paused_at=now_dt, worker_id=None)
            )
            if updated.rowcount == 1:
                db.commit()
                db.refresh(row)
                _finalize_paused_row(row)
                db.commit()
                run_control.request_pause(run_id)
                run_control.publish(run_id, _lightweight_stream_payload(row))
                return _run_report(row)
            db.rollback()
            db.refresh(row)

        if row.status in {"running", "resuming"}:
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.status.in_(["running", "resuming"]),
                )
                .values(status="pausing")
            )
            if updated.rowcount == 1:
                db.commit()
                db.refresh(row)
                state = dict(row.metrics_json or {})
                config = dict(row.configuration_json or {})
                req_raw = config.get("request") or {}
                strats = list(req_raw.get("strategies") or [])
                s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]
                state["progress"] = compute_progress_snapshot(
                    run_id=row.id,
                    run_status="pausing",
                    strategies=strats,
                    sample_ids=s_ids,
                    case_statuses=dict(state.get("case_statuses") or {}),
                    persisted_result_keys=_persisted_result_keys(state),
                    started_at=row.started_at,
                    active_started_at=row.active_started_at,
                    paused_at=row.paused_at,
                    resumed_at=row.resumed_at,
                    accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                    accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                    stage="Pausing evaluation...",
                    now=now_dt,
                )
                row.metrics_json = state
                row.error_details = "Pausing evaluation after in-flight cases..."
                db.commit()
                run_control.request_pause(run_id)
                run_control.publish(run_id, _lightweight_stream_payload(row))
                await asyncio.sleep(0.05)
                db.expire_all()
                refreshed = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
                if refreshed:
                    return _run_report(refreshed)

        db.refresh(row)
        return _run_report(row)


@router.post("/runs/{run_id}/cancel", response_model=BenchmarkRunResponse, summary="Cancel an active or paused evaluation run")
async def cancel_evaluation_run(
    run_id: str,
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    with _get_run_lock(run_id):
        row = _query_run_for_update(db, run_id, owner_id=current_user.id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")

        run_workspace = (row.configuration_json or {}).get("workspace_id")
        if workspace_id is not None:
            ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
            if not ws or (run_workspace is not None and run_workspace != workspace_id):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found for this evaluation run.")

        if row.status in {"completed", "partially_completed", "failed"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Evaluation run has already finished with status '{row.status}' and cannot be cancelled.",
            )

        if row.status in {"cancelled", "cancelling", "cancellation_requested"}:
            run_control.request_cancel(run_id)
            return _run_report(row)

        now_dt = datetime.now(timezone.utc)
        logger.info(
            "Evaluation cancellation requested",
            extra={
                "evaluation_run_id": run_id,
                "previous_status": row.status,
                "timestamp": now_dt.isoformat(),
            },
        )
        if row.status in {"queued", "paused"}:
            prev_status = row.status
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(EvaluationRunRecord.id == run_id, EvaluationRunRecord.status == prev_status)
                .values(status="cancelled", cancel_requested_at=now_dt, cancelled_at=now_dt, completed_at=now_dt, worker_id=None)
            )
            if updated.rowcount == 1:
                db.commit()
                db.refresh(row)
                _finalize_cancelled_row(row)
                db.commit()
                run_control.request_cancel(run_id)
                run_control.publish(run_id, _lightweight_stream_payload(row))
                return _run_report(row)
            db.rollback()
            db.refresh(row)

        if row.status in {"running", "pausing", "resuming"}:
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.status.in_(["running", "pausing", "resuming"]),
                )
                .values(status="cancelling", cancel_requested_at=now_dt)
            )
            if updated.rowcount == 1:
                db.commit()
                db.refresh(row)
                state = dict(row.metrics_json or {})
                config = dict(row.configuration_json or {})
                req_raw = config.get("request") or {}
                strats = list(req_raw.get("strategies") or [])
                s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]
                state["progress"] = compute_progress_snapshot(
                    run_id=row.id,
                    run_status="cancelling",
                    strategies=strats,
                    sample_ids=s_ids,
                    case_statuses=dict(state.get("case_statuses") or {}),
                    persisted_result_keys=_persisted_result_keys(state),
                    started_at=row.started_at,
                    active_started_at=row.active_started_at,
                    paused_at=row.paused_at,
                    resumed_at=row.resumed_at,
                    accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                    accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                    stage="Cancelling evaluation...",
                    now=now_dt,
                )
                row.metrics_json = state
                row.error_details = "Cancelling evaluation..."
                db.commit()
                run_control.request_cancel(run_id)
                run_control.publish(run_id, _lightweight_stream_payload(row))
                await asyncio.sleep(0.05)
                db.expire_all()
                refreshed = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
                if refreshed:
                    return _run_report(refreshed)

        db.refresh(row)
        return _run_report(row)


@router.post("/runs/{run_id}/resume", response_model=BenchmarkRunResponse, status_code=status.HTTP_202_ACCEPTED, summary="Resume a paused or failed evaluation run from its checkpoint")
async def resume_evaluation_run(
    run_id: str,
    payload: Optional[ResumeEvaluationRequest] = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    opts = payload or ResumeEvaluationRequest()
    with _get_run_lock(run_id):
        row = _query_run_for_update(db, run_id, owner_id=current_user.id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
        if row.status in ACTIVE_RUN_STATUSES:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This evaluation run is already active.")
        if row.status == "completed":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Evaluation run has already completed and cannot be resumed.",
            )
        if row.status == "cancelled":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cancelled evaluation runs cannot be resumed. Start a new evaluation run instead.",
            )
        if row.status not in {"paused", "partially_completed", "failed"}:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Evaluation run in status '{row.status}' cannot be resumed.",
            )

        other_active = db.query(EvaluationRunRecord).filter(
            EvaluationRunRecord.owner_id == current_user.id,
            EvaluationRunRecord.id != run_id,
            EvaluationRunRecord.status.in_(list(ACTIVE_RUN_STATUSES)),
        ).first()
        if other_active:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=f"Evaluation run {other_active.id} is already in progress.")

        configuration = dict(row.configuration_json or {})
        if not configuration.get("request") or not (row.metrics_json or {}).get("samples_snapshot"):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This run predates resumable case persistence and cannot be resumed.")

        now_dt = datetime.now(timezone.utc)
        state = dict(row.metrics_json or {})
        statuses = dict(state.get("case_statuses") or {})
        if opts.rerun_completed:
            state["detailed_results"] = []
            state["failed_cases"] = []
            statuses = {}
        else:
            reset_statuses = {"running"}
            if opts.rerun_failed:
                reset_statuses.add("failed")
                state["failed_cases"] = []
            for key, entry in list(statuses.items()):
                if isinstance(entry, dict) and entry.get("status") in reset_statuses:
                    statuses[key] = {**entry, "status": "pending", "error": None, "stage": "Resuming from checkpoint", "completed_at": None}
        state["case_statuses"] = statuses

        req_raw = configuration.get("request") or {}
        strats = list(req_raw.get("strategies") or [])
        s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]

        _flush_paused_slice(row, now_dt)
        row.status = "resuming"
        row.worker_id = None
        row.heartbeat_at = None
        row.resumed_at = now_dt
        row.cancel_requested_at = None
        row.cancelled_at = None
        row.completed_at = None
        row.error_details = None
        state["progress"] = compute_progress_snapshot(
            run_id=row.id,
            run_status="resuming",
            strategies=strats,
            sample_ids=s_ids,
            case_statuses=statuses,
            persisted_result_keys=_persisted_result_keys(state),
            started_at=row.started_at,
            active_started_at=row.active_started_at,
            paused_at=row.paused_at,
            resumed_at=row.resumed_at,
            accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
            accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
            stage="Resuming from checkpoint",
            now=now_dt,
        )
        row.metrics_json = state
        _sync_evaluation_cases_from_state(db, row.id, strats, s_ids, statuses)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another evaluation run is already active for this account.",
            ) from exc
        logger.info(
            "Evaluation resume requested",
            extra={
                "evaluation_run_id": run_id,
                "timestamp": now_dt.isoformat(),
            },
        )
        run_control.clear_cancel(run_id)
        run_control.publish(run_id, _lightweight_stream_payload(row))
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
