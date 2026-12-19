"""RAG Evaluation, Custom Datasets, and Historical Benchmark Runs (DB-Persisted)."""

import asyncio
import anyio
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
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, object_session

from app.api.deps import get_metrics_evaluator
from app.core.config import get_settings
from app.core.security import get_current_user, get_current_user_detached
from app.db.database import SessionLocal, get_db
from app.db.models import (
    EvaluationCaseRecord,
    EvaluationDatasetRecord,
    EvaluationRunRecord,
    EvaluationTransitionRecord,
    User,
    Workspace,
)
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
    can_transition_run,
    canonical_lifecycle_state,
    compute_progress_snapshot,
    run_control,
)
from app.retrieval.sparse_bm25 import sync_bm25_index_from_db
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
    lifecycle_state: Optional[str] = None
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
    lifecycle_epoch: int = 1
    last_transition_source: Optional[str] = None
    last_transition_reason: Optional[str] = None
    created_at: str


_RUN_LOCKS_GUARD = threading.Lock()
_RUN_MUTATION_LOCKS: Dict[str, threading.Lock] = {}
_MAX_RUN_LOCKS = 512


def _get_run_lock(run_id: str) -> threading.Lock:
    with _RUN_LOCKS_GUARD:
        lock = _RUN_MUTATION_LOCKS.pop(run_id, None)
        if lock is None:
            lock = threading.Lock()
        _RUN_MUTATION_LOCKS[run_id] = lock
        if len(_RUN_MUTATION_LOCKS) > _MAX_RUN_LOCKS:
            for old_key in list(_RUN_MUTATION_LOCKS.keys()):
                if len(_RUN_MUTATION_LOCKS) <= _MAX_RUN_LOCKS:
                    break
                if old_key != run_id and not _RUN_MUTATION_LOCKS[old_key].locked():
                    _RUN_MUTATION_LOCKS.pop(old_key, None)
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


def _kick_embedded_worker() -> None:
    """Wake in-process worker or lazily ensure embedded worker loop is running."""
    settings = get_settings()
    run_control.notify_worker()
    if settings.EVALUATION_EMBEDDED_WORKER and settings.APP_ENV != "testing":
        try:
            from app.worker import ensure_embedded_worker_running

            ensure_embedded_worker_running()
        except Exception:
            logger.debug("Deferred embedded worker check", exc_info=True)


def _record_run_transition(
    db: Optional[Session],
    row: EvaluationRunRecord,
    *,
    previous_status: Optional[str],
    new_status: str,
    trigger_source: str,
    trigger_reason: str,
    worker_id: Optional[str] = None,
    exception_details: Optional[str] = None,
    now_dt: Optional[datetime] = None,
) -> None:
    """Persist structured evaluation lifecycle transition metadata and emit audit log."""
    ts = now_dt or datetime.now(timezone.utc)
    if previous_status is not None and not can_transition_run(previous_status, new_status):
        logger.warning(
            "Unexpected evaluation state transition recorded",
            extra={
                "evaluation_run_id": row.id,
                "previous_status": previous_status,
                "new_status": new_status,
                "trigger_source": trigger_source,
                "trigger_reason": trigger_reason,
                "worker_id": worker_id,
                "transition_timestamp": ts.isoformat(),
            },
        )
    epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)
    row.last_transition_source = trigger_source[:48]
    row.last_transition_reason = trigger_reason[:2000]
    if db is not None:
        db.add(
            EvaluationTransitionRecord(
                evaluation_run_id=row.id,
                previous_status=previous_status,
                new_status=new_status,
                lifecycle_epoch=epoch,
                trigger_source=trigger_source[:48],
                trigger_reason=trigger_reason[:2000],
                worker_id=worker_id,
                exception_details=exception_details[:4000] if exception_details else None,
                created_at=ts,
            )
        )
    log_fn = logger.warning if trigger_source in {"WORKER_FAILURE", "EXECUTION_TIMEOUT", "WORKER_LOST", "AUTOMATIC_PAUSE"} else logger.info
    log_fn(
        "Evaluation lifecycle transition",
        extra={
            "evaluation_run_id": row.id,
            "previous_status": previous_status,
            "new_status": new_status,
            "lifecycle_epoch": epoch,
            "transition_timestamp": ts.isoformat(),
            "trigger_source": trigger_source,
            "trigger_reason": trigger_reason,
            "worker_id": worker_id,
            "exception_details": exception_details[:500] if exception_details else None,
        },
    )


def _reconcile_unfinished_cases_for_resume(
    db: Session,
    row: EvaluationRunRecord,
    *,
    rerun_completed: bool = False,
    rerun_failed: bool = True,
    now_dt: Optional[datetime] = None,
) -> tuple[List[str], List[str], Dict[str, Any], int]:
    """Reconcile persisted detailed_results, case_statuses, and EvaluationCaseRecord rows before Resume."""
    now_dt = now_dt or datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    configuration = dict(row.configuration_json or {})
    state = dict(row.metrics_json or {})
    req_raw = configuration.get("request") or {}
    strats = list(req_raw.get("strategies") or [])
    s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]

    if rerun_completed:
        state["detailed_results"] = []
        state["failed_cases"] = []
        persisted_keys: Set[str] = set()
        statuses: Dict[str, Any] = {}
    else:
        raw_results = list(state.get("detailed_results") or [])
        dedup_res: Dict[str, Dict[str, Any]] = {}
        for item in raw_results:
            if isinstance(item, dict) and item.get("retrieval_strategy") and item.get("sample_id"):
                k = f"{item['retrieval_strategy']}:{item['sample_id']}"
                dedup_res[k] = item
        state["detailed_results"] = list(dedup_res.values())
        persisted_keys = set(dedup_res.keys())
        statuses = dict(state.get("case_statuses") or {})
        if rerun_failed:
            state["failed_cases"] = []

    db_cases = {
        f"{c.strategy_id}:{c.sample_id}": c
        for c in db.query(EvaluationCaseRecord).filter(EvaluationCaseRecord.evaluation_run_id == row.id).all()
    }

    pending_count = 0
    for strat in strats:
        for sid in s_ids:
            key = f"{strat}:{sid}"
            entry = dict(statuses.get(key) or {})
            db_case = db_cases.get(key)
            current_st = str(entry.get("status") or (db_case.status if db_case else "pending"))

            if key in persisted_keys and not rerun_completed:
                if current_st != "completed":
                    statuses[key] = {
                        **entry,
                        "status": "completed",
                        "error": None,
                        "stage": "Completed",
                        "completed_at": entry.get("completed_at") or now_iso,
                        "updated_at": now_iso,
                    }
                continue

            if current_st == "failed" and not rerun_failed and not rerun_completed:
                statuses[key] = {**entry, "status": "failed"}
                continue

            if current_st == "skipped" and not rerun_completed:
                statuses[key] = {**entry, "status": "skipped"}
                continue

            # Reset any pending, running (interrupted), cancelled, pausing, stale-completed, or retriable failed case
            statuses[key] = {
                **entry,
                "status": "pending",
                "error": None,
                "stage": "Resuming from checkpoint",
                "completed_at": None,
                "updated_at": now_iso,
            }
            pending_count += 1

    state["case_statuses"] = statuses
    row.metrics_json = state
    _sync_evaluation_cases_from_state(db, row.id, strats, s_ids, statuses, worker_id=None)
    return strats, s_ids, state, pending_count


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
                elif st == "pending":
                    row.worker_id = None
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
    expected_epoch: Optional[int] = None,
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
            if expected_epoch is not None and int(getattr(run_row, "lifecycle_epoch", 1) or 1) != expected_epoch:
                return False
            if worker_id is not None and run_row.worker_id not in (None, worker_id):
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
        "lifecycle_state": canonical_lifecycle_state(row.status),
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
        "lifecycle_epoch": int(getattr(row, "lifecycle_epoch", 1) or 1),
        "last_transition_source": getattr(row, "last_transition_source", None),
        "last_transition_reason": getattr(row, "last_transition_reason", None),
    }


def _finalize_paused_row(
    row: EvaluationRunRecord,
    *,
    error_message: str = "Evaluation paused at checkpoint. Completed cases and metrics are preserved.",
    trigger_source: str = "USER_PAUSE",
    trigger_reason: Optional[str] = None,
    worker_id: Optional[str] = None,
    exception_details: Optional[str] = None,
) -> None:
    """Persist durable PAUSED checkpoint cleanly while freezing active execution time."""
    if row.status in TERMINAL_RUN_STATUSES or row.status == "paused":
        return

    prev_status = row.status
    effective_worker = worker_id or row.worker_id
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
    if sess is not None:
        if strategies and sample_ids:
            _sync_evaluation_cases_from_state(sess, row.id, strategies, sample_ids, statuses)
        # Ensure any claimed-but-unrecorded running rows return cleanly to pending
        sess.execute(
            update(EvaluationCaseRecord)
            .where(
                EvaluationCaseRecord.evaluation_run_id == row.id,
                EvaluationCaseRecord.status == "running",
            )
            .values(status="pending", completed_at=None, stage="Paused at checkpoint", updated_at=now_dt)
        )
        _record_run_transition(
            sess,
            row,
            previous_status=prev_status,
            new_status="paused",
            trigger_source=trigger_source,
            trigger_reason=trigger_reason or error_message,
            worker_id=effective_worker,
            exception_details=exception_details,
            now_dt=now_dt,
        )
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
    trigger_source: str = "USER_CANCEL",
    trigger_reason: Optional[str] = None,
    worker_id: Optional[str] = None,
    exception_details: Optional[str] = None,
) -> None:
    """Persist terminal cancelled state cleanly without overwriting completed results."""
    if row.status in {"completed", "failed"}:
        return

    prev_status = row.status
    effective_worker = worker_id or row.worker_id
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
    if sess is not None:
        if strategies and sample_ids:
            _sync_evaluation_cases_from_state(sess, row.id, strategies, sample_ids, statuses)
        _record_run_transition(
            sess,
            row,
            previous_status=prev_status,
            new_status="cancelled",
            trigger_source=trigger_source,
            trigger_reason=trigger_reason or error_message,
            worker_id=effective_worker,
            exception_details=exception_details,
            now_dt=now_dt,
        )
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
        lifecycle_state=canonical_lifecycle_state(row.status),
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
        lifecycle_epoch=int(getattr(row, "lifecycle_epoch", 1) or 1),
        last_transition_source=getattr(row, "last_transition_source", None),
        last_transition_reason=getattr(row, "last_transition_reason", None),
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
    run_epoch: Optional[int] = None
    cancel_event: Optional[asyncio.Event] = None
    pause_event: Optional[asyncio.Event] = None
    current_task = asyncio.current_task()
    control_watcher_task: Optional[asyncio.Task[None]] = None

    try:
        with _get_run_lock(run_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, run_id)
                if not row:
                    return
                run_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)
                if worker_id is not None and row.worker_id not in (None, worker_id):
                    return
                if row.status in {"cancelling", "cancellation_requested", "cancelled"}:
                    cancel_event = run_control.register_run(run_id, epoch=run_epoch)
                    cancel_event.set()
                    _finalize_cancelled_row(
                        row,
                        trigger_source="USER_CANCEL",
                        trigger_reason="Run was already cancelling/cancelled prior to worker start.",
                        worker_id=worker_id,
                    )
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
                    return
                if row.status in {"pausing", "paused"}:
                    pause_event = run_control.register_pause(run_id, epoch=run_epoch)
                    pause_event.set()
                    _finalize_paused_row(
                        row,
                        trigger_source="USER_PAUSE",
                        trigger_reason="Run was already pausing/paused prior to worker start.",
                        worker_id=worker_id,
                    )
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
                    return
                if row.status in TERMINAL_RUN_STATUSES:
                    return

                cancel_event = run_control.register_run(run_id, epoch=run_epoch)
                pause_event = run_control.register_pause(run_id, epoch=run_epoch)
                if current_task is not None:
                    run_control.attach_task(run_id, current_task)

                now_dt = datetime.now(timezone.utc)
                dataset_id = row.dataset_id
                prev_status = row.status
                was_resuming = prev_status == "resuming" or getattr(row, "paused_at", None) is not None or row.resumed_at is not None
                _flush_paused_slice(row, now_dt)
                row.status = "running"
                row.worker_id = worker_id or row.worker_id
                row.started_at = row.started_at or now_dt
                row.active_started_at = row.active_started_at or now_dt
                if was_resuming:
                    row.resumed_at = row.resumed_at or now_dt
                row.heartbeat_at = now_dt
                configuration = dict(row.configuration_json or {})
                state = dict(row.metrics_json or {})
                samples = [GoldenSample.model_validate(item) for item in state.get("samples_snapshot", [])]
                existing: Dict[str, SampleEvaluationResult] = {}
                for item in state.get("detailed_results", []) or []:
                    try:
                        parsed_item = SampleEvaluationResult.model_validate(item)
                        existing[f"{parsed_item.retrieval_strategy}:{parsed_item.sample_id}"] = parsed_item
                    except Exception:
                        continue
                request = BenchmarkRunRequest.model_validate(configuration["request"])
                sample_ids = [s.id for s in samples]
                statuses = dict(state.get("case_statuses") or {})
                for strat in request.strategies:
                    for sid in sample_ids:
                        k = f"{strat}:{sid}"
                        entry = dict(statuses.get(k) or {})
                        if k in existing:
                            statuses[k] = {
                                **entry,
                                "status": "completed",
                                "error": None,
                                "stage": "Completed",
                                "completed_at": entry.get("completed_at") or now_dt.isoformat(),
                            }
                        elif entry.get("status") in {"running", "cancelled", "pausing", "completed"}:
                            statuses[k] = {
                                **entry,
                                "status": "pending",
                                "error": None,
                                "stage": "Ready for worker",
                                "completed_at": None,
                            }
                state["case_statuses"] = statuses
                state["detailed_results"] = [item.model_dump(mode="json") for item in existing.values()]
                _sync_evaluation_cases_from_state(db, run_id, request.strategies, sample_ids, statuses, worker_id=None)
                state["progress"] = compute_progress_snapshot(
                    run_id=run_id,
                    run_status="running",
                    strategies=request.strategies,
                    sample_ids=sample_ids,
                    case_statuses=statuses,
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
                if prev_status in {"queued", "resuming"}:
                    _record_run_transition(
                        db,
                        row,
                        previous_status=prev_status,
                        new_status="running",
                        trigger_source="WORKER_CLAIM",
                        trigger_reason=(
                            "Coordinator claimed resumed evaluation run from checkpoint."
                            if was_resuming
                            else "Coordinator claimed queued evaluation run."
                        ),
                        worker_id=worker_id,
                        now_dt=now_dt,
                    )
                db.commit()
                run_control.publish(run_id, _lightweight_stream_payload(row))

        assert cancel_event is not None and pause_event is not None and run_epoch is not None

        async def _watch_db_control() -> None:
            settings_local = get_settings()
            heartbeat_interval = max(
                2.0,
                min(
                    10.0,
                    float(getattr(settings_local, "EVALUATION_HEARTBEAT_INTERVAL_SECONDS", 10.0) or 10.0),
                    float(getattr(settings_local, "EVALUATION_WORKER_LEASE_SECONDS", 240) or 240) / 4.0,
                ),
            )
            last_heartbeat_mono = time.monotonic()

            def _poll_and_heartbeat(should_bump_hb: bool) -> tuple[bool, Optional[str]]:
                with SessionLocal() as check_db:
                    rec = (
                        check_db.query(
                            EvaluationRunRecord.status,
                            EvaluationRunRecord.lifecycle_epoch,
                            EvaluationRunRecord.worker_id,
                        )
                        .filter(EvaluationRunRecord.id == run_id)
                        .first()
                    )
                    if not rec:
                        return True, None
                    status_val, db_epoch, db_worker = rec
                    if int(db_epoch or 1) != run_epoch or (
                        worker_id is not None and db_worker not in (None, worker_id)
                    ):
                        cancel_event.set()
                        return True, status_val
                    if status_val in {"cancelling", "cancellation_requested", "cancelled"}:
                        cancel_event.set()
                        run_control.request_cancel(run_id, epoch=run_epoch)
                        return True, status_val
                    if status_val in {"pausing", "paused"}:
                        pause_event.set()
                        run_control.request_pause(run_id, epoch=run_epoch)
                    elif should_bump_hb and status_val in {"running"}:
                        hb_dt = datetime.now(timezone.utc)
                        check_db.execute(
                            update(EvaluationRunRecord)
                            .where(
                                EvaluationRunRecord.id == run_id,
                                EvaluationRunRecord.lifecycle_epoch == run_epoch,
                                EvaluationRunRecord.status == "running",
                                *(
                                    (EvaluationRunRecord.worker_id == worker_id,)
                                    if worker_id is not None
                                    else ()
                                ),
                            )
                            .values(heartbeat_at=hb_dt)
                        )
                        check_db.commit()
                        return False, "bumped"
                    if status_val in {"completed", "failed", "partially_completed", None}:
                        return True, status_val
                    return False, status_val

            consecutive_watch_errors = 0
            while not cancel_event.is_set():
                try:
                    await asyncio.sleep(0.30)
                    now_mono = time.monotonic()
                    should_bump_hb = (now_mono - last_heartbeat_mono) >= heartbeat_interval
                    should_stop, tag = await asyncio.to_thread(_poll_and_heartbeat, should_bump_hb)
                    consecutive_watch_errors = 0
                    if tag == "bumped":
                        last_heartbeat_mono = now_mono
                    if should_stop:
                        return
                except asyncio.CancelledError:
                    raise
                except Exception as watch_exc:
                    consecutive_watch_errors += 1
                    if consecutive_watch_errors in {1, 5, 20}:
                        logger.warning(
                            "Evaluation DB control watcher transient error; retrying cleanly",
                            extra={
                                "evaluation_run_id": run_id,
                                "worker_id": worker_id,
                                "consecutive_errors": consecutive_watch_errors,
                                "error": str(watch_exc)[:240],
                            },
                        )

        control_watcher_task = asyncio.create_task(_watch_db_control())
        cached_parsed_results: Dict[str, SampleEvaluationResult] = dict(existing)

        def persist_case(case_key: str, case_status: str, result: Optional[SampleEvaluationResult], error: Optional[str], stage: str) -> None:
            with _get_run_lock(run_id):
                with SessionLocal() as db:
                    row = _query_run_for_update(db, run_id)
                    if not row:
                        return
                    if int(getattr(row, "lifecycle_epoch", 1) or 1) != run_epoch or (
                        worker_id is not None and row.worker_id not in (None, worker_id)
                    ):
                        cancel_event.set()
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

                    # Prevent starting new cases once user pause was requested, while letting in-flight completions persist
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
                        parsed_start = _parse_iso_dt(started_iso) if started_iso else None
                        if parsed_start is not None:
                            exec_duration_ms = round(max(0.0, (now_dt - parsed_start).total_seconds() * 1000.0), 2)
                        elif result is not None and result.latency_ms >= 0:
                            exec_duration_ms = float(result.latency_ms)

                    statuses[case_key] = {
                        **previous,
                        "status": case_status,
                        "error": None if case_status == "pending" else error,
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
                        cached_parsed_results[case_key] = result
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
                        for rk, r_item in results.items():
                            if rk not in cached_parsed_results:
                                try:
                                    cached_parsed_results[rk] = SampleEvaluationResult.model_validate(r_item)
                                except Exception:
                                    continue
                        parsed_res = list(cached_parsed_results.values())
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
            await asyncio.to_thread(persist_case, case_key, case_status, result, error, stage)

        async def on_case_claim(_case_key: str, strat: str, sid: str) -> bool:
            return await asyncio.to_thread(claim_evaluation_case, run_id, strat, sid, worker_id, run_epoch)

        run_sig = inspect.signature(evaluator.run_benchmark)
        extra_kwargs: Dict[str, Any] = {}
        if "cancel_event" in run_sig.parameters:
            extra_kwargs["cancel_event"] = cancel_event
        if "pause_event" in run_sig.parameters:
            extra_kwargs["pause_event"] = pause_event
        if "run_id" in run_sig.parameters:
            extra_kwargs["run_id"] = run_id
        if "run_epoch" in run_sig.parameters:
            extra_kwargs["run_epoch"] = run_epoch
        if "on_case_claim" in run_sig.parameters:
            extra_kwargs["on_case_claim"] = on_case_claim

        def _sync_bm25_scope() -> None:
            bm25_index = getattr(getattr(evaluator, "retriever", None), "bm25_index", None)
            if bm25_index is None or not hasattr(bm25_index, "sync_scope_chunks"):
                return
            with SessionLocal() as sync_db:
                sync_bm25_index_from_db(
                    sync_db,
                    bm25_index,
                    owner_id=owner_id,
                    workspace_id=workspace_id,
                )

        try:
            await asyncio.to_thread(_sync_bm25_scope)
        except Exception:
            logger.warning(
                "BM25 workspace synchronization skipped prior to benchmark execution",
                extra={"evaluation_run_id": run_id, "owner_id": owner_id, "workspace_id": workspace_id},
                exc_info=True,
            )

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
                    if int(getattr(row, "lifecycle_epoch", 1) or 1) != run_epoch or (
                        worker_id is not None and row.worker_id not in (None, worker_id)
                    ):
                        return
                    if row.status in {"cancelling", "cancellation_requested", "cancelled"} or cancel_event.is_set():
                        # Merge any newly finished completed cases before finalizing cancellation
                        state = dict(row.metrics_json or {})
                        existing_map = {f"{item['retrieval_strategy']}:{item['sample_id']}": item for item in (state.get("detailed_results") or [])}
                        for item in report.detailed_results:
                            existing_map[f"{item.retrieval_strategy}:{item.sample_id}"] = item.model_dump(mode="json")
                        state["detailed_results"] = list(existing_map.values())
                        row.metrics_json = state
                        _finalize_cancelled_row(
                            row,
                            trigger_source="USER_CANCEL",
                            trigger_reason="Evaluation cancelled cleanly after stopping active cases.",
                            worker_id=worker_id,
                        )
                        db.commit()
                        run_control.publish(run_id, _lightweight_stream_payload(row))
                        return

                    if row.status in {"pausing", "paused"} or (
                        pause_event.is_set() and not cancel_event.is_set()
                    ):
                        state = dict(row.metrics_json or {})
                        existing_map = {f"{item['retrieval_strategy']}:{item['sample_id']}": item for item in (state.get("detailed_results") or [])}
                        for item in report.detailed_results:
                            existing_map[f"{item.retrieval_strategy}:{item.sample_id}"] = item.model_dump(mode="json")
                        state["detailed_results"] = list(existing_map.values())
                        row.metrics_json = state
                        _finalize_paused_row(
                            row,
                            trigger_source="USER_PAUSE",
                            trigger_reason="Evaluation paused at durable checkpoint by user request.",
                            worker_id=worker_id,
                        )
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
                    prev_status = row.status
                    total_expected_cases = len(request.strategies) * len(sample_ids)
                    if not state["failed_cases"] and len(dedup_report) >= total_expected_cases:
                        final_run_status = "completed"
                    elif dedup_report:
                        final_run_status = "partially_completed"
                    else:
                        final_run_status = "failed"
                    row.completed_at = now_dt
                    row.status = final_run_status
                    row.worker_id = None
                    row.heartbeat_at = now_dt
                    progress = compute_progress_snapshot(
                        run_id=run_id,
                        run_status=final_run_status,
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
                        stage=("Completed" if final_run_status == "completed" else ("Failed" if final_run_status == "failed" else "Partially completed")),
                        stall_threshold_seconds=float(
                            getattr(get_settings(), "EVALUATION_STALL_THRESHOLD_SECONDS", 120.0) or 120.0
                        ),
                        now=now_dt,
                    )
                    progress["performance"] = state.get("performance", {})
                    state["progress"] = progress
                    row.metrics_json = state
                    _sync_evaluation_cases_from_state(db, run_id, request.strategies, sample_ids, statuses, worker_id)
                    is_partial = final_run_status != "completed"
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
                    row.error_details = None if final_run_status == "completed" else (
                        f"{len(state['failed_cases'])} evaluation case(s) failed. {first_error or 'Completed cases are preserved.'} Resume to retry failed cases."
                    )
                    trigger_src = "COMPLETION"
                    trigger_rsn = "All evaluation cases reached completion."
                    if final_run_status != "completed":
                        err_lower = (first_error or "").lower()
                        if "rate limit" in err_lower or "quota" in err_lower:
                            trigger_src = "PROVIDER_RATE_LIMIT"
                            trigger_rsn = "One or more evaluation cases failed after bounded rate-limit retries; remaining cases executed normally."
                        elif "timeout" in err_lower or "timed out" in err_lower:
                            trigger_src = "EXECUTION_TIMEOUT"
                            trigger_rsn = "One or more evaluation cases timed out."
                        else:
                            trigger_src = "WORKER_FAILURE"
                            trigger_rsn = "One or more evaluation cases failed during execution."
                    _record_run_transition(
                        db,
                        row,
                        previous_status=prev_status,
                        new_status=final_run_status,
                        trigger_source=trigger_src,
                        trigger_reason=trigger_rsn,
                        worker_id=worker_id,
                        exception_details=first_error,
                        now_dt=now_dt,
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
                if row and (run_epoch is None or int(getattr(row, "lifecycle_epoch", 1) or 1) == run_epoch) and (
                    worker_id is None or row.worker_id in (None, worker_id)
                ):
                    if row.status in {"completed", "failed", "cancelled", "paused"}:
                        return
                    is_user_pause = bool(
                        row.status in {"pausing", "paused"}
                        or (pause_event is not None and pause_event.is_set() and (cancel_event is None or not cancel_event.is_set()))
                    )
                    is_user_cancel = bool(
                        row.status in {"cancelling", "cancellation_requested"}
                        or (cancel_event is not None and cancel_event.is_set())
                    )
                    if is_user_cancel:
                        _finalize_cancelled_row(
                            row,
                            trigger_source="USER_CANCEL",
                            trigger_reason="Evaluation task cancelled by user request.",
                            worker_id=worker_id,
                        )
                    elif is_user_pause:
                        _finalize_paused_row(
                            row,
                            trigger_source="USER_PAUSE",
                            trigger_reason="Evaluation task paused cleanly by user request.",
                            worker_id=worker_id,
                        )
                    else:
                        # Worker interruption without user pause/cancel -> requeue remaining pending cases, NEVER fake USER_PAUSE!
                        prev_status = row.status
                        now_dt = datetime.now(timezone.utc)
                        _flush_active_slice(row, now_dt)
                        state = dict(row.metrics_json or {})
                        config = dict(row.configuration_json or {})
                        statuses = dict(state.get("case_statuses") or {})
                        for k, entry in list(statuses.items()):
                            if isinstance(entry, dict) and entry.get("status") in {"running", "cancelled"} and k not in _persisted_result_keys(state):
                                statuses[k] = {
                                    **entry,
                                    "status": "pending",
                                    "error": None,
                                    "stage": "Recovered after worker interruption",
                                    "completed_at": None,
                                    "updated_at": now_dt.isoformat(),
                                }
                        state["case_statuses"] = statuses
                        req_raw = config.get("request") or {}
                        strats = list(req_raw.get("strategies") or [])
                        s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]
                        if strats and s_ids:
                            _sync_evaluation_cases_from_state(db, row.id, strats, s_ids, statuses, worker_id=None)
                            state["progress"] = compute_progress_snapshot(
                                run_id=row.id,
                                run_status="queued",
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
                                stage="Requeued after worker interruption",
                                now=now_dt,
                            )
                        row.metrics_json = state
                        row.status = "queued"
                        row.worker_id = None
                        row.heartbeat_at = None
                        row.lifecycle_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1) + 1
                        row.error_details = "Worker execution was interrupted; remaining cases were requeued automatically."
                        _record_run_transition(
                            db,
                            row,
                            previous_status=prev_status,
                            new_status="queued",
                            trigger_source="SYSTEM_RECOVERY",
                            trigger_reason="Worker task interrupted during execution; pending cases requeued without marking user pause.",
                            worker_id=worker_id,
                            now_dt=now_dt,
                        )
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
    except Exception as exc:
        logger.exception("Evaluation run %s failed", run_id)
        with _get_run_lock(run_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, run_id)
                if row and row.status not in TERMINAL_RUN_STATUSES and (
                    run_epoch is None or int(getattr(row, "lifecycle_epoch", 1) or 1) == run_epoch
                ) and (worker_id is None or row.worker_id in (None, worker_id)):
                    if row.status in {"cancelling", "cancellation_requested"} or (cancel_event is not None and cancel_event.is_set()):
                        _finalize_cancelled_row(
                            row,
                            trigger_source="USER_CANCEL",
                            trigger_reason="Evaluation cancelled cleanly after stopping execution.",
                            worker_id=worker_id,
                        )
                    elif row.status in {"pausing", "paused"} or (pause_event is not None and pause_event.is_set()):
                        _finalize_paused_row(
                            row,
                            trigger_source="USER_PAUSE",
                            trigger_reason="Evaluation paused at checkpoint.",
                            worker_id=worker_id,
                        )
                    else:
                        prev_status = row.status
                        now_dt = datetime.now(timezone.utc)
                        _flush_active_slice(row, now_dt)
                        new_status = "partially_completed" if (row.metrics_json or {}).get("detailed_results") else "failed"
                        row.status = new_status
                        row.worker_id = None
                        row.heartbeat_at = now_dt
                        row.completed_at = now_dt
                        err_summary = f"{type(exc).__name__}: {str(exc) or 'Unexpected evaluation worker error.'}"
                        row.error_details = "Evaluation worker failed. Completed cases were saved; resume to retry remaining cases."
                        state = dict(row.metrics_json or {})
                        statuses = dict(state.get("case_statuses") or {})
                        for k, entry in list(statuses.items()):
                            if isinstance(entry, dict) and entry.get("status") == "running":
                                statuses[k] = {
                                    **entry,
                                    "status": "pending",
                                    "stage": "Worker interrupted on error",
                                    "completed_at": None,
                                    "updated_at": now_dt.isoformat(),
                                }
                        state["case_statuses"] = statuses
                        config = dict(row.configuration_json or {})
                        req_raw = config.get("request") or {}
                        strats = list(req_raw.get("strategies") or [])
                        s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]
                        if strats and s_ids:
                            _sync_evaluation_cases_from_state(db, row.id, strats, s_ids, statuses, worker_id=None)
                            progress = compute_progress_snapshot(
                                run_id=row.id,
                                run_status=row.status,
                                strategies=strats,
                                sample_ids=s_ids,
                                case_statuses=statuses,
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
                        _record_run_transition(
                            db,
                            row,
                            previous_status=prev_status,
                            new_status=new_status,
                            trigger_source="WORKER_FAILURE",
                            trigger_reason="Evaluation worker raised an unhandled exception; partial results preserved.",
                            worker_id=worker_id,
                            exception_details=err_summary,
                            now_dt=now_dt,
                        )
                    db.commit()
                    run_control.publish(run_id, _lightweight_stream_payload(row))
    finally:
        if control_watcher_task is not None:
            control_watcher_task.cancel()
            await asyncio.gather(control_watcher_task, return_exceptions=True)
        if current_task is not None:
            run_control.detach_task(run_id, current_task)
        if run_epoch is not None:
            run_control.cleanup_run(run_id, epoch=run_epoch)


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
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[EvaluationRunSummaryOut]:
    rows = (
        db.query(EvaluationRunRecord)
        .filter(EvaluationRunRecord.owner_id == current_user.id)
        .order_by(EvaluationRunRecord.created_at.desc())
        .limit(limit * 2 if workspace_id else limit)
        .all()
    )
    out: List[EvaluationRunSummaryOut] = []
    for r in rows:
        cfg = r.configuration_json or {}
        if workspace_id is not None and cfg.get("workspace_id") not in (None, workspace_id):
            continue
        if len(out) >= limit:
            break
        prog = _normalized_progress(r)
        out.append(
            EvaluationRunSummaryOut(
                id=r.id,
                dataset_id=r.dataset_id,
                recommended_strategy=r.recommended_strategy,
                status=r.status,
                lifecycle_state=canonical_lifecycle_state(r.status),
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
                lifecycle_epoch=int(getattr(r, "lifecycle_epoch", 1) or 1),
                last_transition_source=getattr(r, "last_transition_source", None),
                last_transition_reason=getattr(r, "last_transition_reason", None),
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
    now_dt = datetime.now(timezone.utc)
    sample_ids = [s.id for s in custom_samples]
    initial_progress = compute_progress_snapshot(
        run_id=run_id,
        run_status="queued",
        strategies=payload.strategies,
        sample_ids=sample_ids,
        case_statuses={},
        stage="Queued",
        now=now_dt,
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
        lifecycle_epoch=1,
    )
    db.add(run_row)
    db.flush()
    _sync_evaluation_cases_from_state(db, run_id, payload.strategies, sample_ids, {})
    _record_run_transition(
        db,
        run_row,
        previous_status=None,
        new_status="queued",
        trigger_source="USER_START",
        trigger_reason="User queued new evaluation benchmark.",
        now_dt=now_dt,
    )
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
    _kick_embedded_worker()
    logger.info(
        "Evaluation run created",
        extra={
            "evaluation_run_id": run_id,
            "dataset_id": dataset_id,
            "total_cases": len(payload.strategies) * len(sample_ids),
            "timestamp": now_dt.isoformat(),
        },
    )
    return _run_report(run_row)


@router.get("/runs/{run_id}", response_model=BenchmarkRunResponse, summary="Get evaluation run progress and persisted results")
async def get_evaluation_run(
    run_id: str,
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    row = db.query(EvaluationRunRecord).filter(
        EvaluationRunRecord.id == run_id,
        EvaluationRunRecord.owner_id == current_user.id,
    ).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
    if workspace_id is not None:
        run_workspace = (row.configuration_json or {}).get("workspace_id")
        if run_workspace is not None and run_workspace != workspace_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found in this workspace.")
    return _run_report(row)


@router.get("/runs/{run_id}/stream", summary="Stream real-time evaluation progress via Server-Sent Events")
async def stream_evaluation_run(
    run_id: str,
    http_request: Request,
    current_user: User = Depends(get_current_user_detached),
) -> StreamingResponse:
    owner_id = current_user.id

    def _load_initial() -> Optional[Dict[str, Any]]:
        with SessionLocal() as db:
            row = (
                db.query(EvaluationRunRecord)
                .filter(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.owner_id == owner_id,
                )
                .first()
            )
            if not row:
                return None
            return _lightweight_stream_payload(row)

    initial_payload = await anyio.to_thread.run_sync(_load_initial)
    if not initial_payload:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")

    idle_timeout_s = float(get_settings().SSE_EVAL_IDLE_TIMEOUT_SECONDS)

    def _poll_snapshot() -> Optional[Dict[str, Any]]:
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
                return None
            return _lightweight_stream_payload(latest)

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
            last_progress_at = time.monotonic()

            while True:
                if await http_request.is_disconnected():
                    return

                pushed: Optional[Dict[str, Any]] = None
                try:
                    pushed = await asyncio.wait_for(queue.get(), timeout=3.0)
                except asyncio.TimeoutError:
                    pushed = None

                if pushed is None:
                    pushed = await anyio.to_thread.run_sync(_poll_snapshot)
                    if not pushed:
                        return

                sig = json.dumps(pushed, sort_keys=True)
                st = str(pushed.get("status") or "")
                now_m = time.monotonic()
                if sig != last_sig:
                    last_sig = sig
                    last_progress_at = now_m
                    yield _format_evt("progress", pushed)
                    last_keepalive = now_m
                elif now_m - last_keepalive >= 10.0:
                    yield ": keepalive\n\n"
                    last_keepalive = now_m

                if st in TERMINAL_RUN_STATUSES or st == "paused":
                    term_evt = (
                        "paused"
                        if st == "paused"
                        else ("cancelled" if st == "cancelled" else ("failed" if st == "failed" else "complete"))
                    )
                    yield _format_evt(term_evt, pushed)
                    return

                if (now_m - last_progress_at) >= idle_timeout_s:
                    yield _format_evt(
                        "error",
                        {
                            "error": "Evaluation progress stream idle timeout exceeded.",
                            "run_id": run_id,
                            "status": st,
                        },
                    )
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
        current_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)
        if row.status in {"paused", "pausing"}:
            run_control.request_pause(run_id, epoch=current_epoch)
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
        if row.status == "queued" or (row.status == "resuming" and row.worker_id is None):
            prev_status = row.status
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.status == prev_status,
                    EvaluationRunRecord.lifecycle_epoch == current_epoch,
                )
                .values(status="paused", paused_at=now_dt, worker_id=None)
            )
            if updated.rowcount == 1:
                db.commit()
                db.refresh(row)
                _finalize_paused_row(
                    row,
                    trigger_source="USER_PAUSE",
                    trigger_reason="User paused queued evaluation run before execution began.",
                )
                # Ensure transition records the original pre-pause status cleanly
                last_tr = (
                    db.query(EvaluationTransitionRecord)
                    .filter(EvaluationTransitionRecord.evaluation_run_id == run_id)
                    .order_by(EvaluationTransitionRecord.created_at.desc())
                    .first()
                )
                if last_tr is not None and last_tr.new_status == "paused":
                    last_tr.previous_status = prev_status
                db.commit()
                run_control.request_pause(run_id, epoch=current_epoch)
                run_control.publish(run_id, _lightweight_stream_payload(row))
                return _run_report(row)
            db.rollback()
            db.refresh(row)

        if row.status in {"running", "resuming"}:
            prev_status = row.status
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.status.in_(["running", "resuming"]),
                    EvaluationRunRecord.lifecycle_epoch == current_epoch,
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
                _record_run_transition(
                    db,
                    row,
                    previous_status=prev_status,
                    new_status="pausing",
                    trigger_source="USER_PAUSE",
                    trigger_reason="User requested cooperative pause; waiting for in-flight cases.",
                    worker_id=row.worker_id,
                    now_dt=now_dt,
                )
                db.commit()
                run_control.request_pause(run_id, epoch=current_epoch)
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

        current_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)
        if row.status in {"cancelled", "cancelling", "cancellation_requested"}:
            run_control.request_cancel(run_id, epoch=current_epoch)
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
        if row.status in {"queued", "paused"} or (row.status == "resuming" and row.worker_id is None):
            prev_status = row.status
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.status == prev_status,
                    EvaluationRunRecord.lifecycle_epoch == current_epoch,
                )
                .values(status="cancelled", cancel_requested_at=now_dt, cancelled_at=now_dt, completed_at=now_dt, worker_id=None)
            )
            if updated.rowcount == 1:
                db.commit()
                db.refresh(row)
                _finalize_cancelled_row(
                    row,
                    trigger_source="USER_CANCEL",
                    trigger_reason="User cancelled evaluation run cleanly.",
                )
                last_tr = (
                    db.query(EvaluationTransitionRecord)
                    .filter(EvaluationTransitionRecord.evaluation_run_id == run_id)
                    .order_by(EvaluationTransitionRecord.created_at.desc())
                    .first()
                )
                if last_tr is not None and last_tr.new_status == "cancelled":
                    last_tr.previous_status = prev_status
                db.commit()
                run_control.request_cancel(run_id, epoch=current_epoch)
                run_control.publish(run_id, _lightweight_stream_payload(row))
                return _run_report(row)
            db.rollback()
            db.refresh(row)

        if row.status in {"running", "pausing", "resuming"}:
            prev_status = row.status
            updated = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == run_id,
                    EvaluationRunRecord.status.in_(["running", "pausing", "resuming"]),
                    EvaluationRunRecord.lifecycle_epoch == current_epoch,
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
                _record_run_transition(
                    db,
                    row,
                    previous_status=prev_status,
                    new_status="cancelling",
                    trigger_source="USER_CANCEL",
                    trigger_reason="User requested cancellation of active evaluation run.",
                    worker_id=row.worker_id,
                    now_dt=now_dt,
                )
                db.commit()
                run_control.request_cancel(run_id, epoch=current_epoch)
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
    workspace_id: Optional[str] = Query(default=None),
    payload: Optional[ResumeEvaluationRequest] = Body(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BenchmarkRunResponse:
    opts = payload or ResumeEvaluationRequest()
    with _get_run_lock(run_id):
        row = _query_run_for_update(db, run_id, owner_id=current_user.id)
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation run not found.")
        if workspace_id is not None:
            run_workspace = (row.configuration_json or {}).get("workspace_id")
            ws = db.query(Workspace).filter(Workspace.id == workspace_id, Workspace.owner_id == current_user.id).first()
            if not ws or (run_workspace is not None and run_workspace != workspace_id):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found for this evaluation run.")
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
        prev_status = row.status
        current_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)
        new_epoch = current_epoch + 1
        strats, s_ids, state, pending_count = _reconcile_unfinished_cases_for_resume(
            db,
            row,
            rerun_completed=opts.rerun_completed,
            rerun_failed=opts.rerun_failed,
            now_dt=now_dt,
        )
        statuses = dict(state.get("case_statuses") or {})

        # TEST G: If zero pending cases remain, finalize directly without queuing unnecessary workers
        if pending_count == 0:
            _flush_paused_slice(row, now_dt)
            row.active_started_at = None
            row.worker_id = None
            row.heartbeat_at = now_dt
            row.lifecycle_epoch = new_epoch
            row.completed_at = now_dt
            row.cancel_requested_at = None
            row.cancelled_at = None

            parsed_results: List[SampleEvaluationResult] = []
            for item in (state.get("detailed_results") or []):
                try:
                    parsed_results.append(SampleEvaluationResult.model_validate(item))
                except Exception:
                    continue
            has_failures = bool(state.get("failed_cases"))
            final_status = "partially_completed" if (has_failures and parsed_results) else ("failed" if has_failures else "completed")
            row.status = final_status
            row.error_details = (
                None
                if final_status == "completed"
                else f"{len(state.get('failed_cases') or [])} evaluation case(s) failed. Completed cases are preserved."
            )

            progress = compute_progress_snapshot(
                run_id=row.id,
                run_status=final_status,
                strategies=strats,
                sample_ids=s_ids,
                case_statuses=statuses,
                persisted_result_keys=_persisted_result_keys(state),
                started_at=row.started_at,
                active_started_at=row.active_started_at,
                paused_at=row.paused_at,
                resumed_at=row.resumed_at,
                completed_at=now_dt,
                accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                accumulated_paused_ms=float(row.accumulated_paused_ms or 0.0),
                stage=("Completed" if final_status == "completed" else "Partially completed"),
                now=now_dt,
            )
            state["progress"] = progress
            req_raw = configuration.get("request") or {}
            if strats and req_raw and parsed_results:
                try:
                    req_model = BenchmarkRunRequest.model_validate(req_raw)
                    summaries = aggregate_strategy_summaries(
                        strats,
                        parsed_results,
                        req_model,
                        strategy_progress=progress.get("strategy_progress"),
                        is_partial=(final_status != "completed"),
                    )
                    row.summary_json = [s.model_dump(mode="json") for s in summaries]
                    row.recommended_strategy = summaries[0].strategy_name if summaries else None
                    state["summary_markdown_table"] = build_markdown_summary(summaries)
                except Exception:
                    pass
            row.metrics_json = state
            run_control.reset_for_resume(run_id, epoch=new_epoch)
            _record_run_transition(
                db,
                row,
                previous_status=prev_status,
                new_status=final_status,
                trigger_source="COMPLETION",
                trigger_reason="Resume requested with zero remaining pending cases; finalized evaluation from persisted checkpoint.",
                now_dt=now_dt,
            )
            db.commit()
            run_control.publish(run_id, _lightweight_stream_payload(row))
            return _run_report(row)

        # CRITICAL: Clear stale pause/cancel flags & advance epoch BEFORE committing 'resuming' to DB
        # so an immediate worker claim never sees a stale pause event from the prior cycle.
        run_control.reset_for_resume(run_id, epoch=new_epoch)

        _flush_paused_slice(row, now_dt)
        row.status = "resuming"
        row.lifecycle_epoch = new_epoch
        row.worker_id = None
        row.heartbeat_at = None
        row.active_started_at = None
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
        _record_run_transition(
            db,
            row,
            previous_status=prev_status,
            new_status="resuming",
            trigger_source="USER_RESUME",
            trigger_reason=f"User resumed evaluation from '{prev_status}' with {pending_count} pending case(s).",
            now_dt=now_dt,
        )
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Another evaluation run is already active for this account.",
            ) from exc
        run_control.reset_for_resume(run_id, epoch=new_epoch)
        _kick_embedded_worker()
        logger.info(
            "Evaluation resume requested",
            extra={
                "evaluation_run_id": run_id,
                "lifecycle_epoch": new_epoch,
                "pending_cases": pending_count,
                "timestamp": now_dt.isoformat(),
            },
        )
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
