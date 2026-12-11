"""Independent PostgreSQL-backed evaluation job worker."""

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import os
import signal
import socket
from typing import Optional
from uuid import uuid4

from sqlalchemy import or_, select, update

from app.api.deps import build_rag_evaluator
from app.api.v1.evaluation import (
    _ensure_utc,
    _execute_evaluation_run,
    _finalize_cancelled_row,
    _finalize_paused_row,
    _flush_active_slice,
    _flush_paused_slice,
    _persisted_result_keys,
    _sync_evaluation_cases_from_state,
)
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.database import SessionLocal, init_db
from app.db.models import EvaluationRunRecord
from app.evaluation.progress import compute_progress_snapshot

logger = logging.getLogger(__name__)


def _worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"


def recover_stale_runs(now: Optional[datetime] = None) -> int:
    """Requeue expired worker leases safely without overwriting cancellations or completions."""
    now = now or datetime.now(timezone.utc)
    stale_before = now - timedelta(seconds=get_settings().EVALUATION_WORKER_LEASE_SECONDS)
    recovered = 0
    with SessionLocal() as db:
        rows = (
            db.query(EvaluationRunRecord)
            .filter(
                EvaluationRunRecord.status.in_(
                    ["running", "pausing", "cancelling", "cancellation_requested"]
                ),
                or_(
                    EvaluationRunRecord.heartbeat_at < stale_before,
                    (
                        EvaluationRunRecord.heartbeat_at.is_(None)
                        & (EvaluationRunRecord.created_at < stale_before)
                    ),
                ),
            )
            .all()
        )
        for row in rows:
            if row.status in {"cancelling", "cancellation_requested"}:
                _finalize_cancelled_row(
                    row,
                    error_message="Evaluation cancelled after worker lease expired. Completed cases were preserved.",
                )
                recovered += 1
                continue
            if row.status == "pausing":
                _finalize_paused_row(
                    row,
                    error_message="Evaluation paused after worker lease expired. Completed cases were preserved.",
                )
                recovered += 1
                continue

            _flush_active_slice(row, _ensure_utc(row.heartbeat_at) if row.heartbeat_at else now)
            state = dict(row.metrics_json or {})
            config = dict(row.configuration_json or {})
            statuses = dict(state.get("case_statuses") or {})
            for case in statuses.values():
                if isinstance(case, dict) and case.get("status") == "running":
                    case.update(status="pending", stage="Recovered after worker lease expired")
            state["case_statuses"] = statuses
            req_raw = config.get("request") or {}
            strats = list(req_raw.get("strategies") or [])
            s_ids = [s.get("id") for s in (state.get("samples_snapshot") or []) if isinstance(s, dict) and s.get("id")]
            if strats and s_ids:
                _sync_evaluation_cases_from_state(db, row.id, strats, s_ids, statuses)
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
                    stage="Recovered after worker restart",
                    now=now,
                )
            else:
                progress = dict(state.get("progress") or {})
                completed = int(progress.get("completed", len(state.get("detailed_results") or [])))
                failed = int(progress.get("failed", 0))
                total = int(progress.get("total", 0))
                state["progress"] = {
                    **progress,
                    "completed": completed,
                    "failed": failed,
                    "running": 0,
                    "pending": max(0, total - completed - failed),
                    "current_case": None,
                    "current_strategy": None,
                    "current_case_id": None,
                    "stage": "Recovered after worker restart",
                    "last_heartbeat_at": now.isoformat(),
                }
            res = db.execute(
                update(EvaluationRunRecord)
                .where(
                    EvaluationRunRecord.id == row.id,
                    EvaluationRunRecord.status == "running",
                )
                .values(
                    metrics_json=state,
                    status="queued",
                    worker_id=None,
                    heartbeat_at=None,
                    active_started_at=None,
                    accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                    error_details="Worker lease expired. Completed cases are preserved; remaining cases were requeued.",
                )
            )
            if res.rowcount == 1:
                recovered += 1
        if recovered:
            db.commit()
    if recovered:
        logger.warning("Requeued or finalized %s evaluation run(s) after stale worker leases", recovered)
    return recovered


def claim_next_run(worker_id: str) -> Optional[tuple[str, str, Optional[str]]]:
    """Atomically claim one queued or resuming run using a conditional database update."""
    with SessionLocal() as db:
        candidate = db.execute(
            select(EvaluationRunRecord.id)
            .where(EvaluationRunRecord.status.in_(["queued", "resuming"]))
            .order_by(EvaluationRunRecord.created_at.asc())
            .limit(1)
        ).scalar_one_or_none()
        if candidate is None:
            return None
        row = db.get(EvaluationRunRecord, candidate)
        if row is None or row.status not in {"queued", "resuming"}:
            return None
        prev_status = row.status
        now = datetime.now(timezone.utc)
        _flush_paused_slice(row, now)
        values_dict = {
            "status": "running",
            "worker_id": worker_id,
            "heartbeat_at": now,
            "started_at": row.started_at or now,
            "active_started_at": now,
            "paused_at": None,
            "accumulated_paused_ms": float(row.accumulated_paused_ms or 0.0),
        }
        if prev_status == "resuming":
            values_dict["resumed_at"] = now
        result = db.execute(
            update(EvaluationRunRecord)
            .where(
                EvaluationRunRecord.id == candidate,
                EvaluationRunRecord.status == prev_status,
            )
            .values(**values_dict)
        )
        if result.rowcount != 1:
            db.rollback()
            return None
        db.expire(row)
        row = db.get(EvaluationRunRecord, candidate)
        if row is None:
            db.rollback()
            return None
        config = dict(row.configuration_json or {})
        db.commit()
        return row.id, row.owner_id, config.get("workspace_id")


async def _worker_loop(worker_id: str, stop: asyncio.Event, evaluator) -> None:
    settings = get_settings()
    while not stop.is_set():
        claimed = claim_next_run(worker_id)
        if claimed is None:
            try:
                await asyncio.wait_for(stop.wait(), timeout=settings.EVALUATION_QUEUE_POLL_SECONDS)
            except asyncio.TimeoutError:
                pass
            continue
        run_id, owner_id, workspace_id = claimed
        logger.info("Evaluation run claimed", extra={"evaluation_run_id": run_id, "worker_id": worker_id})
        await _execute_evaluation_run(run_id, owner_id, workspace_id, evaluator, worker_id)


async def _lease_reaper(stop: asyncio.Event) -> None:
    interval = max(10.0, get_settings().EVALUATION_WORKER_LEASE_SECONDS / 3)
    while not stop.is_set():
        recover_stale_runs()
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


async def serve() -> None:
    settings = get_settings()
    setup_logging(log_level="DEBUG" if settings.DEBUG else "INFO")
    init_db()
    evaluator = build_rag_evaluator()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:
            pass
    workers = [
        asyncio.create_task(_worker_loop(_worker_id(), stop, evaluator))
        for _ in range(settings.EVALUATION_WORKER_COUNT)
    ]
    reaper = asyncio.create_task(_lease_reaper(stop))
    logger.info("Evaluation workers started", extra={"worker_count": len(workers)})
    await stop.wait()
    logger.info("Evaluation worker shutdown requested; active cases will finish before exit")
    await asyncio.gather(*workers, reaper)
    close = getattr(evaluator.metrics.llm, "aclose", None)
    if close:
        await close()


if __name__ == "__main__":
    asyncio.run(serve())
