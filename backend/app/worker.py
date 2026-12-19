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

from app.api.deps import build_rag_evaluator, get_bm25_index
from app.api.v1.evaluation import (
    _ensure_utc,
    _execute_evaluation_run,
    _finalize_cancelled_row,
    _finalize_paused_row,
    _flush_active_slice,
    _flush_paused_slice,
    _get_run_lock,
    _persisted_result_keys,
    _query_run_for_update,
    _record_run_transition,
    _sync_evaluation_cases_from_state,
)
from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.database import SessionLocal, init_db
from app.db.models import EvaluationCaseRecord, EvaluationRunRecord
from app.evaluation.progress import compute_progress_snapshot, run_control
from app.retrieval.sparse_bm25 import sync_bm25_index_from_db

logger = logging.getLogger(__name__)

_embedded_stop: Optional[asyncio.Event] = None
_embedded_tasks: list[asyncio.Task[None]] = []
_embedded_evaluator = None


def _worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid4().hex[:8]}"


def _log_background_task_result(task: asyncio.Task[None]) -> None:
    if task.cancelled():
        return
    try:
        exc = task.exception()
    except Exception:
        return
    if exc is not None:
        logger.error("Embedded evaluation background task crashed: %s", exc, exc_info=exc)


def start_embedded_workers() -> None:
    """Start in-process evaluation worker + lease reaper on the active event loop."""
    global _embedded_stop, _embedded_tasks, _embedded_evaluator
    settings = get_settings()
    if not settings.EVALUATION_EMBEDDED_WORKER or settings.APP_ENV == "testing":
        return
    if len(_embedded_tasks) >= 2 and all(not t.done() for t in _embedded_tasks):
        run_control.notify_worker()
        return
    _embedded_stop = asyncio.Event()
    if _embedded_evaluator is None:
        _embedded_evaluator = build_rag_evaluator()
    worker_task = asyncio.create_task(_worker_loop(f"embedded:{_worker_id()}", _embedded_stop, _embedded_evaluator))
    reaper_task = asyncio.create_task(_lease_reaper(_embedded_stop))
    worker_task.add_done_callback(_log_background_task_result)
    reaper_task.add_done_callback(_log_background_task_result)
    _embedded_tasks = [worker_task, reaper_task]


def ensure_embedded_worker_running() -> None:
    """Self-heal or wake embedded workers whenever an evaluation is queued or resumed."""
    settings = get_settings()
    if not settings.EVALUATION_EMBEDDED_WORKER or settings.APP_ENV == "testing":
        return
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    live_tasks = len(_embedded_tasks) >= 2 and all(not t.done() for t in _embedded_tasks)
    if not live_tasks:
        for old_task in _embedded_tasks:
            if not old_task.done():
                old_task.cancel()
        _embedded_tasks.clear()
        start_embedded_workers()
    else:
        run_control.notify_worker()


async def stop_embedded_workers() -> None:
    """Cancel and await embedded workers cleanly during application shutdown."""
    global _embedded_stop, _embedded_tasks
    if _embedded_stop is not None:
        _embedded_stop.set()
    tasks = list(_embedded_tasks)
    for t in tasks:
        if not t.done():
            t.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _embedded_tasks = []
    _embedded_stop = None


def recover_stale_runs(now: Optional[datetime] = None) -> int:
    """Requeue expired worker leases safely without overwriting healthy workers, pauses, or cancellations."""
    now = now or datetime.now(timezone.utc)
    stale_before = now - timedelta(seconds=get_settings().EVALUATION_WORKER_LEASE_SECONDS)
    recovered = 0
    with SessionLocal() as scan_db:
        candidate_ids = [
            row_id
            for (row_id,) in (
                scan_db.query(EvaluationRunRecord.id)
                .filter(
                    EvaluationRunRecord.status.in_(
                        ["running", "pausing", "resuming", "cancelling", "cancellation_requested"]
                    ),
                    or_(
                        EvaluationRunRecord.heartbeat_at < stale_before,
                        (
                            EvaluationRunRecord.heartbeat_at.is_(None)
                            & (
                                (EvaluationRunRecord.resumed_at < stale_before)
                                | (
                                    EvaluationRunRecord.resumed_at.is_(None)
                                    & (EvaluationRunRecord.created_at < stale_before)
                                )
                            )
                        ),
                    ),
                )
                .all()
            )
        ]

    for row_id in candidate_ids:
        with _get_run_lock(row_id):
            with SessionLocal() as db:
                row = _query_run_for_update(db, row_id)
                if row is None or row.status not in {"running", "pausing", "resuming", "cancelling", "cancellation_requested"}:
                    continue
                hb_dt = _ensure_utc(row.heartbeat_at) if row.heartbeat_at else None
                resumed_dt = _ensure_utc(row.resumed_at) if getattr(row, "resumed_at", None) else None
                created_dt = _ensure_utc(row.created_at)
                is_still_stale = (
                    (hb_dt is not None and hb_dt < stale_before)
                    or (hb_dt is None and resumed_dt is not None and resumed_dt < stale_before)
                    or (hb_dt is None and resumed_dt is None and created_dt < stale_before)
                )
                if not is_still_stale:
                    # Healthy worker refreshed heartbeat concurrently; do not disturb it
                    continue

                old_worker_id = row.worker_id
                old_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)

                if row.status in {"cancelling", "cancellation_requested"}:
                    _finalize_cancelled_row(
                        row,
                        error_message="Evaluation cancelled after worker lease expired. Completed cases were preserved.",
                        trigger_source="SYSTEM_RECOVERY",
                        trigger_reason="Finalized pending cancellation after worker lease expired.",
                        worker_id=old_worker_id,
                    )
                    db.commit()
                    run_control.publish(row.id, {"evaluation_run_id": row.id, "benchmark_id": row.id, "status": row.status})
                    recovered += 1
                    continue

                if row.status == "pausing":
                    _finalize_paused_row(
                        row,
                        error_message="Evaluation paused after worker lease expired. Completed cases were preserved.",
                        trigger_source="SYSTEM_RECOVERY",
                        trigger_reason="Finalized explicit user pause after worker lease expired.",
                        worker_id=old_worker_id,
                    )
                    db.commit()
                    run_control.publish(row.id, {"evaluation_run_id": row.id, "benchmark_id": row.id, "status": row.status})
                    recovered += 1
                    continue

                _flush_active_slice(row, hb_dt if hb_dt else now)
                state = dict(row.metrics_json or {})
                config = dict(row.configuration_json or {})
                statuses = dict(state.get("case_statuses") or {})
                for case in statuses.values():
                    if isinstance(case, dict) and case.get("status") == "running":
                        case.update(status="pending", completed_at=None, stage="Recovered after worker lease expired")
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

                prev_run_status = row.status
                new_epoch = old_epoch + 1
                max_recovery_attempts = max(1, int(os.getenv("EVALUATION_MAX_RECOVERY_ATTEMPTS", "3")))
                recovery_attempts = int(state.get("recovery_attempts", 0) or 0) + 1
                state["recovery_attempts"] = recovery_attempts
                exhausted_retries = recovery_attempts >= max_recovery_attempts
                target_status = "failed" if exhausted_retries else "queued"
                transition_source = "WORKER_LOST_MAX_RETRIES" if exhausted_retries else "WORKER_LOST"
                transition_reason = (
                    f"Worker lease expired {recovery_attempts} times; run marked failed to prevent infinite retry loop."
                    if exhausted_retries
                    else "Worker lease expired without heartbeat; remaining cases were requeued cleanly."
                )
                error_detail = (
                    f"Evaluation stopped after {recovery_attempts} worker crashes/timeouts."
                    if exhausted_retries
                    else "Worker lease expired. Completed cases are preserved; remaining cases were requeued."
                )
                worker_match = (
                    EvaluationRunRecord.worker_id == old_worker_id
                    if old_worker_id is not None
                    else EvaluationRunRecord.worker_id.is_(None)
                )
                hb_match = (
                    EvaluationRunRecord.heartbeat_at == row.heartbeat_at
                    if row.heartbeat_at is not None
                    else EvaluationRunRecord.heartbeat_at.is_(None)
                )
                res = db.execute(
                    update(EvaluationRunRecord)
                    .where(
                        EvaluationRunRecord.id == row.id,
                        EvaluationRunRecord.status.in_(["running", "resuming"]),
                        EvaluationRunRecord.lifecycle_epoch == old_epoch,
                        worker_match,
                        hb_match,
                    )
                    .values(
                        metrics_json=state,
                        status=target_status,
                        worker_id=None,
                        heartbeat_at=None,
                        active_started_at=None,
                        completed_at=now if exhausted_retries else None,
                        lifecycle_epoch=new_epoch,
                        accumulated_active_ms=float(row.accumulated_active_ms or 0.0),
                        last_transition_source=transition_source,
                        last_transition_reason=transition_reason,
                        error_details=error_detail,
                    )
                    .execution_options(synchronize_session=False)
                )
                if res.rowcount == 1:
                    db.execute(
                        update(EvaluationCaseRecord)
                        .where(
                            EvaluationCaseRecord.evaluation_run_id == row.id,
                            EvaluationCaseRecord.status == "running",
                        )
                        .values(
                            status="failed" if exhausted_retries else "pending",
                            completed_at=now if exhausted_retries else None,
                            worker_id=None,
                            updated_at=now,
                        )
                        .execution_options(synchronize_session=False)
                    )
                    db.expire(row)
                    row = db.get(EvaluationRunRecord, row_id)
                    if row is not None:
                        _record_run_transition(
                            db,
                            row,
                            previous_status=prev_run_status,
                            new_status=target_status,
                            trigger_source=transition_source,
                            trigger_reason=transition_reason,
                            worker_id=old_worker_id,
                            now_dt=now,
                        )
                    db.commit()
                    run_control.reset_for_resume(row.id, epoch=new_epoch)
                    run_control.notify_worker()
                    recovered += 1
                else:
                    db.rollback()
    if recovered:
        logger.warning("Requeued or finalized %s evaluation run(s) after stale worker leases", recovered)
    return recovered


def claim_next_run(worker_id: str) -> Optional[tuple[str, str, Optional[str]]]:
    """Atomically claim one queued or resuming run using a conditional database update."""
    with SessionLocal() as scan_db:
        candidate = scan_db.execute(
            select(EvaluationRunRecord.id)
            .where(EvaluationRunRecord.status.in_(["queued", "resuming"]))
            .order_by(EvaluationRunRecord.created_at.asc())
            .limit(1)
        ).scalar_one_or_none()
    if candidate is None:
        return None

    with _get_run_lock(candidate):
        with SessionLocal() as db:
            row = _query_run_for_update(db, candidate)
            if row is None or row.status not in {"queued", "resuming"}:
                return None
            prev_status = row.status
            row_epoch = int(getattr(row, "lifecycle_epoch", 1) or 1)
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
                    EvaluationRunRecord.lifecycle_epoch == row_epoch,
                )
                .values(**values_dict)
                .execution_options(synchronize_session=False)
            )
            if result.rowcount != 1:
                db.rollback()
                return None
            db.execute(
                update(EvaluationCaseRecord)
                .where(
                    EvaluationCaseRecord.evaluation_run_id == candidate,
                    EvaluationCaseRecord.status == "running",
                )
                .values(status="pending", completed_at=None, worker_id=None, updated_at=now)
                .execution_options(synchronize_session=False)
            )
            db.expire(row)
            row = db.get(EvaluationRunRecord, candidate)
            if row is None:
                db.rollback()
                return None
            _record_run_transition(
                db,
                row,
                previous_status=prev_status,
                new_status="running",
                trigger_source="WORKER_CLAIM",
                trigger_reason=(
                    f"Worker {worker_id} claimed resumed evaluation run."
                    if prev_status == "resuming"
                    else f"Worker {worker_id} claimed queued evaluation run."
                ),
                worker_id=worker_id,
                now_dt=now,
            )
            config = dict(row.configuration_json or {})
            try:
                bm25_idx = get_bm25_index()
                sync_bm25_index_from_db(db, bm25_idx, owner_id=row.owner_id)
            except Exception as sync_err:
                logger.debug("Pre-run BM25 DB sync warning: %s", sync_err)
            db.commit()
            return row.id, row.owner_id, config.get("workspace_id")


async def _worker_loop(worker_id: str, stop: asyncio.Event, evaluator) -> None:
    settings = get_settings()
    base_poll = max(0.2, float(settings.EVALUATION_QUEUE_POLL_SECONDS))
    max_poll = max(base_poll, float(getattr(settings, "EVALUATION_IDLE_POLL_MAX_SECONDS", 30.0)))
    current_poll = base_poll
    while not stop.is_set():
        try:
            claimed = await asyncio.to_thread(claim_next_run, worker_id)
            if claimed is None:
                await run_control.wait_worker_wakeup(stop, timeout=current_poll)
                current_poll = min(max_poll, current_poll * 2.0)
                continue
            current_poll = base_poll
            run_id, owner_id, workspace_id = claimed
            logger.info("Evaluation run claimed", extra={"evaluation_run_id": run_id, "worker_id": worker_id})
            await _execute_evaluation_run(run_id, owner_id, workspace_id, evaluator, worker_id)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Evaluation worker loop iteration failed", extra={"worker_id": worker_id})
            try:
                await asyncio.wait_for(stop.wait(), timeout=min(max_poll, 2.0))
            except asyncio.TimeoutError:
                pass


async def _lease_reaper(stop: asyncio.Event) -> None:
    interval = max(30.0, get_settings().EVALUATION_WORKER_LEASE_SECONDS / 3)
    while not stop.is_set():
        try:
            await asyncio.to_thread(recover_stale_runs)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Evaluation lease reaper iteration failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


async def serve() -> None:
    settings = get_settings()
    setup_logging(log_level="DEBUG" if settings.DEBUG else "INFO")
    init_db()
    evaluator = build_rag_evaluator()
    bm25_index = getattr(getattr(evaluator, "retriever", None), "bm25_index", None)
    if bm25_index is not None and hasattr(bm25_index, "sync_scope_chunks"):
        with SessionLocal() as db:
            hydrated = sync_bm25_index_from_db(db, bm25_index)
            logger.info("Hydrated worker BM25 index", extra={"indexed_chunks": hydrated})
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

    from app.services.ingestion_worker import (
        build_ingestion_worker_id,
        ingestion_lease_reaper,
        ingestion_worker_loop,
        recover_stale_ingestion_jobs,
    )

    recover_stale_ingestion_jobs(startup=True)
    ingest_worker = asyncio.create_task(ingestion_worker_loop(build_ingestion_worker_id(), stop))
    ingest_reaper = asyncio.create_task(ingestion_lease_reaper(stop))

    logger.info("Evaluation & document ingestion workers started", extra={"worker_count": len(workers)})
    await stop.wait()
    logger.info("Worker shutdown requested; active tasks will finish before exit")
    await asyncio.gather(*workers, reaper, ingest_worker, ingest_reaper)
    close = getattr(evaluator.metrics.llm, "aclose", None)
    if close:
        await close()


if __name__ == "__main__":
    asyncio.run(serve())
