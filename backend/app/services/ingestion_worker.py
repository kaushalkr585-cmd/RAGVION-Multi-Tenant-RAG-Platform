"""Durable Database-Backed Document Ingestion Worker & Lease Recovery Service."""

import asyncio
from datetime import datetime, timedelta, timezone
import inspect
import os
import socket
from typing import Any, Optional, Tuple
import uuid

from sqlalchemy import and_, or_, update

from app.core.config import get_settings
from app.core.errors import (
    DocumentParsingError,
    FileSizeLimitError,
    InvalidFileTypeError,
)
from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import DocumentIngestionJobRecord, DocumentRecord
from app.services.document_ingestion import (
    DocumentIngestionCancelled,
    enqueue_document_ingestion_job,
    process_document_lifecycle,
)

logger = get_logger(__name__)

_WAKEUP_LOOP: Optional[asyncio.AbstractEventLoop] = None
_WAKEUP_EVENT: Optional[asyncio.Event] = None
_EMBEDDED_STOP: Optional[asyncio.Event] = None
_EMBEDDED_TASKS: list[asyncio.Task[Any]] = []


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def build_ingestion_worker_id() -> str:
    return f"ingest-{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


def register_ingestion_wakeup(loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
    """Register active worker wakeup event so new jobs start without waiting a full poll cycle."""
    global _WAKEUP_LOOP, _WAKEUP_EVENT
    _WAKEUP_LOOP = loop
    _WAKEUP_EVENT = event


def signal_ingestion_worker() -> None:
    """Thread-safely wake the local embedded ingestion worker loop if active."""
    loop = _WAKEUP_LOOP
    event = _WAKEUP_EVENT
    if loop is None or event is None or loop.is_closed():
        return
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    if running_loop is loop:
        event.set()
    else:
        try:
            loop.call_soon_threadsafe(event.set)
        except Exception:
            pass


async def _wait_for_wakeup(stop: asyncio.Event, timeout: float) -> None:
    if _WAKEUP_EVENT is None:
        try:
            await asyncio.wait_for(stop.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return
    _WAKEUP_EVENT.clear()
    stop_task = asyncio.create_task(stop.wait())
    wake_task = asyncio.create_task(_WAKEUP_EVENT.wait())
    try:
        await asyncio.wait(
            {stop_task, wake_task},
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        for task in (stop_task, wake_task):
            if not task.done():
                task.cancel()


def _resolve_override(provider_fn: Any) -> Any:
    """Respect FastAPI app.dependency_overrides in test environments while defaulting to singletons."""
    try:
        from app.main import app

        override = app.dependency_overrides.get(provider_fn)
        if override is not None:
            sig = inspect.signature(override)
            if len(sig.parameters) == 0:
                return override()
    except Exception:
        pass
    return provider_fn()


def _resolve_worker_services():
    from app.api.deps import (
        get_bm25_index,
        get_embedding_provider,
        get_ingestion_pipeline,
        get_vector_store,
    )

    return (
        _resolve_override(get_ingestion_pipeline),
        _resolve_override(get_embedding_provider),
        _resolve_override(get_vector_store),
        _resolve_override(get_bm25_index),
    )


def is_retryable_ingestion_error(exc: Exception) -> bool:
    """Distinguish permanent validation/parsing failures from transient infrastructure errors."""
    if isinstance(exc, (DocumentParsingError, FileSizeLimitError, InvalidFileTypeError, FileNotFoundError)):
        return False
    msg = str(exc).lower()
    permanent_markers = (
        "encrypted",
        "password-protected",
        "contains 0 pages",
        "no extractable text",
        "scanned or image-only",
        "appears corrupted",
        "zero chunks produced",
        "extracted empty text",
        "unsupported file",
        "does not match",
        "is empty (0 bytes)",
    )
    if any(marker in msg for marker in permanent_markers):
        return False
    if isinstance(exc, ValueError) and any(
        hint in msg for hint in ("empty", "invalid", "unsupported", "corrupt")
    ):
        return False
    return True


def recover_stale_ingestion_jobs(*, startup: bool = False) -> int:
    """Re-queue expired worker leases safely without stealing live healthy workers' jobs."""
    now = _utcnow()
    recovered = 0
    with SessionLocal() as db:
        # Always respect lease_expires_at (even when startup=True) so rolling restarts/replicas
        # never hijack active healthy workers renewing their heartbeats.
        stale_condition = and_(
            DocumentIngestionJobRecord.status == "processing",
            or_(
                DocumentIngestionJobRecord.lease_expires_at.is_(None),
                DocumentIngestionJobRecord.lease_expires_at < now,
            ),
        )
        stale_jobs = db.query(DocumentIngestionJobRecord).filter(stale_condition).all()
        for job in stale_jobs:
            doc_row = (
                db.query(DocumentRecord)
                .filter(DocumentRecord.id == job.document_id)
                .first()
            )
            if not doc_row or doc_row.is_deleted or doc_row.status == "cancelled":
                job.status = "cancelled"
                job.current_stage = "cancelled"
                job.lease_expires_at = None
                job.completed_at = now
                continue

            if doc_row.status == "completed":
                job.status = "completed"
                job.current_stage = "ready"
                job.progress_pct = 100
                job.lease_expires_at = None
                job.completed_at = job.completed_at or now
                continue

            if job.retry_count < job.max_retries:
                job.retry_count += 1
                job.status = "queued"
                job.worker_id = None
                job.lease_expires_at = None
                job.next_retry_at = now
                job.error_message = "Recovered after worker interruption; retrying."
                doc_row.status = "queued"
                doc_row.retry_count = job.retry_count
                doc_row.error_details = None
                recovered += 1
            else:
                msg = "Document processing failed after maximum worker recovery attempts."
                job.status = "failed"
                job.current_stage = "failed"
                job.worker_id = None
                job.lease_expires_at = None
                job.error_message = msg
                doc_row.status = "failed"
                doc_row.current_stage = "failed"
                doc_row.embedding_status = "failed"
                doc_row.error_details = msg

        # Also recover orphaned queued/processing documents that lack any active job row
        active_statuses = (
            "queued",
            "validating",
            "extracting",
            "cleaning",
            "chunking",
            "embedding",
            "indexing",
            "processing",
        )
        candidate_docs = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.is_deleted.is_(False),
                DocumentRecord.status.in_(active_statuses),
            )
            .all()
        )
        for doc_row in candidate_docs:
            existing_job = (
                db.query(DocumentIngestionJobRecord.id)
                .filter(
                    DocumentIngestionJobRecord.document_id == doc_row.id,
                    DocumentIngestionJobRecord.status.in_(["queued", "processing"]),
                )
                .first()
            )
            if existing_job is None:
                if doc_row.storage_path and os.path.exists(doc_row.storage_path):
                    enqueue_document_ingestion_job(db, doc_row)
                    recovered += 1
                else:
                    doc_row.status = "failed"
                    doc_row.current_stage = "failed"
                    doc_row.embedding_status = "failed"
                    doc_row.error_details = "Stored source file missing after restart; please retry upload."
        db.commit()
    if recovered:
        logger.info("Recovered stale/orphaned document ingestion jobs", extra={"recovered": recovered})
    return recovered


def claim_next_ingestion_job(worker_id: str) -> Optional[Tuple[str, str]]:
    """Atomically claim the oldest eligible queued ingestion job via compare-and-swap."""
    settings = get_settings()
    now = _utcnow()
    lease_expires = now + timedelta(seconds=settings.INGESTION_WORKER_LEASE_SECONDS)
    with SessionLocal() as db:
        candidates = (
            db.query(DocumentIngestionJobRecord)
            .join(DocumentRecord, DocumentIngestionJobRecord.document_id == DocumentRecord.id)
            .filter(
                DocumentIngestionJobRecord.status == "queued",
                or_(
                    DocumentIngestionJobRecord.next_retry_at.is_(None),
                    DocumentIngestionJobRecord.next_retry_at <= now,
                ),
                DocumentRecord.is_deleted.is_(False),
                DocumentRecord.status != "cancelled",
            )
            .order_by(DocumentIngestionJobRecord.created_at.asc())
            .limit(5)
            .all()
        )
        for cand in candidates:
            result = db.execute(
                update(DocumentIngestionJobRecord)
                .where(
                    DocumentIngestionJobRecord.id == cand.id,
                    DocumentIngestionJobRecord.status == "queued",
                )
                .values(
                    status="processing",
                    worker_id=worker_id,
                    lease_expires_at=lease_expires,
                    heartbeat_at=now,
                    started_at=cand.started_at or now,
                    updated_at=now,
                )
                .execution_options(synchronize_session=False)
            )
            if result.rowcount == 1:
                doc_row = db.query(DocumentRecord).filter(DocumentRecord.id == cand.document_id).first()
                if doc_row is not None and not doc_row.is_deleted and doc_row.status != "cancelled":
                    doc_row.status = "processing"
                    if not doc_row.started_at:
                        doc_row.started_at = now
                db.commit()
                return cand.id, cand.document_id
            db.rollback()
    return None


def _renew_job_heartbeat(job_id: str, worker_id: str) -> bool:
    settings = get_settings()
    now = _utcnow()
    lease_expires = now + timedelta(seconds=settings.INGESTION_WORKER_LEASE_SECONDS)
    with SessionLocal() as db:
        result = db.execute(
            update(DocumentIngestionJobRecord)
            .where(
                DocumentIngestionJobRecord.id == job_id,
                DocumentIngestionJobRecord.worker_id == worker_id,
                DocumentIngestionJobRecord.status == "processing",
            )
            .values(
                heartbeat_at=now,
                lease_expires_at=lease_expires,
                updated_at=now,
            )
            .execution_options(synchronize_session=False)
        )
        db.commit()
        return result.rowcount == 1


def _handle_job_failure(job_id: str, doc_id: str, worker_id: str, exc: Exception) -> str:
    """Schedule bounded exponential-backoff retry on transient failures or mark permanent failure."""
    now = _utcnow()
    retryable = is_retryable_ingestion_error(exc)
    err_text = str(exc) or exc.__class__.__name__
    with SessionLocal() as db:
        job_row = db.query(DocumentIngestionJobRecord).filter(DocumentIngestionJobRecord.id == job_id).first()
        doc_row = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        if not job_row:
            return "failed"
        if job_row.status == "cancelled" or (doc_row and doc_row.status == "cancelled"):
            return "cancelled"

        if retryable and job_row.retry_count < job_row.max_retries:
            job_row.retry_count += 1
            backoff_seconds = min(60, 2 ** job_row.retry_count)
            job_row.status = "queued"
            job_row.worker_id = None
            job_row.lease_expires_at = None
            job_row.next_retry_at = now + timedelta(seconds=backoff_seconds)
            job_row.error_message = err_text
            if doc_row is not None:
                doc_row.status = "queued"
                doc_row.retry_count = job_row.retry_count
                doc_row.embedding_status = "pending"
                doc_row.error_details = err_text
            db.commit()
            logger.warning(
                f"[ingestion job={job_id[:8]}] Retry {job_row.retry_count}/{job_row.max_retries} scheduled in {backoff_seconds}s: {err_text}"
            )
            return "requeued"

        job_row.status = "failed"
        job_row.current_stage = "failed"
        job_row.worker_id = None
        job_row.lease_expires_at = None
        job_row.error_message = err_text
        if doc_row is not None:
            doc_row.status = "failed"
            doc_row.current_stage = "failed"
            doc_row.embedding_status = "failed"
            doc_row.error_details = err_text
        db.commit()
        logger.error(
            f"[ingestion job={job_id[:8]}] Permanent ingestion failure (retryable={retryable}): {err_text}"
        )
        return "failed"


def execute_claimed_job_sync(job_id: str, doc_id: str, worker_id: str) -> str:
    """Execute a claimed ingestion job synchronously (intended for worker thread execution)."""
    ingestion, embedder, vector_store, bm25_index = _resolve_worker_services()
    try:
        resp, err = process_document_lifecycle(
            doc_id=doc_id,
            file_bytes=None,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            raise_on_error=True,
            job_id=job_id,
        )
        if err and not resp:
            return "cancelled" if "cancelled" in err.lower() else "failed"
        return "completed"
    except DocumentIngestionCancelled:
        return "cancelled"
    except Exception as exc:
        return _handle_job_failure(job_id, doc_id, worker_id, exc)


def process_next_queued_ingestion_job(worker_id: Optional[str] = None) -> Optional[str]:
    """Claim and process a single queued ingestion job synchronously (helpful for tests & CLI)."""
    resolved_worker = worker_id or build_ingestion_worker_id()
    claimed = claim_next_ingestion_job(resolved_worker)
    if claimed is None:
        return None
    job_id, doc_id = claimed
    return execute_claimed_job_sync(job_id, doc_id, resolved_worker)


def drain_ingestion_queue(max_jobs: int = 25, worker_id: Optional[str] = None) -> int:
    """Process all immediately due queued ingestion jobs synchronously and return processed count."""
    count = 0
    resolved_worker = worker_id or build_ingestion_worker_id()
    for _ in range(max_jobs):
        outcome = process_next_queued_ingestion_job(resolved_worker)
        if outcome is None:
            break
        count += 1
    return count


async def _heartbeat_loop(job_id: str, worker_id: str, done_evt: asyncio.Event) -> None:
    settings = get_settings()
    interval = max(2.0, float(settings.INGESTION_HEARTBEAT_INTERVAL_SECONDS))
    is_sqlite = settings.DATABASE_URL.startswith("sqlite")
    while not done_evt.is_set():
        try:
            await asyncio.wait_for(done_evt.wait(), timeout=interval)
            break
        except asyncio.TimeoutError:
            if is_sqlite:
                # SQLite batches update heartbeat inside process_document_lifecycle; avoid lock contention
                continue
            try:
                still_active = await asyncio.to_thread(_renew_job_heartbeat, job_id, worker_id)
                if not still_active:
                    break
            except Exception:
                pass


async def ingestion_worker_loop(worker_id: str, stop: asyncio.Event) -> None:
    """Async worker loop claiming and executing document ingestion jobs without blocking the event loop."""
    settings = get_settings()
    base_poll = max(0.2, float(settings.INGESTION_QUEUE_POLL_SECONDS))
    max_poll = max(base_poll, float(getattr(settings, "INGESTION_IDLE_POLL_MAX_SECONDS", 30.0)))
    current_poll = base_poll
    while not stop.is_set():
        try:
            claimed = await asyncio.to_thread(claim_next_ingestion_job, worker_id)
            if claimed is None:
                await _wait_for_wakeup(stop, timeout=current_poll)
                current_poll = min(max_poll, current_poll * 2.0)
                continue
            current_poll = base_poll
            job_id, doc_id = claimed
            done_evt = asyncio.Event()
            hb_task = asyncio.create_task(_heartbeat_loop(job_id, worker_id, done_evt))
            try:
                await asyncio.to_thread(execute_claimed_job_sync, job_id, doc_id, worker_id)
            finally:
                done_evt.set()
                try:
                    await hb_task
                except Exception:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Document ingestion worker iteration failed", extra={"worker_id": worker_id})
            try:
                await asyncio.wait_for(stop.wait(), timeout=min(max_poll, 2.0))
            except asyncio.TimeoutError:
                pass


async def ingestion_lease_reaper(stop: asyncio.Event) -> None:
    """Periodically recover expired document ingestion leases."""
    interval = max(40.0, get_settings().INGESTION_WORKER_LEASE_SECONDS / 3)
    while not stop.is_set():
        try:
            await asyncio.to_thread(recover_stale_ingestion_jobs, startup=False)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Ingestion lease reaper failed")
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
        except asyncio.TimeoutError:
            pass


def start_embedded_ingestion_worker() -> None:
    """Start the lightweight in-process durable ingestion worker during API lifespan."""
    global _EMBEDDED_STOP, _EMBEDDED_TASKS
    if _EMBEDDED_TASKS:
        return
    recover_stale_ingestion_jobs(startup=True)
    loop = asyncio.get_running_loop()
    wake_evt = asyncio.Event()
    register_ingestion_wakeup(loop, wake_evt)
    _EMBEDDED_STOP = asyncio.Event()
    _EMBEDDED_TASKS = [
        asyncio.create_task(ingestion_worker_loop(build_ingestion_worker_id(), _EMBEDDED_STOP)),
        asyncio.create_task(ingestion_lease_reaper(_EMBEDDED_STOP)),
    ]


async def stop_embedded_ingestion_worker(timeout: float = 10.0) -> None:
    """Gracefully shut down the embedded ingestion worker."""
    global _EMBEDDED_STOP, _EMBEDDED_TASKS
    if _EMBEDDED_STOP is not None:
        _EMBEDDED_STOP.set()
    if _WAKEUP_EVENT is not None:
        _WAKEUP_EVENT.set()
    tasks = list(_EMBEDDED_TASKS)
    _EMBEDDED_TASKS = []
    _EMBEDDED_STOP = None
    if tasks:
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
