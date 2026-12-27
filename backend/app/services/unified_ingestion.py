"""Unified Real-Time Ingestion Job Orchestration & DB-Authoritative SSE Broker.

Single centralized subsystem shared by every RAGVION ingestion source:
- Local document uploads (PDF, DOCX, TXT, MD, CSV, XLSX)
- Google Drive imports & folder sync
- GitHub repository imports & incremental commit-SHA sync
- Web URL imports, XML sitemaps, and multi-page documentation crawls
- Future connectors (Notion, Slack, etc.)

Design guarantees:
1. Database (`ingestion_jobs`) is the authoritative source of truth.
2. SSE delivers live notifications with monotonic `id: <job_id>:<seq>` event IDs.
3. Connecting / reconnecting ALWAYS replays the latest persisted DB state first.
4. Progress uses a consistent 7-stage weighted model, is monotonic during normal runs,
   and never reaches 100% until terminal `completed` finalization is persisted.
5. Non-critical intermediate DB writes are throttled while stage transitions and
   terminal states are ALWAYS persisted immediately.
6. Multi-tenant workspace isolation is enforced on every read, stream, cancel, and retry.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from threading import Lock
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set, Tuple
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import IngestionJobRecord
from app.schemas.ingestion import IngestionJobItemOut, IngestionJobOut

logger = get_logger(__name__)

ACTIVE_JOB_STATUSES = frozenset({"queued", "running"})
TERMINAL_JOB_STATUSES = frozenset({"completed", "partially_completed", "failed", "cancelled"})

# Consistent weighted 7-stage model: (stage_start_pct, stage_end_pct)
STAGE_WEIGHT_RANGES: Dict[str, Tuple[int, int]] = {
    "receiving": (0, 10),
    "extraction": (10, 25),
    "cleaning": (25, 30),
    "chunking": (30, 38),
    "embedding": (38, 74),
    "indexing": (74, 94),
    "finalizing": (94, 99),
}

CANONICAL_STAGES: Tuple[str, ...] = (
    "receiving",
    "extraction",
    "cleaning",
    "chunking",
    "embedding",
    "indexing",
    "finalizing",
)

STAGE_ALIASES: Dict[str, str] = {
    "receiving": "receiving",
    "queued": "receiving",
    "uploaded": "receiving",
    "document_received": "receiving",
    "downloading": "receiving",
    "fetching": "receiving",
    "validating": "receiving",
    "validating_url": "receiving",
    "fetching_robots": "receiving",
    "parsing_sitemap": "receiving",
    "discovering": "receiving",
    "crawling": "receiving",
    "extraction": "extraction",
    "pdf_extraction": "extraction",
    "document_extraction": "extraction",
    "extracting": "extraction",
    "extracting_markdown": "extraction",
    "cleaning": "cleaning",
    "text_cleaning": "cleaning",
    "chunking": "chunking",
    "chunk_generation": "chunking",
    "embedding": "embedding",
    "embedding_generation": "embedding",
    "indexing": "indexing",
    "qdrant_indexing": "indexing",
    "finalizing": "finalizing",
    "ready": "completed",
    "completed": "completed",
    "failed": "failed",
    "cancelled": "cancelled",
}

DEFAULT_STAGE_MESSAGES: Dict[str, str] = {
    "receiving": "Receiving source content...",
    "extraction": "Extracting content...",
    "cleaning": "Cleaning and normalizing text...",
    "chunking": "Generating chunks...",
    "embedding": "Generating embeddings...",
    "indexing": "Indexing vectors in Qdrant...",
    "finalizing": "Finalizing metadata and search index...",
    "completed": "Ingestion complete and ready for search.",
    "failed": "Ingestion failed.",
    "cancelled": "Ingestion cancelled.",
}

_MAX_ITEMS_PER_JOB = 100
_THROTTLE_MIN_INTERVAL_SEC = 0.25
_THROTTLE_MIN_PCT_DELTA = 2
_SUBSCRIBER_QUEUE_MAX = 128

_CANCEL_CALLBACKS: Dict[str, Callable[[], None]] = {}
_THROTTLE_LOCK = Lock()
_LAST_PERSIST: Dict[str, Tuple[float, str, int]] = {}  # job_id -> (monotonic_ts, stage, pct)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def normalize_stage(stage: Optional[str]) -> str:
    if not stage:
        return "receiving"
    return STAGE_ALIASES.get(stage.strip().lower(), "receiving")


def compute_weighted_progress(
    stage: str,
    *,
    fraction: Optional[float] = None,
    status: str = "running",
) -> Tuple[int, bool]:
    """Compute overall weighted percentage (0-100) and whether progress is indeterminate.

    Never returns 100 unless terminal status is ``completed``.
    """
    canon = normalize_stage(stage)
    if status == "completed" or canon == "completed":
        return 100, False
    if canon not in STAGE_WEIGHT_RANGES:
        return 0, False

    start_pct, end_pct = STAGE_WEIGHT_RANGES[canon]
    if fraction is None:
        return start_pct, True
    clamped = max(0.0, min(1.0, float(fraction)))
    pct = int(round(start_pct + (end_pct - start_pct) * clamped))
    return min(99, max(0, pct)), False


def sanitize_error_message(raw: Optional[str]) -> Optional[str]:
    """Keep error messages actionable and concise without leaking stack traces or secrets."""
    if not raw:
        return None
    text = str(raw).strip().splitlines()[0][:500]
    lower = text.lower()
    if any(secret_hint in lower for secret_hint in ("api_key", "bearer ", "private key", "client_secret")):
        return "A connector authentication error occurred. Check your connection settings and retry."
    return text


def serialize_job(row: IngestionJobRecord) -> Dict[str, Any]:
    """Convert an `IngestionJobRecord` ORM row into a JSON-serializable event dict."""
    items_raw = row.items_json if isinstance(row.items_json, list) else []
    seq = int(row.last_event_seq or 0)
    status = row.status or "queued"
    can_cancel = status in ACTIVE_JOB_STATUSES and not bool(row.cancel_requested)
    can_retry = status in ("failed", "partially_completed", "cancelled") and row.source_type in (
        "local",
        "web",
        "sitemap",
        "crawl",
    )
    return {
        "id": row.id,
        "event_id": f"{row.id}:{seq}",
        "seq": seq,
        "owner_id": row.owner_id,
        "workspace_id": row.workspace_id,
        "source_type": row.source_type,
        "source_name": row.source_name,
        "source_ref_id": row.source_ref_id,
        "document_id": row.document_id,
        "parent_job_id": row.parent_job_id,
        "status": status,
        "current_stage": normalize_stage(row.current_stage) if status not in ("completed", "failed", "cancelled") else (
            "completed" if status == "completed" else ("cancelled" if status == "cancelled" else (row.current_stage or "failed"))
        ),
        "progress_pct": 100 if status == "completed" else min(99, max(0, int(row.progress_pct or 0))),
        "is_indeterminate": bool(row.is_indeterminate) and status in ACTIVE_JOB_STATUSES,
        "message": row.message or DEFAULT_STAGE_MESSAGES.get(normalize_stage(row.current_stage), "Processing..."),
        "chunking_strategy": row.chunking_strategy,
        "embedding_model": row.embedding_model,
        "loaded_bytes": row.loaded_bytes,
        "total_bytes": row.total_bytes,
        "pages_processed": int(row.pages_processed or 0),
        "total_pages": row.total_pages,
        "files_total": int(row.files_total or 0),
        "files_processed": int(row.files_processed or 0),
        "files_succeeded": int(row.files_succeeded or 0),
        "files_skipped": int(row.files_skipped or 0),
        "files_failed": int(row.files_failed or 0),
        "total_chunks": int(row.total_chunks or 0),
        "embeddings_generated": int(row.embeddings_generated or 0),
        "embedding_batch": int(row.embedding_batch or 0),
        "total_embedding_batches": int(row.total_embedding_batches or 0),
        "indexed_vectors": int(row.indexed_vectors or 0),
        "total_vectors": int(row.total_vectors or 0),
        "duration_ms": round(float(row.duration_ms or 0.0), 1),
        "items": [IngestionJobItemOut(**it).model_dump() for it in items_raw[-_MAX_ITEMS_PER_JOB:] if isinstance(it, dict) and "key" in it and "name" in it],
        "error_stage": row.error_stage,
        "error_message": row.error_message,
        "cancel_requested": bool(row.cancel_requested),
        "can_cancel": can_cancel,
        "can_retry": can_retry,
        "created_at": row.created_at.isoformat() if row.created_at else _utcnow().isoformat(),
        "started_at": row.started_at.isoformat() if row.started_at else None,
        "completed_at": row.completed_at.isoformat() if row.completed_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else _utcnow().isoformat(),
    }


def to_job_out(row: IngestionJobRecord) -> IngestionJobOut:
    return IngestionJobOut(**serialize_job(row))


class _Subscriber:
    __slots__ = ("loop", "queue", "workspace_id", "job_id")

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: "asyncio.Queue[Dict[str, Any]]",
        workspace_id: Optional[str],
        job_id: Optional[str],
    ) -> None:
        self.loop = loop
        self.queue = queue
        self.workspace_id = workspace_id
        self.job_id = job_id


class UnifiedIngestionEventBus:
    """Thread-safe SSE fan-out broker paired with authoritative DB reads on connect/reconnect."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._subscribers: Dict[str, Set[_Subscriber]] = {}  # owner_id -> subscribers

    def publish(self, owner_id: str, payload: Dict[str, Any]) -> None:
        if not owner_id or not payload:
            return
        with self._lock:
            subs = list(self._subscribers.get(owner_id, ()))
        for sub in subs:
            if sub.workspace_id and payload.get("workspace_id") != sub.workspace_id:
                continue
            if sub.job_id and payload.get("id") != sub.job_id:
                continue
            try:
                sub.loop.call_soon_threadsafe(self._enqueue_nowait, sub.queue, payload)
            except RuntimeError:
                pass

    @staticmethod
    def _enqueue_nowait(queue: "asyncio.Queue[Dict[str, Any]]", payload: Dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    @staticmethod
    def _parse_last_event_id(last_event_id: Optional[str]) -> Dict[str, int]:
        """Parse SSE `Last-Event-ID` (`<job_id>:<seq>`) into a per-job sequence cursor."""
        if not last_event_id or ":" not in last_event_id:
            return {}
        job_id, _, seq_str = last_event_id.rpartition(":")
        try:
            return {job_id: int(seq_str)} if job_id else {}
        except ValueError:
            return {}

    @staticmethod
    def _format_sse_frame(payload: Dict[str, Any]) -> str:
        event_id = payload.get("event_id") or f"{payload.get('id')}:{payload.get('seq', 0)}"
        return f"id: {event_id}\nevent: job\ndata: {json.dumps(payload)}\n\n"

    async def stream_sse(
        self,
        *,
        owner_id: str,
        workspace_id: Optional[str] = None,
        job_id: Optional[str] = None,
        last_event_id: Optional[str] = None,
        keepalive_seconds: float = 15.0,
        max_idle_seconds: float = 600.0,
        close_on_terminal: bool = False,
    ) -> AsyncIterator[str]:
        """Stream authoritative DB snapshot(s) followed by live SSE updates with replay protection."""
        loop = asyncio.get_running_loop()
        queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_MAX)
        sub = _Subscriber(loop=loop, queue=queue, workspace_id=workspace_id, job_id=job_id)

        # Subscribe BEFORE reading DB snapshot so zero events are lost between snapshot & live tail.
        with self._lock:
            self._subscribers.setdefault(owner_id, set()).add(sub)

        seen_seq: Dict[str, int] = self._parse_last_event_id(last_event_id)

        try:
            # Step 1: Authoritative replay from persisted database rows.
            initial_snapshots = await asyncio.to_thread(
                load_persisted_job_snapshots,
                owner_id=owner_id,
                workspace_id=workspace_id,
                job_id=job_id,
            )
            for snap in initial_snapshots:
                jid = str(snap["id"])
                seq = int(snap.get("seq") or 0)
                if jid in seen_seq and seq <= seen_seq[jid]:
                    continue
                seen_seq[jid] = seq
                yield self._format_sse_frame(snap)
                if close_on_terminal and job_id == jid and snap.get("status") in TERMINAL_JOB_STATUSES:
                    return

            # Step 2: Live event stream with monotonic per-job deduplication.
            idle_elapsed = 0.0
            while idle_elapsed < max_idle_seconds:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=keepalive_seconds)
                    idle_elapsed = 0.0
                    jid = str(evt["id"])
                    seq = int(evt.get("seq") or 0)
                    if jid in seen_seq and seq <= seen_seq[jid]:
                        continue
                    seen_seq[jid] = seq
                    yield self._format_sse_frame(evt)
                    if close_on_terminal and job_id == jid and evt.get("status") in TERMINAL_JOB_STATUSES:
                        return
                except asyncio.TimeoutError:
                    idle_elapsed += keepalive_seconds
                    yield ": keepalive\n\n"
        finally:
            with self._lock:
                subs = self._subscribers.get(owner_id)
                if subs is not None:
                    subs.discard(sub)
                    if not subs:
                        self._subscribers.pop(owner_id, None)


_GLOBAL_UNIFIED_BUS = UnifiedIngestionEventBus()


def get_unified_ingestion_bus() -> UnifiedIngestionEventBus:
    return _GLOBAL_UNIFIED_BUS


def register_job_cancel_callback(job_id: str, callback: Callable[[], None]) -> None:
    _CANCEL_CALLBACKS[job_id] = callback


def unregister_job_cancel_callback(job_id: str) -> None:
    _CANCEL_CALLBACKS.pop(job_id, None)


def trigger_job_cancel_callback(job_id: str) -> None:
    cb = _CANCEL_CALLBACKS.get(job_id)
    if cb is not None:
        try:
            cb()
        except Exception:
            pass


def load_persisted_job_snapshots(
    *,
    owner_id: str,
    workspace_id: Optional[str] = None,
    job_id: Optional[str] = None,
    active_only: bool = False,
    limit: int = 30,
) -> List[Dict[str, Any]]:
    """Read authoritative job state directly from the database (short-lived session)."""
    with SessionLocal() as db:
        q = db.query(IngestionJobRecord).filter(IngestionJobRecord.owner_id == owner_id)
        if job_id:
            q = q.filter(IngestionJobRecord.id == job_id)
        else:
            if workspace_id:
                q = q.filter(IngestionJobRecord.workspace_id == workspace_id)
            if active_only:
                q = q.filter(IngestionJobRecord.status.in_(ACTIVE_JOB_STATUSES))
        rows = q.order_by(IngestionJobRecord.created_at.desc()).limit(max(1, min(100, limit))).all()
        return [serialize_job(r) for r in rows]


def create_ingestion_job(
    *,
    owner_id: str,
    workspace_id: str,
    source_type: str,
    source_name: str,
    source_ref_id: Optional[str] = None,
    document_id: Optional[str] = None,
    parent_job_id: Optional[str] = None,
    chunking_strategy: Optional[str] = None,
    embedding_model: Optional[str] = None,
    total_bytes: Optional[int] = None,
    files_total: int = 0,
    message: Optional[str] = None,
    status: str = "queued",
    current_stage: str = "receiving",
    is_indeterminate: bool = False,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """Create and persist a new unified ingestion job and broadcast its initial SSE event."""
    now = _utcnow()
    job_id = str(uuid4())
    canon_stage = normalize_stage(current_stage)
    row = IngestionJobRecord(
        id=job_id,
        owner_id=owner_id,
        workspace_id=workspace_id,
        source_type=source_type,
        source_name=(source_name or "Knowledge import")[:255],
        source_ref_id=source_ref_id,
        document_id=document_id,
        parent_job_id=parent_job_id,
        status=status,
        current_stage=canon_stage,
        progress_pct=0,
        is_indeterminate=is_indeterminate,
        message=(message or DEFAULT_STAGE_MESSAGES.get(canon_stage, "Queued for ingestion..."))[:500],
        chunking_strategy=chunking_strategy,
        embedding_model=embedding_model,
        loaded_bytes=0 if total_bytes is not None else None,
        total_bytes=total_bytes,
        files_total=max(0, int(files_total or 0)),
        items_json=[],
        last_event_seq=1,
        started_at=now if status == "running" else None,
    )
    if db is not None:
        db.add(row)
        db.commit()
        db.refresh(row)
        payload = serialize_job(row)
    else:
        with SessionLocal() as local_db:
            local_db.add(row)
            local_db.commit()
            local_db.refresh(row)
            payload = serialize_job(row)

    with _THROTTLE_LOCK:
        _LAST_PERSIST[job_id] = (time.monotonic(), canon_stage, 0)
    _GLOBAL_UNIFIED_BUS.publish(owner_id, payload)
    return payload


def find_active_job_for_document(document_id: str, owner_id: str) -> Optional[str]:
    with SessionLocal() as db:
        row = (
            db.query(IngestionJobRecord.id)
            .filter(
                IngestionJobRecord.document_id == document_id,
                IngestionJobRecord.owner_id == owner_id,
                IngestionJobRecord.status.in_(ACTIVE_JOB_STATUSES),
            )
            .order_by(IngestionJobRecord.created_at.desc())
            .first()
        )
        return row[0] if row else None


def find_job_by_source_ref(source_type: str, source_ref_id: str, owner_id: Optional[str] = None) -> Optional[str]:
    with SessionLocal() as db:
        q = db.query(IngestionJobRecord.id).filter(
            IngestionJobRecord.source_type == source_type,
            IngestionJobRecord.source_ref_id == source_ref_id,
        )
        if owner_id:
            q = q.filter(IngestionJobRecord.owner_id == owner_id)
        row = q.order_by(IngestionJobRecord.created_at.desc()).first()
        return row[0] if row else None


def update_ingestion_job(
    job_id: Optional[str],
    *,
    status: Optional[str] = None,
    stage: Optional[str] = None,
    stage_fraction: Optional[float] = None,
    progress_pct: Optional[int] = None,
    is_indeterminate: Optional[bool] = None,
    message: Optional[str] = None,
    document_id: Optional[str] = None,
    chunking_strategy: Optional[str] = None,
    embedding_model: Optional[str] = None,
    loaded_bytes: Optional[int] = None,
    total_bytes: Optional[int] = None,
    pages_processed: Optional[int] = None,
    total_pages: Optional[int] = None,
    files_total: Optional[int] = None,
    files_processed: Optional[int] = None,
    files_succeeded: Optional[int] = None,
    files_skipped: Optional[int] = None,
    files_failed: Optional[int] = None,
    total_chunks: Optional[int] = None,
    embeddings_generated: Optional[int] = None,
    embedding_batch: Optional[int] = None,
    total_embedding_batches: Optional[int] = None,
    indexed_vectors: Optional[int] = None,
    total_vectors: Optional[int] = None,
    duration_ms: Optional[float] = None,
    item_update: Optional[Dict[str, Any]] = None,
    error_stage: Optional[str] = None,
    error_message: Optional[str] = None,
    force: bool = False,
    allow_progress_reset: bool = False,
) -> Optional[Dict[str, Any]]:
    """Update persisted job state with throttling, monotonic progress, and live SSE broadcast."""
    if not job_id:
        return None

    now_mono = time.monotonic()
    canon_stage = normalize_stage(stage) if stage is not None else None
    is_terminal = status in TERMINAL_JOB_STATUSES if status else False

    # Fast throttle check for high-frequency intra-stage progress updates
    if not force and not is_terminal and item_update is None and error_message is None:
        with _THROTTLE_LOCK:
            last = _LAST_PERSIST.get(job_id)
        if last is not None:
            last_mono, last_stage, last_pct = last
            stage_unchanged = canon_stage is None or canon_stage == last_stage
            candidate_pct = progress_pct
            if candidate_pct is None and canon_stage is not None and stage_fraction is not None:
                candidate_pct, _ = compute_weighted_progress(
                    canon_stage, fraction=stage_fraction, status=status or "running"
                )
            pct_delta = abs(int(candidate_pct) - last_pct) if candidate_pct is not None else 0
            if (
                stage_unchanged
                and status is None
                and (now_mono - last_mono) < _THROTTLE_MIN_INTERVAL_SEC
                and pct_delta < _THROTTLE_MIN_PCT_DELTA
            ):
                return None

    with SessionLocal() as db:
        row = db.query(IngestionJobRecord).filter(IngestionJobRecord.id == job_id).first()
        if row is None:
            return None

        # Never regress a terminal job (except explicit retry reset)
        if row.status in TERMINAL_JOB_STATUSES and not allow_progress_reset:
            return serialize_job(row)

        now = _utcnow()
        prev_pct = int(row.progress_pct or 0)
        next_status = status or row.status
        next_stage = canon_stage or row.current_stage

        if next_status == "running" and row.started_at is None:
            row.started_at = now
        if next_status in TERMINAL_JOB_STATUSES:
            row.completed_at = now
            if row.started_at is not None and duration_ms is None:
                row.duration_ms = round(max(0.0, (now - _as_utc(row.started_at)).total_seconds() * 1000.0), 1)
        elif row.started_at is not None and duration_ms is None:
            row.duration_ms = round(max(0.0, (now - _as_utc(row.started_at)).total_seconds() * 1000.0), 1)

        if duration_ms is not None:
            row.duration_ms = round(max(0.0, float(duration_ms)), 1)

        if next_status == "completed":
            computed_pct = 100
            computed_indet = False
        elif progress_pct is not None:
            computed_pct = max(0, min(99, int(progress_pct)))
            computed_indet = bool(is_indeterminate) if is_indeterminate is not None else False
        elif canon_stage is not None or stage_fraction is not None:
            computed_pct, computed_indet = compute_weighted_progress(
                next_stage, fraction=stage_fraction, status=next_status
            )
            if is_indeterminate is not None:
                computed_indet = bool(is_indeterminate)
        else:
            computed_pct = prev_pct
            computed_indet = bool(is_indeterminate) if is_indeterminate is not None else bool(row.is_indeterminate)

        # Enforce strictly non-decreasing progress during normal runs
        if not allow_progress_reset and next_status != "failed" and next_status != "cancelled":
            computed_pct = max(prev_pct, computed_pct)
        if next_status != "completed" and computed_pct >= 100:
            computed_pct = 99

        row.status = next_status
        row.current_stage = (
            "completed"
            if next_status == "completed"
            else ("cancelled" if next_status == "cancelled" else next_stage)
        )
        row.progress_pct = computed_pct
        row.is_indeterminate = computed_indet if next_status in ACTIVE_JOB_STATUSES else False

        if message is not None:
            row.message = str(message)[:500]
        elif canon_stage is not None or status is not None:
            row.message = DEFAULT_STAGE_MESSAGES.get(row.current_stage, row.message)

        if document_id is not None:
            row.document_id = document_id
        if chunking_strategy is not None:
            row.chunking_strategy = chunking_strategy
        if embedding_model is not None:
            row.embedding_model = embedding_model[:128]
        if loaded_bytes is not None:
            row.loaded_bytes = int(loaded_bytes)
        if total_bytes is not None:
            row.total_bytes = int(total_bytes)
        if pages_processed is not None:
            row.pages_processed = max(0, int(pages_processed))
        if total_pages is not None:
            row.total_pages = max(0, int(total_pages))
        if files_total is not None:
            row.files_total = max(0, int(files_total))
        if files_processed is not None:
            row.files_processed = max(0, int(files_processed))
        if files_succeeded is not None:
            row.files_succeeded = max(0, int(files_succeeded))
        if files_skipped is not None:
            row.files_skipped = max(0, int(files_skipped))
        if files_failed is not None:
            row.files_failed = max(0, int(files_failed))
        if total_chunks is not None:
            row.total_chunks = max(0, int(total_chunks))
        if embeddings_generated is not None:
            row.embeddings_generated = max(0, int(embeddings_generated))
        if embedding_batch is not None:
            row.embedding_batch = max(0, int(embedding_batch))
        if total_embedding_batches is not None:
            row.total_embedding_batches = max(0, int(total_embedding_batches))
        if indexed_vectors is not None:
            row.indexed_vectors = max(0, int(indexed_vectors))
        if total_vectors is not None:
            row.total_vectors = max(0, int(total_vectors))
        if error_stage is not None:
            row.error_stage = normalize_stage(error_stage)
        if error_message is not None:
            row.error_message = sanitize_error_message(error_message)
            if not row.error_stage and next_status == "failed":
                row.error_stage = next_stage

        if item_update is not None and isinstance(item_update, dict) and item_update.get("key"):
            items = list(row.items_json) if isinstance(row.items_json, list) else []
            key = str(item_update["key"])
            replaced = False
            for idx, existing in enumerate(items):
                if isinstance(existing, dict) and existing.get("key") == key:
                    merged = {**existing, **item_update}
                    items[idx] = merged
                    replaced = True
                    break
            if not replaced:
                items.append(item_update)
            row.items_json = items[-_MAX_ITEMS_PER_JOB:]

        row.last_event_seq = int(row.last_event_seq or 0) + 1
        row.updated_at = now
        db.commit()
        db.refresh(row)
        owner_id = row.owner_id
        payload = serialize_job(row)

    with _THROTTLE_LOCK:
        if is_terminal:
            _LAST_PERSIST.pop(job_id, None)
        else:
            _LAST_PERSIST[job_id] = (now_mono, payload["current_stage"], payload["progress_pct"])

    _GLOBAL_UNIFIED_BUS.publish(owner_id, payload)
    if is_terminal:
        unregister_job_cancel_callback(job_id)
    return payload


def is_job_cancel_requested(job_id: Optional[str]) -> bool:
    if not job_id:
        return False
    with SessionLocal() as db:
        val = db.query(IngestionJobRecord.cancel_requested).filter(IngestionJobRecord.id == job_id).scalar()
        return bool(val)


def request_cancel_ingestion_job(job_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
    """Persist cancellation request and invoke any registered live cancel callback."""
    with SessionLocal() as db:
        row = (
            db.query(IngestionJobRecord)
            .filter(
                IngestionJobRecord.id == job_id,
                IngestionJobRecord.owner_id == owner_id,
            )
            .first()
        )
        if row is None:
            return None
        if row.status in TERMINAL_JOB_STATUSES:
            return serialize_job(row)
        row.cancel_requested = True
        row.message = "Cancellation requested..."
        if row.status == "queued":
            row.status = "cancelled"
            row.current_stage = "cancelled"
            row.completed_at = _utcnow()
            row.is_indeterminate = False
            row.message = "Ingestion cancelled."
        row.last_event_seq = int(row.last_event_seq or 0) + 1
        db.commit()
        db.refresh(row)
        payload = serialize_job(row)

    _GLOBAL_UNIFIED_BUS.publish(owner_id, payload)
    trigger_job_cancel_callback(job_id)
    return payload


def reset_job_for_retry(job_id: str, owner_id: str) -> Optional[Dict[str, Any]]:
    """Reset a failed/cancelled job row for idempotent retry (never creates duplicate doc chunks)."""
    with SessionLocal() as db:
        row = (
            db.query(IngestionJobRecord)
            .filter(
                IngestionJobRecord.id == job_id,
                IngestionJobRecord.owner_id == owner_id,
            )
            .first()
        )
        if row is None:
            return None
        row.status = "queued"
        row.current_stage = "receiving"
        row.progress_pct = 0
        row.is_indeterminate = False
        row.message = "Queued for retry..."
        row.error_stage = None
        row.error_message = None
        row.cancel_requested = False
        row.completed_at = None
        row.last_event_seq = int(row.last_event_seq or 0) + 1
        db.commit()
        db.refresh(row)
        payload = serialize_job(row)

    with _THROTTLE_LOCK:
        _LAST_PERSIST.pop(job_id, None)
    _GLOBAL_UNIFIED_BUS.publish(owner_id, payload)
    return payload
