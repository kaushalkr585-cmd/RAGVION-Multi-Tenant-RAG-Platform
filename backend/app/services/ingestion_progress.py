"""Centralized real-time document upload & ingestion progress event bus (SSE-backed).

Provides zero-extra-infrastructure, tenant-isolated progress fan-out for:
1. Authenticated local uploads, retries, and rechunks (scope: ``user:<owner_id>``).
2. Google Drive downloads, imports, and folder syncs (scope: ``user:<owner_id>``).
3. Ephemeral guest document uploads (scope: ``guest:<guest_session_id>`` — zero SQL DB persistence).

Events originate exclusively from real backend stages and byte/chunk counters.
Progress is ``None`` whenever a stage's completion ratio cannot be measured
(e.g., Google Drive download without a known Content-Length).
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from threading import Lock
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple


_MAX_SNAPSHOTS_PER_SCOPE = 128
_MAX_SCOPES = 512
_SUBSCRIBER_QUEUE_MAX = 64

STAGE_MESSAGES: Dict[str, str] = {
    "downloading": "Downloading from Google Drive...",
    "document_received": "Document received on server.",
    "uploaded": "Document received on server.",
    "queued": "Queued for processing...",
    "validating": "Validating document...",
    "pdf_extraction": "Extracting PDF text...",
    "document_extraction": "Extracting document text...",
    "extracting": "Extracting text...",
    "text_cleaning": "Cleaning and preprocessing text...",
    "cleaning": "Cleaning and preprocessing text...",
    "chunk_generation": "Chunking document...",
    "chunking": "Chunking document...",
    "embedding_generation": "Generating embeddings...",
    "embedding": "Generating embeddings...",
    "qdrant_indexing": "Indexing vectors in Qdrant...",
    "indexing": "Indexing vectors in Qdrant...",
    "finalizing": "Finalizing document metadata...",
    "ready": "Successfully indexed and ready for search.",
    "completed": "Successfully indexed and ready for search.",
    "failed": "Document processing failed.",
    "cancelled": "Document processing cancelled.",
}


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_progress_event(
    *,
    document_id: str,
    filename: str,
    user_id: str,
    workspace_id: str,
    phase: str,
    status: str,
    stage: str,
    progress: Optional[int],
    message: Optional[str] = None,
    loaded_bytes: Optional[int] = None,
    total_bytes: Optional[int] = None,
    total_chunks: Optional[int] = None,
    processed_chunks: Optional[int] = None,
    error_details: Optional[str] = None,
) -> Dict[str, Any]:
    clamped_progress: Optional[int] = None
    if progress is not None:
        clamped_progress = max(0, min(100, int(progress)))
        # Never report 100% ingestion completion before terminal completed state
        if phase == "ingestion" and status != "completed" and clamped_progress >= 100:
            clamped_progress = 99

    return {
        "document_id": str(document_id),
        "filename": str(filename),
        "user_id": str(user_id),
        "workspace_id": str(workspace_id),
        "phase": phase,
        "status": status,
        "stage": stage,
        "progress": clamped_progress,
        "loaded_bytes": loaded_bytes,
        "total_bytes": total_bytes,
        "total_chunks": total_chunks,
        "processed_chunks": processed_chunks,
        "message": message or STAGE_MESSAGES.get(stage, "Processing document..."),
        "error_details": error_details,
        "timestamp": _iso_now(),
    }


@dataclass(frozen=True)
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: "asyncio.Queue[Dict[str, Any]]"
    workspace_id: Optional[str]
    document_id: Optional[str]


class IngestionProgressBus:
    """Thread-safe in-memory progress snapshot store & asyncio SSE pub-sub broker."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._snapshots: "OrderedDict[str, OrderedDict[str, Dict[str, Any]]]" = OrderedDict()
        self._subscribers: Dict[str, Set[_Subscriber]] = {}

    def publish(self, scope_key: str, event: Dict[str, Any]) -> Dict[str, Any]:
        """Store latest document snapshot and push live update to matching SSE subscribers."""
        doc_id = str(event.get("document_id") or "")
        if not scope_key or not doc_id:
            return event

        with self._lock:
            scope_map = self._snapshots.get(scope_key)
            if scope_map is None:
                scope_map = OrderedDict()
                self._snapshots[scope_key] = scope_map
                while len(self._snapshots) > _MAX_SCOPES:
                    self._snapshots.popitem(last=False)
            else:
                self._snapshots.move_to_end(scope_key)

            scope_map[doc_id] = event
            scope_map.move_to_end(doc_id)
            while len(scope_map) > _MAX_SNAPSHOTS_PER_SCOPE:
                scope_map.popitem(last=False)

            subs = list(self._subscribers.get(scope_key, ()))

        for sub in subs:
            if sub.workspace_id and event.get("workspace_id") and event["workspace_id"] != sub.workspace_id:
                continue
            if sub.document_id and event.get("document_id") != sub.document_id:
                continue
            try:
                sub.loop.call_soon_threadsafe(self._enqueue_nowait, sub.queue, event)
            except RuntimeError:
                # Subscriber event loop already closed; cleanup happens in finally block
                pass
        return event

    @staticmethod
    def _enqueue_nowait(queue: "asyncio.Queue[Dict[str, Any]]", event: Dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass

    def get_snapshot(self, scope_key: str, document_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            scope_map = self._snapshots.get(scope_key)
            if not scope_map:
                return None
            return scope_map.get(str(document_id))

    def _list_snapshots_unlocked(
        self,
        scope_key: str,
        *,
        workspace_id: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        scope_map = self._snapshots.get(scope_key)
        if not scope_map:
            return []
        out: List[Dict[str, Any]] = []
        for evt in scope_map.values():
            if workspace_id and evt.get("workspace_id") != workspace_id:
                continue
            if document_id and evt.get("document_id") != document_id:
                continue
            out.append(evt)
        return out

    def list_snapshots(
        self,
        scope_key: str,
        *,
        workspace_id: Optional[str] = None,
        document_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            return self._list_snapshots_unlocked(
                scope_key, workspace_id=workspace_id, document_id=document_id
            )

    def clear_document(self, scope_key: str, document_id: str) -> None:
        with self._lock:
            scope_map = self._snapshots.get(scope_key)
            if scope_map:
                scope_map.pop(str(document_id), None)

    def clear_scope(self, scope_key: str) -> None:
        with self._lock:
            self._snapshots.pop(scope_key, None)

    async def stream_sse(
        self,
        scope_key: str,
        *,
        workspace_id: Optional[str] = None,
        document_id: Optional[str] = None,
        keepalive_seconds: float = 15.0,
        max_idle_seconds: float = 600.0,
    ) -> AsyncIterator[str]:
        """Yield SSE frames: initial snapshot replay, live updates, and periodic keepalives."""
        loop = asyncio.get_running_loop()
        queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=_SUBSCRIBER_QUEUE_MAX)
        sub = _Subscriber(
            loop=loop,
            queue=queue,
            workspace_id=workspace_id,
            document_id=document_id,
        )
        with self._lock:
            self._subscribers.setdefault(scope_key, set()).add(sub)
            initial_events = self._list_snapshots_unlocked(
                scope_key, workspace_id=workspace_id, document_id=document_id
            )

        try:
            for evt in initial_events:
                yield f"event: progress\ndata: {json.dumps(evt)}\n\n"

            idle_elapsed = 0.0
            while idle_elapsed < max_idle_seconds:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=keepalive_seconds)
                    idle_elapsed = 0.0
                    yield f"event: progress\ndata: {json.dumps(evt)}\n\n"
                except asyncio.TimeoutError:
                    idle_elapsed += keepalive_seconds
                    yield ": keepalive\n\n"
        finally:
            with self._lock:
                subs = self._subscribers.get(scope_key)
                if subs is not None:
                    subs.discard(sub)
                    if not subs:
                        self._subscribers.pop(scope_key, None)


_GLOBAL_PROGRESS_BUS = IngestionProgressBus()


def get_ingestion_progress_bus() -> IngestionProgressBus:
    """Return the process-wide IngestionProgressBus singleton."""
    return _GLOBAL_PROGRESS_BUS


def publish_document_progress(
    *,
    scope_key: str,
    document_id: str,
    filename: str,
    user_id: str,
    workspace_id: str,
    phase: str,
    status: str,
    stage: str,
    progress: Optional[int],
    message: Optional[str] = None,
    loaded_bytes: Optional[int] = None,
    total_bytes: Optional[int] = None,
    total_chunks: Optional[int] = None,
    processed_chunks: Optional[int] = None,
    error_details: Optional[str] = None,
) -> Dict[str, Any]:
    """Build and publish a normalized progress event onto the global bus."""
    evt = build_progress_event(
        document_id=document_id,
        filename=filename,
        user_id=user_id,
        workspace_id=workspace_id,
        phase=phase,
        status=status,
        stage=stage,
        progress=progress,
        message=message,
        loaded_bytes=loaded_bytes,
        total_bytes=total_bytes,
        total_chunks=total_chunks,
        processed_chunks=processed_chunks,
        error_details=error_details,
    )
    return _GLOBAL_PROGRESS_BUS.publish(scope_key, evt)
