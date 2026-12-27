"""Pydantic schemas for Unified Real-Time Ingestion Jobs & SSE Progress Events."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

CanonicalIngestionStage = Literal[
    "receiving",
    "extraction",
    "cleaning",
    "chunking",
    "embedding",
    "indexing",
    "finalizing",
    "completed",
    "failed",
    "cancelled",
]

IngestionJobStatus = Literal[
    "queued",
    "running",
    "completed",
    "partially_completed",
    "failed",
    "cancelled",
]


class IngestionJobItemOut(BaseModel):
    """Per-file or per-page status entry inside a multi-item ingestion job."""

    key: str
    name: str
    status: str = "pending"  # pending | processing | completed | skipped | unchanged | failed | cancelled
    stage: Optional[str] = None
    document_id: Optional[str] = None
    chunks: int = 0
    error: Optional[str] = None


class IngestionJobOut(BaseModel):
    """Authoritative serialized snapshot of a unified ingestion job."""

    id: str
    event_id: str
    seq: int
    owner_id: str
    workspace_id: str
    source_type: str
    source_name: str
    source_ref_id: Optional[str] = None
    document_id: Optional[str] = None
    parent_job_id: Optional[str] = None
    status: str
    current_stage: str
    progress_pct: int = Field(ge=0, le=100)
    is_indeterminate: bool = False
    message: Optional[str] = None
    chunking_strategy: Optional[str] = None
    embedding_model: Optional[str] = None
    loaded_bytes: Optional[int] = None
    total_bytes: Optional[int] = None
    pages_processed: int = 0
    total_pages: Optional[int] = None
    files_total: int = 0
    files_processed: int = 0
    files_succeeded: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    total_chunks: int = 0
    embeddings_generated: int = 0
    embedding_batch: int = 0
    total_embedding_batches: int = 0
    indexed_vectors: int = 0
    total_vectors: int = 0
    duration_ms: float = 0.0
    items: List[IngestionJobItemOut] = Field(default_factory=list)
    error_stage: Optional[str] = None
    error_message: Optional[str] = None
    cancel_requested: bool = False
    can_cancel: bool = False
    can_retry: bool = False
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    updated_at: str


class IngestionJobListResponse(BaseModel):
    """List wrapper returned by GET /api/v1/ingestion/jobs."""

    jobs: List[IngestionJobOut] = Field(default_factory=list)
    active_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
