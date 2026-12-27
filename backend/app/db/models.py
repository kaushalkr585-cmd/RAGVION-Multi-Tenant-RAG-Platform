"""Relational Database Models for Ragvion Production SaaS.

Covers users, OAuth/refresh sessions, workspaces/knowledge bases, documents,
persisted text chunks (enabling BM25 hydration across restarts), Google Drive
sync state, conversations, messages, evaluations, experiments, observability traces,
and security audit logs.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    """Registered user account."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    password_hash: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    auth_provider: Mapped[str] = mapped_column(
        String(32), default="email", nullable=False
    )
    google_sub: Mapped[Optional[str]] = mapped_column(
        String(255), unique=True, nullable=True
    )
    avatar_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    token_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    verification_token: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    reset_token: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    reset_token_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    sessions: Mapped[List["UserSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    workspaces: Mapped[List["Workspace"]] = relationship(
        back_populates="owner", cascade="all, delete-orphan"
    )
    preferences: Mapped[Optional["UserPreference"]] = relationship(
        back_populates="user", cascade="all, delete-orphan", uselist=False
    )


class UserSession(Base):
    """Persisted refresh token sessions allowing revocation and secure logout."""

    __tablename__ = "user_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    refresh_token_hash: Mapped[str] = mapped_column(
        String(128), unique=True, index=True, nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    family_id: Mapped[str] = mapped_column(
        String(64), default=_uuid, index=True, nullable=False
    )
    user_agent: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


    user: Mapped["User"] = relationship(back_populates="sessions")


class UserPreference(Base):
    """Per-user persisted appearance, retrieval, LLM, privacy, and guardrail settings."""

    __tablename__ = "user_preferences"

    user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    theme: Mapped[str] = mapped_column(String(16), default="light", nullable=False)
    accent_color: Mapped[str] = mapped_column(
        String(16), default="#F1F1F1", nullable=False
    )
    default_retrieval_strategy: Mapped[str] = mapped_column(
        String(32), default="hybrid_rerank", nullable=False
    )
    default_query_mode: Mapped[str] = mapped_column(
        String(32), default="rewrite", nullable=False
    )
    default_chunking_strategy: Mapped[str] = mapped_column(
        String(32), default="recursive", nullable=False
    )
    default_chunk_size: Mapped[int] = mapped_column(
        Integer, default=500, nullable=False
    )
    default_chunk_overlap: Mapped[int] = mapped_column(
        Integer, default=50, nullable=False
    )
    default_top_k: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    knowledge_mode: Mapped[str] = mapped_column(
        String(32), default="hybrid_knowledge", nullable=False
    )
    similarity_threshold: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    rerank_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    llm_model: Mapped[str] = mapped_column(
        String(120), default="llama-3.3-70b-versatile", nullable=False
    )
    llm_temperature: Mapped[float] = mapped_column(Float, default=0.1, nullable=False)
    llm_max_tokens: Mapped[int] = mapped_column(Integer, default=1024, nullable=False)
    enable_guardrails: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    mask_pii_in_traces: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    enable_streaming: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    participate_ab_tests: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="preferences")


class Workspace(Base):
    """Tenant-owned Knowledge Base / Workspace container."""

    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    config_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    owner: Mapped["User"] = relationship(back_populates="workspaces")


class DocumentRecord(Base):
    """Persisted document ingestion metadata and lifecycle status."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_owner_ws", "owner_id", "workspace_id"),
        Index("ix_documents_drive_id", "owner_id", "drive_file_id"),
        Index("ix_documents_github_repo_path", "owner_id", "github_repo", "github_path"),
        Index("ix_documents_web_source_url", "owner_id", "workspace_id", "source_url"),
        Index("ix_documents_crawl_collection", "crawl_collection_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(32), nullable=False)
    mime_type: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(128), nullable=False)
    source: Mapped[str] = mapped_column(String(32), default="local", nullable=False)
    drive_file_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    drive_modified_time: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    github_repo: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    github_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    github_sha: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    canonical_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    page_title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    crawl_collection_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("crawl_collections.id", ondelete="SET NULL"), nullable=True
    )
    fetched_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_modified: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    extraction_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    storage_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    chunking_strategy: Mapped[str] = mapped_column(
        String(32), default="recursive", nullable=False
    )
    chunk_size: Mapped[int] = mapped_column(Integer, default=500, nullable=False)
    chunk_overlap: Mapped[int] = mapped_column(Integer, default=50, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="uploaded", nullable=False)
    current_stage: Mapped[Optional[str]] = mapped_column(String(64), default="uploaded", nullable=True)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    total_pages: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    embedding_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False
    )
    error_details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class DocumentIngestionJobRecord(Base):
    """Durable job record tracking asynchronous document parsing, chunking, embedding, and indexing."""

    __tablename__ = "document_ingestion_jobs"
    __table_args__ = (
        Index("ix_doc_jobs_status_retry", "status", "next_retry_at", "created_at"),
        Index("ix_doc_jobs_doc_created", "document_id", "created_at"),
        Index("ix_doc_jobs_owner_ws_idem", "owner_id", "workspace_id", "idempotency_key"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    current_stage: Mapped[str] = mapped_column(String(64), default="uploaded", nullable=False)
    progress_percentage: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    retry_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_retries: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    worker_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    lease_expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_retry_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class IngestionJobRecord(Base):
    """Unified persistent ingestion job shared across all sources (local, Drive, GitHub, web, sitemap, crawl).

    Authoritative database source of truth paired with live SSE progress streaming.
    """

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        Index("ix_ingestion_jobs_owner_ws_created", "owner_id", "workspace_id", "created_at"),
        Index("ix_ingestion_jobs_owner_status", "owner_id", "status"),
        Index("ix_ingestion_jobs_source_ref", "source_type", "source_ref_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)  # local | google_drive | github | web | sitemap | crawl | <future>
    source_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_ref_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    document_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), index=True, nullable=True
    )
    parent_job_id: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)  # queued | running | completed | partially_completed | failed | cancelled
    current_stage: Mapped[str] = mapped_column(String(64), default="receiving", nullable=False)
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    is_indeterminate: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    message: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    chunking_strategy: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    embedding_model: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    loaded_bytes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_bytes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    pages_processed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_pages: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    files_total: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    files_processed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    files_succeeded: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    files_skipped: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    files_failed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    embeddings_generated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    embedding_batch: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_embedding_batches: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_vectors: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_vectors: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    items_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, default=list, nullable=False)
    error_stage: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_event_seq: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class DocumentChunkRecord(Base):
    """Persisted text chunks allowing BM25 index hydration across server restarts."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        Index("ix_chunks_owner_ws_doc", "owner_id", "workspace_id", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )


class DriveIntegrationRecord(Base):
    """Per-user Google Drive OAuth credentials, identity, and incremental sync checkpoint."""

    __tablename__ = "drive_integrations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    workspace_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    connected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    auth_mode: Mapped[str] = mapped_column(String(32), default="oauth", nullable=False)
    service_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    google_user_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    google_avatar_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    granted_scopes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    encrypted_access_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    encrypted_refresh_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    token_expiry: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    token_revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    folder_id: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    drive_changes_page_token: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )
    last_sync_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_sync_status: Mapped[str] = mapped_column(
        String(32), default="idle", nullable=False
    )
    discovered_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    connected_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class GitHubIntegrationRecord(Base):
    """Per-user GitHub App OAuth credentials, selected repo, and incremental commit SHA checkpoint."""

    __tablename__ = "github_integrations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    workspace_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    connected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    github_user_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    github_login: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    github_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    github_avatar_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    installation_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    encrypted_access_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    encrypted_refresh_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    token_expiry: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    token_revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    selected_repo_full_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    selected_branch: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    last_synced_commit_sha: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    last_sync_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_sync_status: Mapped[str] = mapped_column(
        String(32), default="idle", nullable=False
    )
    discovered_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    connected_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class NotionIntegrationRecord(Base):
    """Per-user Notion Public OAuth credentials, workspace info, and sync checkpoint."""

    __tablename__ = "notion_integrations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    workspace_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    connected: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    notion_workspace_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    notion_workspace_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    notion_workspace_icon: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    bot_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    owner_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    owner_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    encrypted_access_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    token_revoked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_sync_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_sync_status: Mapped[str] = mapped_column(
        String(32), default="idle", nullable=False
    )
    discovered_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    connected_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class CrawlCollectionRecord(Base):
    """Workspace-scoped web crawl collection grouping individually manageable webpage documents."""

    __tablename__ = "crawl_collections"
    __table_args__ = (
        Index("ix_crawl_collections_owner_ws", "owner_id", "workspace_id"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    root_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    origin: Mapped[str] = mapped_column(String(255), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), default="crawl", nullable=False)  # single | sitemap | crawl
    max_pages: Mapped[int] = mapped_column(Integer, default=100, nullable=False)
    max_depth: Mapped[int] = mapped_column(Integer, default=3, nullable=False)
    respect_robots: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    chunking_strategy: Mapped[str] = mapped_column(String(32), default="recursive", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    robots_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    discovered_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_chunks: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_crawled_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class CrawlJobRecord(Base):
    """Background execution record for an initial web crawl, re-crawl, or failed-page retry."""

    __tablename__ = "crawl_jobs"
    __table_args__ = (
        Index("ix_crawl_jobs_collection_created", "collection_id", "created_at"),
        Index("ix_crawl_jobs_owner_status", "owner_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("crawl_collections.id", ondelete="CASCADE"), index=True, nullable=False
    )
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    job_type: Mapped[str] = mapped_column(String(32), default="initial", nullable=False)  # initial | recrawl | retry_failed
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    stage: Mapped[str] = mapped_column(String(64), default="queued", nullable=False)
    current_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    discovered_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    queued_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fetched_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    extracted_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    indexed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    unchanged_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    skipped_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_chunks_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    elapsed_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class CrawlPageRecord(Base):
    """Per-URL state, content hash, skip/error reasons, and linked DocumentRecord for a crawl collection."""

    __tablename__ = "crawl_pages"
    __table_args__ = (
        UniqueConstraint("collection_id", "normalized_url", name="uq_crawl_page_collection_url"),
        Index("ix_crawl_pages_owner_ws", "owner_id", "workspace_id"),
        Index("ix_crawl_pages_collection_status", "collection_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    collection_id: Mapped[str] = mapped_column(
        ForeignKey("crawl_collections.id", ondelete="CASCADE"), index=True, nullable=False
    )
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("documents.id", ondelete="SET NULL"), nullable=True
    )
    normalized_url: Mapped[str] = mapped_column(String(1024), nullable=False)
    canonical_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    page_title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    depth: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="discovered", nullable=False)  # discovered|fetching|indexed|unchanged|skipped|failed|cancelled|deleted
    extraction_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    skip_reason: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    content_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    content_type: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    last_modified: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fetched_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class Conversation(Base):
    """Persisted multi-turn conversation thread."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conv_owner_updated", "owner_id", "updated_at"),
        Index(
            "ix_conv_owner_ws_del_upd",
            "owner_id",
            "workspace_id",
            "is_deleted",
            "updated_at",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(
        String(255), default="New Research Session", nullable=False
    )
    is_deleted: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    messages: Mapped[List["MessageRecord"]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )


class ConversationStateRecord(Base):
    """User-visible sidebar state kept separately for backwards-compatible schema creation."""

    __tablename__ = "conversation_states"
    __table_args__ = (
        Index("ix_conv_state_arch_pin", "is_archived", "is_pinned", "conversation_id"),
    )

    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True
    )
    is_pinned: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_unread: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_archived: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ConversationPinOrderRecord(Base):
    """Stable per-conversation pin timestamp used to order the pinned sidebar section."""

    __tablename__ = "conversation_pin_order"

    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True
    )
    pinned_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class MessageRecord(Base):
    """Persisted user or assistant turn with genuine retrieved sources, citations & telemetry."""

    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_msg_conv_created", "conversation_id", "created_at"),
        Index("ix_msg_conv_created_id", "conversation_id", "created_at", "id"),
        Index(
            "ix_msg_conv_role_created_id",
            "conversation_id",
            "role",
            "created_at",
            "id",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(24), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    citations_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    guardrails_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSON, nullable=True
    )
    trace_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    strategy_used: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    variant_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    feedback_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    feedback_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


    conversation: Mapped["Conversation"] = relationship(back_populates="messages")


class ResponseFeedbackRecord(Base):
    """Durable response feedback plus delivery state for owner notifications."""

    __tablename__ = "response_feedback"
    __table_args__ = (
        Index(
            "uq_feedback_response_submitter",
            "response_id",
            "submitter_key",
            unique=True,
        ),
        Index("ix_feedback_notification_status", "notification_status"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    response_id: Mapped[str] = mapped_column(String(64), nullable=False)
    message_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("conversations.id", ondelete="SET NULL"), index=True, nullable=True
    )
    user_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True
    )
    workspace_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    guest_session_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    submitter_key: Mapped[str] = mapped_column(String(128), nullable=False)
    feedback_type: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    original_question: Mapped[str] = mapped_column(Text, nullable=False)
    response_content: Mapped[str] = mapped_column(Text, nullable=False)
    model_provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    notification_status: Mapped[str] = mapped_column(
        String(16), default="pending", nullable=False
    )
    notification_attempts: Mapped[int] = mapped_column(
        Integer, default=0, nullable=False
    )
    notification_error: Mapped[Optional[str]] = mapped_column(
        String(240), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class EvaluationDatasetRecord(Base):
    """Persisted evaluation dataset containing question + reference ground-truth pairs."""

    __tablename__ = "evaluation_datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    items_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )



class EvaluationRunRecord(Base):
    """Persisted historical RAGAS evaluation execution record."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index(
            "uq_evaluation_run_active_owner",
            "owner_id",
            unique=True,
            postgresql_where=text(
                "status IN ('queued', 'running', 'pausing', 'resuming', 'cancelling', 'cancellation_requested')"
            ),
            sqlite_where=text(
                "status IN ('queued', 'running', 'pausing', 'resuming', 'cancelling', 'cancellation_requested')"
            ),
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    dataset_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    experiment_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    configuration_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    metrics_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    summary_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    recommended_strategy: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    status: Mapped[str] = mapped_column(String(32), default="completed", nullable=False)
    error_details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    worker_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    lifecycle_epoch: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    last_transition_source: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    last_transition_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    paused_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    resumed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    active_started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    accumulated_active_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    accumulated_paused_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    cancel_requested_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    cancelled_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )



class EvaluationCaseRecord(Base):
    """Relational per-case execution record for atomic claiming, retries, and progress truth."""

    __tablename__ = "evaluation_cases"
    __table_args__ = (
        UniqueConstraint(
            "evaluation_run_id",
            "strategy_id",
            "sample_id",
            name="uq_eval_case_run_strategy_sample",
        ),
        Index("ix_eval_case_run_status", "evaluation_run_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(200), primary_key=True)
    evaluation_run_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    strategy_id: Mapped[str] = mapped_column(String(64), nullable=False)
    sample_id: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    execution_duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    stage: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    worker_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class ExperimentRecord(Base):
    """Persisted A/B experiment configuration."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(24), default="active", nullable=False)
    variants_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    tags_json: Mapped[List[str]] = mapped_column(JSON, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class EvaluationTransitionRecord(Base):
    """Durable structured lifecycle transition audit trail for evaluation runs."""

    __tablename__ = "evaluation_transitions"
    __table_args__ = (
        Index("ix_eval_transition_run_created", "evaluation_run_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    evaluation_run_id: Mapped[str] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True, nullable=False
    )
    previous_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    lifecycle_epoch: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    trigger_source: Mapped[str] = mapped_column(String(48), nullable=False)
    trigger_reason: Mapped[str] = mapped_column(Text, nullable=False)
    worker_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    exception_details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )



class ExperimentImpressionRecord(Base):
    """Persisted impression & outcome log for statistical A/B comparisons."""

    __tablename__ = "experiment_impressions"
    __table_args__ = (Index("ix_imp_exp_owner", "experiment_id", "owner_id"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    experiment_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    variant_name: Mapped[str] = mapped_column(String(64), nullable=False)
    trace_id: Mapped[Optional[str]] = mapped_column(
        String(64), index=True, nullable=True
    )
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    tokens_consumed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    unsupported: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    feedback_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )



class TraceLogRecord(Base):
    """Persisted pipeline execution trace with detailed stage durations, chunks & tokens."""

    __tablename__ = "trace_logs"
    __table_args__ = (Index("ix_trace_owner_created", "owner_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    session_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    name: Mapped[str] = mapped_column(
        String(120), default="rag_langgraph_pipeline", nullable=False
    )
    status: Mapped[str] = mapped_column(String(24), default="success", nullable=False)
    total_duration_ms: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    stages_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    retrieval_results_json: Mapped[List[Dict[str, Any]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    tags_json: Mapped[List[str]] = mapped_column(
        JSON, default=list, nullable=False
    )
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    estimated_cost_usd: Mapped[float] = mapped_column(
        Float, default=0.0, nullable=False
    )
    error_details: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    user_feedback_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    user_feedback_comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )



class AuditLogRecord(Base):
    """Security & mutation audit trail."""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    details_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    ip_address: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )


class RateLimitRecord(Base):
    """Persistent sliding-window rate limit counter shared across worker processes."""

    __tablename__ = "rate_limit_entries"

    bucket_key: Mapped[str] = mapped_column(String(160), primary_key=True)
    window_start: Mapped[float] = mapped_column(Float, nullable=False)
    count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

