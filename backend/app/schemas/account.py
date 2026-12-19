"""Account, Authentication, Theme, Connector & Ragvion Preferences Schemas."""

from datetime import datetime, timezone
import re
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

from app.chunking.factory import ChunkingStrategy
from app.core.knowledge_mode import parse_knowledge_mode_strict
from app.schemas.chat import KnowledgeModeType, QueryModeType, RetrievalStrategyType


class RagvionPreferences(BaseModel):
    """User-configurable runtime preferences for Ragvion."""

    theme: Literal["light", "dark"] = Field(default="light")
    accent_color: str = Field(default="#F1F1F1")
    default_retrieval_strategy: RetrievalStrategyType = Field(default="hybrid_rerank")
    default_query_mode: QueryModeType = Field(default="rewrite")
    default_chunking_strategy: ChunkingStrategy = Field(default="recursive")
    default_chunk_size: int = Field(default=500, ge=100, le=2000)
    default_top_k: int = Field(default=4, ge=1, le=10)
    knowledge_mode: KnowledgeModeType = Field(default="hybrid_knowledge")
    enable_guardrails: bool = Field(default=True)

    @field_validator("accent_color", mode="before")
    @classmethod
    def _validate_accent_color(cls, value: Optional[str]) -> str:
        if value is None or not str(value).strip():
            return "#F1F1F1"
        cleaned = str(value).strip().upper()
        if not re.fullmatch(r"#[0-9A-F]{6}", cleaned):
            raise ValueError("accent_color must be a valid #RRGGBB hex color.")
        return cleaned

    @field_validator("knowledge_mode", mode="before")
    @classmethod
    def _normalize_knowledge_mode(cls, value: Optional[str]) -> KnowledgeModeType:
        parsed = parse_knowledge_mode_strict(value)
        return parsed or "hybrid_knowledge"
    mask_pii_in_traces: bool = Field(default=True)
    enable_streaming: bool = Field(default=True)
    participate_ab_tests: bool = Field(default=True)


class GoogleDriveConnectionState(BaseModel):
    """Status of user's Google Drive connector authentication & sync telemetry."""

    connected: bool = Field(default=False)
    account_email: Optional[str] = Field(default=None)
    account_name: Optional[str] = Field(default=None)
    avatar_url: Optional[str] = Field(default=None)
    folder_id: Optional[str] = Field(default="")
    mode: Literal["mock", "live"] = Field(default="live")
    granted_scopes: List[str] = Field(default_factory=list)
    picker_configured: bool = Field(default=False)
    needs_reauth: bool = Field(default=False)
    sync_status: str = Field(default="idle")
    last_sync_at: Optional[str] = Field(default=None)
    discovered_count: int = Field(default=0)
    indexed_count: int = Field(default=0)
    skipped_count: int = Field(default=0)
    failed_count: int = Field(default=0)
    last_error: Optional[str] = Field(default=None)
    connected_at: Optional[str] = Field(default=None)


class UserAccountState(BaseModel):
    """Unified authenticated user profile and preferences state."""

    signed_in: bool = Field(default=True)
    user_id: str = Field(default="default")
    name: str = Field(default="Kushal")
    email: str = Field(default="kushal@ragvion.ai")
    auth_provider: Literal["google_oauth", "email", "guest"] = Field(default="google_oauth")
    avatar_url: Optional[str] = Field(default=None)
    google_drive: GoogleDriveConnectionState = Field(default_factory=GoogleDriveConnectionState)
    preferences: RagvionPreferences = Field(default_factory=RagvionPreferences)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class SignInRequest(BaseModel):
    """Sign-in payload for email or Google OAuth."""

    name: str = Field(..., min_length=1, max_length=120)
    email: str = Field(..., min_length=3, max_length=200)
    provider: Literal["google_oauth", "email"] = Field(default="google_oauth")
    user_id: Optional[str] = None


class GoogleDriveConnectRequest(BaseModel):
    """Connect / login payload for Google Drive."""

    account_email: str = Field(..., min_length=3)
    folder_id: Optional[str] = Field(default="")


class DeleteAccountResponse(BaseModel):
    """Confirmation of tenant account deletion and vector purge."""

    status: str = Field(default="deleted")
    deleted_user_id: str
    vectors_purged: bool = Field(default=True)
    bm25_chunks_removed: int = Field(default=0)
