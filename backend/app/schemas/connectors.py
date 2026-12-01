"""Pydantic schemas for Cloud Storage and Google Drive connectors.

Defines request/response contracts for file listing, manual document import,
batch folder sync, and connector status inspection.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from app.chunking.factory import ChunkingStrategy
from app.schemas.document import IngestionResponse


class GoogleDriveFile(BaseModel):
    """Metadata representation of a file or folder in Google Drive."""

    id: str = Field(..., description="Google Drive unique file ID")
    name: str = Field(..., description="File name including extension (e.g. astronomy.pdf)")
    mime_type: str = Field(..., description="MIME type of the Google Drive item")
    size_bytes: int = Field(default=0, description="File size in bytes")
    modified_time: Optional[str] = Field(default=None, description="ISO-8601 modification timestamp")
    is_supported: bool = Field(
        default=True,
        description="Whether this file format can be ingested into the RAG pipeline",
    )
    is_folder: bool = Field(default=False, description="True if item is a Google Drive folder")
    parents: List[str] = Field(default_factory=list, description="Parent folder IDs")
    web_view_link: Optional[str] = Field(default=None, description="Direct URL to view in Google Drive")
    thumbnail_link: Optional[str] = Field(default=None, description="Drive preview thumbnail URL")
    ingested_status: Optional[str] = Field(
        default=None,
        description="Current Ragvion document lifecycle status if already imported",
    )


class GoogleDriveBreadcrumb(BaseModel):
    """Breadcrumb segment for Google Drive folder navigation."""

    id: str
    name: str


class GoogleDriveListResponse(BaseModel):
    """Response containing files discovered in Google Drive."""

    folder_id: Optional[str] = Field(default=None, description="Queried folder ID")
    breadcrumbs: List[GoogleDriveBreadcrumb] = Field(default_factory=list)
    total_files: int = Field(..., description="Total items returned")
    files: List[GoogleDriveFile] = Field(default_factory=list, description="List of remote items")
    next_page_token: Optional[str] = Field(default=None, description="Pagination cursor")
    search_query: Optional[str] = Field(default=None, description="Active search query filter")
    connected_account_email: Optional[str] = Field(default=None, description="Connected Google email")
    mode: str = Field(default="live", description="'live' or 'mock'")


class GoogleDriveOAuthCallbackRequest(BaseModel):
    """Authorization code & signed CSRF state exchanged after Google Drive consent."""

    code: str = Field(..., min_length=4)
    state: str = Field(..., min_length=10)
    redirect_uri: Optional[str] = None


class GoogleDriveImportRequest(BaseModel):
    """Request payload for manually importing a file from Google Drive."""

    file_id: str = Field(..., description="Unique Google Drive file ID to download and ingest")
    strategy: ChunkingStrategy = Field(
        default="recursive",
        description="Chunking algorithm to segment the downloaded document",
    )
    chunk_size: Optional[int] = Field(
        default=None,
        ge=50,
        le=4000,
        description="Optional custom chunk size in characters",
    )
    chunk_overlap: Optional[int] = Field(
        default=None,
        ge=0,
        le=1000,
        description="Optional chunk overlap in characters",
    )
    user_id: Optional[str] = Field(
        default="default",
        description="Owner tenant/user ID for multi-tenant access isolation",
    )


class GoogleDriveBatchImportRequest(BaseModel):
    """Request payload for importing multiple files or a whole folder."""

    folder_id: Optional[str] = Field(
        default=None,
        description="Optional folder ID. If omitted, uses configured default folder",
    )
    file_ids: Optional[List[str]] = Field(
        default=None,
        description="Specific list of file IDs to import",
    )
    strategy: ChunkingStrategy = Field(default="recursive")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)
    workspace_id: Optional[str] = Field(default=None)
    user_id: Optional[str] = Field(default="default")


class GoogleDriveImportResult(BaseModel):
    """Result summary of a single file import."""

    file_id: str
    filename: str
    status: str = Field(..., description="'success', 'skipped', or 'error'")
    ingestion: Optional[IngestionResponse] = None
    error_message: Optional[str] = None


class GoogleDriveBatchImportResponse(BaseModel):
    """Result summary of batch import execution."""

    total_requested: int
    successful_imports: int
    failed_imports: int
    results: List[GoogleDriveImportResult]
    total_chunks_created: int
