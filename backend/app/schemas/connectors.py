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


# --- GitHub Repository Connector Schemas ---


class GitHubRepoItem(BaseModel):
    """Repository accessible via connected GitHub App / OAuth account."""

    full_name: str
    name: str
    owner: str
    default_branch: str = "main"
    private: bool = False
    description: Optional[str] = None
    html_url: Optional[str] = None
    pushed_at: Optional[str] = None
    language: Optional[str] = None


class GitHubRepoListResponse(BaseModel):
    """Response containing accessible GitHub repositories."""

    repos: List[GitHubRepoItem] = Field(default_factory=list)
    total_repos: int = 0
    mode: str = "live"
    connected_login: Optional[str] = None


class GitHubTreeFile(BaseModel):
    """Single supported file entry inside a GitHub repository tree."""

    path: str
    name: str
    sha: str
    size_bytes: int = 0
    category: str = "code"  # "docs" | "readme" | "code" | "config"
    ingested_status: Optional[str] = None
    outdated: bool = False


class GitHubTreeResponse(BaseModel):
    """Supported files discovered in a GitHub repository branch."""

    repo: str
    branch: str
    commit_sha: Optional[str] = None
    total_files: int = 0
    files: List[GitHubTreeFile] = Field(default_factory=list)
    mode: str = "live"


class GitHubOAuthCallbackRequest(BaseModel):
    """Authorization code & signed CSRF state exchanged after GitHub OAuth."""

    code: str = Field(..., min_length=4)
    state: str = Field(..., min_length=10)
    installation_id: Optional[str] = None


class GitHubImportRequest(BaseModel):
    """Import selected repository paths into a workspace."""

    repo: str = Field(..., min_length=3, max_length=255)
    branch: Optional[str] = Field(default=None, max_length=128)
    paths: List[str] = Field(..., min_length=1, max_length=100)
    workspace_id: Optional[str] = None
    strategy: ChunkingStrategy = Field(default="recursive")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)


class GitHubSyncRequest(BaseModel):
    """Incrementally sync a GitHub repository by commit/blob SHA."""

    repo: str = Field(..., min_length=3, max_length=255)
    branch: Optional[str] = Field(default=None, max_length=128)
    paths: Optional[List[str]] = None
    workspace_id: Optional[str] = None
    full_resync: bool = False
    strategy: ChunkingStrategy = Field(default="recursive")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)


class GitHubImportResult(BaseModel):
    """Result summary for a single imported or synced repository file."""

    path: str
    filename: str
    sha: Optional[str] = None
    status: str  # "success" | "skipped" | "error"
    document_id: Optional[str] = None
    chunk_count: int = 0
    error_message: Optional[str] = None


class GitHubBatchImportResponse(BaseModel):
    """Result summary for a GitHub import or incremental sync operation."""

    repo: str
    branch: str
    commit_sha: Optional[str] = None
    total_requested: int
    indexed_count: int
    skipped_count: int
    failed_count: int
    total_chunks_created: int
    results: List[GitHubImportResult] = Field(default_factory=list)


# ---------- Notion Public OAuth Connector ----------


class NotionPageItem(BaseModel):
    """Metadata for a shared Notion page or database returned by Search."""

    id: str
    object_type: str = "page"  # "page" | "database"
    title: str
    url: Optional[str] = None
    icon: Optional[str] = None
    parent_type: Optional[str] = None
    last_edited_time: Optional[str] = None
    archived: bool = False
    ingested_status: Optional[str] = None
    outdated: bool = False


class NotionPageListResponse(BaseModel):
    """List of Notion pages and databases accessible to the user's OAuth connection."""

    pages: List[NotionPageItem] = Field(default_factory=list)
    total_pages: int = 0
    mode: str = "live"
    workspace_name: Optional[str] = None


class NotionOAuthCallbackRequest(BaseModel):
    """Authorization code & signed CSRF state exchanged after Notion OAuth."""

    code: str = Field(..., min_length=4)
    state: str = Field(..., min_length=10)


class NotionImportRequest(BaseModel):
    """Import selected Notion pages/databases into a workspace."""

    page_ids: List[str] = Field(..., min_length=1, max_length=50)
    workspace_id: Optional[str] = None
    strategy: ChunkingStrategy = Field(default="recursive")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)


class NotionSyncRequest(BaseModel):
    """Incrementally sync shared Notion pages/databases by last_edited_time & hash."""

    page_ids: Optional[List[str]] = None
    workspace_id: Optional[str] = None
    full_resync: bool = False
    strategy: ChunkingStrategy = Field(default="recursive")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)


class NotionImportResult(BaseModel):
    """Result summary for a single imported or synced Notion page/database."""

    page_id: str
    object_type: str = "page"
    title: str
    filename: str
    url: Optional[str] = None
    last_edited_time: Optional[str] = None
    status: str  # "success" | "skipped" | "error"
    document_id: Optional[str] = None
    chunk_count: int = 0
    error_message: Optional[str] = None


class NotionBatchImportResponse(BaseModel):
    """Result summary for a Notion import or incremental sync operation."""

    workspace_name: Optional[str] = None
    total_requested: int
    indexed_count: int
    skipped_count: int
    failed_count: int
    total_chunks_created: int
    results: List[NotionImportResult] = Field(default_factory=list)


