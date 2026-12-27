"""Pydantic request and response schemas for Web Knowledge Crawler."""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

CrawlModeType = Literal["single", "sitemap", "crawl"]
CrawlJobStatusType = Literal["queued", "running", "completed", "partially_completed", "failed", "cancelled"]
ChunkingStrategyType = Literal["fixed", "recursive", "semantic", "agentic"]


class StartCrawlRequest(BaseModel):
    """Request payload to start a new Web Knowledge Import crawl job."""

    url: str = Field(..., min_length=8, max_length=1024, description="Target webpage, sitemap XML, or docs root URL.")
    mode: CrawlModeType = Field(default="single", description="Import mode: 'single', 'sitemap', or 'crawl'.")
    name: Optional[str] = Field(default=None, max_length=255, description="Optional friendly collection name.")
    workspace_id: Optional[str] = Field(default=None, description="Target workspace UUID (defaults to user's primary workspace).")
    max_pages: int = Field(default=100, ge=1, le=500, description="Maximum pages to crawl (server-clamped).")
    max_depth: int = Field(default=3, ge=0, le=5, description="Maximum link depth from root URL (server-clamped).")
    respect_robots: bool = Field(default=True, description="Respect origin robots.txt disallow rules and crawl-delay.")
    chunking_strategy: ChunkingStrategyType = Field(default="recursive", description="Existing RAGvion chunking strategy.")


class RecrawlRequest(BaseModel):
    """Optional overrides when re-crawling an existing collection."""

    retry_failed_only: bool = Field(default=False, description="When true, re-attempts only previously failed pages.")
    max_pages: Optional[int] = Field(default=None, ge=1, le=500)
    max_depth: Optional[int] = Field(default=None, ge=0, le=5)
    respect_robots: Optional[bool] = None
    chunking_strategy: Optional[ChunkingStrategyType] = None


class CrawlPageOut(BaseModel):
    """Single discovered/crawled webpage record."""

    id: str
    collection_id: str
    document_id: Optional[str] = None
    normalized_url: str
    canonical_url: Optional[str] = None
    page_title: Optional[str] = None
    depth: int
    status: str
    extraction_status: Optional[str] = None
    skip_reason: Optional[str] = None
    error_message: Optional[str] = None
    content_hash: Optional[str] = None
    content_type: Optional[str] = None
    last_modified: Optional[str] = None
    chunk_count: int = 0
    fetched_at: Optional[str] = None
    updated_at: str


class CrawlJobOut(BaseModel):
    """Real-time progress and completion payload for a crawl job."""

    id: str
    collection_id: str
    workspace_id: str
    job_type: str
    status: str
    stage: str
    current_url: Optional[str] = None
    cancel_requested: bool = False
    discovered_count: int = 0
    queued_count: int = 0
    fetched_count: int = 0
    extracted_count: int = 0
    indexed_count: int = 0
    unchanged_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    total_chunks_created: int = 0
    elapsed_ms: float = 0.0
    error_message: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    created_at: str
    updated_at: str


class CrawlCollectionOut(BaseModel):
    """Summary payload for a workspace-scoped web crawl collection."""

    id: str
    workspace_id: str
    name: str
    root_url: str
    origin: str
    mode: str
    max_pages: int
    max_depth: int
    respect_robots: bool
    chunking_strategy: str
    status: str
    robots_status: Optional[str] = None
    discovered_count: int = 0
    indexed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    total_chunks: int = 0
    active_job: Optional[CrawlJobOut] = None
    last_crawled_at: Optional[str] = None
    last_error: Optional[str] = None
    created_at: str
    updated_at: str


class StartCrawlResponse(BaseModel):
    """Returned immediately (HTTP 202) when a background crawl job is queued."""

    collection: CrawlCollectionOut
    job: CrawlJobOut
