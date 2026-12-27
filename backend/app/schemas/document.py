"""Document and Chunk Data Contracts.

Defines Pydantic schemas for raw documents, extracted chunks, and ingestion responses.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import uuid4
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata attributes associated with an ingested document."""
    
    filename: str = Field(..., description="Original filename of the document")
    file_type: str = Field(..., description="File extension / MIME classification (pdf, docx, txt, md)")
    file_size_bytes: int = Field(..., ge=0, description="Size of the raw document in bytes")
    sha256_hash: str = Field(..., description="SHA-256 cryptographic digest for duplicate detection")
    total_pages: Optional[int] = Field(default=None, description="Total page count (for PDFs)")
    uploaded_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp when document entered ingestion pipeline",
    )
    extra: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary custom metadata attributes")


class Document(BaseModel):
    """Representation of an ingested, parsed, and cleaned document."""
    
    document_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Unique UUID identifying this document entity",
    )
    text: str = Field(..., min_length=1, description="Complete sanitized text extracted from the file")
    metadata: DocumentMetadata = Field(..., description="Structured metadata regarding document origin")


class TextChunk(BaseModel):
    """An individual text segment resulting from chunking operations."""
    
    chunk_id: str = Field(
        default_factory=lambda: str(uuid4()),
        description="Globally unique UUID for this text chunk",
    )
    document_id: str = Field(..., description="Parent document identifier this chunk originated from")
    text: str = Field(..., min_length=1, description="Textual content contained within the chunk")
    chunk_index: int = Field(..., ge=0, description="0-indexed ordinal sequence number of the chunk")
    page_number: Optional[int] = Field(default=None, ge=1, description="Source page number where chunk occurs")
    char_count: int = Field(..., ge=1, description="Total character length of chunk text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Inherited and chunk-specific attributes")


class IngestionResponse(BaseModel):
    """API response schema returned upon successful document ingestion and indexing."""
    
    document_id: str = Field(..., description="ID assigned to the ingested document")
    filename: str = Field(..., description="Name of the file processed")
    total_chunks: int = Field(..., ge=0, description="Number of vector chunks created and indexed")
    indexed_chunks: int = Field(default=0, ge=0, description="Verified chunk count persisted in Qdrant")
    total_pages: Optional[int] = Field(default=None, description="Extracted page count")
    embedding_dimension: int = Field(default=384, description="Dense embedding dimensionality")
    total_characters: int = Field(..., ge=0, description="Total characters extracted and normalized")
    duration_ms: float = Field(..., ge=0.0, description="Total ingestion latency in milliseconds")
    status: str = Field(default="INDEXED", description="Terminal state of ingestion pipeline")
    job_id: Optional[str] = Field(default=None, description="Durable ingestion job identifier when queued asynchronously")
    message: Optional[str] = Field(default=None, description="Human-readable status message")


class DocumentRecordOut(BaseModel):
    """Persisted document record returned to authenticated workspace UI."""

    document_id: str
    workspace_id: str
    filename: str
    file_type: str
    mime_type: Optional[str] = None
    file_size_bytes: int
    source: str
    drive_file_id: Optional[str] = None
    source_url: Optional[str] = None
    canonical_url: Optional[str] = None
    page_title: Optional[str] = None
    crawl_collection_id: Optional[str] = None
    fetched_at: Optional[str] = None
    last_modified: Optional[str] = None
    extraction_status: Optional[str] = None
    chunking_strategy: str
    chunk_size: int
    chunk_overlap: int
    status: str
    progress_pct: int
    chunk_count: int
    total_pages: Optional[int] = None
    embedding_status: str
    current_stage: Optional[str] = None
    total_chunks: int = 0
    processed_chunks: int = 0
    retry_count: int = 0
    job_id: Optional[str] = None
    error_details: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    created_at: str
    updated_at: str


class DocumentStatusOut(BaseModel):
    """Lightweight polling payload for asynchronous ingestion progress."""

    document_id: str
    filename: str
    status: str
    progress_pct: int
    chunk_count: int
    chunking_strategy: Optional[str] = None
    embedding_status: str
    current_stage: Optional[str] = None
    progress_percentage: Optional[int] = None
    total_chunks: int = 0
    processed_chunks: int = 0
    retry_count: int = 0
    file_type: Optional[str] = None
    file_size_bytes: Optional[int] = None
    total_pages: Optional[int] = None
    job_id: Optional[str] = None
    error_details: Optional[str] = None
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    updated_at: str


class BatchDocumentStatusRequest(BaseModel):
    """Batch lookup request for workspace document processing statuses."""

    document_ids: List[str] = Field(..., min_length=1, max_length=100)


class BatchDocumentStatusResponse(BaseModel):
    """Batch lookup response mapping requested workspace document statuses."""

    statuses: List[DocumentStatusOut] = Field(default_factory=list)


class DocumentSuggestionsRequest(BaseModel):
    """Request payload for context-aware document suggestions."""

    workspace_id: Optional[str] = None
    document_ids: Optional[List[str]] = None
    count: int = Field(default=4, ge=3, le=5)
    force_refresh: bool = False


class SuggestionEvidenceRef(BaseModel):
    """Verified passage-level provenance linking a suggestion to indexed document chunks."""

    document_id: str
    filename: str
    chunk_id: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    supporting_excerpt: str = ""


class GroundedSuggestionItem(BaseModel):
    """Evidence-validated prompt suggestion with provenance and answerability state."""

    question: str
    answerability: Literal["ANSWERABLE", "PARTIALLY_ANSWERABLE", "UNANSWERABLE"] = "ANSWERABLE"
    is_comparison: bool = False
    document_ids: List[str] = Field(default_factory=list)
    chunk_ids: List[str] = Field(default_factory=list)
    components: List[str] = Field(default_factory=list)
    evidence: List[SuggestionEvidenceRef] = Field(default_factory=list)
    coverage_summary: Optional[str] = None


class DocumentSuggestionsResponse(BaseModel):
    """Response payload containing grounded document prompt suggestions."""

    state: Literal["empty", "ready", "error"]
    fingerprint: str
    document_count: int = 0
    cached: bool = False
    suggestions: List[str] = Field(default_factory=list)
    grounded_suggestions: List[GroundedSuggestionItem] = Field(default_factory=list)
    error: Optional[str] = None
