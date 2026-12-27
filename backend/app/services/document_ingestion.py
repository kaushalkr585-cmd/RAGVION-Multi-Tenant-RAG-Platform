"""Unified Persistent Document Storage vault and Multi-Stage Ingestion Lifecycle Service."""

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
import re
import time
from typing import Callable, Dict, List, Optional, Tuple, Union
from uuid import NAMESPACE_URL, uuid4, uuid5

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.chunking.factory import ChunkingStrategy, get_chunker
from app.core.config import get_settings
from app.core.errors import FileSizeLimitError
from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import (
    DocumentChunkRecord,
    DocumentIngestionJobRecord,
    DocumentRecord,
    Workspace,
)
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.document import (
    DocumentRecordOut,
    DocumentStatusOut,
    IngestionResponse,
    TextChunk,
)
from app.services.ingestion_progress import publish_document_progress
from app.services.unified_ingestion import (
    create_ingestion_job,
    find_active_job_for_document,
    update_ingestion_job,
)

logger = get_logger(__name__)

STORAGE_ROOT = Path(__file__).resolve().parents[2] / "storage"
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    base = os.path.basename(filename or "document.bin")
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return cleaned[:180] or "document.bin"


def resolve_user_workspace(
    db: Session,
    owner_id: str,
    workspace_id: Optional[str],
    *,
    strict: bool = False,
) -> str:
    """Resolve explicit workspace_id (verifying ownership) or user's first active workspace."""
    if workspace_id:
        ws = (
            db.query(Workspace)
            .filter(
                Workspace.id == workspace_id,
                Workspace.owner_id == owner_id,
                Workspace.is_deleted.is_(False),
            )
            .first()
        )
        if ws:
            return ws.id
        if strict:
            from fastapi import HTTPException, status

            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Workspace not found.",
            )
    ws = (
        db.query(Workspace)
        .filter(Workspace.owner_id == owner_id, Workspace.is_deleted.is_(False))
        .order_by(Workspace.created_at.asc())
        .first()
    )
    if ws:
        return ws.id
    created = Workspace(owner_id=owner_id, name="Default Workspace", description="Primary workspace")
    db.add(created)
    db.commit()
    db.refresh(created)
    return created.id


def save_raw_file(owner_id: str, doc_id: str, filename: str, file_bytes: bytes) -> str:
    """Persist raw uploaded bytes in tenant-scoped vault directory and return file path."""
    target_dir = STORAGE_ROOT / owner_id / doc_id
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    full_path = target_dir / safe_name
    full_path.write_bytes(file_bytes)
    return str(full_path)


async def stream_upload_file(
    file: UploadFile,
    target_path: Path,
    max_bytes: int,
    chunk_size: int = 1024 * 1024,
) -> Tuple[int, str]:
    """Stream incoming upload directly to disk while checking byte count and computing sha256.
    
    Returns:
        Tuple of (total_bytes_written, sha256_hex_digest).
    Raises:
        FileSizeLimitError if file exceeds max_bytes.
    """
    hasher = hashlib.sha256()
    total_bytes = 0
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_target = target_path.with_suffix(f"{target_path.suffix}.tmp_{uuid4().hex[:8]}")

    try:
        with open(temp_target, "wb") as f_out:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    max_mb = max_bytes / (1024 * 1024)
                    actual_mb = total_bytes / (1024 * 1024)
                    raise FileSizeLimitError(
                        f"File '{file.filename}' size ({actual_mb:.2f} MB) exceeds maximum allowed limit ({max_mb:.1f} MB)."
                    )
                hasher.update(chunk)
                f_out.write(chunk)

        if total_bytes == 0:
            raise ValueError(f"Uploaded file '{file.filename}' is empty (0 bytes).")

        temp_target.replace(target_path)
        return total_bytes, hasher.hexdigest()
    except Exception:
        if temp_target.exists():
            try:
                temp_target.unlink()
            except Exception:
                pass
        raise


def delete_stored_file(storage_path: Optional[str]) -> None:
    if not storage_path:
        return
    try:
        p = Path(storage_path)
        if p.exists() and p.is_file():
            p.unlink()
        if p.parent.exists() and p.parent.is_dir() and not any(p.parent.iterdir()):
            p.parent.rmdir()
    except Exception as exc:
        logger.warning(f"Failed removing stored file '{storage_path}': {exc}")


def ensure_document_bm25_synced(
    db: Session,
    doc_row: DocumentRecord,
    bm25_index: BM25Index,
) -> None:
    """Hydrate BM25 in the API process when a separate worker process finished indexing a document."""
    if doc_row.status != "completed" or doc_row.is_deleted or (doc_row.chunk_count or 0) <= 0:
        return
    if bm25_index.has_document(doc_row.id):
        return
    rows = (
        db.query(DocumentChunkRecord)
        .filter(
            DocumentChunkRecord.document_id == doc_row.id,
            DocumentChunkRecord.owner_id == doc_row.owner_id,
        )
        .order_by(DocumentChunkRecord.chunk_index.asc())
        .all()
    )
    if not rows:
        return
    upserts = [
        TextChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            text=r.text,
            chunk_index=r.chunk_index,
            page_number=r.page_number,
            char_count=r.char_count,
            metadata={
                **(r.metadata_json or {}),
                "filename": (r.metadata_json or {}).get("filename") or doc_row.filename,
                "user_id": r.owner_id,
                "workspace_id": r.workspace_id,
            },
        )
        for r in rows
    ]
    bm25_index.index_chunks(upserts)


def ensure_documents_bm25_synced_batch(
    db: Session,
    doc_rows: List[DocumentRecord],
    bm25_index: BM25Index,
) -> None:
    """Batch-hydrate missing completed documents into BM25 with a single SQL query (avoids N+1)."""
    missing_docs = [
        d
        for d in doc_rows
        if d.status == "completed"
        and not d.is_deleted
        and (d.chunk_count or 0) > 0
        and not bm25_index.has_document(d.id)
    ]
    if not missing_docs:
        return
    missing_by_id = {d.id: d for d in missing_docs}
    owner_ids = list({d.owner_id for d in missing_docs})
    rows = (
        db.query(DocumentChunkRecord)
        .filter(
            DocumentChunkRecord.document_id.in_(list(missing_by_id.keys())),
            DocumentChunkRecord.owner_id.in_(owner_ids),
        )
        .order_by(DocumentChunkRecord.document_id.asc(), DocumentChunkRecord.chunk_index.asc())
        .all()
    )
    if not rows:
        return
    upserts = [
        TextChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            text=r.text,
            chunk_index=r.chunk_index,
            page_number=r.page_number,
            char_count=r.char_count,
            metadata={
                **(r.metadata_json or {}),
                "filename": (r.metadata_json or {}).get("filename")
                or (missing_by_id[r.document_id].filename if r.document_id in missing_by_id else ""),
                "user_id": r.owner_id,
                "workspace_id": r.workspace_id,
            },
        )
        for r in rows
    ]
    bm25_index.index_chunks(upserts)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def deterministic_chunk_id(document_id: str, chunk_index: int) -> str:
    """Return a deterministic UUIDv5 string so retries upsert idempotently without duplicate vectors."""
    return str(uuid5(NAMESPACE_URL, f"ragvion:doc:{document_id}:chunk:{chunk_index}"))


def assign_deterministic_chunk_ids(document_id: str, chunks: List[TextChunk]) -> List[TextChunk]:
    """Rewrite chunk_id fields deterministically for idempotent vector & SQL indexing."""
    for chunk in chunks:
        chunk.chunk_id = deterministic_chunk_id(document_id, chunk.chunk_index)
    return chunks


def _compute_stage_progress(
    stage: str,
    processed_chunks: int = 0,
    total_chunks: int = 0,
    fraction: float = 0.0,
) -> int:
    clamped = max(0.0, min(1.0, float(fraction)))
    if stage == "uploaded":
        return 5
    if stage in ("pdf_extraction", "document_extraction"):
        return 10 + round(14 * clamped)
    if stage == "text_cleaning":
        return 28
    if stage == "chunk_generation":
        return 35
    if stage == "embedding_generation":
        denom = max(1, total_chunks)
        ratio = max(0.0, min(1.0, processed_chunks / denom))
        return 35 + round(45 * ratio)
    if stage == "qdrant_indexing":
        return 80 + round(16 * clamped)
    if stage == "ready":
        return 100
    return 0


class DocumentIngestionCancelled(RuntimeError):
    """Raised when an ingestion job was explicitly cancelled during execution."""


def to_document_record_out(
    row: DocumentRecord,
    job_row: Optional[DocumentIngestionJobRecord] = None,
) -> DocumentRecordOut:
    total_chunks = (
        int(job_row.total_chunks)
        if job_row is not None and (job_row.total_chunks or 0) > 0
        else int(getattr(row, "total_chunks", 0) or row.chunk_count or 0)
    )
    processed_chunks = (
        int(job_row.processed_chunks)
        if job_row is not None and (job_row.processed_chunks or 0) > 0
        else int(getattr(row, "processed_chunks", 0) or 0)
    )
    if row.status == "completed" and total_chunks > 0:
        processed_chunks = total_chunks
    stage = (
        job_row.current_stage
        if job_row is not None and job_row.current_stage
        else (getattr(row, "current_stage", None) or ("ready" if row.status == "completed" else "uploaded"))
    )
    started = (job_row.started_at if job_row else None) or getattr(row, "started_at", None)
    completed = (job_row.completed_at if job_row else None) or getattr(row, "completed_at", None)
    return DocumentRecordOut(
        document_id=row.id,
        workspace_id=row.workspace_id,
        filename=row.filename,
        file_type=row.file_type,
        mime_type=row.mime_type,
        file_size_bytes=row.file_size_bytes,
        source=row.source,
        drive_file_id=row.drive_file_id,
        source_url=getattr(row, "source_url", None),
        canonical_url=getattr(row, "canonical_url", None),
        page_title=getattr(row, "page_title", None),
        crawl_collection_id=getattr(row, "crawl_collection_id", None),
        fetched_at=row.fetched_at.isoformat() if getattr(row, "fetched_at", None) else None,
        last_modified=getattr(row, "last_modified", None),
        extraction_status=getattr(row, "extraction_status", None),
        chunking_strategy=row.chunking_strategy,
        chunk_size=row.chunk_size,
        chunk_overlap=row.chunk_overlap,
        status=row.status,
        progress_pct=row.progress_pct,
        chunk_count=row.chunk_count or total_chunks,
        total_pages=row.total_pages,
        embedding_status=row.embedding_status,
        current_stage=stage,
        total_chunks=total_chunks,
        processed_chunks=processed_chunks,
        retry_count=int(
            job_row.retry_count if job_row is not None else (getattr(row, "retry_count", 0) or 0)
        ),
        job_id=job_row.id if job_row is not None else None,
        error_details=row.error_details,
        started_at=started.isoformat() if started else None,
        completed_at=completed.isoformat() if completed else None,
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


def build_document_status_out(
    doc_row: DocumentRecord,
    job_row: Optional[DocumentIngestionJobRecord] = None,
) -> DocumentStatusOut:
    """Build normalized single/batch polling payload from persisted document & job rows."""
    progress = (
        int(job_row.progress_percentage)
        if job_row is not None
        else int(doc_row.progress_pct or 0)
    )
    if doc_row.status == "completed":
        progress = 100
    total_chunks = max(
        int(doc_row.chunk_count or 0),
        int(getattr(doc_row, "total_chunks", 0) or 0),
        int(job_row.total_chunks if job_row is not None else 0),
    )
    processed_chunks = max(
        int(getattr(doc_row, "processed_chunks", 0) or 0),
        int(job_row.processed_chunks if job_row is not None else 0),
    )
    if doc_row.status == "completed" and total_chunks > 0:
        processed_chunks = total_chunks
    stage = (
        (job_row.current_stage if job_row is not None and job_row.current_stage else None)
        or getattr(doc_row, "current_stage", None)
        or (
            "ready"
            if doc_row.status == "completed"
            else ("failed" if doc_row.status == "failed" else ("cancelled" if doc_row.status == "cancelled" else "uploaded"))
        )
    )
    error_msg = (
        (job_row.error_message if job_row is not None and job_row.error_message else None)
        or doc_row.error_details
    )
    started = (job_row.started_at if job_row else None) or getattr(doc_row, "started_at", None)
    completed = (job_row.completed_at if job_row else None) or getattr(doc_row, "completed_at", None)
    created = (job_row.created_at if job_row else None) or doc_row.created_at
    updated = max(
        [dt for dt in (doc_row.updated_at, job_row.updated_at if job_row else None) if dt is not None]
    )
    return DocumentStatusOut(
        document_id=doc_row.id,
        job_id=job_row.id if job_row is not None else None,
        filename=doc_row.filename,
        status=doc_row.status,
        current_stage=stage,
        progress_pct=progress,
        progress_percentage=progress,
        chunk_count=total_chunks,
        total_chunks=total_chunks,
        processed_chunks=processed_chunks,
        retry_count=int(
            job_row.retry_count if job_row is not None else (getattr(doc_row, "retry_count", 0) or 0)
        ),
        file_type=doc_row.file_type,
        file_size_bytes=doc_row.file_size_bytes,
        total_pages=doc_row.total_pages,
        chunking_strategy=doc_row.chunking_strategy,
        embedding_status=doc_row.embedding_status,
        error_details=error_msg,
        error_message=error_msg,
        created_at=created.isoformat() if created else None,
        started_at=started.isoformat() if started else None,
        completed_at=completed.isoformat() if completed else None,
        updated_at=updated.isoformat(),
    )


def create_pending_document_record(
    db: Session,
    owner_id: str,
    workspace_id: str,
    filename: str,
    file_bytes: Optional[bytes] = None,
    mime_type: Optional[str] = None,
    source: str = "local",
    chunking_strategy: ChunkingStrategy = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    drive_file_id: Optional[str] = None,
    drive_modified_time: Optional[str] = None,
    github_repo: Optional[str] = None,
    github_path: Optional[str] = None,
    github_sha: Optional[str] = None,
    source_url: Optional[str] = None,
    canonical_url: Optional[str] = None,
    page_title: Optional[str] = None,
    crawl_collection_id: Optional[str] = None,
    fetched_at: Optional[datetime] = None,
    last_modified: Optional[str] = None,
    extraction_status: Optional[str] = None,
    storage_path: Optional[str] = None,
    file_size_bytes: Optional[int] = None,
    sha256_hash: Optional[str] = None,
    idempotency_key: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> DocumentRecord:
    doc_id = doc_id or str(uuid4())
    _, ext = os.path.splitext(filename)
    file_type = ext.lstrip(".").lower() or "bin"

    if storage_path is None and file_bytes is not None:
        sha256_hash = hashlib.sha256(file_bytes).hexdigest()
        file_size_bytes = len(file_bytes)
        storage_path = save_raw_file(owner_id=owner_id, doc_id=doc_id, filename=filename, file_bytes=file_bytes)
    elif storage_path is None:
        raise ValueError("Either file_bytes or storage_path must be supplied to create_pending_document_record.")

    row = DocumentRecord(
        id=doc_id,
        owner_id=owner_id,
        workspace_id=workspace_id,
        filename=filename,
        file_type=file_type,
        mime_type=mime_type,
        file_size_bytes=file_size_bytes or 0,
        sha256_hash=sha256_hash or "",
        source=source,
        drive_file_id=drive_file_id,
        drive_modified_time=drive_modified_time,
        github_repo=github_repo,
        github_path=github_path,
        github_sha=github_sha,
        source_url=source_url,
        canonical_url=canonical_url,
        page_title=page_title,
        crawl_collection_id=crawl_collection_id,
        fetched_at=fetched_at,
        last_modified=last_modified,
        extraction_status=extraction_status,
        storage_path=storage_path,
        chunking_strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        status="queued",
        current_stage="uploaded",
        progress_pct=5,
        chunk_count=0,
        total_chunks=0,
        processed_chunks=0,
        retry_count=0,
        idempotency_key=idempotency_key,
        embedding_status="pending",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def enqueue_document_ingestion_job(
    db: Session,
    doc_row: DocumentRecord,
    idempotency_key: Optional[str] = None,
    max_retries: Optional[int] = None,
) -> DocumentIngestionJobRecord:
    """Create or reuse the active durable ingestion job row for a document."""
    settings = get_settings()
    resolved_max_retries = settings.INGESTION_MAX_RETRIES if max_retries is None else int(max_retries)
    active_job = (
        db.query(DocumentIngestionJobRecord)
        .filter(
            DocumentIngestionJobRecord.document_id == doc_row.id,
            DocumentIngestionJobRecord.status.in_(["queued", "processing"]),
        )
        .order_by(DocumentIngestionJobRecord.created_at.desc())
        .first()
    )
    if active_job:
        return active_job

    now = _utcnow()
    doc_row.status = "queued"
    doc_row.current_stage = "uploaded"
    doc_row.progress_pct = 5
    doc_row.processed_chunks = 0
    doc_row.error_details = None
    doc_row.completed_at = None

    job = DocumentIngestionJobRecord(
        document_id=doc_row.id,
        owner_id=doc_row.owner_id,
        workspace_id=doc_row.workspace_id,
        idempotency_key=idempotency_key or getattr(doc_row, "idempotency_key", None),
        status="queued",
        current_stage="uploaded",
        progress_percentage=5,
        total_chunks=0,
        processed_chunks=0,
        retry_count=0,
        max_retries=resolved_max_retries,
        next_retry_at=now,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def purge_document_vectors_and_chunks(
    db: Session,
    doc_id: str,
    owner_id: str,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
    *,
    strict: bool = True,
) -> None:
    """Remove all prior vector points, BM25 entries, and SQL chunk rows atomically."""
    try:
        vector_store.delete_by_document(document_id=doc_id, user_id=owner_id)
    except Exception as q_exc:
        if strict:
            logger.error(f"Strict vector purge failed for doc '{doc_id}': {q_exc}")
            raise
        logger.warning(f"Best-effort warning purging vectors for doc '{doc_id}': {q_exc}")

    try:
        bm25_index.delete_by_document(document_id=doc_id, user_id=owner_id)
    except Exception as bm_exc:
        if strict:
            logger.error(f"Strict BM25 purge failed for doc '{doc_id}': {bm_exc}")
            raise
        logger.warning(f"Best-effort warning purging BM25 entries for doc '{doc_id}': {bm_exc}")

    db.query(DocumentChunkRecord).filter(
        DocumentChunkRecord.document_id == doc_id,
        DocumentChunkRecord.owner_id == owner_id,
    ).delete()
    db.commit()


def process_document_lifecycle(
    doc_id: str,
    file_bytes: Optional[bytes] = None,
    ingestion: Optional[IngestionPipeline] = None,
    embedder: Optional[FastEmbedBGEProvider] = None,
    vector_store: Optional[QdrantVectorStore] = None,
    bm25_index: Optional[BM25Index] = None,
    raise_on_error: bool = False,
    file_path: Optional[str] = None,
    job_id: Optional[str] = None,
    unified_job_id: Optional[str] = None,
    progress_hook: Optional[Callable[[Dict], None]] = None,
) -> Tuple[Optional[IngestionResponse], Optional[str]]:
    """Run durable step-by-step document lifecycle in its own DB session with batch progress."""
    start_time = time.perf_counter()
    settings = get_settings()
    from app.api.deps import (
        get_bm25_index,
        get_embedding_provider,
        get_ingestion_pipeline,
        get_vector_store,
    )

    ingestion = ingestion or get_ingestion_pipeline()
    embedder = embedder or get_embedding_provider()
    vector_store = vector_store or get_vector_store()
    bm25_index = bm25_index or get_bm25_index()
    embedding_model_name = getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME

    with SessionLocal() as db:
        doc_row = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        if not doc_row or doc_row.is_deleted:
            return None, "Document record not found or deleted."

        resolved_unified_job_id = unified_job_id
        if resolved_unified_job_id is None and progress_hook is None and doc_row.source == "local":
            resolved_unified_job_id = find_active_job_for_document(doc_row.id, doc_row.owner_id)
            if resolved_unified_job_id is None:
                created_u = create_ingestion_job(
                    owner_id=doc_row.owner_id,
                    workspace_id=doc_row.workspace_id,
                    source_type="local",
                    source_name=doc_row.filename,
                    source_ref_id=doc_row.id,
                    document_id=doc_row.id,
                    chunking_strategy=doc_row.chunking_strategy,
                    embedding_model=embedding_model_name,
                    total_bytes=doc_row.file_size_bytes or None,
                    files_total=1,
                    status="running",
                    current_stage="receiving",
                    db=db,
                )
                resolved_unified_job_id = created_u["id"]

        def _emit_unified(
            *,
            stage: str,
            status_val: str = "running",
            fraction: Optional[float] = None,
            message: Optional[str] = None,
            pages_processed: Optional[int] = None,
            total_pages: Optional[int] = None,
            total_chunks: Optional[int] = None,
            embeddings_generated: Optional[int] = None,
            embedding_batch: Optional[int] = None,
            total_embedding_batches: Optional[int] = None,
            indexed_vectors: Optional[int] = None,
            total_vectors: Optional[int] = None,
            error_stage: Optional[str] = None,
            error_message: Optional[str] = None,
            force: bool = False,
        ) -> None:
            hook_payload = {
                "document_id": doc_row.id,
                "filename": doc_row.filename,
                "stage": stage,
                "status": status_val,
                "fraction": fraction,
                "message": message,
                "chunking_strategy": doc_row.chunking_strategy,
                "embedding_model": embedding_model_name,
                "pages_processed": pages_processed,
                "total_pages": total_pages,
                "total_chunks": total_chunks,
                "embeddings_generated": embeddings_generated,
                "embedding_batch": embedding_batch,
                "total_embedding_batches": total_embedding_batches,
                "indexed_vectors": indexed_vectors,
                "total_vectors": total_vectors,
                "error_stage": error_stage,
                "error_message": error_message,
            }
            if progress_hook is not None:
                try:
                    progress_hook(hook_payload)
                except Exception:
                    pass
            if resolved_unified_job_id:
                extra_kwargs: Dict = {}
                if status_val == "completed":
                    extra_kwargs["files_processed"] = 1
                    extra_kwargs["files_succeeded"] = 1
                    extra_kwargs["duration_ms"] = round((time.perf_counter() - start_time) * 1000.0, 1)
                elif status_val == "failed":
                    extra_kwargs["files_processed"] = 1
                    extra_kwargs["files_failed"] = 1
                update_ingestion_job(
                    resolved_unified_job_id,
                    status=status_val,
                    stage=stage,
                    stage_fraction=fraction,
                    message=message,
                    document_id=doc_row.id,
                    chunking_strategy=doc_row.chunking_strategy,
                    embedding_model=embedding_model_name,
                    loaded_bytes=doc_row.file_size_bytes or None,
                    total_bytes=doc_row.file_size_bytes or None,
                    pages_processed=pages_processed,
                    total_pages=total_pages,
                    total_chunks=total_chunks,
                    embeddings_generated=embeddings_generated,
                    embedding_batch=embedding_batch,
                    total_embedding_batches=total_embedding_batches,
                    indexed_vectors=indexed_vectors,
                    total_vectors=total_vectors,
                    error_stage=error_stage,
                    error_message=error_message,
                    force=force,
                    **extra_kwargs,
                )

        job_row: Optional[DocumentIngestionJobRecord] = None
        if job_id:
            job_row = (
                db.query(DocumentIngestionJobRecord)
                .filter(DocumentIngestionJobRecord.id == job_id)
                .first()
            )
        else:
            job_row = (
                db.query(DocumentIngestionJobRecord)
                .filter(
                    DocumentIngestionJobRecord.document_id == doc_row.id,
                    DocumentIngestionJobRecord.status.in_(["queued", "processing"]),
                )
                .order_by(DocumentIngestionJobRecord.created_at.desc())
                .first()
            )

        log_job_id = (job_row.id if job_row else doc_row.id)[:8]

        def _check_not_cancelled() -> None:
            latest_doc_status = (
                db.query(DocumentRecord.status, DocumentRecord.is_deleted)
                .filter(DocumentRecord.id == doc_row.id)
                .first()
            )
            if not latest_doc_status or latest_doc_status[1] or latest_doc_status[0] == "cancelled":
                raise DocumentIngestionCancelled(f"Document '{doc_row.id}' was cancelled or deleted.")
            if job_row is not None:
                latest_job_status = (
                    db.query(DocumentIngestionJobRecord.status)
                    .filter(DocumentIngestionJobRecord.id == job_row.id)
                    .scalar()
                )
                if latest_job_status == "cancelled":
                    raise DocumentIngestionCancelled(f"Ingestion job '{job_row.id}' was cancelled.")

        def _sync_progress(
            stage: str,
            *,
            doc_status: Optional[str] = None,
            progress_pct: Optional[int] = None,
            total_chunks: Optional[int] = None,
            processed_chunks: Optional[int] = None,
            embedding_status: Optional[str] = None,
            mark_started: bool = False,
            mark_completed: bool = False,
            check_cancel: bool = True,
        ) -> None:
            if check_cancel:
                _check_not_cancelled()
            now = _utcnow()
            resolved_total = (
                total_chunks
                if total_chunks is not None
                else int(getattr(doc_row, "total_chunks", 0) or 0)
            )
            resolved_processed = (
                processed_chunks
                if processed_chunks is not None
                else int(getattr(doc_row, "processed_chunks", 0) or 0)
            )
            resolved_pct = (
                int(progress_pct)
                if progress_pct is not None
                else _compute_stage_progress(stage, resolved_processed, resolved_total)
            )

            doc_row.current_stage = stage
            if doc_status is not None:
                doc_row.status = doc_status
            doc_row.progress_pct = resolved_pct
            if total_chunks is not None:
                doc_row.total_chunks = total_chunks
                doc_row.chunk_count = total_chunks
            if processed_chunks is not None:
                doc_row.processed_chunks = processed_chunks
            if embedding_status is not None:
                doc_row.embedding_status = embedding_status
            doc_row.error_details = None
            if mark_started and not doc_row.started_at:
                doc_row.started_at = now
            if mark_completed:
                doc_row.completed_at = now

            if job_row is not None:
                job_row.current_stage = stage
                if doc_status is not None:
                    job_row.status = doc_status
                job_row.progress_percentage = resolved_pct
                if total_chunks is not None:
                    job_row.total_chunks = total_chunks
                if processed_chunks is not None:
                    job_row.processed_chunks = processed_chunks
                job_row.error_message = None
                job_row.heartbeat_at = now
                if job_row.status == "processing":
                    from datetime import timedelta

                    job_row.lease_expires_at = now + timedelta(
                        seconds=settings.INGESTION_WORKER_LEASE_SECONDS
                    )
                if mark_started and not job_row.started_at:
                    job_row.started_at = now
                if mark_completed:
                    job_row.completed_at = now
                    job_row.lease_expires_at = None
            db.commit()

            publish_document_progress(
                scope_key=f"user:{doc_row.owner_id}",
                document_id=doc_row.id,
                filename=doc_row.filename,
                user_id=doc_row.owner_id,
                workspace_id=doc_row.workspace_id,
                phase="ingestion",
                status=doc_row.status,
                stage=stage,
                progress=resolved_pct,
                total_chunks=resolved_total if resolved_total > 0 else None,
                processed_chunks=resolved_processed if resolved_total > 0 else None,
                message=(
                    f"Generating embeddings ({resolved_processed}/{resolved_total} chunks)..."
                    if stage == "embedding_generation" and resolved_total > 0
                    else None
                ),
            )

        try:
            # Resolve file path on disk
            target_file_path = file_path or doc_row.storage_path
            if target_file_path and not os.path.exists(target_file_path):
                if file_bytes:
                    target_file_path = save_raw_file(
                        owner_id=doc_row.owner_id,
                        doc_id=doc_row.id,
                        filename=doc_row.filename,
                        file_bytes=file_bytes,
                    )
                    doc_row.storage_path = target_file_path
                    db.commit()
                else:
                    raise FileNotFoundError(f"Stored document file '{target_file_path}' does not exist.")

            extract_stage = "pdf_extraction" if doc_row.file_type == "pdf" else "document_extraction"
            _sync_progress(
                extract_stage,
                doc_status="processing",
                progress_pct=10,
                embedding_status="pending",
                mark_started=True,
            )
            _emit_unified(
                stage="extraction",
                status_val="running",
                fraction=0.0,
                message=f"Extracting {'PDF' if doc_row.file_type == 'pdf' else doc_row.file_type.upper()} content...",
                force=True,
            )

            logger.info(
                f"[ingestion job={log_job_id}] Extracting document='{doc_row.id}' user='{doc_row.owner_id}' file='{doc_row.filename}'"
            )

            # Non-destructive re-ingestion: keep prior Qdrant/BM25/SQL chunks intact until
            # parsing, chunking, and embedding all succeed completely.
            prior_chunk_ids = {
                row[0]
                for row in db.query(DocumentChunkRecord.id)
                .filter(
                    DocumentChunkRecord.document_id == doc_row.id,
                    DocumentChunkRecord.owner_id == doc_row.owner_id,
                )
                .all()
            }

            def _on_stage_change(stage_name: str, total_pages: Optional[int]) -> None:
                if total_pages is not None and total_pages != doc_row.total_pages:
                    doc_row.total_pages = total_pages
                if stage_name == "text_cleaning":
                    _sync_progress(
                        "text_cleaning",
                        doc_status="processing",
                        progress_pct=_compute_stage_progress("text_cleaning"),
                    )
                    _emit_unified(
                        stage="cleaning",
                        status_val="running",
                        fraction=0.5,
                        message="Cleaning and normalizing extracted text...",
                        pages_processed=total_pages or 0,
                        total_pages=total_pages,
                        force=True,
                    )

            def _on_extract_progress(page_num: int, total_pages: int) -> None:
                if doc_row.total_pages != total_pages:
                    doc_row.total_pages = total_pages
                pct = _compute_stage_progress(
                    extract_stage, fraction=page_num / max(1, total_pages)
                )
                _sync_progress(extract_stage, doc_status="processing", progress_pct=pct)
                _emit_unified(
                    stage="extraction",
                    status_val="running",
                    fraction=page_num / max(1, total_pages),
                    message=f"Extracting pages: {page_num} / {total_pages}",
                    pages_processed=page_num,
                    total_pages=total_pages,
                )

            document, page_texts = ingestion.process_file(
                file_bytes=file_bytes if not target_file_path else None,
                file_path=target_file_path,
                filename=doc_row.filename,
                custom_metadata={
                    "user_id": doc_row.owner_id,
                    "workspace_id": doc_row.workspace_id,
                    "source": doc_row.source,
                    "source_type": doc_row.source,
                },
                document_id=doc_row.id,
                content_type=doc_row.mime_type,
                on_extract_progress=_on_extract_progress,
                on_stage_change=_on_stage_change,
            )
            doc_row.total_pages = document.metadata.total_pages
            if not document.text or not document.text.strip():
                raise ValueError(
                    f"Extracted empty text from '{doc_row.filename}'. Scanned/image-only or empty documents cannot be indexed."
                )

            # Stage 3: Chunk generation
            _sync_progress(
                "chunk_generation",
                doc_status="processing",
                progress_pct=_compute_stage_progress("chunk_generation"),
            )
            _emit_unified(
                stage="chunking",
                status_val="running",
                fraction=0.1,
                message=f"Chunking with {doc_row.chunking_strategy} strategy...",
                pages_processed=doc_row.total_pages or 0,
                total_pages=doc_row.total_pages,
                force=True,
            )

            chunker = get_chunker(
                strategy=doc_row.chunking_strategy,  # type: ignore[arg-type]
                chunk_size=doc_row.chunk_size,
                chunk_overlap=doc_row.chunk_overlap,
                embedder=embedder if doc_row.chunking_strategy == "semantic" else None,
            )
            chunks = chunker.chunk_document(document=document, page_texts=page_texts)
            if not chunks:
                raise ValueError(f"Zero chunks produced from '{doc_row.filename}'; aborting indexing.")

            assign_deterministic_chunk_ids(doc_row.id, chunks)
            created_ts = doc_row.created_at.isoformat() if doc_row.created_at else None
            for c in chunks:
                c.metadata["user_id"] = doc_row.owner_id
                c.metadata["workspace_id"] = doc_row.workspace_id
                c.metadata["filename"] = doc_row.filename
                c.metadata["file_type"] = doc_row.file_type
                c.metadata["source"] = doc_row.source
                c.metadata["source_type"] = doc_row.source
                if getattr(doc_row, "source_url", None):
                    c.metadata["source_url"] = doc_row.source_url
                if getattr(doc_row, "page_title", None):
                    c.metadata["page_title"] = doc_row.page_title
                if getattr(doc_row, "crawl_collection_id", None):
                    c.metadata["crawl_collection_id"] = doc_row.crawl_collection_id
                if created_ts:
                    c.metadata["created_at"] = created_ts
                c.metadata["sha256"] = document.metadata.sha256_hash

            total_chunk_count = len(chunks)
            batch_size = max(1, int(settings.INGESTION_EMBED_BATCH_SIZE))
            total_embed_batches = max(1, (total_chunk_count + batch_size - 1) // batch_size)
            _emit_unified(
                stage="chunking",
                status_val="running",
                fraction=1.0,
                message=f"Generated {total_chunk_count} chunks ({doc_row.chunking_strategy}).",
                total_chunks=total_chunk_count,
                force=True,
            )
            _sync_progress(
                "embedding_generation",
                doc_status="processing",
                progress_pct=_compute_stage_progress("embedding_generation", 0, total_chunk_count),
                total_chunks=total_chunk_count,
                processed_chunks=0,
                embedding_status="embedding",
            )
            _emit_unified(
                stage="embedding",
                status_val="running",
                fraction=0.0,
                message=f"Generating embeddings: 0 / {total_chunk_count}",
                total_chunks=total_chunk_count,
                embeddings_generated=0,
                embedding_batch=0,
                total_embedding_batches=total_embed_batches,
                force=True,
            )

            # Stage 4: Controlled embedding batching with retries and persisted chunk progress
            chunk_texts = [c.text for c in chunks]
            all_vectors: list = []
            for batch_ordinal, b_idx in enumerate(range(0, len(chunk_texts), batch_size), start=1):
                _check_not_cancelled()
                sub_texts = chunk_texts[b_idx : b_idx + batch_size]
                sub_vecs = None
                last_embed_exc: Optional[Exception] = None
                for attempt in range(3):
                    try:
                        sub_vecs = embedder.embed_documents(sub_texts)
                        break
                    except Exception as emb_exc:
                        last_embed_exc = emb_exc
                        if attempt < 2:
                            backoff = 0.4 * (2 ** attempt)
                            logger.warning(
                                f"[ingestion job={log_job_id}] Embedding batch retry {attempt + 1} after error: {emb_exc}"
                            )
                            time.sleep(backoff)
                if sub_vecs is None:
                    raise RuntimeError(
                        f"Embedding generation failed at chunk offset {b_idx}: {last_embed_exc}"
                    ) from last_embed_exc
                all_vectors.extend(sub_vecs)
                done_count = min(total_chunk_count, b_idx + len(sub_texts))
                _sync_progress(
                    "embedding_generation",
                    doc_status="processing",
                    progress_pct=_compute_stage_progress("embedding_generation", done_count, total_chunk_count),
                    total_chunks=total_chunk_count,
                    processed_chunks=done_count,
                    embedding_status="embedding",
                )
                _emit_unified(
                    stage="embedding",
                    status_val="running",
                    fraction=done_count / max(1, total_chunk_count),
                    message=f"Generating embeddings: {done_count} / {total_chunk_count}",
                    total_chunks=total_chunk_count,
                    embeddings_generated=done_count,
                    embedding_batch=batch_ordinal,
                    total_embedding_batches=total_embed_batches,
                    force=(done_count == total_chunk_count),
                )
            vectors = all_vectors

            if len(vectors) != len(chunks):
                raise RuntimeError(
                    f"Embedding vector count mismatch ({len(vectors)} != {len(chunks)}) for '{doc_row.filename}'."
                )

            # Stage 5: Qdrant + SQL + BM25 indexing
            _sync_progress(
                "qdrant_indexing",
                doc_status="processing",
                progress_pct=_compute_stage_progress("qdrant_indexing", total_chunk_count, total_chunk_count, 0.0),
                total_chunks=total_chunk_count,
                processed_chunks=total_chunk_count,
            )
            _emit_unified(
                stage="indexing",
                status_val="running",
                fraction=0.0,
                message=f"Indexing vectors in Qdrant: 0 / {total_chunk_count}",
                total_chunks=total_chunk_count,
                embeddings_generated=total_chunk_count,
                indexed_vectors=0,
                total_vectors=total_chunk_count,
                force=True,
            )

            try:
                upsert_batch_size = max(1, int(settings.INGESTION_UPSERT_BATCH_SIZE))
                for u_idx in range(0, len(chunks), upsert_batch_size):
                    _check_not_cancelled()
                    sub_chunks = chunks[u_idx : u_idx + upsert_batch_size]
                    sub_vecs = vectors[u_idx : u_idx + upsert_batch_size]
                    vector_store.upsert_chunks(chunks=sub_chunks, vectors=sub_vecs)
                    done_upserts = min(total_chunk_count, u_idx + len(sub_chunks))
                    _sync_progress(
                        "qdrant_indexing",
                        doc_status="processing",
                        progress_pct=_compute_stage_progress(
                            "qdrant_indexing",
                            total_chunk_count,
                            total_chunk_count,
                            done_upserts / max(1, total_chunk_count),
                        ),
                        total_chunks=total_chunk_count,
                        processed_chunks=total_chunk_count,
                    )
                    _emit_unified(
                        stage="indexing",
                        status_val="running",
                        fraction=done_upserts / max(1, total_chunk_count),
                        message=f"Indexing vectors: {done_upserts} / {total_chunk_count}",
                        total_chunks=total_chunk_count,
                        embeddings_generated=total_chunk_count,
                        indexed_vectors=done_upserts,
                        total_vectors=total_chunk_count,
                        force=(done_upserts == total_chunk_count),
                    )

                new_chunk_ids = {chunk.chunk_id for chunk in chunks}
                stale_chunk_ids = list(prior_chunk_ids - new_chunk_ids)

                bm25_index.delete_by_document(document_id=doc_row.id, user_id=doc_row.owner_id)
                bm25_index.index_chunks(chunks=chunks)
                # Ensure zero duplicate primary keys on SQL chunk persistence
                db.query(DocumentChunkRecord).filter(
                    DocumentChunkRecord.document_id == doc_row.id,
                    DocumentChunkRecord.owner_id == doc_row.owner_id,
                ).delete()
                for chunk in chunks:
                    db.add(
                        DocumentChunkRecord(
                            id=chunk.chunk_id,
                            document_id=doc_row.id,
                            owner_id=doc_row.owner_id,
                            workspace_id=doc_row.workspace_id,
                            chunk_index=chunk.chunk_index,
                            page_number=chunk.page_number,
                            text=chunk.text,
                            char_count=chunk.char_count,
                            metadata_json=chunk.metadata,
                        )
                    )
                db.flush()
                if stale_chunk_ids and hasattr(vector_store, "delete_chunk_ids"):
                    vector_store.delete_chunk_ids(
                        document_id=doc_row.id,
                        user_id=doc_row.owner_id,
                        chunk_ids=stale_chunk_ids,
                    )
            except DocumentIngestionCancelled:
                db.rollback()
                raise
            except Exception as index_exc:
                db.rollback()
                if not prior_chunk_ids:
                    logger.error(
                        f"[ingestion job={log_job_id}] Initial indexing failed partway; cleaning up partial vectors/chunks: {index_exc}"
                    )
                    try:
                        purge_document_vectors_and_chunks(
                            db=db,
                            doc_id=doc_row.id,
                            owner_id=doc_row.owner_id,
                            vector_store=vector_store,
                            bm25_index=bm25_index,
                            strict=False,
                        )
                    except Exception as cleanup_exc:
                        logger.warning(f"[ingestion job={log_job_id}] Partial cleanup warning: {cleanup_exc}")
                else:
                    logger.error(
                        f"[ingestion job={log_job_id}] Re-ingestion indexing failed; preserving {len(prior_chunk_ids)} prior chunks: {index_exc}"
                    )
                raise

            _check_not_cancelled()
            _sync_progress(
                "finalizing",
                doc_status="processing",
                progress_pct=95,
                total_chunks=total_chunk_count,
                processed_chunks=total_chunk_count,
                embedding_status="completed",
            )
            _emit_unified(
                stage="finalizing",
                status_val="running",
                fraction=0.5,
                message="Finalizing metadata and search index...",
                total_chunks=total_chunk_count,
                embeddings_generated=total_chunk_count,
                indexed_vectors=total_chunk_count,
                total_vectors=total_chunk_count,
                force=True,
            )
            _sync_progress(
                "ready",
                doc_status="completed",
                progress_pct=100,
                total_chunks=total_chunk_count,
                processed_chunks=total_chunk_count,
                embedding_status="completed",
                mark_completed=True,
            )
            _emit_unified(
                stage="completed",
                status_val="completed",
                fraction=1.0,
                message=f"Indexed {total_chunk_count} chunks and ready for search.",
                pages_processed=doc_row.total_pages or 0,
                total_pages=doc_row.total_pages,
                total_chunks=total_chunk_count,
                embeddings_generated=total_chunk_count,
                indexed_vectors=total_chunk_count,
                total_vectors=total_chunk_count,
                force=True,
            )
            from app.services.document_suggestions import invalidate_suggestion_cache_for_scope
            invalidate_suggestion_cache_for_scope(f"auth:{doc_row.owner_id}:{doc_row.workspace_id}")
            logger.info(
                f"[ingestion job={log_job_id}] Completed document='{doc_row.id}' chunks={len(chunks)} source={doc_row.source}"
            )

            duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
            resp = IngestionResponse(
                document_id=doc_row.id,
                filename=doc_row.filename,
                total_chunks=len(chunks),
                indexed_chunks=len(chunks),
                total_pages=doc_row.total_pages,
                embedding_dimension=embedder.dimension,
                total_characters=len(document.text),
                duration_ms=duration_ms,
                status="completed",
                job_id=job_row.id if job_row else None,
            )
            return resp, None

        except DocumentIngestionCancelled as cancel_exc:
            logger.info(f"[ingestion job={log_job_id}] Cancelled document='{doc_row.id}': {cancel_exc}")
            try:
                purge_document_vectors_and_chunks(
                    db=db,
                    doc_id=doc_row.id,
                    owner_id=doc_row.owner_id,
                    vector_store=vector_store,
                    bm25_index=bm25_index,
                    strict=False,
                )
            except Exception:
                pass
            doc_row.status = "cancelled"
            doc_row.current_stage = "cancelled"
            doc_row.embedding_status = "cancelled"
            doc_row.error_details = "Ingestion cancelled by user."
            doc_row.completed_at = _utcnow()
            if job_row is not None:
                job_row.status = "cancelled"
                job_row.current_stage = "cancelled"
                job_row.error_message = "Ingestion cancelled by user."
                job_row.lease_expires_at = None
                job_row.completed_at = _utcnow()
            db.commit()
            publish_document_progress(
                scope_key=f"user:{doc_row.owner_id}",
                document_id=doc_row.id,
                filename=doc_row.filename,
                user_id=doc_row.owner_id,
                workspace_id=doc_row.workspace_id,
                phase="ingestion",
                status="cancelled",
                stage="cancelled",
                progress=int(getattr(doc_row, "progress_pct", 0) or 0),
                message="Ingestion cancelled by user.",
                error_details="Ingestion cancelled by user.",
            )
            _emit_unified(
                stage="cancelled",
                status_val="cancelled",
                message="Ingestion cancelled by user.",
                error_message="Ingestion cancelled by user.",
                force=True,
            )
            return None, "Ingestion cancelled by user."

        except Exception as exc:
            logger.error(f"Ingestion failure for document '{doc_row.id}' ({doc_row.filename}): {exc}")
            failed_stage = getattr(doc_row, "current_stage", None) or "extraction"
            db.rollback()
            doc_row = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first() or doc_row
            if job_id:
                job_row = db.query(DocumentIngestionJobRecord).filter(DocumentIngestionJobRecord.id == job_id).first()
            doc_row.status = "failed"
            doc_row.current_stage = "failed"
            doc_row.embedding_status = "failed"
            doc_row.error_details = str(exc)
            if job_row is not None:
                job_row.error_message = str(exc)
                job_row.lease_expires_at = None
            db.commit()
            publish_document_progress(
                scope_key=f"user:{doc_row.owner_id}",
                document_id=doc_row.id,
                filename=doc_row.filename,
                user_id=doc_row.owner_id,
                workspace_id=doc_row.workspace_id,
                phase="ingestion",
                status="failed",
                stage="failed",
                progress=int(getattr(doc_row, "progress_pct", 0) or 0),
                message=str(exc),
                error_details=str(exc),
            )
            _emit_unified(
                stage=failed_stage,
                status_val="failed",
                message=str(exc),
                error_stage=failed_stage,
                error_message=str(exc),
                force=True,
            )
            if raise_on_error:
                raise
            return None, str(exc)
