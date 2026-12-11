"""Unified Persistent Document Storage vault and Multi-Stage Ingestion Lifecycle Service."""

import hashlib
import os
from pathlib import Path
import re
import time
from typing import Dict, Optional, Tuple, Union
from uuid import uuid4

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.chunking.factory import ChunkingStrategy, get_chunker
from app.core.config import get_settings
from app.core.errors import FileSizeLimitError
from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import DocumentChunkRecord, DocumentRecord, Workspace
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.document import DocumentRecordOut, IngestionResponse

logger = get_logger(__name__)

STORAGE_ROOT = Path(__file__).resolve().parents[2] / "storage"
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    base = os.path.basename(filename or "document.bin")
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", base)
    return cleaned[:180] or "document.bin"


def resolve_user_workspace(db: Session, owner_id: str, workspace_id: Optional[str]) -> str:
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


def to_document_record_out(row: DocumentRecord) -> DocumentRecordOut:
    return DocumentRecordOut(
        document_id=row.id,
        workspace_id=row.workspace_id,
        filename=row.filename,
        file_type=row.file_type,
        mime_type=row.mime_type,
        file_size_bytes=row.file_size_bytes,
        source=row.source,
        drive_file_id=row.drive_file_id,
        chunking_strategy=row.chunking_strategy,
        chunk_size=row.chunk_size,
        chunk_overlap=row.chunk_overlap,
        status=row.status,
        progress_pct=row.progress_pct,
        chunk_count=row.chunk_count,
        total_pages=row.total_pages,
        embedding_status=row.embedding_status,
        error_details=row.error_details,
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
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
    storage_path: Optional[str] = None,
    file_size_bytes: Optional[int] = None,
    sha256_hash: Optional[str] = None,
) -> DocumentRecord:
    doc_id = str(uuid4())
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
        storage_path=storage_path,
        chunking_strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        status="queued",
        progress_pct=10,
        chunk_count=0,
        embedding_status="pending",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def purge_document_vectors_and_chunks(
    db: Session,
    doc_id: str,
    owner_id: str,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
) -> None:
    """Remove all prior vector points, BM25 entries, and SQL chunk rows for a document."""
    try:
        vector_store.delete_by_document(document_id=doc_id, user_id=owner_id)
    except Exception as q_exc:
        logger.warning(f"Warning purging vectors for doc '{doc_id}': {q_exc}")

    try:
        bm25_index.delete_by_document(document_id=doc_id)
    except Exception as bm_exc:
        logger.warning(f"Warning purging BM25 entries for doc '{doc_id}': {bm_exc}")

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
) -> Tuple[Optional[IngestionResponse], Optional[str]]:
    """Run real step-by-step document lifecycle in its own DB session without loading large files into RAM."""
    start_time = time.perf_counter()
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

    with SessionLocal() as db:
        doc_row = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        if not doc_row or doc_row.is_deleted:
            return None, "Document record not found or deleted."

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

            # Stage 1: Validating
            doc_row.status = "validating"
            doc_row.progress_pct = 15
            doc_row.error_details = None
            db.commit()

            job_id = doc_row.id[:8]
            logger.info(
                f"[ingestion job={job_id}] Validating document='{doc_row.id}' user='{doc_row.owner_id}' file='{doc_row.filename}'"
            )

            # Purge any stale vectors from prior attempts
            purge_document_vectors_and_chunks(
                db=db,
                doc_id=doc_row.id,
                owner_id=doc_row.owner_id,
                vector_store=vector_store,
                bm25_index=bm25_index,
            )

            # Stage 2: Extract & Clean
            doc_row.status = "extracting"
            doc_row.progress_pct = 30
            doc_row.embedding_status = "pending"
            db.commit()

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
            )
            doc_row.total_pages = document.metadata.total_pages
            if not document.text or not document.text.strip():
                raise ValueError(
                    f"Extracted empty text from '{doc_row.filename}'. Scanned/image-only or empty documents cannot be indexed."
                )

            # Stage 3: Chunking
            doc_row.status = "chunking"
            doc_row.progress_pct = 50
            db.commit()

            chunker = get_chunker(
                strategy=doc_row.chunking_strategy,  # type: ignore[arg-type]
                chunk_size=doc_row.chunk_size,
                chunk_overlap=doc_row.chunk_overlap,
                embedder=embedder if doc_row.chunking_strategy == "semantic" else None,
            )
            chunks = chunker.chunk_document(document=document, page_texts=page_texts)
            if not chunks:
                raise ValueError(f"Zero chunks produced from '{doc_row.filename}'; aborting indexing.")

            created_ts = doc_row.created_at.isoformat() if doc_row.created_at else None
            for c in chunks:
                c.metadata["user_id"] = doc_row.owner_id
                c.metadata["workspace_id"] = doc_row.workspace_id
                c.metadata["filename"] = doc_row.filename
                c.metadata["file_type"] = doc_row.file_type
                c.metadata["source"] = doc_row.source
                c.metadata["source_type"] = doc_row.source
                if created_ts:
                    c.metadata["created_at"] = created_ts
                c.metadata["sha256"] = document.metadata.sha256_hash

            # Stage 4: Embedding (batched in 64 items to protect memory and connection limits)
            doc_row.status = "embedding"
            doc_row.progress_pct = 72
            doc_row.embedding_status = "embedding"
            db.commit()

            batch_size = 64
            chunk_texts = [c.text for c in chunks]
            all_vectors: list = []
            for b_idx in range(0, len(chunk_texts), batch_size):
                sub_texts = chunk_texts[b_idx : b_idx + batch_size]
                sub_vecs = embedder.embed_documents(sub_texts)
                all_vectors.extend(sub_vecs)
            vectors = all_vectors

            if len(vectors) != len(chunks):
                raise RuntimeError(
                    f"Embedding vector count mismatch ({len(vectors)} != {len(chunks)}) for '{doc_row.filename}'."
                )

            # Stage 5: Indexing (Qdrant in batches of 100 + BM25 + SQL Chunk Persistence)
            doc_row.status = "indexing"
            doc_row.progress_pct = 90
            db.commit()

            try:
                upsert_batch_size = 100
                for u_idx in range(0, len(chunks), upsert_batch_size):
                    sub_chunks = chunks[u_idx : u_idx + upsert_batch_size]
                    sub_vecs = vectors[u_idx : u_idx + upsert_batch_size]
                    vector_store.upsert_chunks(chunks=sub_chunks, vectors=sub_vecs)

                bm25_index.index_chunks(chunks=chunks)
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
            except Exception as index_exc:
                logger.error(
                    f"[ingestion job={job_id}] Indexing failed partway; cleaning up partial vectors/chunks: {index_exc}"
                )
                db.rollback()
                try:
                    purge_document_vectors_and_chunks(
                        db=db,
                        doc_id=doc_row.id,
                        owner_id=doc_row.owner_id,
                        vector_store=vector_store,
                        bm25_index=bm25_index,
                    )
                except Exception as cleanup_exc:
                    logger.warning(f"[ingestion job={job_id}] Partial cleanup warning: {cleanup_exc}")
                raise

            doc_row.status = "completed"
            doc_row.progress_pct = 100
            doc_row.chunk_count = len(chunks)
            doc_row.embedding_status = "completed"
            doc_row.error_details = None
            db.commit()
            from app.services.document_suggestions import invalidate_suggestion_cache_for_scope
            invalidate_suggestion_cache_for_scope(f"auth:{doc_row.owner_id}:{doc_row.workspace_id}")
            logger.info(
                f"[ingestion job={job_id}] Completed document='{doc_row.id}' chunks={len(chunks)} source={doc_row.source}"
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
            )
            return resp, None

        except Exception as exc:
            logger.error(f"Ingestion failure for document '{doc_row.id}' ({doc_row.filename}): {exc}")
            doc_row.status = "failed"
            doc_row.embedding_status = "failed"
            doc_row.error_details = str(exc)
            db.commit()
            if raise_on_error:
                raise
            return None, str(exc)
