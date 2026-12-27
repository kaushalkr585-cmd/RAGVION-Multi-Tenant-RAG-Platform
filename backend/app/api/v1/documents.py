"""Document Ingestion, Storage Vault, Lifecycle Status, Retry, Deletion, & Benchmarking."""

from typing import Any, Dict, List, Optional
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import anyio
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_llm_client,
    get_vector_store,
)
from app.chunking.benchmark import BenchmarkReport, ChunkingBenchmark
from app.chunking.factory import ChunkingStrategy
from app.core.config import Settings, get_settings
from app.core.errors import AppException, FileSizeLimitError
from app.core.security import get_current_user, get_current_user_detached, record_audit_event
from app.db.database import get_db
from app.db.models import DocumentIngestionJobRecord, DocumentRecord, User
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import GroqLLMClient
from app.ingestion.parsers import validate_file_content
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.document import (
    BatchDocumentStatusRequest,
    BatchDocumentStatusResponse,
    DocumentRecordOut,
    DocumentStatusOut,
    DocumentSuggestionsRequest,
    DocumentSuggestionsResponse,
    IngestionResponse,
)
from app.services.document_ingestion import (
    STORAGE_ROOT,
    build_document_status_out,
    create_pending_document_record,
    delete_stored_file,
    enqueue_document_ingestion_job,
    ensure_document_bm25_synced,
    ensure_documents_bm25_synced_batch,
    process_document_lifecycle,
    purge_document_vectors_and_chunks,
    resolve_user_workspace,
    sanitize_filename,
    stream_upload_file,
    to_document_record_out,
)
from app.services.ingestion_progress import (
    get_ingestion_progress_bus,
    publish_document_progress,
)
from app.services.ingestion_worker import signal_ingestion_worker
from app.services.unified_ingestion import (
    create_ingestion_job,
    find_active_job_for_document,
    request_cancel_ingestion_job,
)
from app.services.document_preview import (
    build_document_preview,
    guess_media_type,
    resolve_safe_storage_path,
)
from app.services.document_suggestions import (
    extract_authenticated_document_contexts,
    generate_document_suggestions,
    invalidate_suggestion_cache_for_scope,
)
from uuid import uuid4
import os
from pathlib import Path

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get(
    "",
    response_model=List[DocumentRecordOut],
    summary="List tenant documents in a workspace",
)
async def list_documents(
    workspace_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> List[DocumentRecordOut]:
    query = db.query(DocumentRecord).filter(
        DocumentRecord.owner_id == current_user.id,
        DocumentRecord.is_deleted.is_(False),
    )
    if workspace_id:
        verified_ws = resolve_user_workspace(db, current_user.id, workspace_id, strict=True)
        query = query.filter(DocumentRecord.workspace_id == verified_ws)
    rows = (
        query.order_by(DocumentRecord.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    job_map: Dict[str, DocumentIngestionJobRecord] = {}
    if rows:
        doc_ids = [r.id for r in rows]
        job_rows = (
            db.query(DocumentIngestionJobRecord)
            .filter(DocumentIngestionJobRecord.document_id.in_(doc_ids))
            .order_by(DocumentIngestionJobRecord.created_at.desc())
            .all()
        )
        for job in job_rows:
            if job.document_id not in job_map:
                job_map[job.document_id] = job
        ensure_documents_bm25_synced_batch(db, rows, bm25_index)
    return [to_document_record_out(r, job_map.get(r.id)) for r in rows]


@router.get(
    "/limits",
    summary="Retrieve configured document upload size limits and supported file extensions",
)
async def get_document_limits(
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """Return maximum individual file upload limit in MB, bytes, and accepted extensions."""
    return {
        "max_upload_size_mb": settings.MAX_UPLOAD_SIZE_MB,
        "max_upload_size_bytes": settings.MAX_UPLOAD_SIZE_BYTES,
        "allowed_extensions": [".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx"],
    }


@router.post(
    "/upload",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload, validate, store, chunk, embed, and index a document",
)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Document file (.pdf, .docx, .txt, .md, .csv, .xlsx)"),
    strategy: ChunkingStrategy = Query(default="recursive", description="Chunking strategy"),
    chunk_size: Optional[int] = Query(default=None, ge=50, le=4000, description="Custom chunk size"),
    chunk_overlap: Optional[int] = Query(default=None, ge=0, le=1000, description="Custom chunk overlap"),
    workspace_id: Optional[str] = Query(default=None, description="Target workspace ID"),
    workspace_id_form: Optional[str] = Form(default=None),
    async_process: bool = Query(default=False, description="Process in background and poll /status"),
    idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Any:
    """Receive document upload via stream, validate bytes, persist DB record + original file, and index or queue."""
    settings = get_settings()
    filename = file.filename or "uploaded_document"
    raw_ws = workspace_id or workspace_id_form
    resolved_ws = resolve_user_workspace(
        db, current_user.id, raw_ws, strict=bool(raw_ws)
    )
    eff_chunk_size = chunk_size or settings.DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP
    clean_idem = idempotency_key.strip()[:128] if idempotency_key and idempotency_key.strip() else None

    if clean_idem:
        existing_by_idem = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.owner_id == current_user.id,
                DocumentRecord.workspace_id == resolved_ws,
                DocumentRecord.idempotency_key == clean_idem,
                DocumentRecord.is_deleted.is_(False),
            )
            .order_by(DocumentRecord.created_at.desc())
            .first()
        )
        if existing_by_idem:
            existing_job = (
                db.query(DocumentIngestionJobRecord)
                .filter(DocumentIngestionJobRecord.document_id == existing_by_idem.id)
                .order_by(DocumentIngestionJobRecord.created_at.desc())
                .first()
            )
            payload = IngestionResponse(
                document_id=existing_by_idem.id,
                filename=existing_by_idem.filename,
                total_chunks=existing_by_idem.chunk_count or 0,
                indexed_chunks=existing_by_idem.chunk_count or 0,
                total_pages=existing_by_idem.total_pages,
                embedding_dimension=embedder.dimension,
                total_characters=0,
                duration_ms=0.0,
                status=existing_by_idem.status,
                job_id=existing_job.id if existing_job else None,
                message="Existing document upload returned idempotently.",
            )
            if async_process:
                signal_ingestion_worker()
                return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump())
            return payload

    doc_id = str(uuid4())
    safe_name = sanitize_filename(filename)
    target_path = STORAGE_ROOT / current_user.id / doc_id / safe_name

    try:
        file_size, sha256_hash = await stream_upload_file(
            file=file,
            target_path=target_path,
            max_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        )
        validate_file_content(filename=filename, file_path=target_path, content_type=file.content_type)
    except FileSizeLimitError as e:
        delete_stored_file(str(target_path))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        ) from e
    except AppException as e:
        delete_stored_file(str(target_path))
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=e.message) from e
    except Exception as e:
        delete_stored_file(str(target_path))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed receiving file '{filename}': {str(e)}",
        ) from e

    # Prevent duplicate concurrent in-flight ingestion for identical binary + config in same workspace
    in_flight_dup = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.workspace_id == resolved_ws,
            DocumentRecord.sha256_hash == sha256_hash,
            DocumentRecord.chunking_strategy == strategy,
            DocumentRecord.chunk_size == eff_chunk_size,
            DocumentRecord.chunk_overlap == eff_chunk_overlap,
            DocumentRecord.is_deleted.is_(False),
            DocumentRecord.status.in_(["queued", "processing", "validating", "extracting", "cleaning", "chunking", "embedding", "indexing"]),
        )
        .order_by(DocumentRecord.created_at.desc())
        .first()
    )
    if in_flight_dup:
        delete_stored_file(str(target_path))
        dup_job = enqueue_document_ingestion_job(db, in_flight_dup, idempotency_key=clean_idem)
        signal_ingestion_worker()
        payload = IngestionResponse(
            document_id=in_flight_dup.id,
            filename=in_flight_dup.filename,
            total_chunks=in_flight_dup.chunk_count or 0,
            indexed_chunks=in_flight_dup.chunk_count or 0,
            total_pages=in_flight_dup.total_pages,
            embedding_dimension=embedder.dimension,
            total_characters=0,
            duration_ms=0.0,
            status=in_flight_dup.status,
            job_id=dup_job.id,
            message="Document is already queued or processing.",
        )
        if async_process:
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump())
        return payload

    doc_row = DocumentRecord(
        id=doc_id,
        owner_id=current_user.id,
        workspace_id=resolved_ws,
        filename=filename,
        file_type=os.path.splitext(filename)[1].lstrip(".").lower() or "bin",
        mime_type=file.content_type,
        file_size_bytes=file_size,
        sha256_hash=sha256_hash,
        source="local",
        storage_path=str(target_path),
        chunking_strategy=strategy,
        chunk_size=eff_chunk_size,
        chunk_overlap=eff_chunk_overlap,
        status="queued",
        current_stage="uploaded",
        progress_pct=5,
        chunk_count=0,
        total_chunks=0,
        processed_chunks=0,
        retry_count=0,
        idempotency_key=clean_idem,
        embedding_status="pending",
    )
    db.add(doc_row)
    record_audit_event(
        db,
        action="document.upload",
        resource_type="document",
        user_id=current_user.id,
        resource_id=doc_row.id,
        details={"filename": filename, "workspace_id": resolved_ws, "size_bytes": file_size},
    )
    db.commit()
    db.refresh(doc_row)

    if async_process:
        job_row = enqueue_document_ingestion_job(db, doc_row, idempotency_key=clean_idem)
        create_ingestion_job(
            owner_id=current_user.id,
            workspace_id=resolved_ws,
            source_type="local",
            source_name=filename,
            source_ref_id=doc_row.id,
            document_id=doc_row.id,
            chunking_strategy=strategy,
            embedding_model=getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME,
            total_bytes=file_size,
            files_total=1,
            message="Document received on server. Queued for processing...",
            status="queued",
            current_stage="receiving",
            db=db,
        )
        publish_document_progress(
            scope_key=f"user:{current_user.id}",
            document_id=doc_row.id,
            filename=filename,
            user_id=current_user.id,
            workspace_id=resolved_ws,
            phase="ingestion",
            status="queued",
            stage="document_received",
            progress=5,
            message="Document received on server. Queued for processing...",
            loaded_bytes=file_size,
            total_bytes=file_size,
        )
        signal_ingestion_worker()
        payload = IngestionResponse(
            document_id=doc_row.id,
            filename=filename,
            total_chunks=0,
            indexed_chunks=0,
            total_pages=None,
            embedding_dimension=embedder.dimension,
            total_characters=0,
            duration_ms=0.0,
            status="queued",
            job_id=job_row.id,
            message="Document uploaded and queued for processing.",
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump())

    doc_id_to_process = doc_row.id
    storage_path_to_process = str(target_path)
    # Release request DB session before process_document_lifecycle opens its own SessionLocal()
    db.close()

    resp, err = await anyio.to_thread.run_sync(
        lambda: process_document_lifecycle(
            doc_id=doc_id_to_process,
            file_bytes=None,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            file_path=storage_path_to_process,
        )
    )
    if err or not resp:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=err or f"Failed processing document '{filename}'.",
        )
    return resp


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusOut,
    summary="Poll real processing status of a document",
)
async def get_document_status(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> DocumentStatusOut:
    doc_row = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    job_row = (
        db.query(DocumentIngestionJobRecord)
        .filter(DocumentIngestionJobRecord.document_id == doc_row.id)
        .order_by(DocumentIngestionJobRecord.created_at.desc())
        .first()
    )
    if doc_row.status == "completed":
        ensure_document_bm25_synced(db, doc_row, bm25_index)
    return build_document_status_out(doc_row, job_row)


@router.post(
    "/status/batch",
    response_model=BatchDocumentStatusResponse,
    summary="Batch poll processing status for active workspace documents",
)
async def get_documents_status_batch(
    payload: BatchDocumentStatusRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> BatchDocumentStatusResponse:
    unique_ids = list(dict.fromkeys(payload.document_ids))
    if not unique_ids:
        return BatchDocumentStatusResponse(statuses=[])
    doc_rows = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id.in_(unique_ids),
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    doc_by_id = {d.id: d for d in doc_rows}
    job_map: Dict[str, DocumentIngestionJobRecord] = {}
    if doc_by_id:
        job_rows = (
            db.query(DocumentIngestionJobRecord)
            .filter(DocumentIngestionJobRecord.document_id.in_(list(doc_by_id.keys())))
            .order_by(DocumentIngestionJobRecord.created_at.desc())
            .all()
        )
        for job in job_rows:
            if job.document_id not in job_map:
                job_map[job.document_id] = job

    ensure_documents_bm25_synced_batch(db, list(doc_by_id.values()), bm25_index)
    statuses: List[DocumentStatusOut] = []
    for doc_id in unique_ids:
        doc_row = doc_by_id.get(doc_id)
        if not doc_row:
            continue
        statuses.append(build_document_status_out(doc_row, job_map.get(doc_row.id)))
    return BatchDocumentStatusResponse(statuses=statuses)


@router.get(
    "/progress/stream",
    summary="Stream real-time document upload and ingestion progress via SSE",
)
async def stream_document_progress(
    workspace_id: Optional[str] = Query(default=None),
    document_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user_detached),
) -> StreamingResponse:
    """Push real-time tenant-isolated ingestion progress events without holding a DB session open."""
    verified_ws: Optional[str] = None
    if workspace_id:
        from app.db.database import SessionLocal

        with SessionLocal() as short_db:
            verified_ws = resolve_user_workspace(short_db, current_user.id, workspace_id, strict=True)

    bus = get_ingestion_progress_bus()
    return StreamingResponse(
        bus.stream_sse(
            scope_key=f"user:{current_user.id}",
            workspace_id=verified_ws,
            document_id=document_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/{document_id}/cancel",
    response_model=DocumentStatusOut,
    summary="Cancel queued or running background document ingestion",
)
async def cancel_document_ingestion(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> DocumentStatusOut:
    doc_row = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    latest_job = (
        db.query(DocumentIngestionJobRecord)
        .filter(DocumentIngestionJobRecord.document_id == doc_row.id)
        .order_by(DocumentIngestionJobRecord.created_at.desc())
        .first()
    )
    if doc_row.status == "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Completed document ingestion cannot be cancelled.",
        )
    if doc_row.status == "cancelled":
        return build_document_status_out(doc_row, latest_job)

    was_queued = doc_row.status == "queued"
    doc_row.status = "cancelled"
    doc_row.current_stage = "cancelled"
    doc_row.embedding_status = "cancelled"
    doc_row.error_details = "Ingestion cancelled by user."
    if latest_job is not None and latest_job.status in ("queued", "processing"):
        latest_job.status = "cancelled"
        latest_job.current_stage = "cancelled"
        latest_job.lease_expires_at = None
        latest_job.error_message = "Ingestion cancelled by user."
    db.commit()
    publish_document_progress(
        scope_key=f"user:{current_user.id}",
        document_id=doc_row.id,
        filename=doc_row.filename,
        user_id=current_user.id,
        workspace_id=doc_row.workspace_id,
        phase="ingestion",
        status="cancelled",
        stage="cancelled",
        progress=int(doc_row.progress_pct or 0),
        message="Ingestion cancelled by user.",
        error_details="Ingestion cancelled by user.",
    )
    active_unified_id = find_active_job_for_document(doc_row.id, current_user.id)
    if active_unified_id:
        request_cancel_ingestion_job(active_unified_id, current_user.id)

    if was_queued:
        try:
            purge_document_vectors_and_chunks(
                db=db,
                doc_id=doc_row.id,
                owner_id=current_user.id,
                vector_store=vector_store,
                bm25_index=bm25_index,
            )
        except Exception:
            pass
    db.refresh(doc_row)
    if latest_job is not None:
        db.refresh(latest_job)
    return build_document_status_out(doc_row, latest_job)


def _get_owned_document_or_404(db: Session, document_id: str, owner_id: str) -> DocumentRecord:
    doc_row = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.is_deleted.is_(False),
        )
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return doc_row


@router.get(
    "/{document_id}/content",
    summary="Stream or download the original stored file for an owned document",
)
async def get_document_content(
    document_id: str,
    download: bool = Query(default=False, description="Force attachment download disposition"),
    raw: bool = Query(default=False, description="Serve as raw octet-stream without filename disposition"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FileResponse:
    doc_row = _get_owned_document_or_404(db, document_id, current_user.id)
    resolved_path = resolve_safe_storage_path(doc_row.storage_path)
    if raw:
        return FileResponse(path=resolved_path, media_type="application/octet-stream")
    media_type = guess_media_type(doc_row.filename, doc_row.mime_type)
    return FileResponse(
        path=resolved_path,
        media_type=media_type,
        filename=doc_row.filename,
        content_disposition_type="attachment" if download else "inline",
    )


@router.get(
    "/{document_id}/preview",
    summary="Retrieve structured preview metadata or parsed content for an owned document",
)
async def get_document_preview(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    doc_row = _get_owned_document_or_404(db, document_id, current_user.id)
    resolved_path = resolve_safe_storage_path(doc_row.storage_path)
    return await anyio.to_thread.run_sync(
        lambda: build_document_preview(
            document_id=doc_row.id,
            filename=doc_row.filename,
            storage_path=resolved_path,
            file_size_bytes=doc_row.file_size_bytes,
            mime_type=doc_row.mime_type,
        )
    )


@router.post(
    "/{document_id}/rechunk",
    response_model=IngestionResponse,
    summary="Re-chunk and re-index an existing workspace document using a different chunking strategy",
)
async def rechunk_document(
    document_id: str,
    background_tasks: BackgroundTasks,
    strategy: ChunkingStrategy = Query(..., description="New chunking strategy to apply"),
    chunk_size: Optional[int] = Query(default=None, ge=50, le=4000),
    chunk_overlap: Optional[int] = Query(default=None, ge=0, le=1000),
    async_process: bool = Query(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> IngestionResponse:
    doc_row = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    if not doc_row.storage_path or not os.path.exists(doc_row.storage_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Stored source file is unavailable for re-chunking. Please re-upload the document.",
        )

    doc_row.chunking_strategy = strategy
    if chunk_size is not None:
        doc_row.chunk_size = chunk_size
    if chunk_overlap is not None:
        doc_row.chunk_overlap = chunk_overlap
    doc_row.status = "queued"
    doc_row.progress_pct = 10
    doc_row.chunk_count = 0
    doc_row.embedding_status = "pending"
    doc_row.error_details = None
    record_audit_event(
        db,
        action="document.rechunk",
        resource_type="document",
        user_id=current_user.id,
        resource_id=doc_row.id,
        details={"strategy": strategy, "chunk_size": doc_row.chunk_size},
    )
    db.commit()

    if async_process:
        job_row = enqueue_document_ingestion_job(db, doc_row)
        create_ingestion_job(
            owner_id=current_user.id,
            workspace_id=doc_row.workspace_id,
            source_type="local",
            source_name=doc_row.filename,
            source_ref_id=doc_row.id,
            document_id=doc_row.id,
            chunking_strategy=doc_row.chunking_strategy,
            embedding_model=getattr(embedder, "model_name", None) or get_settings().EMBEDDING_MODEL_NAME,
            total_bytes=doc_row.file_size_bytes or None,
            files_total=1,
            message="Queued for re-chunking...",
            status="queued",
            current_stage="receiving",
            db=db,
        )
        signal_ingestion_worker()
        payload = IngestionResponse(
            document_id=doc_row.id,
            filename=doc_row.filename,
            total_chunks=0,
            indexed_chunks=0,
            total_pages=doc_row.total_pages,
            embedding_dimension=embedder.dimension,
            total_characters=0,
            duration_ms=0.0,
            status="queued",
            job_id=job_row.id,
            message="Document queued for re-chunking.",
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump())

    doc_id_to_rechunk = doc_row.id
    filename_to_rechunk = doc_row.filename
    storage_path_to_rechunk = doc_row.storage_path
    db.close()

    resp, err = await anyio.to_thread.run_sync(
        lambda: process_document_lifecycle(
            doc_id=doc_id_to_rechunk,
            file_bytes=None,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            file_path=storage_path_to_rechunk,
        )
    )
    if err or not resp:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=err or f"Failed re-chunking document '{filename_to_rechunk}'.",
        )
    return resp


@router.post(
    "/{document_id}/retry",
    response_model=IngestionResponse,
    summary="Safely retry failed or stale document indexing without duplicate chunks",
)
async def retry_document_ingestion(
    document_id: str,
    background_tasks: BackgroundTasks,
    async_process: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> IngestionResponse:
    doc_row = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    doc_row.status = "queued"
    doc_row.progress_pct = 10
    doc_row.error_details = None
    db.commit()

    if async_process:
        job_row = enqueue_document_ingestion_job(db, doc_row)
        create_ingestion_job(
            owner_id=current_user.id,
            workspace_id=doc_row.workspace_id,
            source_type="local",
            source_name=doc_row.filename,
            source_ref_id=doc_row.id,
            document_id=doc_row.id,
            chunking_strategy=doc_row.chunking_strategy,
            embedding_model=getattr(embedder, "model_name", None) or get_settings().EMBEDDING_MODEL_NAME,
            total_bytes=doc_row.file_size_bytes or None,
            files_total=1,
            message="Queued for retry...",
            status="queued",
            current_stage="receiving",
            db=db,
        )
        signal_ingestion_worker()
        payload = IngestionResponse(
            document_id=doc_row.id,
            filename=doc_row.filename,
            total_chunks=0,
            indexed_chunks=0,
            total_pages=doc_row.total_pages,
            embedding_dimension=embedder.dimension,
            total_characters=0,
            duration_ms=0.0,
            status="queued",
            job_id=job_row.id,
            message="Document retry queued for processing.",
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=payload.model_dump())

    doc_id_to_retry = doc_row.id
    db.close()

    resp, err = await anyio.to_thread.run_sync(
        lambda: process_document_lifecycle(
            doc_id=doc_id_to_retry,
            file_bytes=None,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
        )
    )
    if err or not resp:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=err or "Retry failed.")
    return resp


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete document record, vectors, BM25 chunks, and stored file",
)
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, Any]:
    doc_row = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .first()
    )
    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    doc_row.status = "deleting"
    doc_row.current_stage = "cancelled"
    active_jobs = (
        db.query(DocumentIngestionJobRecord)
        .filter(
            DocumentIngestionJobRecord.document_id == doc_row.id,
            DocumentIngestionJobRecord.status.in_(["queued", "processing"]),
        )
        .all()
    )
    for job in active_jobs:
        job.status = "cancelled"
        job.current_stage = "cancelled"
        job.lease_expires_at = None
        job.error_message = "Document deleted by user."
    db.commit()

    try:
        purge_document_vectors_and_chunks(
            db=db,
            doc_id=doc_row.id,
            owner_id=current_user.id,
            vector_store=vector_store,
            bm25_index=bm25_index,
        )
        delete_stored_file(doc_row.storage_path)
    except Exception as exc:
        doc_row.status = "failed"
        doc_row.error_details = f"Deletion failed: {str(exc)}"
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to purge document vectors cleanly: {str(exc)}",
        ) from exc

    doc_row.is_deleted = True
    doc_row.status = "deleted"
    record_audit_event(
        db,
        action="document.delete",
        resource_type="document",
        user_id=current_user.id,
        resource_id=doc_row.id,
        details={"filename": doc_row.filename},
    )
    db.commit()
    invalidate_suggestion_cache_for_scope(f"auth:{current_user.id}:{doc_row.workspace_id}")
    return {"status": "deleted", "document_id": document_id}


@router.post(
    "/benchmark",
    response_model=BenchmarkReport,
    summary="Benchmark all 4 chunking strategies on an uploaded document",
)
async def benchmark_chunking(
    file: UploadFile = File(..., description="Document to benchmark"),
    test_query: Optional[str] = Query(
        default=None,
        description="Optional query to test retrieval score differences across chunkers",
    ),
    chunk_size: int = Query(default=500, ge=50, le=4000),
    chunk_overlap: int = Query(default=50, ge=0, le=1000),
    current_user: User = Depends(get_current_user),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
) -> BenchmarkReport:
    """Run all 4 strategies (Fixed, Recursive, Semantic, Agentic) and return a comparison report."""
    settings = get_settings()
    filename = file.filename or "benchmark_doc"
    chunks_buf = bytearray()
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        chunks_buf.extend(chunk)
        if len(chunks_buf) > settings.MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB} MB.",
            )
    file_bytes = bytes(chunks_buf)
    if not file_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        def _run_bench() -> BenchmarkReport:
            document, page_texts = ingestion.process_file(
                file_bytes=file_bytes,
                filename=filename,
                content_type=file.content_type,
            )
            return ChunkingBenchmark.run_full_benchmark(
                document=document,
                page_texts=page_texts,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                test_query=test_query,
            )

        return await anyio.to_thread.run_sync(_run_bench)
    except AppException as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=e.message) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Benchmark execution failed: {str(e)}",
        ) from e


@router.get("/stats", response_model=Dict[str, Any], summary="Get tenant & global index statistics")
async def get_document_stats(
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, Any]:
    """Return persisted document/chunk stats scoped for the authenticated user plus vector store count."""
    query = db.query(DocumentRecord).filter(
        DocumentRecord.owner_id == current_user.id,
        DocumentRecord.is_deleted.is_(False),
    )
    if workspace_id:
        verified_ws = resolve_user_workspace(db, current_user.id, workspace_id, strict=True)
        query = query.filter(DocumentRecord.workspace_id == verified_ws)
    user_docs = query.all()
    user_chunks = sum(d.chunk_count for d in user_docs)
    completed_docs = sum(1 for d in user_docs if d.status == "completed")

    dense_count = vector_store.count()
    return {
        "collection_name": vector_store.collection_name,
        "user_documents": len(user_docs),
        "user_completed_documents": completed_docs,
        "user_indexed_chunks": user_chunks,
        "total_indexed_chunks": dense_count,
        "total_dense_vectors": dense_count,
        "total_bm25_chunks": bm25_index.count(),
    }


@router.post(
    "/suggestions",
    response_model=DocumentSuggestionsResponse,
    summary="Generate cached context-aware prompt suggestions from active indexed documents",
)
async def get_workspace_document_suggestions(
    payload: DocumentSuggestionsRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    llm: GroqLLMClient = Depends(get_llm_client),
) -> DocumentSuggestionsResponse:
    """Return 3-5 AI-generated questions grounded in active tenant documents with fingerprint caching."""
    target_ws = resolve_user_workspace(
        db,
        current_user.id,
        payload.workspace_id,
        strict=bool(payload.workspace_id),
    )
    contexts = extract_authenticated_document_contexts(
        db=db,
        owner_id=current_user.id,
        workspace_id=target_ws,
        document_ids=payload.document_ids,
    )
    result = await generate_document_suggestions(
        contexts=contexts,
        scope_prefix=f"auth:{current_user.id}:{target_ws}",
        llm_client=llm,
        count=payload.count,
        force_refresh=payload.force_refresh,
    )
    return DocumentSuggestionsResponse(
        state=result.state,
        fingerprint=result.fingerprint,
        document_count=result.document_count,
        cached=result.cached,
        suggestions=result.suggestions,
        grounded_suggestions=result.grounded_suggestions,
        error=result.error,
    )
