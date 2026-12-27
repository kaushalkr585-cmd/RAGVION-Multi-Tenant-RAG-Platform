"""Unified Real-Time Ingestion Jobs REST & SSE Streaming API (`/api/v1/ingestion`).

Single progress-monitoring API shared by every knowledge source:
- Local document uploads
- Google Drive imports & folder sync
- GitHub repository imports & commit-SHA sync
- Web URL imports, XML sitemaps, and documentation crawls
- Future connectors

Guarantees:
- Authoritative DB state is replayed before live SSE updates.
- Event IDs (`id: <job_id>:<seq>`) + `Last-Event-ID` prevent duplicate processing.
- Every endpoint enforces authentication and workspace/owner isolation.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.core.security import get_current_user, get_current_user_detached, record_audit_event
from app.crawler.service import (
    clamp_crawl_limits,
    launch_crawl_job_background,
    request_crawl_cancellation,
)
from app.db.database import SessionLocal, get_db
from app.db.models import (
    CrawlCollectionRecord,
    CrawlJobRecord,
    DocumentRecord,
    IngestionJobRecord,
    User,
)
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.ingestion import IngestionJobListResponse, IngestionJobOut
from app.services.document_ingestion import (
    enqueue_document_ingestion_job,
    purge_document_vectors_and_chunks,
    resolve_user_workspace,
)
from app.services.ingestion_worker import signal_ingestion_worker
from app.services.unified_ingestion import (
    ACTIVE_JOB_STATUSES,
    TERMINAL_JOB_STATUSES,
    create_ingestion_job,
    get_unified_ingestion_bus,
    load_persisted_job_snapshots,
    request_cancel_ingestion_job,
    reset_job_for_retry,
    serialize_job,
    to_job_out,
)

router = APIRouter(prefix="/ingestion", tags=["Unified Ingestion Jobs"])


def _get_owned_job(db: Session, owner_id: str, job_id: str) -> IngestionJobRecord:
    row = (
        db.query(IngestionJobRecord)
        .filter(
            IngestionJobRecord.id == job_id,
            IngestionJobRecord.owner_id == owner_id,
        )
        .first()
    )
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found.")
    return row


@router.get(
    "/jobs",
    response_model=IngestionJobListResponse,
    summary="List persisted unified ingestion jobs for a user/workspace",
)
def list_ingestion_jobs(
    workspace_id: Optional[str] = Query(default=None),
    active_only: bool = Query(default=False),
    limit: int = Query(default=30, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> IngestionJobListResponse:
    verified_ws: Optional[str] = None
    if workspace_id:
        verified_ws = resolve_user_workspace(db, current_user.id, workspace_id, strict=True)

    snapshots = load_persisted_job_snapshots(
        owner_id=current_user.id,
        workspace_id=verified_ws,
        active_only=active_only,
        limit=limit,
    )
    jobs = [IngestionJobOut(**s) for s in snapshots]
    active_count = sum(1 for j in jobs if j.status in ACTIVE_JOB_STATUSES)
    return IngestionJobListResponse(jobs=jobs, active_count=active_count)


@router.get(
    "/jobs/{job_id}",
    response_model=IngestionJobOut,
    summary="Get authoritative persisted state of a single ingestion job",
)
def get_ingestion_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> IngestionJobOut:
    row = _get_owned_job(db, current_user.id, job_id)
    return to_job_out(row)


@router.get(
    "/stream",
    summary="Stream real-time unified ingestion job events for a user/workspace via SSE",
)
async def stream_ingestion_jobs(
    workspace_id: Optional[str] = Query(default=None),
    last_seq_header: Optional[str] = Header(default=None, alias="Last-Event-ID"),
    current_user: User = Depends(get_current_user_detached),
) -> StreamingResponse:
    """Replay latest persisted DB job states then push live SSE events without holding a DB session open."""
    verified_ws: Optional[str] = None
    if workspace_id:
        with SessionLocal() as short_db:
            verified_ws = resolve_user_workspace(short_db, current_user.id, workspace_id, strict=True)

    bus = get_unified_ingestion_bus()
    return StreamingResponse(
        bus.stream_sse(
            owner_id=current_user.id,
            workspace_id=verified_ws,
            last_event_id=last_seq_header,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/jobs/{job_id}/stream",
    summary="Stream real-time SSE events for a single ingestion job with replay protection",
)
async def stream_single_ingestion_job(
    job_id: str,
    last_seq: Optional[int] = Query(default=None, ge=0),
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
    current_user: User = Depends(get_current_user_detached),
) -> StreamingResponse:
    """Validate ownership in a short-lived DB session, then replay DB snapshot + live updates."""
    with SessionLocal() as short_db:
        _get_owned_job(short_db, current_user.id, job_id)

    effective_last_id = last_event_id or (f"{job_id}:{last_seq}" if last_seq is not None else None)
    bus = get_unified_ingestion_bus()
    return StreamingResponse(
        bus.stream_sse(
            owner_id=current_user.id,
            job_id=job_id,
            last_event_id=effective_last_id,
            close_on_terminal=True,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=IngestionJobOut,
    summary="Cooperatively cancel an active unified ingestion job",
)
def cancel_ingestion_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> IngestionJobOut:
    row = _get_owned_job(db, current_user.id, job_id)
    if row.status in TERMINAL_JOB_STATUSES:
        return to_job_out(row)

    # Propagate cancellation to underlying document/crawl record when linked
    if row.source_type == "local" and row.document_id:
        doc = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.id == row.document_id,
                DocumentRecord.owner_id == current_user.id,
                DocumentRecord.is_deleted.is_(False),
            )
            .first()
        )
        if doc and doc.status != "completed":
            was_queued = doc.status == "queued"
            doc.status = "cancelled"
            doc.current_stage = "cancelled"
            doc.embedding_status = "cancelled"
            doc.error_details = "Ingestion cancelled by user."
            db.commit()
            if was_queued:
                try:
                    purge_document_vectors_and_chunks(
                        db=db,
                        doc_id=doc.id,
                        owner_id=current_user.id,
                        vector_store=vector_store,
                        bm25_index=bm25_index,
                        strict=False,
                    )
                except Exception:
                    pass
    elif row.source_type in ("web", "sitemap", "crawl") and row.source_ref_id:
        crawl_job = (
            db.query(CrawlJobRecord)
            .filter(
                CrawlJobRecord.id == row.source_ref_id,
                CrawlJobRecord.owner_id == current_user.id,
            )
            .first()
        )
        if crawl_job and crawl_job.status not in TERMINAL_JOB_STATUSES:
            crawl_job.cancel_requested = True
            crawl_job.stage = "cancelling"
            db.commit()
            request_crawl_cancellation(crawl_job.id)

    payload = request_cancel_ingestion_job(row.id, current_user.id)
    if payload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found.")

    record_audit_event(
        db,
        action="ingestion_job_cancelled",
        resource_type="ingestion_job",
        user_id=current_user.id,
        resource_id=row.id,
        details={"source_type": row.source_type},
    )
    return IngestionJobOut(**payload)


@router.post(
    "/jobs/{job_id}/retry",
    response_model=IngestionJobOut,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Safely retry a failed, partially completed, or cancelled ingestion job without duplicates",
)
async def retry_ingestion_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> IngestionJobOut:
    row = _get_owned_job(db, current_user.id, job_id)
    if row.status in ACTIVE_JOB_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is already running or queued.",
        )

    if row.source_type == "local" and row.document_id:
        doc = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.id == row.document_id,
                DocumentRecord.owner_id == current_user.id,
                DocumentRecord.is_deleted.is_(False),
            )
            .first()
        )
        if not doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source document no longer exists.")

        reset_payload = reset_job_for_retry(row.id, current_user.id)
        enqueue_document_ingestion_job(db, doc)
        signal_ingestion_worker()
        return IngestionJobOut(**(reset_payload or serialize_job(row)))

    if row.source_type in ("web", "sitemap", "crawl") and row.source_ref_id:
        prev_crawl = (
            db.query(CrawlJobRecord)
            .filter(
                CrawlJobRecord.id == row.source_ref_id,
                CrawlJobRecord.owner_id == current_user.id,
            )
            .first()
        )
        if not prev_crawl:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source crawl record not found.")

        col = (
            db.query(CrawlCollectionRecord)
            .filter(
                CrawlCollectionRecord.id == prev_crawl.collection_id,
                CrawlCollectionRecord.owner_id == current_user.id,
            )
            .first()
        )
        if not col:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Crawl collection not found.")

        # Idempotent retry: retry failed pages if any failed, else incremental SHA-256 recrawl
        retry_failed = row.status == "partially_completed" or int(col.failed_count or 0) > 0
        clamp_crawl_limits(col.max_pages, col.max_depth)
        col.status = "queued"
        db.commit()

        new_crawl_job = CrawlJobRecord(
            collection_id=col.id,
            owner_id=current_user.id,
            workspace_id=col.workspace_id,
            job_type="retry_failed" if retry_failed else "recrawl",
            status="queued",
            stage="queued",
        )
        db.add(new_crawl_job)
        db.commit()
        db.refresh(new_crawl_job)

        unified_payload = create_ingestion_job(
            owner_id=current_user.id,
            workspace_id=col.workspace_id,
            source_type=col.mode if col.mode in ("sitemap", "crawl") else "web",
            source_name=col.name,
            source_ref_id=new_crawl_job.id,
            chunking_strategy=col.chunking_strategy,
            message="Queued for retry...",
            status="queued",
            current_stage="receiving",
            db=db,
        )

        launch_crawl_job_background(
            job_id=new_crawl_job.id,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
        )
        return IngestionJobOut(**unified_payload)

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Retry directly from this job is not supported for source '{row.source_type}'. Trigger sync from the connector card.",
    )
