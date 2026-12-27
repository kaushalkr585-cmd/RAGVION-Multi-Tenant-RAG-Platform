"""Web Knowledge Crawler REST API Endpoints (`/api/v1/crawler`).

All endpoints enforce authenticated tenant isolation and workspace membership checks.
User-provided URLs are validated strictly server-side before queueing background crawls.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.core.security import get_current_user, record_audit_event
from app.crawler.security import SSRFBlockedError, get_origin, validate_url_syntax_and_host
from app.crawler.service import (
    clamp_crawl_limits,
    delete_crawl_collection_and_vectors,
    delete_crawl_page_and_vectors,
    derive_collection_name,
    launch_crawl_job_background,
    request_crawl_cancellation,
    to_collection_out,
    to_job_out,
    to_page_out,
)
from app.db.database import get_db
from app.db.models import (
    CrawlCollectionRecord,
    CrawlJobRecord,
    CrawlPageRecord,
    User,
)
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.crawler import (
    CrawlCollectionOut,
    CrawlJobOut,
    CrawlPageOut,
    RecrawlRequest,
    StartCrawlRequest,
    StartCrawlResponse,
)
from app.services.document_ingestion import resolve_user_workspace
from app.services.unified_ingestion import (
    create_ingestion_job,
    find_job_by_source_ref,
    request_cancel_ingestion_job,
)

router = APIRouter(prefix="/crawler", tags=["Web Knowledge Crawler"])


def _get_owned_collection(db: Session, owner_id: str, collection_id: str) -> CrawlCollectionRecord:
    col = (
        db.query(CrawlCollectionRecord)
        .filter(
            CrawlCollectionRecord.id == collection_id,
            CrawlCollectionRecord.owner_id == owner_id,
        )
        .first()
    )
    if col is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Crawl collection not found.")
    return col


def _get_latest_active_job(db: Session, collection_id: str) -> Optional[CrawlJobRecord]:
    return (
        db.query(CrawlJobRecord)
        .filter(CrawlJobRecord.collection_id == collection_id)
        .order_by(CrawlJobRecord.created_at.desc())
        .first()
    )


@router.post(
    "/crawl",
    response_model=StartCrawlResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a background Web Knowledge Import job (single URL, sitemap, or website crawl)",
)
async def start_crawl(
    payload: StartCrawlRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> StartCrawlResponse:
    workspace_id = resolve_user_workspace(db, current_user.id, payload.workspace_id, strict=bool(payload.workspace_id))

    try:
        norm_url, _, _, _ = validate_url_syntax_and_host(payload.url)
    except SSRFBlockedError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    max_pages, max_depth, _ = clamp_crawl_limits(payload.max_pages, payload.max_depth)
    if payload.mode == "single":
        max_pages = 1
        max_depth = 0
    origin = get_origin(norm_url)
    name = derive_collection_name(norm_url, payload.mode, payload.name)

    col = CrawlCollectionRecord(
        owner_id=current_user.id,
        workspace_id=workspace_id,
        name=name,
        root_url=norm_url,
        origin=origin,
        mode=payload.mode,
        max_pages=max_pages,
        max_depth=max_depth,
        respect_robots=payload.respect_robots,
        chunking_strategy=payload.chunking_strategy,
        status="queued",
    )
    db.add(col)
    db.commit()
    db.refresh(col)

    job = CrawlJobRecord(
        collection_id=col.id,
        owner_id=current_user.id,
        workspace_id=workspace_id,
        job_type="initial",
        status="queued",
        stage="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    create_ingestion_job(
        owner_id=current_user.id,
        workspace_id=workspace_id,
        source_type=payload.mode if payload.mode in ("sitemap", "crawl") else "web",
        source_name=name,
        source_ref_id=job.id,
        chunking_strategy=payload.chunking_strategy,
        files_total=1 if payload.mode == "single" else max_pages,
        message=f"Queued {payload.mode} import for {name}...",
        status="queued",
        current_stage="receiving",
        is_indeterminate=(payload.mode != "single"),
        db=db,
    )

    record_audit_event(
        db,
        action="web_crawl_started",
        resource_type="crawl_collection",
        user_id=current_user.id,
        resource_id=col.id,
        details={"mode": payload.mode, "origin": origin, "max_pages": max_pages, "max_depth": max_depth},
    )

    launch_crawl_job_background(
        job_id=job.id,
        pipeline=pipeline,
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
    )
    return StartCrawlResponse(collection=to_collection_out(col, job), job=to_job_out(job))


@router.get(
    "/jobs/{job_id}",
    response_model=CrawlJobOut,
    summary="Get real-time crawl job status and counters",
)
def get_crawl_job_status(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CrawlJobOut:
    job = (
        db.query(CrawlJobRecord)
        .filter(
            CrawlJobRecord.id == job_id,
            CrawlJobRecord.owner_id == current_user.id,
        )
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Crawl job not found.")
    return to_job_out(job)


@router.post(
    "/jobs/{job_id}/cancel",
    response_model=CrawlJobOut,
    summary="Cancel an active background crawl job (preserves already indexed pages)",
)
def cancel_crawl_job(
    job_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CrawlJobOut:
    job = (
        db.query(CrawlJobRecord)
        .filter(
            CrawlJobRecord.id == job_id,
            CrawlJobRecord.owner_id == current_user.id,
        )
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Crawl job not found.")
    if job.status in ("completed", "partially_completed", "failed", "cancelled"):
        return to_job_out(job)

    job.cancel_requested = True
    job.stage = "cancelling"
    db.commit()
    db.refresh(job)
    request_crawl_cancellation(job.id)
    for stype in ("web", "sitemap", "crawl"):
        uid = find_job_by_source_ref(stype, job.id, owner_id=current_user.id)
        if uid:
            request_cancel_ingestion_job(uid, current_user.id)
            break
    record_audit_event(
        db,
        action="web_crawl_cancelled",
        resource_type="crawl_job",
        user_id=current_user.id,
        resource_id=job.id,
        details={"collection_id": job.collection_id},
    )
    return to_job_out(job)


@router.get(
    "/collections",
    response_model=List[CrawlCollectionOut],
    summary="List crawl collections for a workspace",
)
def list_crawl_collections(
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[CrawlCollectionOut]:
    query = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.owner_id == current_user.id)
    if workspace_id:
        verified_ws = resolve_user_workspace(db, current_user.id, workspace_id, strict=True)
        query = query.filter(CrawlCollectionRecord.workspace_id == verified_ws)
    rows = query.order_by(CrawlCollectionRecord.created_at.desc()).all()
    return [to_collection_out(r, _get_latest_active_job(db, r.id)) for r in rows]


@router.get(
    "/collections/{collection_id}",
    response_model=CrawlCollectionOut,
    summary="Get details for a single crawl collection",
)
def get_crawl_collection(
    collection_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CrawlCollectionOut:
    col = _get_owned_collection(db, current_user.id, collection_id)
    return to_collection_out(col, _get_latest_active_job(db, col.id))


@router.get(
    "/collections/{collection_id}/pages",
    response_model=List[CrawlPageOut],
    summary="List pages discovered/indexed inside a crawl collection",
)
def list_collection_pages(
    collection_id: str,
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[CrawlPageOut]:
    col = _get_owned_collection(db, current_user.id, collection_id)
    query = db.query(CrawlPageRecord).filter(
        CrawlPageRecord.collection_id == col.id,
        CrawlPageRecord.owner_id == current_user.id,
    )
    if status_filter:
        query = query.filter(CrawlPageRecord.status == status_filter)
    pages = query.order_by(CrawlPageRecord.depth.asc(), CrawlPageRecord.created_at.asc()).all()
    return [to_page_out(p) for p in pages]


@router.post(
    "/collections/{collection_id}/recrawl",
    response_model=StartCrawlResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Incrementally re-crawl a collection or retry only failed pages",
)
async def recrawl_collection(
    collection_id: str,
    payload: RecrawlRequest = RecrawlRequest(),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> StartCrawlResponse:
    col = _get_owned_collection(db, current_user.id, collection_id)

    active = (
        db.query(CrawlJobRecord)
        .filter(
            CrawlJobRecord.collection_id == col.id,
            CrawlJobRecord.status.in_(("queued", "running")),
        )
        .first()
    )
    if active is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A crawl job is already running for this collection.",
        )

    if payload.max_pages is not None or payload.max_depth is not None:
        mp, md, _ = clamp_crawl_limits(
            payload.max_pages if payload.max_pages is not None else col.max_pages,
            payload.max_depth if payload.max_depth is not None else col.max_depth,
        )
        col.max_pages = mp
        col.max_depth = md
    if payload.respect_robots is not None:
        col.respect_robots = payload.respect_robots
    if payload.chunking_strategy is not None:
        col.chunking_strategy = payload.chunking_strategy
    col.status = "queued"
    db.commit()

    job = CrawlJobRecord(
        collection_id=col.id,
        owner_id=current_user.id,
        workspace_id=col.workspace_id,
        job_type="retry_failed" if payload.retry_failed_only else "recrawl",
        status="queued",
        stage="queued",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    create_ingestion_job(
        owner_id=current_user.id,
        workspace_id=col.workspace_id,
        source_type=col.mode if col.mode in ("sitemap", "crawl") else "web",
        source_name=col.name,
        source_ref_id=job.id,
        chunking_strategy=col.chunking_strategy,
        files_total=1 if col.mode == "single" else col.max_pages,
        message=f"Queued {'failed-page retry' if payload.retry_failed_only else 're-crawl'} for {col.name}...",
        status="queued",
        current_stage="receiving",
        is_indeterminate=True,
        db=db,
    )

    launch_crawl_job_background(
        job_id=job.id,
        pipeline=pipeline,
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
    )
    return StartCrawlResponse(collection=to_collection_out(col, job), job=to_job_out(job))


@router.delete(
    "/collections/{collection_id}/pages/{page_id}",
    summary="Delete a single crawled page and purge its vectors and BM25 entries",
)
def delete_collection_page(
    collection_id: str,
    page_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, str]:
    col = _get_owned_collection(db, current_user.id, collection_id)
    page = (
        db.query(CrawlPageRecord)
        .filter(
            CrawlPageRecord.id == page_id,
            CrawlPageRecord.collection_id == col.id,
            CrawlPageRecord.owner_id == current_user.id,
        )
        .first()
    )
    if page is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Crawled page not found.")

    delete_crawl_page_and_vectors(
        db=db,
        owner_id=current_user.id,
        page=page,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )
    return {"status": "deleted", "page_id": page_id}


@router.delete(
    "/collections/{collection_id}",
    summary="Delete a crawl collection and purge every associated document, vector, and BM25 entry",
)
def delete_collection(
    collection_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, object]:
    col = _get_owned_collection(db, current_user.id, collection_id)
    deleted_docs = delete_crawl_collection_and_vectors(
        db=db,
        owner_id=current_user.id,
        collection=col,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )
    record_audit_event(
        db,
        action="web_crawl_collection_deleted",
        resource_type="crawl_collection",
        user_id=current_user.id,
        resource_id=collection_id,
        details={"deleted_documents": deleted_docs},
    )
    return {"status": "deleted", "collection_id": collection_id, "deleted_documents": deleted_docs}
