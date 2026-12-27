"""Asynchronous Web Knowledge Crawler Engine & Background Job Manager.

Orchestrates:
- Single URL import
- XML Sitemap / Sitemap Index import (via `defusedxml`)
- Same-origin bounded BFS documentation crawl

All extracted clean Markdown passes directly through RAGvion's existing ingestion pipeline:
`create_pending_document_record` -> `process_document_lifecycle` (normalizer, chunker,
embeddings, Qdrant, BM25, SQL chunks, suggestion cache invalidation).
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime, timezone
import hashlib
import logging
import time
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit

import httpx
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.crawler.extractor import (
    build_web_document_filename,
    extract_page_markdown,
    parse_sitemap_xml,
)
from app.crawler.security import (
    CrawlFetchError,
    ResolverFunc,
    RobotsPolicy,
    SSRFBlockedError,
    USER_AGENT,
    fetch_robots_policy,
    get_origin,
    is_eligible_crawl_url,
    is_same_origin,
    normalize_url,
    resolve_and_validate_ips,
    safe_fetch,
    validate_url_syntax_and_host,
)
from app.db.database import SessionLocal
from app.db.models import (
    CrawlCollectionRecord,
    CrawlJobRecord,
    CrawlPageRecord,
    DocumentRecord,
)
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.crawler import CrawlCollectionOut, CrawlJobOut, CrawlPageOut
from app.services.document_ingestion import (
    create_pending_document_record,
    delete_stored_file,
    process_document_lifecycle,
    purge_document_vectors_and_chunks,
)
from app.services.unified_ingestion import (
    create_ingestion_job,
    find_job_by_source_ref,
    register_job_cancel_callback,
    update_ingestion_job,
)

logger = logging.getLogger(__name__)

_ACTIVE_TASKS: Dict[str, asyncio.Task[None]] = {}
_CANCEL_EVENTS: Dict[str, asyncio.Event] = {}

_ALLOWED_PAGE_CONTENT_TYPES = frozenset({
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "",
})

_ALLOWED_SITEMAP_CONTENT_TYPES = frozenset({
    "application/xml",
    "text/xml",
    "application/xhtml+xml",
    "text/plain",
    "",
})


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def clamp_crawl_limits(max_pages: int, max_depth: int, concurrency: Optional[int] = None) -> Tuple[int, int, int]:
    """Enforce strict server-side ceilings on user-supplied crawl limits."""
    settings = get_settings()
    pages = max(1, min(int(max_pages), int(settings.WEB_CRAWL_MAX_PAGES_LIMIT)))
    depth = max(0, min(int(max_depth), int(settings.WEB_CRAWL_MAX_DEPTH_LIMIT)))
    conc = max(1, min(int(concurrency or settings.WEB_CRAWL_MAX_CONCURRENCY), 10))
    return pages, depth, conc


def derive_collection_name(root_url: str, mode: str, explicit_name: Optional[str] = None) -> str:
    if explicit_name and explicit_name.strip():
        return explicit_name.strip()[:255]
    parts = urlsplit(root_url)
    host = parts.hostname or "Website"
    seg = [p for p in parts.path.split("/") if p]
    if mode == "single" and seg:
        return f"{host} / {seg[-1]}"[:255]
    if mode == "sitemap":
        return f"{host} (Sitemap)"[:255]
    if seg:
        return f"{host} / {seg[0]}"[:255]
    return host[:255]


def to_job_out(row: CrawlJobRecord) -> CrawlJobOut:
    return CrawlJobOut(
        id=row.id,
        collection_id=row.collection_id,
        workspace_id=row.workspace_id,
        job_type=row.job_type,
        status=row.status,
        stage=row.stage,
        current_url=row.current_url,
        cancel_requested=bool(row.cancel_requested),
        discovered_count=int(row.discovered_count or 0),
        queued_count=int(row.queued_count or 0),
        fetched_count=int(row.fetched_count or 0),
        extracted_count=int(row.extracted_count or 0),
        indexed_count=int(row.indexed_count or 0),
        unchanged_count=int(row.unchanged_count or 0),
        skipped_count=int(row.skipped_count or 0),
        failed_count=int(row.failed_count or 0),
        total_chunks_created=int(row.total_chunks_created or 0),
        elapsed_ms=round(float(row.elapsed_ms or 0.0), 1),
        error_message=row.error_message,
        started_at=row.started_at.isoformat() if row.started_at else None,
        completed_at=row.completed_at.isoformat() if row.completed_at else None,
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


def to_page_out(row: CrawlPageRecord) -> CrawlPageOut:
    return CrawlPageOut(
        id=row.id,
        collection_id=row.collection_id,
        document_id=row.document_id,
        normalized_url=row.normalized_url,
        canonical_url=row.canonical_url,
        page_title=row.page_title,
        depth=int(row.depth or 0),
        status=row.status,
        extraction_status=row.extraction_status,
        skip_reason=row.skip_reason,
        error_message=row.error_message,
        content_hash=row.content_hash,
        content_type=row.content_type,
        last_modified=row.last_modified,
        chunk_count=int(row.chunk_count or 0),
        fetched_at=row.fetched_at.isoformat() if row.fetched_at else None,
        updated_at=row.updated_at.isoformat(),
    )


def to_collection_out(
    row: CrawlCollectionRecord,
    active_job: Optional[CrawlJobRecord] = None,
) -> CrawlCollectionOut:
    return CrawlCollectionOut(
        id=row.id,
        workspace_id=row.workspace_id,
        name=row.name,
        root_url=row.root_url,
        origin=row.origin,
        mode=row.mode,
        max_pages=int(row.max_pages or 100),
        max_depth=int(row.max_depth or 3),
        respect_robots=bool(row.respect_robots),
        chunking_strategy=row.chunking_strategy,
        status=row.status,
        robots_status=row.robots_status,
        discovered_count=int(row.discovered_count or 0),
        indexed_count=int(row.indexed_count or 0),
        skipped_count=int(row.skipped_count or 0),
        failed_count=int(row.failed_count or 0),
        total_chunks=int(row.total_chunks or 0),
        active_job=to_job_out(active_job) if active_job is not None else None,
        last_crawled_at=row.last_crawled_at.isoformat() if row.last_crawled_at else None,
        last_error=row.last_error,
        created_at=row.created_at.isoformat(),
        updated_at=row.updated_at.isoformat(),
    )


def request_crawl_cancellation(job_id: str) -> None:
    """Signal immediate cooperative cancellation for an active in-process crawl task."""
    evt = _CANCEL_EVENTS.get(job_id)
    if evt is not None:
        evt.set()


def _is_cancelled(db: Session, job_id: str, cancel_evt: asyncio.Event) -> bool:
    if cancel_evt.is_set():
        return True
    row = db.query(CrawlJobRecord.cancel_requested).filter(CrawlJobRecord.id == job_id).first()
    if row and bool(row[0]):
        cancel_evt.set()
        return True
    return False


def _refresh_collection_aggregates(db: Session, collection_id: str) -> None:
    """Recompute accurate collection counters from persisted `crawl_pages` rows."""
    col = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.id == collection_id).first()
    if not col:
        return
    pages = db.query(CrawlPageRecord).filter(
        CrawlPageRecord.collection_id == collection_id,
        CrawlPageRecord.status != "deleted",
    ).all()
    col.discovered_count = len(pages)
    col.indexed_count = sum(1 for p in pages if p.status in ("indexed", "unchanged"))
    col.skipped_count = sum(1 for p in pages if p.status == "skipped")
    col.failed_count = sum(1 for p in pages if p.status == "failed")
    col.total_chunks = sum(int(p.chunk_count or 0) for p in pages if p.status in ("indexed", "unchanged"))
    db.commit()


def _upsert_page_row(
    db: Session,
    *,
    collection: CrawlCollectionRecord,
    normalized_url: str,
    depth: int,
) -> CrawlPageRecord:
    row = (
        db.query(CrawlPageRecord)
        .filter(
            CrawlPageRecord.collection_id == collection.id,
            CrawlPageRecord.normalized_url == normalized_url,
        )
        .first()
    )
    if row is None:
        row = CrawlPageRecord(
            collection_id=collection.id,
            owner_id=collection.owner_id,
            workspace_id=collection.workspace_id,
            normalized_url=normalized_url,
            depth=depth,
            status="discovered",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    else:
        if depth < row.depth:
            row.depth = depth
        if row.status == "deleted":
            row.status = "discovered"
        db.commit()
        db.refresh(row)
    return row


async def _expand_sitemap_urls(
    sitemap_url: str,
    *,
    root_origin: str,
    max_pages: int,
    max_sitemaps: int = 10,
    resolver: Optional[ResolverFunc] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    cancel_evt: Optional[asyncio.Event] = None,
) -> List[str]:
    """Recursively expand a sitemap or sitemap index within the allowed origin and caps."""
    settings = get_settings()
    queue: deque[str] = deque([sitemap_url])
    seen_sitemaps: Set[str] = set()
    page_urls: List[str] = []
    seen_pages: Set[str] = set()

    while queue and len(seen_sitemaps) < max_sitemaps and len(page_urls) < max_pages:
        if cancel_evt is not None and cancel_evt.is_set():
            break
        cur = queue.popleft()
        if cur in seen_sitemaps:
            continue
        seen_sitemaps.add(cur)

        fetched = await safe_fetch(
            cur,
            allowed_content_types=_ALLOWED_SITEMAP_CONTENT_TYPES,
            max_redirects=int(settings.WEB_CRAWL_MAX_REDIRECTS),
            max_bytes=int(settings.WEB_CRAWL_MAX_RESPONSE_BYTES),
            read_timeout=float(settings.WEB_CRAWL_REQUEST_TIMEOUT_SEC),
            resolver=resolver,
            transport=transport,
        )
        parsed = parse_sitemap_xml(fetched.body, source_url=fetched.final_url, max_urls=max_pages * 2)
        for child_sm in parsed.child_sitemaps:
            if is_same_origin(child_sm, root_origin) and child_sm not in seen_sitemaps:
                queue.append(child_sm)
        for p_url in parsed.page_urls:
            if not is_same_origin(p_url, root_origin):
                continue
            eligible, _ = is_eligible_crawl_url(p_url)
            if not eligible:
                continue
            if p_url not in seen_pages:
                seen_pages.add(p_url)
                page_urls.append(p_url)
                if len(page_urls) >= max_pages:
                    break
    return page_urls


def _ingest_markdown_sync(
    *,
    owner_id: str,
    workspace_id: str,
    collection_id: str,
    page_url: str,
    canonical_url: Optional[str],
    page_title: str,
    markdown: str,
    content_hash: str,
    last_modified: Optional[str],
    chunking_strategy: str,
    prev_doc_id: Optional[str],
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
    embedder: FastEmbedBGEProvider,
    bm25_index: BM25Index,
    progress_hook=None,
) -> Tuple[str, int]:
    """Run RAGvion's existing ingestion pipeline with non-destructive replacement semantics.

    Returns `(new_document_id, chunk_count)`.
    """
    settings = get_settings()
    file_bytes = markdown.encode("utf-8")
    filename = build_web_document_filename(page_title, page_url)
    now = _utcnow()

    with SessionLocal() as db:
        new_doc = create_pending_document_record(
            db=db,
            owner_id=owner_id,
            workspace_id=workspace_id,
            filename=filename,
            file_bytes=file_bytes,
            mime_type="text/markdown",
            source="web",
            chunking_strategy=chunking_strategy,  # type: ignore[arg-type]
            chunk_size=settings.DEFAULT_CHUNK_SIZE,
            chunk_overlap=settings.DEFAULT_CHUNK_OVERLAP,
            source_url=page_url,
            canonical_url=canonical_url or page_url,
            page_title=page_title[:255],
            crawl_collection_id=collection_id,
            fetched_at=now,
            last_modified=last_modified,
            extraction_status="ok",
            sha256_hash=hashlib.sha256(file_bytes).hexdigest(),
            file_size_bytes=len(file_bytes),
        )
        new_doc_id = new_doc.id

    # Execute RAGvion's canonical ingestion lifecycle (chunking, embedding, Qdrant, BM25, SQL)
    resp, err_msg = process_document_lifecycle(
        doc_id=new_doc_id,
        file_bytes=file_bytes,
        ingestion=pipeline,
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
        progress_hook=progress_hook,
    )

    with SessionLocal() as db:
        created = db.query(DocumentRecord).filter(DocumentRecord.id == new_doc_id).first()
        if not created or created.status != "completed" or err_msg:
            if created and not created.is_deleted:
                try:
                    purge_document_vectors_and_chunks(
                        db=db,
                        doc_id=created.id,
                        owner_id=owner_id,
                        vector_store=vector_store,
                        bm25_index=bm25_index,
                        strict=False,
                    )
                    delete_stored_file(created.storage_path)
                    created.is_deleted = True
                    db.commit()
                except Exception:
                    db.rollback()
            raise RuntimeError(err_msg or (created.error_details if created else "Ingestion failed."))

        # Safe replacement: ONLY delete prior version after replacement succeeded completely!
        if prev_doc_id and prev_doc_id != new_doc_id:
            prev_doc = (
                db.query(DocumentRecord)
                .filter(
                    DocumentRecord.id == prev_doc_id,
                    DocumentRecord.owner_id == owner_id,
                    DocumentRecord.workspace_id == workspace_id,
                    DocumentRecord.is_deleted.is_(False),
                )
                .first()
            )
            if prev_doc is not None:
                purge_document_vectors_and_chunks(
                    db=db,
                    doc_id=prev_doc.id,
                    owner_id=owner_id,
                    vector_store=vector_store,
                    bm25_index=bm25_index,
                    strict=False,
                )
                delete_stored_file(prev_doc.storage_path)
                prev_doc.is_deleted = True
                prev_doc.status = "deleted"
                db.commit()

        return new_doc_id, int((resp.indexed_chunks if resp else created.chunk_count) or 0)


async def execute_crawl_job(
    *,
    job_id: str,
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
    embedder: FastEmbedBGEProvider,
    bm25_index: BM25Index,
    resolver: Optional[ResolverFunc] = None,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> None:
    """Execute a queued crawl job end-to-end with real persisted progress and cancellation."""
    settings = get_settings()
    cancel_evt = _CANCEL_EVENTS.setdefault(job_id, asyncio.Event())
    started_mono = time.monotonic()
    deadline_mono = started_mono + float(settings.WEB_CRAWL_MAX_DURATION_SEC)
    robots_policy: Optional[RobotsPolicy] = None
    seen_canonical_hashes: Set[str] = set()

    with SessionLocal() as db:
        job = db.query(CrawlJobRecord).filter(CrawlJobRecord.id == job_id).first()
        if not job:
            return
        col = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.id == job.collection_id).first()
        if not col:
            job.status = "failed"
            job.stage = "failed"
            job.error_message = "Parent crawl collection not found."
            job.completed_at = _utcnow()
            db.commit()
            return

        if job.cancel_requested:
            job.status = "cancelled"
            job.stage = "cancelled"
            job.completed_at = _utcnow()
            col.status = "cancelled"
            db.commit()
            return

        job.status = "running"
        job.stage = "validating_url"
        job.started_at = _utcnow()
        col.status = "running"
        col.last_error = None
        db.commit()

        collection_id = col.id
        collection_name = col.name
        owner_id = col.owner_id
        workspace_id = col.workspace_id
        root_url = col.root_url
        origin = col.origin
        mode = col.mode
        max_pages, max_depth, max_conc = clamp_crawl_limits(col.max_pages, col.max_depth)
        respect_robots = bool(col.respect_robots)
        chunking_strategy = col.chunking_strategy
        job_type = job.job_type

    unified_source_type = mode if mode in ("sitemap", "crawl") else "web"
    unified_job_id = find_job_by_source_ref(unified_source_type, job_id, owner_id=owner_id)
    if unified_job_id is None:
        u_payload = create_ingestion_job(
            owner_id=owner_id,
            workspace_id=workspace_id,
            source_type=unified_source_type,
            source_name=collection_name,
            source_ref_id=job_id,
            chunking_strategy=chunking_strategy,
            embedding_model=getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME,
            files_total=1 if mode == "single" else max_pages,
            message=f"Starting {unified_source_type} import for {collection_name}...",
            status="running",
            current_stage="receiving",
            is_indeterminate=(mode != "single"),
        )
        unified_job_id = u_payload["id"]
    else:
        update_ingestion_job(
            unified_job_id,
            status="running",
            stage="receiving",
            embedding_model=getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME,
            message=f"Starting {unified_source_type} import for {collection_name}...",
            force=True,
        )

    register_job_cancel_callback(unified_job_id, lambda: request_crawl_cancellation(job_id))

    def _update_job(**fields: object) -> None:
        with SessionLocal() as db:
            j = db.query(CrawlJobRecord).filter(CrawlJobRecord.id == job_id).first()
            if not j:
                return
            for k, v in fields.items():
                setattr(j, k, v)
            j.elapsed_ms = round((time.monotonic() - started_mono) * 1000.0, 1)
            db.commit()
            disc = int(j.discovered_count or 0)
            fetched_c = int(j.fetched_count or 0)
            idx_c = int(j.indexed_count or 0)
            unch_c = int(j.unchanged_count or 0)
            skip_c = int(j.skipped_count or 0)
            fail_c = int(j.failed_count or 0)
            chunks_c = int(j.total_chunks_created or 0)
            stage_val = j.stage
            cur_url = j.current_url

        done_pages = idx_c + unch_c + skip_c + fail_c
        frac = (done_pages / max(1, disc)) if disc > 0 else None
        msg_prefix = f"Pages processed: {done_pages} / {disc}" if disc > 0 else stage_val.replace("_", " ").title()
        update_ingestion_job(
            unified_job_id,
            stage=stage_val,
            stage_fraction=frac if stage_val in ("indexing", "crawling", "extracting_markdown") else None,
            is_indeterminate=(disc == 0 and stage_val in ("validating_url", "fetching_robots", "parsing_sitemap")),
            message=f"{msg_prefix}{f' · {cur_url}' if cur_url else ''}"[:480],
            files_total=disc or (1 if mode == "single" else max_pages),
            files_processed=done_pages,
            files_succeeded=idx_c,
            files_skipped=skip_c + unch_c,
            files_failed=fail_c,
            pages_processed=fetched_c,
            total_pages=disc if disc > 0 else None,
            total_chunks=chunks_c,
            embeddings_generated=chunks_c,
            indexed_vectors=chunks_c,
            total_vectors=chunks_c,
        )

    def _check_cancel() -> bool:
        with SessionLocal() as db:
            return _is_cancelled(db, job_id, cancel_evt)

    try:
        # Step 1: Validate root URL + DNS before any network call
        norm_root, root_host, root_port, _ = validate_url_syntax_and_host(root_url)
        await asyncio.to_thread(resolve_and_validate_ips, root_host, root_port, resolver)

        # Step 2: Robots.txt policy
        if respect_robots:
            _update_job(stage="fetching_robots", current_url=f"{origin}/robots.txt")
            robots_policy = await fetch_robots_policy(origin, resolver=resolver, transport=transport)
            with SessionLocal() as db:
                c = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.id == collection_id).first()
                if c:
                    c.robots_status = robots_policy.fetch_status
                    db.commit()

        polite_delay = float(settings.WEB_CRAWL_DELAY_SEC)
        if robots_policy and robots_policy.crawl_delay is not None:
            polite_delay = max(polite_delay, robots_policy.crawl_delay)
        if transport is not None:
            polite_delay = 0.0  # Keep mocked automated tests snappy

        # Step 3: Build initial work queue
        work_queue: deque[Tuple[str, int]] = deque()
        discovered_set: Set[str] = set()

        if job_type == "retry_failed":
            with SessionLocal() as db:
                failed_rows = (
                    db.query(CrawlPageRecord)
                    .filter(
                        CrawlPageRecord.collection_id == collection_id,
                        CrawlPageRecord.status == "failed",
                    )
                    .all()
                )
                for r in failed_rows:
                    work_queue.append((r.normalized_url, r.depth))
                    discovered_set.add(r.normalized_url)
        elif mode == "sitemap":
            _update_job(stage="parsing_sitemap", current_url=norm_root)
            sitemap_urls = await _expand_sitemap_urls(
                norm_root,
                root_origin=origin,
                max_pages=max_pages,
                resolver=resolver,
                transport=transport,
                cancel_evt=cancel_evt,
            )
            if not sitemap_urls:
                raise CrawlFetchError("No eligible same-origin URLs found in sitemap.", code="empty_sitemap")
            for u in sitemap_urls:
                work_queue.append((u, 0))
                discovered_set.add(u)
        else:
            work_queue.append((norm_root, 0))
            discovered_set.add(norm_root)

        _update_job(
            stage="crawling",
            discovered_count=len(discovered_set),
            queued_count=len(work_queue),
        )

        # Counters tracked under asyncio single-thread event loop
        counters = {
            "discovered": len(discovered_set),
            "fetched": 0,
            "extracted": 0,
            "indexed": 0,
            "unchanged": 0,
            "skipped": 0,
            "failed": 0,
            "chunks": 0,
        }
        sem = asyncio.Semaphore(max_conc)

        async def _process_one(page_url: str, depth: int) -> List[Tuple[str, int]]:
            if cancel_evt.is_set() or time.monotonic() > deadline_mono:
                return []

            async with sem:
                if _check_cancel() or time.monotonic() > deadline_mono:
                    return []

                with SessionLocal() as db:
                    col_ref = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.id == collection_id).first()
                    if not col_ref:
                        return []
                    page_row = _upsert_page_row(db, collection=col_ref, normalized_url=page_url, depth=depth)
                    page_row_id = page_row.id
                    page_row.status = "fetching"
                    page_row.skip_reason = None
                    page_row.error_message = None
                    prev_hash = page_row.content_hash
                    prev_doc_id = page_row.document_id
                    prev_doc_ok = False
                    if prev_doc_id:
                        pdoc = db.query(DocumentRecord).filter(
                            DocumentRecord.id == prev_doc_id,
                            DocumentRecord.owner_id == owner_id,
                            DocumentRecord.is_deleted.is_(False),
                        ).first()
                        prev_doc_ok = bool(pdoc and pdoc.status == "completed")
                    db.commit()

                _update_job(stage="fetching", current_url=page_url)

                # Robots check (never treated as SSRF protection — SSRF always runs in safe_fetch!)
                if respect_robots and robots_policy is not None and not robots_policy.is_allowed(page_url):
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.status = "skipped"
                            pr.extraction_status = "skipped_robots"
                            pr.skip_reason = "disallowed_by_robots_txt"
                            db.commit()
                    counters["skipped"] += 1
                    _update_job(
                        skipped_count=counters["skipped"],
                        queued_count=len(work_queue),
                    )
                    return []

                if polite_delay > 0:
                    await asyncio.sleep(polite_delay)

                if _check_cancel():
                    return []

                try:
                    fetched = await safe_fetch(
                        page_url,
                        allowed_content_types=_ALLOWED_PAGE_CONTENT_TYPES,
                        max_redirects=int(settings.WEB_CRAWL_MAX_REDIRECTS),
                        max_bytes=int(settings.WEB_CRAWL_MAX_RESPONSE_BYTES),
                        read_timeout=float(settings.WEB_CRAWL_REQUEST_TIMEOUT_SEC),
                        resolver=resolver,
                        transport=transport,
                    )
                except (SSRFBlockedError, CrawlFetchError) as exc:
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.status = "failed"
                            pr.error_message = str(exc)[:1000]
                            db.commit()
                    counters["failed"] += 1
                    _update_job(failed_count=counters["failed"])
                    return []

                counters["fetched"] += 1
                _update_job(stage="extracting_markdown", fetched_count=counters["fetched"], current_url=fetched.final_url)

                extracted = extract_page_markdown(
                    body=fetched.body,
                    charset=fetched.charset,
                    content_type=fetched.content_type,
                    page_url=fetched.final_url,
                    root_origin=origin,
                    min_chars=int(settings.WEB_CRAWL_MIN_CONTENT_CHARS),
                )

                # Discover internal links for website crawl mode
                new_links: List[Tuple[str, int]] = []
                if mode == "crawl" and depth < max_depth and job_type != "retry_failed":
                    for link in extracted.discovered_links:
                        if link not in discovered_set and len(discovered_set) < max_pages * 3:
                            new_links.append((link, depth + 1))

                if extracted.extraction_status != "ok":
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.page_title = extracted.title[:255] if extracted.title else None
                            pr.canonical_url = extracted.canonical_url
                            pr.content_type = fetched.content_type
                            pr.extraction_status = extracted.extraction_status
                            pr.status = "skipped"
                            pr.skip_reason = extracted.skip_reason or "no_extractable_content"
                            pr.fetched_at = _utcnow()
                            db.commit()
                    counters["skipped"] += 1
                    _update_job(skipped_count=counters["skipped"])
                    return new_links

                counters["extracted"] += 1

                # Cross-page duplicate content hash check within same crawl run
                if extracted.content_hash in seen_canonical_hashes and not prev_doc_ok:
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.page_title = extracted.title[:255]
                            pr.canonical_url = extracted.canonical_url
                            pr.content_hash = extracted.content_hash
                            pr.status = "skipped"
                            pr.extraction_status = "skipped_duplicate"
                            pr.skip_reason = "duplicate_content_hash"
                            pr.fetched_at = _utcnow()
                            db.commit()
                    counters["skipped"] += 1
                    _update_job(extracted_count=counters["extracted"], skipped_count=counters["skipped"])
                    return new_links

                seen_canonical_hashes.add(extracted.content_hash)

                # Incremental re-crawl: unchanged content skips expensive re-embedding!
                if prev_hash and prev_hash == extracted.content_hash and prev_doc_ok:
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.status = "unchanged"
                            pr.page_title = extracted.title[:255]
                            pr.canonical_url = extracted.canonical_url
                            pr.content_type = fetched.content_type
                            pr.last_modified = fetched.last_modified
                            pr.fetched_at = _utcnow()
                            db.commit()
                        if prev_doc_id:
                            doc_ref = db.query(DocumentRecord).filter(DocumentRecord.id == prev_doc_id).first()
                            if doc_ref:
                                doc_ref.fetched_at = _utcnow()
                                if fetched.last_modified:
                                    doc_ref.last_modified = fetched.last_modified
                                db.commit()
                    counters["unchanged"] += 1
                    _update_job(extracted_count=counters["extracted"], unchanged_count=counters["unchanged"])
                    return new_links

                if _check_cancel():
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.status = "cancelled"
                            db.commit()
                    return []

                _update_job(stage="indexing", current_url=fetched.final_url, extracted_count=counters["extracted"])

                try:
                    def _web_progress_hook(evt: dict, _url: str = fetched.final_url, _title: str = extracted.title) -> None:
                        st = evt.get("stage") or "extraction"
                        if st in ("completed", "failed", "cancelled"):
                            return
                        done_so_far = counters["indexed"] + counters["unchanged"] + counters["skipped"] + counters["failed"]
                        denom = max(1, counters["discovered"])
                        base_chunks = counters["chunks"]
                        cur_chunks = int(evt.get("total_chunks") or 0)
                        update_ingestion_job(
                            unified_job_id,
                            stage=st,
                            stage_fraction=(done_so_far + float(evt.get("fraction") or 0.5)) / denom,
                            message=f"[{done_so_far + 1}/{denom}] {(_title or _url)[:80]}: {evt.get('message') or st}"[:480],
                            total_chunks=base_chunks + cur_chunks,
                            embeddings_generated=base_chunks + int(evt.get("embeddings_generated") or 0),
                            embedding_batch=int(evt.get("embedding_batch") or 0),
                            total_embedding_batches=int(evt.get("total_embedding_batches") or 0),
                            indexed_vectors=base_chunks + int(evt.get("indexed_vectors") or 0),
                            total_vectors=base_chunks + cur_chunks,
                            item_update={"key": _url, "name": (_title or _url)[:120], "status": "processing", "stage": st},
                        )

                    new_doc_id, chunk_cnt = await asyncio.to_thread(
                        _ingest_markdown_sync,
                        owner_id=owner_id,
                        workspace_id=workspace_id,
                        collection_id=collection_id,
                        page_url=fetched.final_url,
                        canonical_url=extracted.canonical_url,
                        page_title=extracted.title,
                        markdown=extracted.markdown,
                        content_hash=extracted.content_hash,
                        last_modified=fetched.last_modified,
                        chunking_strategy=chunking_strategy,
                        prev_doc_id=prev_doc_id if prev_doc_ok else None,
                        pipeline=pipeline,
                        vector_store=vector_store,
                        embedder=embedder,
                        bm25_index=bm25_index,
                        progress_hook=_web_progress_hook,
                    )
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.document_id = new_doc_id
                            pr.canonical_url = extracted.canonical_url
                            pr.page_title = extracted.title[:255]
                            pr.content_hash = extracted.content_hash
                            pr.content_type = fetched.content_type
                            pr.last_modified = fetched.last_modified
                            pr.extraction_status = "ok"
                            pr.status = "indexed"
                            pr.chunk_count = chunk_cnt
                            pr.fetched_at = _utcnow()
                            db.commit()
                    counters["indexed"] += 1
                    counters["chunks"] += chunk_cnt
                    update_ingestion_job(
                        unified_job_id,
                        item_update={
                            "key": fetched.final_url,
                            "name": (extracted.title or fetched.final_url)[:120],
                            "status": "completed",
                            "document_id": new_doc_id,
                            "chunks": chunk_cnt,
                        },
                    )
                    _update_job(
                        indexed_count=counters["indexed"],
                        total_chunks_created=counters["chunks"],
                    )
                except Exception as exc:
                    with SessionLocal() as db:
                        pr = db.query(CrawlPageRecord).filter(CrawlPageRecord.id == page_row_id).first()
                        if pr:
                            pr.status = "failed"
                            pr.error_message = f"Indexing failed: {exc}"[:1000]
                            db.commit()
                    counters["failed"] += 1
                    _update_job(failed_count=counters["failed"])
                return new_links

        # Bounded BFS batch loop honoring max_pages & cancellation
        processed_urls = 0
        while work_queue and processed_urls < max_pages:
            if _check_cancel():
                break
            if time.monotonic() > deadline_mono:
                _update_job(error_message="Crawl stopped after reaching maximum allowed duration.")
                break

            batch: List[Tuple[str, int]] = []
            while work_queue and len(batch) < max_conc and (processed_urls + len(batch)) < max_pages:
                batch.append(work_queue.popleft())
            processed_urls += len(batch)

            _update_job(queued_count=len(work_queue))
            results = await asyncio.gather(*[_process_one(u, d) for u, d in batch])

            for link_list in results:
                for next_url, next_depth in link_list:
                    if next_url not in discovered_set and len(discovered_set) < max_pages:
                        discovered_set.add(next_url)
                        work_queue.append((next_url, next_depth))
            counters["discovered"] = len(discovered_set)
            _update_job(discovered_count=counters["discovered"], queued_count=len(work_queue))

        # Determine honest terminal state
        cancelled = _check_cancel()
        if cancelled:
            final_status = "cancelled"
        elif counters["failed"] > 0 and (counters["indexed"] > 0 or counters["unchanged"] > 0):
            final_status = "partially_completed"
        elif counters["failed"] > 0 and counters["indexed"] == 0 and counters["unchanged"] == 0:
            final_status = "failed"
        else:
            final_status = "completed"

        with SessionLocal() as db:
            _refresh_collection_aggregates(db, collection_id)
            j = db.query(CrawlJobRecord).filter(CrawlJobRecord.id == job_id).first()
            c = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.id == collection_id).first()
            now = _utcnow()
            if j:
                j.status = final_status
                j.stage = final_status
                j.current_url = None
                j.queued_count = 0
                j.discovered_count = counters["discovered"]
                j.fetched_count = counters["fetched"]
                j.extracted_count = counters["extracted"]
                j.indexed_count = counters["indexed"]
                j.unchanged_count = counters["unchanged"]
                j.skipped_count = counters["skipped"]
                j.failed_count = counters["failed"]
                j.total_chunks_created = counters["chunks"]
                j.elapsed_ms = round((time.monotonic() - started_mono) * 1000.0, 1)
                j.completed_at = now
                db.commit()
            if c:
                c.status = final_status
                c.last_crawled_at = now
                db.commit()
        update_ingestion_job(
            unified_job_id,
            status=final_status,
            stage=final_status,
            files_total=counters["discovered"],
            files_processed=counters["indexed"] + counters["unchanged"] + counters["skipped"] + counters["failed"],
            files_succeeded=counters["indexed"],
            files_skipped=counters["skipped"] + counters["unchanged"],
            files_failed=counters["failed"],
            pages_processed=counters["fetched"],
            total_pages=counters["discovered"],
            total_chunks=counters["chunks"],
            embeddings_generated=counters["chunks"],
            indexed_vectors=counters["chunks"],
            total_vectors=counters["chunks"],
            duration_ms=round((time.monotonic() - started_mono) * 1000.0, 1),
            message=(
                f"Indexed {counters['indexed']} page(s), {counters['skipped']} skipped, "
                f"{counters['unchanged']} unchanged, {counters['failed']} failed ({counters['chunks']} chunks)."
            ),
            force=True,
        )
    except Exception as exc:
        logger.warning(f"Crawl job {job_id} failed: {exc}")
        with SessionLocal() as db:
            _refresh_collection_aggregates(db, collection_id)
            j = db.query(CrawlJobRecord).filter(CrawlJobRecord.id == job_id).first()
            c = db.query(CrawlCollectionRecord).filter(CrawlCollectionRecord.id == collection_id).first()
            now = _utcnow()
            if j:
                j.status = "cancelled" if cancel_evt.is_set() else "failed"
                j.stage = j.status
                j.error_message = str(exc)[:1000]
                j.elapsed_ms = round((time.monotonic() - started_mono) * 1000.0, 1)
                j.completed_at = now
                db.commit()
            if c:
                c.status = "cancelled" if cancel_evt.is_set() else "failed"
                c.last_error = str(exc)[:1000]
                db.commit()
        update_ingestion_job(
            unified_job_id,
            status="cancelled" if cancel_evt.is_set() else "failed",
            stage="cancelled" if cancel_evt.is_set() else "failed",
            error_message=str(exc)[:500],
            duration_ms=round((time.monotonic() - started_mono) * 1000.0, 1),
            force=True,
        )
    finally:
        _CANCEL_EVENTS.pop(job_id, None)
        _ACTIVE_TASKS.pop(job_id, None)


def launch_crawl_job_background(
    *,
    job_id: str,
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
    embedder: FastEmbedBGEProvider,
    bm25_index: BM25Index,
) -> None:
    """Schedule a crawl job as a managed asyncio background task."""
    task = asyncio.create_task(
        execute_crawl_job(
            job_id=job_id,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
        )
    )
    _ACTIVE_TASKS[job_id] = task


def delete_crawl_page_and_vectors(
    *,
    db: Session,
    owner_id: str,
    page: CrawlPageRecord,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
) -> None:
    """Delete an individual crawled page along with its DocumentRecord, Qdrant vectors, and BM25 entries."""
    if page.document_id:
        doc = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.id == page.document_id,
                DocumentRecord.owner_id == owner_id,
                DocumentRecord.is_deleted.is_(False),
            )
            .first()
        )
        if doc is not None:
            purge_document_vectors_and_chunks(
                db=db,
                doc_id=doc.id,
                owner_id=owner_id,
                vector_store=vector_store,
                bm25_index=bm25_index,
                strict=False,
            )
            delete_stored_file(doc.storage_path)
            doc.is_deleted = True
            doc.status = "deleted"
    col_id = page.collection_id
    db.delete(page)
    db.commit()
    _refresh_collection_aggregates(db, col_id)


def delete_crawl_collection_and_vectors(
    *,
    db: Session,
    owner_id: str,
    collection: CrawlCollectionRecord,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
) -> int:
    """Cancel any active jobs and purge every document, vector, BM25 chunk, and record in a collection."""
    active_jobs = (
        db.query(CrawlJobRecord)
        .filter(
            CrawlJobRecord.collection_id == collection.id,
            CrawlJobRecord.status.in_(("queued", "running")),
        )
        .all()
    )
    for j in active_jobs:
        j.cancel_requested = True
        j.status = "cancelled"
        j.completed_at = _utcnow()
        request_crawl_cancellation(j.id)
    db.commit()

    docs = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.crawl_collection_id == collection.id,
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    deleted_docs = 0
    for doc in docs:
        purge_document_vectors_and_chunks(
            db=db,
            doc_id=doc.id,
            owner_id=owner_id,
            vector_store=vector_store,
            bm25_index=bm25_index,
            strict=False,
        )
        delete_stored_file(doc.storage_path)
        doc.is_deleted = True
        doc.status = "deleted"
        deleted_docs += 1

    db.delete(collection)
    db.commit()
    return deleted_docs
