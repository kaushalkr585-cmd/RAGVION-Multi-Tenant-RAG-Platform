"""Per-User Notion Public OAuth Connector API Endpoints."""

from datetime import datetime, timezone
import logging
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.connectors.notion import (
    NotionClient,
    NotionConnectorError,
    canonical_notion_key,
    normalize_notion_id,
    to_notion_filename,
)
from app.core.config import get_settings
from app.core.security import (
    create_oauth_state_token,
    decrypt_oauth_token,
    encrypt_oauth_token,
    get_current_user,
    record_audit_event,
    verify_oauth_state_token,
)
from app.db.database import get_db
from app.db.models import DocumentRecord, NotionIntegrationRecord, User
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.connectors import (
    NotionBatchImportResponse,
    NotionImportRequest,
    NotionImportResult,
    NotionOAuthCallbackRequest,
    NotionPageItem,
    NotionPageListResponse,
    NotionSyncRequest,
)
from app.services.document_ingestion import (
    create_pending_document_record,
    delete_stored_file,
    process_document_lifecycle,
    purge_document_vectors_and_chunks,
    resolve_user_workspace,
)
from app.services.unified_ingestion import (
    create_ingestion_job,
    is_job_cancel_requested,
    update_ingestion_job,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/connectors/notion", tags=["Notion Connector"])


def get_notion_client() -> NotionClient:
    return NotionClient()


def _get_or_create_notion_record(db: Session, user_id: str) -> NotionIntegrationRecord:
    row = (
        db.query(NotionIntegrationRecord)
        .filter(NotionIntegrationRecord.owner_id == user_id)
        .first()
    )
    if not row:
        row = NotionIntegrationRecord(
            owner_id=user_id,
            connected=False,
            last_sync_status="idle",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _resolve_redirect_uri(request: Optional[Request] = None) -> str:
    settings = get_settings()
    if settings.NOTION_OAUTH_REDIRECT_URI:
        return settings.NOTION_OAUTH_REDIRECT_URI.strip()
    if request is not None:
        base = str(request.base_url).rstrip("/")
        return f"{base}{settings.API_V1_STR}/connectors/notion/oauth/callback"
    base = (settings.FRONTEND_URL or "http://localhost:3000").rstrip("/")
    return f"{base}{settings.API_V1_STR}/connectors/notion/oauth/callback"


def _resolve_access_token(row: NotionIntegrationRecord, client: NotionClient) -> Optional[str]:
    if client.mock_mode:
        if not row.connected and row.last_sync_status == "disconnected":
            raise NotionConnectorError(
                "Notion is not connected for this account. Click 'Connect Notion' to authorize access.",
                status_code=401,
            )
        return "mock_notion_access_token"
    if not row.connected or row.token_revoked:
        raise NotionConnectorError(
            "Notion is not connected for this account. Click 'Connect Notion' to authorize access.",
            status_code=401,
        )
    tok = decrypt_oauth_token(row.encrypted_access_token)
    if not tok:
        raise NotionConnectorError(
            "Missing Notion OAuth credentials. Please reconnect Notion.",
            status_code=401,
        )
    return tok


def _format_status(row: NotionIntegrationRecord, client: NotionClient) -> Dict[str, Any]:
    if client.mock_mode:
        is_connected = bool(row.connected or row.last_sync_status != "disconnected")
    else:
        is_connected = bool(
            row.connected and not row.token_revoked and row.encrypted_access_token
        )
    return {
        "connected": is_connected,
        "configured": client.is_live_configured or client.mock_mode,
        "mode": "mock" if client.mock_mode else "live",
        "needs_reauth": bool(row.token_revoked and not client.mock_mode),
        "workspace_id": row.notion_workspace_id if is_connected else None,
        "workspace_name": (
            row.notion_workspace_name or ("RAGvion Demo Workspace" if client.mock_mode else None)
        )
        if is_connected
        else None,
        "workspace_icon": row.notion_workspace_icon if is_connected else None,
        "owner_name": (
            row.owner_name or ("Demo Notion User" if client.mock_mode else None)
        )
        if is_connected
        else None,
        "owner_email": row.owner_email if is_connected else None,
        "last_sync_at": row.last_sync_at.isoformat() if row.last_sync_at else None,
        "sync_status": row.last_sync_status,
        "discovered_count": row.discovered_count,
        "indexed_count": row.indexed_count,
        "skipped_count": row.skipped_count,
        "failed_count": row.failed_count,
        "last_error": row.last_error,
    }


def _persist_oauth_connection(
    db: Session,
    row: NotionIntegrationRecord,
    exchange: Dict[str, Any],
) -> None:
    now = datetime.now(timezone.utc)
    row.connected = True
    row.token_revoked = False
    if row.last_sync_status == "disconnected":
        row.last_sync_status = "idle"
    row.bot_id = exchange.get("bot_id")
    row.notion_workspace_id = exchange.get("workspace_id")
    row.notion_workspace_name = exchange.get("workspace_name")
    row.notion_workspace_icon = exchange.get("workspace_icon")
    row.owner_name = exchange.get("owner_name")
    row.owner_email = exchange.get("owner_email")
    row.encrypted_access_token = encrypt_oauth_token(exchange.get("access_token"))
    row.connected_at = now
    row.last_error = None
    db.commit()
    db.refresh(row)


def _ingest_notion_items(
    *,
    db: Session,
    user: User,
    workspace_id: str,
    row: NotionIntegrationRecord,
    client: NotionClient,
    access_token: Optional[str],
    items: List[NotionPageItem],
    full_resync: bool,
    strategy: str,
    chunk_size: Optional[int],
    chunk_overlap: Optional[int],
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
    embedder: FastEmbedBGEProvider,
    bm25_index: BM25Index,
) -> NotionBatchImportResponse:
    settings = get_settings()
    max_pages = int(settings.NOTION_MAX_PAGES_PER_SYNC)
    deduped: Dict[str, NotionPageItem] = {}
    for item in items:
        if item.id not in deduped:
            deduped[item.id] = item
    target_items = list(deduped.values())[:max_pages]

    eff_chunk_size = chunk_size or settings.DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP

    existing_rows = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == user.id,
            DocumentRecord.workspace_id == workspace_id,
            DocumentRecord.source == "notion",
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    existing_by_key = {r.canonical_url: r for r in existing_rows if r.canonical_url}

    ws_label = row.notion_workspace_name or ("RAGvion Demo Workspace" if client.mock_mode else "Notion")
    embedding_model_name = getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME

    unified_job = create_ingestion_job(
        owner_id=user.id,
        workspace_id=workspace_id,
        source_type="notion",
        source_name=ws_label,
        source_ref_id=row.notion_workspace_id or "notion",
        chunking_strategy=strategy,
        embedding_model=embedding_model_name,
        files_total=len(target_items),
        message=f"Syncing {len(target_items)} item(s) from Notion...",
        status="running",
        current_stage="receiving",
    )
    unified_job_id = unified_job["id"]

    indexed_count = 0
    skipped_count = 0
    failed_count = 0
    total_chunks = 0
    embeddings_total = 0
    vectors_total = 0
    results: List[NotionImportResult] = []
    cancelled_mid_sync = False

    for idx, item in enumerate(target_items):
        if is_job_cancel_requested(unified_job_id):
            cancelled_mid_sync = True
            break
        canon_key = canonical_notion_key(item.id, item.object_type)
        filename = to_notion_filename(item.title, item.id, item.object_type)
        prev_doc = existing_by_key.get(canon_key)

        update_ingestion_job(
            unified_job_id,
            stage="receiving",
            stage_fraction=(idx + 0.1) / max(1, len(target_items)),
            message=f"Fetching '{item.title}' ({idx + 1}/{len(target_items)})...",
            files_processed=idx,
            item_update={"key": item.id, "name": item.title, "status": "processing", "stage": "receiving"},
        )

        try:
            # Fast skip if last_edited_time hasn't changed since last completed index.
            if (
                not full_resync
                and prev_doc is not None
                and prev_doc.status in ("completed", "indexed")
                and prev_doc.last_modified
                and item.last_edited_time
                and prev_doc.last_modified == item.last_edited_time
            ):
                skipped_count += 1
                results.append(
                    NotionImportResult(
                        page_id=item.id,
                        object_type=item.object_type,
                        title=item.title,
                        filename=filename,
                        url=item.url,
                        last_edited_time=item.last_edited_time,
                        status="skipped",
                        document_id=prev_doc.id,
                        chunk_count=int(prev_doc.chunk_count or 0),
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=idx + 1,
                    files_skipped=skipped_count,
                    message=f"Skipped unchanged '{item.title}' ({idx + 1}/{len(target_items)})",
                    item_update={
                        "key": item.id,
                        "name": item.title,
                        "status": "skipped",
                        "document_id": prev_doc.id,
                        "chunks": int(prev_doc.chunk_count or 0),
                    },
                )
                continue

            md_bytes, content_hash = client.fetch_item_markdown(access_token=access_token, item=item)

            # Secondary hash skip if timestamp changed due to metadata tweak without content change.
            if (
                not full_resync
                and prev_doc is not None
                and prev_doc.status in ("completed", "indexed")
                and prev_doc.sha256_hash == content_hash
            ):
                prev_doc.last_modified = item.last_edited_time
                prev_doc.fetched_at = datetime.now(timezone.utc)
                db.commit()
                skipped_count += 1
                results.append(
                    NotionImportResult(
                        page_id=item.id,
                        object_type=item.object_type,
                        title=item.title,
                        filename=filename,
                        url=item.url,
                        last_edited_time=item.last_edited_time,
                        status="skipped",
                        document_id=prev_doc.id,
                        chunk_count=int(prev_doc.chunk_count or 0),
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=idx + 1,
                    files_skipped=skipped_count,
                    message=f"Skipped unchanged '{item.title}' ({idx + 1}/{len(target_items)})",
                    item_update={
                        "key": item.id,
                        "name": item.title,
                        "status": "skipped",
                        "document_id": prev_doc.id,
                        "chunks": int(prev_doc.chunk_count or 0),
                    },
                )
                continue

            # Non-destructive replacement: index new doc before purging old vectors.
            new_doc = create_pending_document_record(
                db=db,
                owner_id=user.id,
                workspace_id=workspace_id,
                filename=filename,
                file_bytes=md_bytes,
                mime_type="text/markdown",
                source="notion",
                chunking_strategy=strategy,  # type: ignore[arg-type]
                chunk_size=eff_chunk_size,
                chunk_overlap=eff_chunk_overlap,
                source_url=item.url,
                canonical_url=canon_key,
                page_title=item.title[:255],
                fetched_at=datetime.now(timezone.utc),
                last_modified=item.last_edited_time,
                sha256_hash=content_hash,
                file_size_bytes=len(md_bytes),
            )

            def _notion_hook(evt: Dict[str, Any], _title: str = item.title, _id: str = item.id, _idx: int = idx) -> None:
                st = evt.get("stage") or "extraction"
                if st in ("completed", "failed", "cancelled"):
                    return
                update_ingestion_job(
                    unified_job_id,
                    stage=st,
                    stage_fraction=((_idx + float(evt.get("fraction") or 0.5)) / max(1, len(target_items))),
                    message=f"[{_idx + 1}/{len(target_items)}] {_title}: {evt.get('message') or st}",
                    total_chunks=total_chunks + int(evt.get("total_chunks") or 0),
                    embeddings_generated=embeddings_total + int(evt.get("embeddings_generated") or 0),
                    embedding_batch=int(evt.get("embedding_batch") or 0),
                    total_embedding_batches=int(evt.get("total_embedding_batches") or 0),
                    indexed_vectors=vectors_total + int(evt.get("indexed_vectors") or 0),
                    total_vectors=total_chunks + int(evt.get("total_vectors") or 0),
                    item_update={"key": _id, "name": _title, "status": "processing", "stage": st},
                )

            process_document_lifecycle(
                doc_id=new_doc.id,
                file_bytes=md_bytes,
                ingestion=pipeline,
                vector_store=vector_store,
                embedder=embedder,
                bm25_index=bm25_index,
                progress_hook=_notion_hook,
            )
            db.refresh(new_doc)
            if new_doc.status in ("completed", "indexed"):
                if prev_doc is not None and prev_doc.id != new_doc.id:
                    purge_document_vectors_and_chunks(
                        db=db,
                        doc_id=prev_doc.id,
                        owner_id=user.id,
                        vector_store=vector_store,
                        bm25_index=bm25_index,
                    )
                    delete_stored_file(prev_doc.storage_path)
                    prev_doc.is_deleted = True
                    db.commit()
                c_count = int(new_doc.chunk_count or 0)
                indexed_count += 1
                total_chunks += c_count
                embeddings_total += c_count
                vectors_total += c_count
                results.append(
                    NotionImportResult(
                        page_id=item.id,
                        object_type=item.object_type,
                        title=item.title,
                        filename=filename,
                        url=item.url,
                        last_edited_time=item.last_edited_time,
                        status="success",
                        document_id=new_doc.id,
                        chunk_count=c_count,
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=idx + 1,
                    files_succeeded=indexed_count,
                    total_chunks=total_chunks,
                    embeddings_generated=embeddings_total,
                    indexed_vectors=vectors_total,
                    total_vectors=total_chunks,
                    item_update={
                        "key": item.id,
                        "name": item.title,
                        "status": "completed",
                        "document_id": new_doc.id,
                        "chunks": c_count,
                    },
                )
            else:
                failed_count += 1
                err_msg = new_doc.error_details or "Ingestion failed."
                results.append(
                    NotionImportResult(
                        page_id=item.id,
                        object_type=item.object_type,
                        title=item.title,
                        filename=filename,
                        url=item.url,
                        last_edited_time=item.last_edited_time,
                        status="error",
                        document_id=new_doc.id,
                        error_message=err_msg,
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=idx + 1,
                    files_failed=failed_count,
                    item_update={
                        "key": item.id,
                        "name": item.title,
                        "status": "failed",
                        "document_id": new_doc.id,
                        "error": err_msg,
                    },
                )
        except Exception as exc:
            failed_count += 1
            results.append(
                NotionImportResult(
                    page_id=item.id,
                    object_type=item.object_type,
                    title=item.title,
                    filename=filename,
                    url=item.url,
                    last_edited_time=item.last_edited_time,
                    status="error",
                    error_message=str(exc),
                )
            )
            update_ingestion_job(
                unified_job_id,
                files_processed=idx + 1,
                files_failed=failed_count,
                item_update={"key": item.id, "name": item.title, "status": "failed", "error": str(exc)},
            )

    now = datetime.now(timezone.utc)
    if cancelled_mid_sync:
        sync_status = "cancelled"
    elif failed_count == 0:
        sync_status = "completed"
    elif indexed_count > 0 or skipped_count > 0:
        sync_status = "partially_completed"
    else:
        sync_status = "failed"

    row.workspace_id = workspace_id
    row.last_sync_at = now
    row.last_sync_status = sync_status
    row.discovered_count = len(target_items)
    row.indexed_count = indexed_count
    row.skipped_count = skipped_count
    row.failed_count = failed_count
    row.last_error = results[0].error_message if sync_status == "failed" and results else None
    db.commit()

    final_msg = (
        f"Notion sync {sync_status}: {indexed_count} indexed, {skipped_count} skipped, {failed_count} failed."
    )
    update_ingestion_job(
        unified_job_id,
        status=sync_status,
        stage="completed" if sync_status in ("completed", "partially_completed") else sync_status,
        progress_pct=100 if sync_status in ("completed", "partially_completed") else None,
        message=final_msg,
        files_succeeded=indexed_count,
        files_skipped=skipped_count,
        files_failed=failed_count,
        total_chunks=total_chunks,
        embeddings_generated=embeddings_total,
        indexed_vectors=vectors_total,
        total_vectors=total_chunks,
    )

    return NotionBatchImportResponse(
        workspace_name=ws_label,
        total_requested=len(target_items),
        indexed_count=indexed_count,
        skipped_count=skipped_count,
        failed_count=failed_count,
        total_chunks_created=total_chunks,
        results=results,
    )


@router.get("/status", summary="Get per-user Notion connector status")
def notion_status(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
) -> Dict[str, Any]:
    row = _get_or_create_notion_record(db, current_user.id)
    return _format_status(row, client)


@router.get("/oauth/url", summary="Generate CSRF-protected Notion Public OAuth authorization URL")
def notion_oauth_url(
    request: Request,
    current_user: User = Depends(get_current_user),
    client: NotionClient = Depends(get_notion_client),
) -> Dict[str, Any]:
    if not client.is_live_configured and not client.mock_mode:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Notion OAuth credentials are not configured on the server.",
        )
    state = create_oauth_state_token(
        redirect_to="/?tab=documents",
        purpose="notion_connect",
        user_id=current_user.id,
    )
    redirect_uri = _resolve_redirect_uri(request)
    return {
        "auth_url": client.build_oauth_url(state=state, redirect_uri=redirect_uri),
        "redirect_uri": redirect_uri,
        "state": state,
        "mode": "mock" if client.mock_mode else "live",
    }


@router.post("/oauth/callback", summary="Exchange Notion OAuth code for encrypted workspace token")
def notion_oauth_callback_post(
    payload: NotionOAuthCallbackRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
) -> Dict[str, Any]:
    state_data = verify_oauth_state_token(payload.state)
    if state_data.get("purpose") != "notion_connect" or state_data.get("user_id") != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or mismatched Notion OAuth state token.",
        )
    row = _get_or_create_notion_record(db, current_user.id)
    try:
        exchange = client.exchange_oauth_code(
            code=payload.code,
            redirect_uri=_resolve_redirect_uri(request),
        )
    except NotionConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    _persist_oauth_connection(db, row, exchange)
    record_audit_event(
        db,
        action="notion_connected",
        resource_type="notion_integration",
        user_id=current_user.id,
        resource_id=row.id,
        details={"workspace_name": row.notion_workspace_name},
    )
    return _format_status(row, client)


@router.get("/oauth/callback", summary="Handle direct browser OAuth callback from Notion")
@router.get("/callback", include_in_schema=False)
def notion_oauth_callback_get(
    request: Request,
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
) -> RedirectResponse:
    frontend_base = (get_settings().FRONTEND_URL or "http://localhost:3000").rstrip("/")
    if error or not code or not state:
        qs = urlencode({"tab": "documents", "notion": "error", "reason": error or "missing_code"})
        return RedirectResponse(url=f"{frontend_base}/?{qs}")
    try:
        state_data = verify_oauth_state_token(state)
        uid = state_data.get("user_id")
        if state_data.get("purpose") != "notion_connect" or not uid:
            raise ValueError("Invalid state purpose.")
        user = db.query(User).filter(User.id == uid).first()
        if not user:
            raise ValueError("User not found.")
        row = _get_or_create_notion_record(db, user.id)
        exchange = client.exchange_oauth_code(code=code, redirect_uri=_resolve_redirect_uri(request))
        _persist_oauth_connection(db, row, exchange)
        record_audit_event(
            db,
            action="notion_connected",
            resource_type="notion_integration",
            user_id=user.id,
            resource_id=row.id,
            details={"workspace_name": row.notion_workspace_name},
        )
        return RedirectResponse(url=f"{frontend_base}/?tab=documents&notion=connected")
    except Exception as exc:
        logger.warning(f"Notion OAuth browser callback failed: {exc}")
        qs = urlencode({"tab": "documents", "notion": "error", "reason": "oauth_failed"})
        return RedirectResponse(url=f"{frontend_base}/?{qs}")


@router.post("/disconnect", summary="Disconnect Notion (preserves already imported documents)")
def notion_disconnect(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
) -> Dict[str, Any]:
    row = _get_or_create_notion_record(db, current_user.id)
    row.connected = False
    row.encrypted_access_token = None
    row.token_revoked = False
    row.last_sync_status = "disconnected"
    row.last_error = None
    db.commit()
    db.refresh(row)
    record_audit_event(
        db,
        action="notion_disconnected",
        resource_type="notion_integration",
        user_id=current_user.id,
        resource_id=row.id,
        details={},
    )
    return _format_status(row, client)


@router.get("/pages", response_model=NotionPageListResponse, summary="List shared Notion pages and databases")
def notion_list_pages(
    search: str = Query(default=""),
    object_type: Optional[str] = Query(default=None),
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
) -> NotionPageListResponse:
    ws_id = resolve_user_workspace(db, current_user.id, workspace_id)
    row = _get_or_create_notion_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        pages = client.list_items(access_token=tok, search=search, object_type=object_type)
    except NotionConnectorError as exc:
        if exc.status_code == 401 and not client.mock_mode:
            row.token_revoked = True
            db.commit()
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    existing = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.workspace_id == ws_id,
            DocumentRecord.source == "notion",
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    by_key = {d.canonical_url: d for d in existing if d.canonical_url}
    for p in pages:
        key = canonical_notion_key(p.id, p.object_type)
        prev = by_key.get(key)
        if prev:
            p.ingested_status = prev.status
            p.outdated = bool(
                prev.last_modified and p.last_edited_time and prev.last_modified != p.last_edited_time
            )

    return NotionPageListResponse(
        pages=pages,
        total_pages=len(pages),
        mode="mock" if client.mock_mode else "live",
        workspace_name=row.notion_workspace_name or ("RAGvion Demo Workspace" if client.mock_mode else None),
    )


@router.post("/import", response_model=NotionBatchImportResponse, summary="Import selected Notion pages and databases")
def notion_import_pages(
    payload: NotionImportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> NotionBatchImportResponse:
    ws_id = resolve_user_workspace(db, current_user.id, payload.workspace_id)
    row = _get_or_create_notion_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        target_ids = list(dict.fromkeys(normalize_notion_id(pid) for pid in payload.page_ids))
        catalog = {item.id: item for item in client.list_items(access_token=tok)}
        items: List[NotionPageItem] = []
        for pid in target_ids:
            if pid in catalog:
                items.append(catalog[pid])
            else:
                items.append(client.get_item_metadata(access_token=tok, page_id=pid))
        return _ingest_notion_items(
            db=db,
            user=current_user,
            workspace_id=ws_id,
            row=row,
            client=client,
            access_token=tok,
            items=items,
            full_resync=False,
            strategy=payload.strategy,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
        )
    except NotionConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/sync", response_model=NotionBatchImportResponse, summary="Incrementally sync shared Notion pages/databases")
def notion_sync_workspace(
    payload: NotionSyncRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: NotionClient = Depends(get_notion_client),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> NotionBatchImportResponse:
    ws_id = resolve_user_workspace(db, current_user.id, payload.workspace_id)
    row = _get_or_create_notion_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        all_items = client.list_items(access_token=tok)
        if payload.page_ids:
            wanted = {normalize_notion_id(pid) for pid in payload.page_ids}
            items = [it for it in all_items if it.id in wanted]
        else:
            items = all_items
        return _ingest_notion_items(
            db=db,
            user=current_user,
            workspace_id=ws_id,
            row=row,
            client=client,
            access_token=tok,
            items=items,
            full_resync=payload.full_resync,
            strategy=payload.strategy,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
        )
    except NotionConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
