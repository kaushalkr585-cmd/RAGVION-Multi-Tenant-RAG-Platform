"""Per-User GitHub App / OAuth Repository Connector API Endpoints."""

from datetime import datetime, timedelta, timezone
import hashlib
import logging
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.connectors.github import (
    GitHubClient,
    GitHubConnectorError,
    to_ingestion_filename,
    validate_repo_full_name,
    validate_repo_path,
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
from app.db.models import DocumentRecord, GitHubIntegrationRecord, User
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.connectors import (
    GitHubBatchImportResponse,
    GitHubImportRequest,
    GitHubImportResult,
    GitHubOAuthCallbackRequest,
    GitHubRepoListResponse,
    GitHubSyncRequest,
    GitHubTreeResponse,
)
from app.services.document_ingestion import (
    create_pending_document_record,
    delete_stored_file,
    process_document_lifecycle,
    purge_document_vectors_and_chunks,
    resolve_user_workspace,
    save_raw_file,
)
from app.services.unified_ingestion import (
    create_ingestion_job,
    is_job_cancel_requested,
    update_ingestion_job,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/connectors/github", tags=["GitHub Connector"])


def get_github_client() -> GitHubClient:
    return GitHubClient()


def _get_or_create_github_record(db: Session, user_id: str) -> GitHubIntegrationRecord:
    row = db.query(GitHubIntegrationRecord).filter(GitHubIntegrationRecord.owner_id == user_id).first()
    if not row:
        row = GitHubIntegrationRecord(
            owner_id=user_id,
            connected=False,
            selected_repo_full_name="",
            selected_branch="",
            last_sync_status="idle",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def _resolve_redirect_uri() -> str:
    settings = get_settings()
    if settings.GITHUB_OAUTH_REDIRECT_URI:
        return settings.GITHUB_OAUTH_REDIRECT_URI.strip()
    base = (settings.FRONTEND_URL or "http://localhost:3000").rstrip("/")
    return f"{base}/api/v1/connectors/github/oauth/callback"


def _resolve_access_token(row: GitHubIntegrationRecord, client: GitHubClient) -> Optional[str]:
    if client.mock_mode:
        if not row.connected and row.last_sync_status == "disconnected":
            raise GitHubConnectorError(
                "GitHub is not connected for this account. Click 'Connect GitHub' to authorize access.",
                status_code=401,
            )
        return "mock_gh_access_token"
    if not row.connected or row.token_revoked:
        raise GitHubConnectorError(
            "GitHub is not connected for this account. Click 'Connect GitHub' to authorize access.",
            status_code=401,
        )
    tok = decrypt_oauth_token(row.encrypted_access_token)
    if not tok:
        raise GitHubConnectorError(
            "Missing GitHub OAuth credentials. Please reconnect GitHub.", status_code=401
        )
    return tok


def _format_status(row: GitHubIntegrationRecord, client: GitHubClient) -> Dict[str, Any]:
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
        "login": (row.github_login or ("demo-github-user" if client.mock_mode else None)) if is_connected else None,
        "name": (row.github_name or ("Demo GitHub User" if client.mock_mode else None)) if is_connected else None,
        "avatar_url": row.github_avatar_url if is_connected else None,
        "app_slug": client.app_slug,
        "install_url": client.build_app_install_url(),
        "selected_repo": row.selected_repo_full_name or None,
        "selected_branch": row.selected_branch or None,
        "last_synced_commit_sha": row.last_synced_commit_sha,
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
    row: GitHubIntegrationRecord,
    exchange: Dict[str, Any],
    installation_id: Optional[str] = None,
) -> None:
    now = datetime.now(timezone.utc)
    row.connected = True
    row.token_revoked = False
    if row.last_sync_status == "disconnected":
        row.last_sync_status = "idle"
    row.github_user_id = exchange.get("user_id")
    row.github_login = exchange.get("login")
    row.github_name = exchange.get("name")
    row.github_avatar_url = exchange.get("avatar_url")
    if installation_id:
        row.installation_id = str(installation_id)
    row.encrypted_access_token = encrypt_oauth_token(exchange.get("access_token"))
    row.encrypted_refresh_token = encrypt_oauth_token(exchange.get("refresh_token"))
    expires_in = exchange.get("expires_in")
    row.token_expiry = (now + timedelta(seconds=int(expires_in))) if expires_in else None
    row.connected_at = now
    row.last_error = None
    db.commit()
    db.refresh(row)


def _ingest_repo_paths(
    *,
    db: Session,
    user: User,
    workspace_id: str,
    row: GitHubIntegrationRecord,
    client: GitHubClient,
    access_token: Optional[str],
    repo: str,
    branch: Optional[str],
    paths: List[str],
    full_resync: bool,
    strategy: str,
    chunk_size: Optional[int],
    chunk_overlap: Optional[int],
    pipeline: IngestionPipeline,
    vector_store: QdrantVectorStore,
    embedder: FastEmbedBGEProvider,
    bm25_index: BM25Index,
) -> GitHubBatchImportResponse:
    settings = get_settings()
    max_files = int(settings.GITHUB_MAX_FILES_PER_SYNC)
    full_repo = validate_repo_full_name(repo)
    resolved_branch, commit_sha = client.get_branch_and_commit_sha(
        access_token=access_token, repo=full_repo, branch=branch
    )
    eff_paths = list(dict.fromkeys(validate_repo_path(p) for p in paths))[:max_files]
    eff_chunk_size = chunk_size or settings.DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP

    existing_rows = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == user.id,
            DocumentRecord.workspace_id == workspace_id,
            DocumentRecord.github_repo == full_repo,
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    existing_by_path = {r.github_path: r for r in existing_rows if r.github_path}

    indexed_count = 0
    skipped_count = 0
    failed_count = 0
    total_chunks = 0
    embeddings_total = 0
    vectors_total = 0
    results: List[GitHubImportResult] = []
    embedding_model_name = getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME

    unified_job = create_ingestion_job(
        owner_id=user.id,
        workspace_id=workspace_id,
        source_type="github",
        source_name=f"{full_repo} ({resolved_branch})",
        source_ref_id=full_repo,
        chunking_strategy=strategy,
        embedding_model=embedding_model_name,
        files_total=len(eff_paths),
        message=f"Syncing {len(eff_paths)} file(s) from {full_repo}...",
        status="running",
        current_stage="receiving",
    )
    unified_job_id = unified_job["id"]

    cancelled_mid_sync = False
    for file_idx, rel_path in enumerate(eff_paths):
        if is_job_cancel_requested(unified_job_id):
            cancelled_mid_sync = True
            break
        filename = to_ingestion_filename(full_repo, rel_path)
        prev_doc = existing_by_path.get(rel_path)
        update_ingestion_job(
            unified_job_id,
            stage="receiving",
            stage_fraction=(file_idx + 0.1) / max(1, len(eff_paths)),
            message=f"Fetching {rel_path} ({file_idx + 1}/{len(eff_paths)})...",
            files_processed=file_idx,
            item_update={"key": rel_path, "name": rel_path, "status": "processing", "stage": "receiving"},
        )
        try:
            file_bytes, blob_sha = client.fetch_file_bytes(
                access_token=access_token,
                repo=full_repo,
                path=rel_path,
                ref=resolved_branch,
            )
            if (
                not full_resync
                and prev_doc is not None
                and prev_doc.status in ("completed", "indexed")
                and prev_doc.github_sha
                and prev_doc.github_sha == blob_sha
            ):
                skipped_count += 1
                results.append(
                    GitHubImportResult(
                        path=rel_path,
                        filename=filename,
                        sha=blob_sha,
                        status="skipped",
                        document_id=prev_doc.id,
                        chunk_count=int(prev_doc.chunk_count or 0),
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=file_idx + 1,
                    files_skipped=skipped_count,
                    message=f"Skipped unchanged {rel_path} ({file_idx + 1}/{len(eff_paths)})",
                    item_update={
                        "key": rel_path,
                        "name": rel_path,
                        "status": "skipped",
                        "document_id": prev_doc.id,
                        "chunks": int(prev_doc.chunk_count or 0),
                    },
                )
                continue

            # Non-destructive replacement: fetch & persist replacement before removing old vectors.
            new_doc = create_pending_document_record(
                db=db,
                owner_id=user.id,
                workspace_id=workspace_id,
                filename=filename,
                file_bytes=file_bytes,
                source="github",
                chunking_strategy=strategy,  # type: ignore[arg-type]
                chunk_size=eff_chunk_size,
                chunk_overlap=eff_chunk_overlap,
                github_repo=full_repo,
                github_path=rel_path,
                github_sha=blob_sha,
                sha256_hash=hashlib.sha256(file_bytes).hexdigest(),
                file_size_bytes=len(file_bytes),
            )

            def _gh_hook(evt: Dict[str, Any], _path: str = rel_path, _idx: int = file_idx) -> None:
                st = evt.get("stage") or "extraction"
                if st in ("completed", "failed", "cancelled"):
                    return
                update_ingestion_job(
                    unified_job_id,
                    stage=st,
                    stage_fraction=((_idx + float(evt.get("fraction") or 0.5)) / max(1, len(eff_paths))),
                    message=f"[{_idx + 1}/{len(eff_paths)}] {_path}: {evt.get('message') or st}",
                    total_chunks=total_chunks + int(evt.get("total_chunks") or 0),
                    embeddings_generated=embeddings_total + int(evt.get("embeddings_generated") or 0),
                    embedding_batch=int(evt.get("embedding_batch") or 0),
                    total_embedding_batches=int(evt.get("total_embedding_batches") or 0),
                    indexed_vectors=vectors_total + int(evt.get("indexed_vectors") or 0),
                    total_vectors=total_chunks + int(evt.get("total_vectors") or 0),
                    item_update={"key": _path, "name": _path, "status": "processing", "stage": st},
                )

            process_document_lifecycle(
                doc_id=new_doc.id,
                file_bytes=file_bytes,
                ingestion=pipeline,
                vector_store=vector_store,
                embedder=embedder,
                bm25_index=bm25_index,
                progress_hook=_gh_hook,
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
                    GitHubImportResult(
                        path=rel_path,
                        filename=filename,
                        sha=blob_sha,
                        status="success",
                        document_id=new_doc.id,
                        chunk_count=c_count,
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=file_idx + 1,
                    files_succeeded=indexed_count,
                    total_chunks=total_chunks,
                    embeddings_generated=embeddings_total,
                    indexed_vectors=vectors_total,
                    total_vectors=total_chunks,
                    item_update={
                        "key": rel_path,
                        "name": rel_path,
                        "status": "completed",
                        "document_id": new_doc.id,
                        "chunks": c_count,
                    },
                )
            else:
                failed_count += 1
                err_msg = new_doc.error_details or "Ingestion failed."
                results.append(
                    GitHubImportResult(
                        path=rel_path,
                        filename=filename,
                        sha=blob_sha,
                        status="error",
                        document_id=new_doc.id,
                        error_message=err_msg,
                    )
                )
                update_ingestion_job(
                    unified_job_id,
                    files_processed=file_idx + 1,
                    files_failed=failed_count,
                    item_update={
                        "key": rel_path,
                        "name": rel_path,
                        "status": "failed",
                        "document_id": new_doc.id,
                        "error": err_msg,
                    },
                )
        except Exception as exc:
            failed_count += 1
            results.append(
                GitHubImportResult(
                    path=rel_path,
                    filename=filename,
                    status="error",
                    error_message=str(exc),
                )
            )
            update_ingestion_job(
                unified_job_id,
                files_processed=file_idx + 1,
                files_failed=failed_count,
                item_update={"key": rel_path, "name": rel_path, "status": "failed", "error": str(exc)},
            )

    final_job_status = (
        "cancelled"
        if cancelled_mid_sync
        else (
            "failed"
            if failed_count > 0 and indexed_count == 0 and skipped_count == 0
            else ("partially_completed" if failed_count > 0 else "completed")
        )
    )
    update_ingestion_job(
        unified_job_id,
        status=final_job_status,
        stage="finalizing" if final_job_status != "cancelled" else "cancelled",
        message=(
            f"Cancelled after {indexed_count} indexed, {skipped_count} skipped."
            if cancelled_mid_sync
            else f"Synced {indexed_count} file(s), {skipped_count} unchanged, {failed_count} failed ({total_chunks} chunks)."
        ),
        files_processed=len(results),
        files_succeeded=indexed_count,
        files_skipped=skipped_count,
        files_failed=failed_count,
        total_chunks=total_chunks,
        embeddings_generated=embeddings_total,
        indexed_vectors=vectors_total,
        total_vectors=total_chunks,
        error_message=f"{failed_count} file(s) failed to index." if failed_count > 0 else None,
        force=True,
    )

    row.selected_repo_full_name = full_repo
    row.selected_branch = resolved_branch
    row.last_synced_commit_sha = commit_sha
    row.last_sync_at = datetime.now(timezone.utc)
    row.last_sync_status = "completed" if failed_count == 0 else ("partial" if indexed_count > 0 else "error")
    row.discovered_count = len(eff_paths)
    row.indexed_count = indexed_count
    row.skipped_count = skipped_count
    row.failed_count = failed_count
    row.last_error = None if failed_count == 0 else f"{failed_count} file(s) failed to index."
    db.commit()

    return GitHubBatchImportResponse(
        repo=full_repo,
        branch=resolved_branch,
        commit_sha=commit_sha,
        total_requested=len(eff_paths),
        indexed_count=indexed_count,
        skipped_count=skipped_count,
        failed_count=failed_count,
        total_chunks_created=total_chunks,
        results=results,
    )


@router.get("/status", summary="Get per-user GitHub connector status")
def github_status(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
) -> Dict[str, Any]:
    row = _get_or_create_github_record(db, current_user.id)
    return _format_status(row, client)


@router.get("/oauth/url", summary="Generate CSRF-protected GitHub OAuth authorization URL")
def github_oauth_url(
    current_user: User = Depends(get_current_user),
    client: GitHubClient = Depends(get_github_client),
) -> Dict[str, Any]:
    if not client.is_live_configured and not client.mock_mode:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GitHub App OAuth credentials are not configured on the server.",
        )
    state = create_oauth_state_token(
        redirect_to="/?tab=documents",
        purpose="github_connect",
        user_id=current_user.id,
    )
    redirect_uri = _resolve_redirect_uri()
    return {
        "auth_url": client.build_oauth_url(state=state, redirect_uri=redirect_uri),
        "install_url": client.build_app_install_url(),
        "state": state,
        "mode": "mock" if client.mock_mode else "live",
    }


@router.post("/oauth/callback", summary="Exchange GitHub OAuth code for encrypted user tokens")
def github_oauth_callback_post(
    payload: GitHubOAuthCallbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
) -> Dict[str, Any]:
    state_data = verify_oauth_state_token(payload.state)
    if state_data.get("purpose") != "github_connect" or state_data.get("user_id") != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or mismatched GitHub OAuth state token.",
        )
    row = _get_or_create_github_record(db, current_user.id)
    try:
        exchange = client.exchange_oauth_code(
            code=payload.code,
            redirect_uri=_resolve_redirect_uri(),
        )
    except GitHubConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    _persist_oauth_connection(db, row, exchange, installation_id=payload.installation_id)
    record_audit_event(
        db,
        action="github_connected",
        resource_type="github_integration",
        user_id=current_user.id,
        resource_id=row.id,
        details={"login": row.github_login},
    )
    return _format_status(row, client)


@router.get("/oauth/callback", summary="Handle direct browser OAuth callback from GitHub App")
@router.get("/callback", include_in_schema=False)
def github_oauth_callback_get(
    code: Optional[str] = Query(default=None),
    state: Optional[str] = Query(default=None),
    installation_id: Optional[str] = Query(default=None),
    error: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
) -> RedirectResponse:
    frontend_base = (get_settings().FRONTEND_URL or "http://localhost:3000").rstrip("/")
    if error or not code or not state:
        qs = urlencode({"tab": "documents", "github": "error", "reason": error or "missing_code"})
        return RedirectResponse(url=f"{frontend_base}/?{qs}")
    try:
        state_data = verify_oauth_state_token(state)
        uid = state_data.get("user_id")
        if state_data.get("purpose") != "github_connect" or not uid:
            raise ValueError("Invalid state purpose.")
        user = db.query(User).filter(User.id == uid).first()
        if not user:
            raise ValueError("User not found.")
        row = _get_or_create_github_record(db, user.id)
        exchange = client.exchange_oauth_code(code=code, redirect_uri=_resolve_redirect_uri())
        _persist_oauth_connection(db, row, exchange, installation_id=installation_id)
        record_audit_event(
            db,
            action="github_connected",
            resource_type="github_integration",
            user_id=user.id,
            resource_id=row.id,
            details={"login": row.github_login},
        )
        return RedirectResponse(url=f"{frontend_base}/?tab=documents&github=connected")
    except Exception as exc:
        logger.warning(f"GitHub OAuth browser callback failed: {exc}")
        qs = urlencode({"tab": "documents", "github": "error", "reason": "oauth_failed"})
        return RedirectResponse(url=f"{frontend_base}/?{qs}")


@router.post("/disconnect", summary="Disconnect GitHub (preserves already imported documents)")
def github_disconnect(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
) -> Dict[str, Any]:
    row = _get_or_create_github_record(db, current_user.id)
    row.connected = False
    row.encrypted_access_token = None
    row.encrypted_refresh_token = None
    row.token_expiry = None
    row.token_revoked = False
    row.last_sync_status = "disconnected"
    row.last_error = None
    db.commit()
    db.refresh(row)
    record_audit_event(
        db,
        action="github_disconnected",
        resource_type="github_integration",
        user_id=current_user.id,
        resource_id=row.id,
        details={},
    )
    return _format_status(row, client)


@router.get("/repos", response_model=GitHubRepoListResponse, summary="List accessible GitHub repositories")
def github_list_repos(
    search: str = Query(default=""),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
) -> GitHubRepoListResponse:
    row = _get_or_create_github_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        repos = client.list_repos(access_token=tok, search=search)
    except GitHubConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return GitHubRepoListResponse(
        repos=repos,
        total_repos=len(repos),
        mode="mock" if client.mock_mode else "live",
        connected_login=row.github_login or ("demo-github-user" if client.mock_mode else None),
    )


@router.get("/tree", response_model=GitHubTreeResponse, summary="List supported files in a GitHub repository")
def github_list_tree(
    repo: str = Query(..., min_length=3, max_length=255),
    branch: Optional[str] = Query(default=None),
    search: str = Query(default=""),
    category: Optional[str] = Query(default=None),
    workspace_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
) -> GitHubTreeResponse:
    ws_id = resolve_user_workspace(db, current_user.id, workspace_id)
    row = _get_or_create_github_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        resolved_branch, commit_sha, files = client.list_repo_tree(
            access_token=tok, repo=repo, branch=branch, search=search, category=category
        )
    except GitHubConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    existing = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.workspace_id == ws_id,
            DocumentRecord.github_repo == validate_repo_full_name(repo),
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    by_path = {d.github_path: d for d in existing if d.github_path}
    for f in files:
        prev = by_path.get(f.path)
        if prev:
            f.ingested_status = prev.status
            f.outdated = bool(prev.github_sha and f.sha and prev.github_sha != f.sha)

    return GitHubTreeResponse(
        repo=validate_repo_full_name(repo),
        branch=resolved_branch,
        commit_sha=commit_sha,
        total_files=len(files),
        files=files,
        mode="mock" if client.mock_mode else "live",
    )


@router.post("/import", response_model=GitHubBatchImportResponse, summary="Import selected GitHub repository files")
def github_import_files(
    payload: GitHubImportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> GitHubBatchImportResponse:
    ws_id = resolve_user_workspace(db, current_user.id, payload.workspace_id)
    row = _get_or_create_github_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        return _ingest_repo_paths(
            db=db,
            user=current_user,
            workspace_id=ws_id,
            row=row,
            client=client,
            access_token=tok,
            repo=payload.repo,
            branch=payload.branch,
            paths=payload.paths,
            full_resync=False,
            strategy=payload.strategy,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
        )
    except GitHubConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@router.post("/sync", response_model=GitHubBatchImportResponse, summary="Incrementally sync a GitHub repository by SHA")
def github_sync_repo(
    payload: GitHubSyncRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GitHubClient = Depends(get_github_client),
    pipeline: IngestionPipeline = Depends(get_ingestion_pipeline),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> GitHubBatchImportResponse:
    ws_id = resolve_user_workspace(db, current_user.id, payload.workspace_id)
    row = _get_or_create_github_record(db, current_user.id)
    try:
        tok = _resolve_access_token(row, client)
        if payload.paths:
            target_paths = payload.paths
            branch = payload.branch
        else:
            branch, _, tree_files = client.list_repo_tree(
                access_token=tok, repo=payload.repo, branch=payload.branch
            )
            target_paths = [f.path for f in tree_files]
        return _ingest_repo_paths(
            db=db,
            user=current_user,
            workspace_id=ws_id,
            row=row,
            client=client,
            access_token=tok,
            repo=payload.repo,
            branch=branch,
            paths=target_paths,
            full_resync=payload.full_resync,
            strategy=payload.strategy,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
        )
    except GitHubConnectorError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
