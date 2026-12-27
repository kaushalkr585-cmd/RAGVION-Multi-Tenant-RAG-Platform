"""Cloud Storage & Per-User Google Drive Connector Endpoints (OAuth2, Picker, Browser & Incremental Sync)."""

from datetime import datetime, timedelta, timezone
import hashlib
import logging
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, status
import httpx
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_google_drive_client,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.api.v1.auth import _resolve_oauth_redirect_uri
from app.chunking.factory import ChunkingStrategy
from app.connectors.google_drive import (
    DRIVE_OAUTH_SCOPES,
    FOLDER_MIME_TYPE,
    GoogleDriveClient,
    GoogleDriveConnectorError,
    _to_drive_file,
    extract_drive_folder_id,
    resolve_user_drive_credentials,
)
from app.core.config import get_settings
from app.core.security import (
    create_oauth_state_token,
    decrypt_oauth_token,
    encrypt_oauth_token,
    get_current_user,
    record_audit_event,
    sanitize_redirect_path,
    verify_oauth_state_token,
)
from app.db.database import get_db
from app.db.models import DocumentRecord, DriveIntegrationRecord, User
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.connectors import (
    GoogleDriveBatchImportRequest,
    GoogleDriveBatchImportResponse,
    GoogleDriveImportRequest,
    GoogleDriveImportResult,
    GoogleDriveListResponse,
    GoogleDriveOAuthCallbackRequest,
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
router = APIRouter(prefix="/connectors/gdrive", tags=["Google Drive Connector"])


class DriveFolderUpdateRequest(BaseModel):
    folder_id: str = Field(..., min_length=0, max_length=255)
    workspace_id: Optional[str] = None


class DriveSyncRequest(BaseModel):
    folder_id: Optional[str] = None
    workspace_id: Optional[str] = None
    full_resync: bool = False
    strategy: ChunkingStrategy = Field(default="recursive")
    chunk_size: Optional[int] = Field(default=None, ge=50, le=4000)
    chunk_overlap: Optional[int] = Field(default=None, ge=0, le=1000)


def _get_or_create_drive_record(db: Session, user_id: str) -> DriveIntegrationRecord:
    row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == user_id).first()
    if not row:
        row = DriveIntegrationRecord(
            owner_id=user_id,
            connected=False,
            auth_mode="oauth",
            folder_id="",
            last_sync_status="idle",
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


_DRIVE_FILE_ACCESS_SCOPES = {
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/drive.file",
}


def _has_drive_scope(granted_scopes: Optional[str]) -> bool:
    scopes = {s.strip() for s in (granted_scopes or "").split() if s.strip()}
    return bool(scopes & _DRIVE_FILE_ACCESS_SCOPES)


def _resolve_creds_for_user(
    db: Session,
    client: GoogleDriveClient,
    drive_row: DriveIntegrationRecord,
) -> Any:
    if client.mock_mode:
        return None
    if drive_row.connected and not drive_row.token_revoked and (
        drive_row.encrypted_access_token or drive_row.encrypted_refresh_token
    ):
        if drive_row.granted_scopes and not _has_drive_scope(drive_row.granted_scopes):
            raise GoogleDriveConnectorError(
                "Google Drive permission was not granted. Click 'Reconnect Google Drive' and check the Google Drive access box on Google's consent screen.",
                status_code=401,
            )
        return resolve_user_drive_credentials(drive_row, db)
    if drive_row.auth_mode == "service_account" and get_settings().GOOGLE_DRIVE_SERVICE_ACCOUNT_INFO:
        return None
    raise GoogleDriveConnectorError(
        "Google Drive is not connected for this account. Click 'Connect Google Drive' to authorize access.",
        status_code=401,
    )


def _format_drive_status(drive_row: DriveIntegrationRecord, client: GoogleDriveClient) -> Dict[str, Any]:
    settings = get_settings()
    app_id = settings.GOOGLE_APP_ID or (
        settings.GOOGLE_CLIENT_ID.split("-")[0] if "-" in settings.GOOGLE_CLIENT_ID else ""
    )
    has_service_account = bool(settings.GOOGLE_DRIVE_SERVICE_ACCOUNT_INFO)
    has_oauth_tokens = bool(drive_row.encrypted_access_token or drive_row.encrypted_refresh_token)
    scopes_list = [s for s in (drive_row.granted_scopes or "").split() if s]
    missing_drive_scope = bool(
        not client.mock_mode
        and drive_row.auth_mode != "service_account"
        and has_oauth_tokens
        and not _has_drive_scope(drive_row.granted_scopes)
    )
    is_service_account = drive_row.auth_mode == "service_account" and has_service_account
    is_connected = bool(
        client.mock_mode
        or (
            drive_row.connected
            and not drive_row.token_revoked
            and ((has_oauth_tokens and not missing_drive_scope) or is_service_account)
        )
        or (not drive_row.connected and is_service_account)
    )
    default_folder = drive_row.folder_id or (settings.GOOGLE_DRIVE_FOLDER_ID if is_service_account else None)
    return {
        "provider": "google_drive",
        "mock_mode": client.mock_mode,
        "connected": is_connected,
        "oauth_connected": bool(
            drive_row.connected and not drive_row.token_revoked and has_oauth_tokens and not missing_drive_scope
        ),
        "account_email": drive_row.service_email,
        "account_name": drive_row.google_user_name,
        "avatar_url": drive_row.google_avatar_url,
        "granted_scopes": scopes_list,
        "default_folder_id": default_folder,
        "oauth_configured": bool(settings.GOOGLE_CLIENT_ID and settings.GOOGLE_CLIENT_SECRET),
        "credentials_configured": bool(settings.GOOGLE_CLIENT_ID and settings.GOOGLE_CLIENT_SECRET) or has_service_account,
        # Keep Drive OAuth tokens exclusively on the server side; never expose bearer tokens to browser JS.
        "picker_configured": False,
        "server_side_browser": True,
        "app_id": app_id or None,
        "needs_reauth": bool(drive_row.token_revoked or missing_drive_scope),
        "sync_status": drive_row.last_sync_status,
        "last_sync_at": drive_row.last_sync_at.isoformat() if drive_row.last_sync_at else None,
        "discovered_count": drive_row.discovered_count,
        "synced_file_count": drive_row.indexed_count,
        "indexed_count": drive_row.indexed_count,
        "skipped_count": drive_row.skipped_count,
        "failed_count": drive_row.failed_count,
        "last_error": drive_row.last_error,
        "connected_at": drive_row.connected_at.isoformat() if drive_row.connected_at else None,
        "status": "ready",
    }


@router.get("/status", summary="Inspect per-user Google Drive OAuth status & sync metrics")
async def get_connector_status(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
) -> Dict[str, Any]:
    drive_row = _get_or_create_drive_record(db, current_user.id)
    return _format_drive_status(drive_row, client)


@router.get("/oauth/url", summary="Generate per-user Google Drive OAuth2 authorization URL")
async def get_drive_oauth_url(
    redirect_to: str = Query(default="/?tab=documents"),
    redirect_uri: Optional[str] = Query(default=None),
    scope_mode: Literal["full", "picker_only"] = Query(default="full"),
    switch_account: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
) -> Dict[str, str]:
    settings = get_settings()
    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth is not configured on this server (missing GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET).",
        )

    safe_redirect_to = sanitize_redirect_path(redirect_to, default="/?tab=documents")
    state = create_oauth_state_token(
        redirect_to=safe_redirect_to,
        purpose="drive_connect",
        user_id=current_user.id,
    )
    target_redirect = (
        _resolve_oauth_redirect_uri(redirect_uri, settings)
        if redirect_uri
        else (settings.GOOGLE_DRIVE_REDIRECT_URI or settings.GOOGLE_OAUTH_REDIRECT_URI)
    )
    scopes = (
        ["openid", "email", "profile", "https://www.googleapis.com/auth/drive.file"]
        if scope_mode == "picker_only"
        else DRIVE_OAUTH_SCOPES
    )

    params: Dict[str, str] = {
        "client_id": settings.GOOGLE_CLIENT_ID,
        "redirect_uri": target_redirect,
        "response_type": "code",
        "scope": " ".join(scopes),
        "state": state,
        "access_type": "offline",
        "include_granted_scopes": "true",
        "prompt": "consent select_account" if switch_account else "consent select_account",
    }
    if not switch_account and current_user.email and current_user.auth_provider == "google_oauth":
        params["login_hint"] = current_user.email

    full_url = f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"
    return {
        "authorization_url": full_url,
        "auth_url": full_url,
        "state": state,
        "redirect_uri": target_redirect,
    }


@router.post("/oauth/callback", summary="Exchange Google Drive OAuth code & encrypt per-user tokens")
async def complete_drive_oauth_callback(
    payload: GoogleDriveOAuthCallbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
) -> Dict[str, Any]:
    settings = get_settings()
    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth credentials are not configured.",
        )

    claims = verify_oauth_state_token(payload.state)
    if claims.get("purpose") != "drive_connect":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="OAuth state mismatch (expected drive_connect).")
    if claims.get("user_id") != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Google Drive OAuth session does not match the currently signed-in account.",
        )

    safe_dest = sanitize_redirect_path(claims.get("redirect_to"), default="/?tab=documents")

    target_redirect = (
        _resolve_oauth_redirect_uri(payload.redirect_uri, settings)
        if payload.redirect_uri
        else (settings.GOOGLE_DRIVE_REDIRECT_URI or settings.GOOGLE_OAUTH_REDIRECT_URI)
    )

    async with httpx.AsyncClient(timeout=20.0) as http:
        token_resp = await http.post(
            "https://oauth2.googleapis.com/token",
            data={
                "code": payload.code,
                "client_id": settings.GOOGLE_CLIENT_ID,
                "client_secret": settings.GOOGLE_CLIENT_SECRET,
                "redirect_uri": target_redirect,
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Google Drive OAuth token exchange failed: {token_resp.text}",
            )
        token_data = token_resp.json()
        access_token = token_data.get("access_token")
        if not access_token:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing access token from Google.")

        userinfo_resp = await http.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if userinfo_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Failed retrieving verified Google account details.",
            )
        profile: Dict[str, Any] = userinfo_resp.json()

    google_email = (profile.get("email") or "").lower().strip()
    google_name = profile.get("name") or google_email.split("@")[0] or "Google User"
    google_avatar = profile.get("picture")
    refresh_token = token_data.get("refresh_token")
    expires_in = int(token_data.get("expires_in", 3600) or 3600)
    granted_scopes = str(token_data.get("scope") or " ".join(DRIVE_OAUTH_SCOPES))

    drive_row = _get_or_create_drive_record(db, current_user.id)
    same_google_account = bool(drive_row.service_email and drive_row.service_email.lower() == google_email)

    if not client.mock_mode and not _has_drive_scope(granted_scopes):
        drive_row.connected = False
        drive_row.auth_mode = "oauth"
        drive_row.service_email = google_email or drive_row.service_email
        drive_row.google_user_name = google_name
        drive_row.google_avatar_url = google_avatar
        drive_row.granted_scopes = granted_scopes
        drive_row.encrypted_access_token = None
        drive_row.encrypted_refresh_token = None
        drive_row.token_revoked = True
        drive_row.last_sync_status = "error"
        drive_row.last_error = (
            "Google Drive access permission was not granted. Please click 'Reconnect Google Drive' and check the "
            "'See and download all your Google Drive files' box on Google's consent screen."
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=drive_row.last_error,
        )

    drive_row.connected = True
    drive_row.auth_mode = "oauth"
    drive_row.service_email = google_email or drive_row.service_email
    drive_row.google_user_name = google_name
    drive_row.google_avatar_url = google_avatar
    drive_row.granted_scopes = granted_scopes
    drive_row.encrypted_access_token = encrypt_oauth_token(access_token)
    if refresh_token:
        drive_row.encrypted_refresh_token = encrypt_oauth_token(refresh_token)
    elif not same_google_account:
        drive_row.encrypted_refresh_token = None
    drive_row.token_expiry = datetime.now(timezone.utc) + timedelta(seconds=expires_in)
    drive_row.token_revoked = False
    drive_row.last_sync_status = "connected"
    drive_row.last_error = None
    drive_row.connected_at = datetime.now(timezone.utc)

    # Fetch initial changes cursor so future incremental syncs are delta-aware
    if not client.mock_mode:
        try:
            creds = resolve_user_drive_credentials(drive_row, db)
            start_token = client.get_changes_start_token(credentials=creds)
            if start_token:
                drive_row.drive_changes_page_token = start_token
        except Exception as exc:
            logger.warning(f"Drive startPageToken warning for user '{current_user.id}': {exc}")

    record_audit_event(
        db,
        action="gdrive.oauth.connect",
        resource_type="connector",
        user_id=current_user.id,
        details={"google_email": google_email, "scopes_count": len(granted_scopes.split())},
    )
    db.commit()
    db.refresh(drive_row)

    status_payload = _format_drive_status(drive_row, client)
    status_payload["redirect_to"] = safe_dest
    return status_payload


@router.post("/disconnect", summary="Revoke & disconnect per-user Google Drive OAuth session")
async def disconnect_drive_connector(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
) -> Dict[str, Any]:
    drive_row = _get_or_create_drive_record(db, current_user.id)
    token_to_revoke = decrypt_oauth_token(drive_row.encrypted_refresh_token) or decrypt_oauth_token(
        drive_row.encrypted_access_token
    )
    if token_to_revoke and not client.mock_mode:
        try:
            async with httpx.AsyncClient(timeout=8.0) as http:
                await http.post(
                    "https://oauth2.googleapis.com/revoke",
                    params={"token": token_to_revoke},
                    headers={"content-type": "application/x-www-form-urlencoded"},
                )
        except Exception as exc:
            logger.warning(f"Best-effort Google token revoke failed for user '{current_user.id}': {exc}")

    drive_row.connected = False
    drive_row.service_email = None
    drive_row.google_user_name = None
    drive_row.google_avatar_url = None
    drive_row.granted_scopes = None
    drive_row.encrypted_access_token = None
    drive_row.encrypted_refresh_token = None
    drive_row.token_expiry = None
    drive_row.token_revoked = False
    drive_row.drive_changes_page_token = None
    drive_row.last_sync_status = "disconnected"
    drive_row.last_error = None
    record_audit_event(
        db,
        action="gdrive.oauth.disconnect",
        resource_type="connector",
        user_id=current_user.id,
    )
    db.commit()
    db.refresh(drive_row)
    return _format_drive_status(drive_row, client)


@router.get("/picker-config", summary="Return server-side Drive browser capability without exposing OAuth tokens")
async def get_picker_config(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
) -> Dict[str, Any]:
    settings = get_settings()
    _ = _get_or_create_drive_record(db, current_user.id)
    app_id = settings.GOOGLE_APP_ID or (
        settings.GOOGLE_CLIENT_ID.split("-")[0] if "-" in settings.GOOGLE_CLIENT_ID else ""
    )

    return {
        "enabled": False,
        "server_side_browser": True,
        "reason": "Server-side Google Drive browser is active; OAuth bearer tokens are kept exclusively on the backend.",
        "access_token": None,
        "developer_key": None,
        "client_id": settings.GOOGLE_CLIENT_ID or None,
        "app_id": app_id or None,
    }


@router.post("/test", summary="Test live Google Drive connection and folder access")
async def test_drive_connection(
    folder_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
) -> Dict[str, Any]:
    drive_row = _get_or_create_drive_record(db, current_user.id)
    settings = get_settings()
    fallback_folder = settings.GOOGLE_DRIVE_FOLDER_ID if drive_row.auth_mode == "service_account" else ""
    target_folder = extract_drive_folder_id(folder_id) or drive_row.folder_id or fallback_folder or "root"
    try:
        creds = _resolve_creds_for_user(db, client, drive_row)
    except GoogleDriveConnectorError as e:
        return {
            "connected": False,
            "mode": "live",
            "service_email": drive_row.service_email,
            "folder_id": target_folder,
            "folder_name": None,
            "reachable_files": 0,
            "error": e.message,
        }

    report = client.test_connection(
        folder_id=target_folder,
        credentials=creds,
        account_email=drive_row.service_email,
    )
    if not report.get("connected"):
        drive_row.last_error = report.get("error")
        drive_row.last_sync_status = "error"
    else:
        drive_row.last_error = None
        if not drive_row.service_email and report.get("service_email"):
            drive_row.service_email = report["service_email"]
    db.commit()
    return report


@router.put("/folder", summary="Update active default Google Drive folder ID")
async def update_drive_folder(
    payload: DriveFolderUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    drive_row = _get_or_create_drive_record(db, current_user.id)
    drive_row.folder_id = extract_drive_folder_id(payload.folder_id)
    if payload.workspace_id:
        drive_row.workspace_id = resolve_user_workspace(
            db, current_user.id, payload.workspace_id, strict=True
        )
    record_audit_event(
        db,
        action="gdrive.folder.update",
        resource_type="connector",
        user_id=current_user.id,
        details={"folder_id": drive_row.folder_id},
    )
    db.commit()
    return {"folder_id": drive_row.folder_id, "status": "updated"}


@router.get("/files", response_model=GoogleDriveListResponse, summary="Browse & search user's Google Drive files")
async def list_drive_files(
    folder_id: Optional[str] = Query(default=None, description="Folder ID ('root' for My Drive)"),
    q: Optional[str] = Query(default=None, description="Search query against file names"),
    page_token: Optional[str] = Query(default=None, description="Next page pagination token"),
    page_size: int = Query(default=50, ge=1, le=100),
    include_folders: bool = Query(default=True),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
) -> GoogleDriveListResponse:
    drive_row = _get_or_create_drive_record(db, current_user.id)
    try:
        creds = _resolve_creds_for_user(db, client, drive_row)
        target_folder = (
            (extract_drive_folder_id(folder_id) or "root")
            if folder_id is not None
            else (drive_row.folder_id or "root")
        )
        files, breadcrumbs, next_token = client.browse_files(
            folder_id=target_folder,
            search_query=q,
            page_token=page_token,
            page_size=page_size,
            include_folders=include_folders,
            credentials=creds,
        )

        # Annotate with already-ingested status for this user
        drive_ids = [f.id for f in files if not f.is_folder]
        status_map: Dict[str, str] = {}
        if drive_ids:
            existing_rows = (
                db.query(DocumentRecord.drive_file_id, DocumentRecord.status)
                .filter(
                    DocumentRecord.owner_id == current_user.id,
                    DocumentRecord.drive_file_id.in_(drive_ids),
                    DocumentRecord.is_deleted.is_(False),
                )
                .all()
            )
            status_map = {dfid: st for dfid, st in existing_rows if dfid}
        for f in files:
            if f.id in status_map:
                f.ingested_status = status_map[f.id]

        return GoogleDriveListResponse(
            folder_id=target_folder,
            breadcrumbs=breadcrumbs,
            total_files=len(files),
            files=files,
            next_page_token=next_token,
            search_query=q,
            connected_account_email=drive_row.service_email,
            mode="mock" if client.mock_mode else "live",
        )
    except GoogleDriveConnectorError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list Google Drive files: {str(e)}",
        ) from e


def _sync_single_drive_file(
    db: Session,
    owner_id: str,
    workspace_id: str,
    drive_file_id: str,
    drive_modified_time: Optional[str],
    strategy: ChunkingStrategy,
    chunk_size: int,
    chunk_overlap: int,
    client: GoogleDriveClient,
    credentials: Any,
    ingestion: IngestionPipeline,
    embedder: FastEmbedBGEProvider,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
    unified_job_id: Optional[str] = None,
    file_index: int = 0,
    files_total: int = 1,
    prior_chunks: int = 0,
) -> GoogleDriveImportResult:
    from app.services.ingestion_progress import publish_document_progress

    progress_doc_id = f"gdrive:{drive_file_id}"
    scope_key = f"user:{owner_id}"
    owns_unified_job = False
    resolved_unified_job_id = unified_job_id
    embedding_model_name = getattr(embedder, "model_name", None) or get_settings().EMBEDDING_MODEL_NAME
    if resolved_unified_job_id is None:
        u_job = create_ingestion_job(
            owner_id=owner_id,
            workspace_id=workspace_id,
            source_type="google_drive",
            source_name=drive_file_id,
            source_ref_id=drive_file_id,
            chunking_strategy=strategy,
            embedding_model=embedding_model_name,
            files_total=1,
            message="Downloading from Google Drive...",
            status="running",
            current_stage="receiving",
            is_indeterminate=True,
        )
        resolved_unified_job_id = u_job["id"]
        owns_unified_job = True

    def _on_drive_download_progress(loaded: int, total: Optional[int], fname: str) -> None:
        pct = int(round((max(0, loaded) / total) * 100)) if (total and total > 0) else None
        publish_document_progress(
            scope_key=scope_key,
            document_id=progress_doc_id,
            filename=fname or drive_file_id,
            user_id=owner_id,
            workspace_id=workspace_id,
            phase="upload",
            status="uploading",
            stage="downloading",
            progress=pct,
            loaded_bytes=loaded,
            total_bytes=total,
            message=(
                f"Downloading from Google Drive ({pct}%)..."
                if pct is not None
                else "Downloading from Google Drive..."
            ),
        )
        update_ingestion_job(
            resolved_unified_job_id,
            stage="receiving",
            stage_fraction=((file_index + (pct / 100.0)) / max(1, files_total)) if pct is not None else None,
            is_indeterminate=(pct is None),
            loaded_bytes=loaded,
            total_bytes=total,
            message=(
                f"Downloading {fname or drive_file_id} ({pct}%)..."
                if pct is not None
                else f"Downloading {fname or drive_file_id}..."
            ),
        )

    try:
        try:
            filename, file_bytes = client.download_file(
                file_id=drive_file_id,
                credentials=credentials,
                progress_callback=_on_drive_download_progress,
            )
        except TypeError:
            # Backward-compatibility with test doubles that omit progress_callback
            filename, file_bytes = client.download_file(file_id=drive_file_id, credentials=credentials)
        new_sha = hashlib.sha256(file_bytes).hexdigest()

        existing = (
            db.query(DocumentRecord)
            .filter(
                DocumentRecord.owner_id == owner_id,
                DocumentRecord.workspace_id == workspace_id,
                DocumentRecord.drive_file_id == drive_file_id,
                DocumentRecord.is_deleted.is_(False),
            )
            .first()
        )
        if existing and existing.status == "completed" and existing.sha256_hash == new_sha:
            if drive_modified_time and existing.drive_modified_time != drive_modified_time:
                existing.drive_modified_time = drive_modified_time
                db.commit()
            if owns_unified_job:
                update_ingestion_job(
                    resolved_unified_job_id,
                    status="completed",
                    stage="completed",
                    files_processed=1,
                    files_skipped=1,
                    total_chunks=int(existing.chunk_count or 0),
                    message=f"'{filename}' is unchanged since last sync.",
                    item_update={"key": drive_file_id, "name": filename, "status": "skipped", "document_id": existing.id, "chunks": int(existing.chunk_count or 0)},
                    force=True,
                )
            return GoogleDriveImportResult(
                file_id=drive_file_id,
                filename=filename,
                status="skipped",
                error_message="Unchanged since last sync (SHA-256 matched).",
            )

        if existing:
            existing.filename = filename
            existing.sha256_hash = new_sha
            existing.file_size_bytes = len(file_bytes)
            existing.drive_modified_time = drive_modified_time
            existing.chunking_strategy = strategy
            existing.chunk_size = chunk_size
            existing.chunk_overlap = chunk_overlap
            existing.storage_path = save_raw_file(owner_id, existing.id, filename, file_bytes)
            existing.status = "queued"
            existing.error_details = None
            db.commit()
            doc_id = existing.id
        else:
            row = create_pending_document_record(
                db=db,
                owner_id=owner_id,
                workspace_id=workspace_id,
                filename=filename,
                file_bytes=file_bytes,
                mime_type=None,
                source="google_drive",
                chunking_strategy=strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                drive_file_id=drive_file_id,
                drive_modified_time=drive_modified_time,
            )
            doc_id = row.id

        publish_document_progress(
            scope_key=scope_key,
            document_id=progress_doc_id,
            filename=filename,
            user_id=owner_id,
            workspace_id=workspace_id,
            phase="upload",
            status="upload_completed",
            stage="document_received",
            progress=100,
            loaded_bytes=len(file_bytes),
            total_bytes=len(file_bytes),
            message="Download completed. Starting ingestion...",
        )
        publish_document_progress(
            scope_key=scope_key,
            document_id=doc_id,
            filename=filename,
            user_id=owner_id,
            workspace_id=workspace_id,
            phase="ingestion",
            status="queued",
            stage="document_received",
            progress=5,
            message="Document received on server.",
        )

        def _drive_hook(evt: Dict[str, Any]) -> None:
            st = evt.get("stage") or "extraction"
            if st in ("completed", "failed", "cancelled") and not owns_unified_job:
                return
            frac = float(evt.get("fraction") or 0.5)
            agg_frac = frac if owns_unified_job else (file_index + frac) / max(1, files_total)
            file_chunks = int(evt.get("total_chunks") or 0)
            file_emb = int(evt.get("embeddings_generated") or 0)
            file_vec = int(evt.get("indexed_vectors") or 0)
            update_ingestion_job(
                resolved_unified_job_id,
                stage=st,
                stage_fraction=agg_frac,
                is_indeterminate=False,
                document_id=doc_id,
                message=(
                    f"{filename}: {evt.get('message') or st}"
                    if not owns_unified_job
                    else evt.get("message")
                ),
                pages_processed=evt.get("pages_processed"),
                total_pages=evt.get("total_pages"),
                total_chunks=prior_chunks + file_chunks,
                embeddings_generated=prior_chunks + file_emb,
                embedding_batch=int(evt.get("embedding_batch") or 0),
                total_embedding_batches=int(evt.get("total_embedding_batches") or 0),
                indexed_vectors=prior_chunks + file_vec,
                total_vectors=prior_chunks + file_chunks,
                item_update={"key": drive_file_id, "name": filename, "status": "processing", "stage": st, "document_id": doc_id},
            )

        resp, err = process_document_lifecycle(
            doc_id=doc_id,
            file_bytes=file_bytes,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            progress_hook=_drive_hook,
        )
        if err or not resp:
            if owns_unified_job:
                update_ingestion_job(
                    resolved_unified_job_id,
                    status="failed",
                    files_processed=1,
                    files_failed=1,
                    error_message=err or "Processing failed.",
                    item_update={"key": drive_file_id, "name": filename, "status": "failed", "document_id": doc_id, "error": err or "Processing failed."},
                    force=True,
                )
            publish_document_progress(
                scope_key=scope_key,
                document_id=progress_doc_id,
                filename=filename,
                user_id=owner_id,
                workspace_id=workspace_id,
                phase="ingestion",
                status="failed",
                stage="failed",
                progress=0,
                message=err or "Processing failed.",
                error_details=err or "Processing failed.",
            )
            return GoogleDriveImportResult(
                file_id=drive_file_id,
                filename=filename,
                status="error",
                error_message=err or "Processing failed.",
            )
        if owns_unified_job:
            update_ingestion_job(
                resolved_unified_job_id,
                status="completed",
                stage="completed",
                document_id=doc_id,
                files_processed=1,
                files_succeeded=1,
                total_chunks=resp.total_chunks,
                embeddings_generated=resp.total_chunks,
                indexed_vectors=resp.indexed_chunks,
                total_vectors=resp.total_chunks,
                message=f"Imported '{filename}' ({resp.total_chunks} chunks).",
                item_update={"key": drive_file_id, "name": filename, "status": "completed", "document_id": doc_id, "chunks": resp.total_chunks},
                force=True,
            )
        publish_document_progress(
            scope_key=scope_key,
            document_id=progress_doc_id,
            filename=filename,
            user_id=owner_id,
            workspace_id=workspace_id,
            phase="ingestion",
            status="completed",
            stage="completed",
            progress=100,
            total_chunks=resp.total_chunks,
            processed_chunks=resp.total_chunks,
            message="Successfully indexed and ready for search.",
        )
        return GoogleDriveImportResult(
            file_id=drive_file_id,
            filename=filename,
            status="success",
            ingestion=resp,
        )
    except Exception as e:
        if owns_unified_job:
            update_ingestion_job(
                resolved_unified_job_id,
                status="failed",
                files_processed=1,
                files_failed=1,
                error_message=str(e),
                item_update={"key": drive_file_id, "name": drive_file_id, "status": "failed", "error": str(e)},
                force=True,
            )
        publish_document_progress(
            scope_key=scope_key,
            document_id=progress_doc_id,
            filename=drive_file_id,
            user_id=owner_id,
            workspace_id=workspace_id,
            phase="upload",
            status="failed",
            stage="failed",
            progress=0,
            message=str(e),
            error_details=str(e),
        )
        return GoogleDriveImportResult(
            file_id=drive_file_id,
            filename=drive_file_id,
            status="error",
            error_message=str(e),
        )


def _aggregate_batch_response(results: List[GoogleDriveImportResult]) -> GoogleDriveBatchImportResponse:
    succeeded = sum(1 for r in results if r.status in ("success", "skipped"))
    failed = sum(1 for r in results if r.status == "error")
    total_chunks = sum(r.ingestion.total_chunks for r in results if r.ingestion is not None)
    return GoogleDriveBatchImportResponse(
        total_requested=len(results),
        successful_imports=succeeded,
        failed_imports=failed,
        results=results,
        total_chunks_created=total_chunks,
    )


@router.post("/sync", response_model=GoogleDriveBatchImportResponse, summary="Incremental & delta sync from Google Drive")
async def sync_google_drive(
    request: DriveSyncRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> GoogleDriveBatchImportResponse:
    settings = get_settings()
    drive_row = _get_or_create_drive_record(db, current_user.id)
    fallback_folder = settings.GOOGLE_DRIVE_FOLDER_ID if drive_row.auth_mode == "service_account" else ""
    target_folder = (
        extract_drive_folder_id(request.folder_id) if request.folder_id is not None else drive_row.folder_id
    ) or fallback_folder or ""
    target_ws = request.workspace_id or drive_row.workspace_id
    ws_id = resolve_user_workspace(
        db, current_user.id, target_ws, strict=bool(request.workspace_id)
    )
    eff_chunk_size = request.chunk_size or settings.DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = request.chunk_overlap if request.chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP

    drive_row.last_sync_status = "scanning"
    drive_row.last_error = None
    db.commit()

    try:
        creds = _resolve_creds_for_user(db, client, drive_row)
    except GoogleDriveConnectorError as e:
        drive_row.last_sync_status = "failed"
        drive_row.last_error = e.message
        db.commit()
        raise HTTPException(status_code=e.status_code, detail=e.message) from e

    drive_row.last_sync_status = "discovering_files"
    db.commit()

    existing_drive_docs = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.workspace_id == ws_id,
            DocumentRecord.source == "google_drive",
            DocumentRecord.is_deleted.is_(False),
        )
        .all()
    )
    existing_by_drive_id = {d.drive_file_id: d for d in existing_drive_docs if d.drive_file_id}

    try:
        use_changes_api = (
            not client.mock_mode
            and not request.full_resync
            and not target_folder
            and bool(drive_row.drive_changes_page_token)
            and bool(existing_drive_docs)
        )

        files_to_process = []
        removed_ids: set[str] = set()
        new_changes_token = drive_row.drive_changes_page_token

        if use_changes_api and drive_row.drive_changes_page_token:
            changes, new_changes_token = client.list_changes(
                page_token=drive_row.drive_changes_page_token,
                credentials=creds,
            )
            for ch in changes:
                fid = ch.get("fileId")
                fobj = ch.get("file") or {}
                if ch.get("removed") or fobj.get("trashed"):
                    if fid:
                        removed_ids.add(fid)
                    continue
                if fobj and fobj.get("mimeType") != FOLDER_MIME_TYPE:
                    files_to_process.append(_to_drive_file(fobj))
        else:
            if hasattr(client, "list_files_paginated"):
                files_to_process, listing_truncated = client.list_files_paginated(
                    folder_id=target_folder or "root",
                    recursive=True,
                    credentials=creds,
                )
            else:
                files_to_process = client.list_files(folder_id=target_folder or "root", recursive=True, credentials=creds)
                listing_truncated = False
            if listing_truncated:
                # Never treat unvisited Drive files past the pagination cap as deleted.
                logger.warning(
                    "Google Drive listing reached max_items cap for user '%s'; skipping remote deletion reconciliation.",
                    current_user.id,
                )
            else:
                remote_ids = {f.id for f in files_to_process}
                for dfid in existing_by_drive_id:
                    if dfid not in remote_ids:
                        removed_ids.add(dfid)
                if not client.mock_mode:
                    new_changes_token = client.get_changes_start_token(credentials=creds) or new_changes_token
    except GoogleDriveConnectorError as e:
        drive_row.last_sync_status = "failed"
        drive_row.last_error = e.message
        db.commit()
        raise HTTPException(status_code=e.status_code, detail=e.message) from e

    for dfid in removed_ids:
        doc = existing_by_drive_id.get(dfid)
        if doc and not doc.is_deleted:
            try:
                purge_document_vectors_and_chunks(
                    db=db,
                    doc_id=doc.id,
                    owner_id=current_user.id,
                    vector_store=vector_store,
                    bm25_index=bm25_index,
                    strict=False,
                )
            except Exception as exc:
                logger.warning("Failed purging removed Drive doc '%s': %s", doc.id, exc)
            if doc.storage_path:
                delete_stored_file(doc.storage_path)
            doc.is_deleted = True
            doc.status = "deleted"
            doc.current_stage = "deleted"
            doc.error_details = "Remote file removed or trashed in Google Drive."

    drive_row.last_sync_status = "downloading"
    drive_row.discovered_count = len(files_to_process)
    db.commit()

    results: List[GoogleDriveImportResult] = []
    if files_to_process:
        drive_row.last_sync_status = "processing"
        db.commit()

    sync_job = create_ingestion_job(
        owner_id=current_user.id,
        workspace_id=ws_id,
        source_type="google_drive",
        source_name=f"Google Drive Sync ({len(files_to_process)} files)",
        source_ref_id=target_folder or "root",
        chunking_strategy=request.strategy,
        embedding_model=getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME,
        files_total=len(files_to_process),
        message=f"Discovered {len(files_to_process)} Drive file(s).",
        status="running",
        current_stage="receiving",
    )
    sync_job_id = sync_job["id"]
    running_chunks = 0
    sync_cancelled = False

    for file_idx, f in enumerate(files_to_process):
        if is_job_cancel_requested(sync_job_id):
            sync_cancelled = True
            break
        if not f.is_supported:
            results.append(
                GoogleDriveImportResult(
                    file_id=f.id,
                    filename=f.name,
                    status="skipped",
                    error_message="Unsupported file type",
                )
            )
            update_ingestion_job(
                sync_job_id,
                files_processed=file_idx + 1,
                files_skipped=sum(1 for r in results if r.status == "skipped"),
                item_update={"key": f.id, "name": f.name, "status": "skipped", "error": "Unsupported file type"},
            )
            continue

        existing_doc = existing_by_drive_id.get(f.id)
        if (
            existing_doc
            and existing_doc.status == "completed"
            and f.modified_time
            and existing_doc.drive_modified_time == f.modified_time
        ):
            results.append(
                GoogleDriveImportResult(
                    file_id=f.id,
                    filename=f.name,
                    status="skipped",
                    error_message="Unchanged timestamp since last sync.",
                )
            )
            update_ingestion_job(
                sync_job_id,
                files_processed=file_idx + 1,
                files_skipped=sum(1 for r in results if r.status == "skipped"),
                item_update={"key": f.id, "name": f.name, "status": "skipped", "chunks": int(existing_doc.chunk_count or 0)},
            )
            continue

        drive_row.last_sync_status = "indexing"
        res_item = _sync_single_drive_file(
            db=db,
            owner_id=current_user.id,
            workspace_id=ws_id,
            drive_file_id=f.id,
            drive_modified_time=f.modified_time,
            strategy=request.strategy,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_chunk_overlap,
            client=client,
            credentials=creds,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            unified_job_id=sync_job_id,
            file_index=file_idx,
            files_total=max(1, len(files_to_process)),
            prior_chunks=running_chunks,
        )
        results.append(res_item)
        if res_item.ingestion is not None:
            running_chunks += int(res_item.ingestion.total_chunks or 0)
        update_ingestion_job(
            sync_job_id,
            files_processed=file_idx + 1,
            files_succeeded=sum(1 for r in results if r.status == "success"),
            files_skipped=sum(1 for r in results if r.status == "skipped"),
            files_failed=sum(1 for r in results if r.status == "error"),
            total_chunks=running_chunks,
            embeddings_generated=running_chunks,
            indexed_vectors=running_chunks,
            total_vectors=running_chunks,
            item_update={
                "key": f.id,
                "name": res_item.filename or f.name,
                "status": "completed" if res_item.status == "success" else ("skipped" if res_item.status == "skipped" else "failed"),
                "chunks": int(res_item.ingestion.total_chunks or 0) if res_item.ingestion else 0,
                "error": res_item.error_message,
            },
        )

    batch = _aggregate_batch_response(results)
    imported_count = sum(1 for r in results if r.status == "success")
    skipped_count = sum(1 for r in results if r.status == "skipped")
    failed_count = sum(1 for r in results if r.status == "error")

    final_sync_status = (
        "cancelled"
        if sync_cancelled
        else ("failed" if failed_count > 0 and imported_count == 0 and skipped_count == 0 else ("partially_completed" if failed_count > 0 else "completed"))
    )
    update_ingestion_job(
        sync_job_id,
        status=final_sync_status,
        stage="cancelled" if sync_cancelled else "finalizing",
        files_processed=len(results),
        files_succeeded=imported_count,
        files_skipped=skipped_count,
        files_failed=failed_count,
        total_chunks=batch.total_chunks_created,
        embeddings_generated=batch.total_chunks_created,
        indexed_vectors=batch.total_chunks_created,
        total_vectors=batch.total_chunks_created,
        message=(
            f"Sync cancelled ({imported_count} indexed, {skipped_count} skipped)."
            if sync_cancelled
            else f"Synced {imported_count} indexed, {skipped_count} unchanged, {failed_count} failed ({batch.total_chunks_created} chunks)."
        ),
        force=True,
    )

    if failed_count > 0 and imported_count == 0 and skipped_count == 0:
        drive_row.last_sync_status = "failed"
    elif failed_count > 0:
        drive_row.last_sync_status = "partially_completed"
    else:
        drive_row.last_sync_status = "completed"

    drive_row.last_sync_at = datetime.now(timezone.utc)
    drive_row.discovered_count = len(files_to_process)
    drive_row.indexed_count = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.source == "google_drive",
            DocumentRecord.status == "completed",
            DocumentRecord.is_deleted.is_(False),
        )
        .count()
        if client.mock_mode is False
        else batch.successful_imports
    )
    drive_row.skipped_count = skipped_count
    drive_row.failed_count = failed_count
    drive_row.drive_changes_page_token = new_changes_token
    drive_row.last_error = (
        next((r.error_message for r in results if r.status == "error"), None) if failed_count > 0 else None
    )

    record_audit_event(
        db,
        action="gdrive.sync",
        resource_type="connector",
        user_id=current_user.id,
        details={
            "folder_id": target_folder or "root",
            "discovered": len(files_to_process),
            "imported": imported_count,
            "skipped": skipped_count,
            "failed": failed_count,
        },
    )
    db.commit()
    return batch


@router.post("/import", response_model=GoogleDriveImportResult, summary="Import single Google Drive file")
async def import_drive_file(
    request: GoogleDriveImportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> GoogleDriveImportResult:
    settings = get_settings()
    drive_row = _get_or_create_drive_record(db, current_user.id)
    try:
        creds = _resolve_creds_for_user(db, client, drive_row)
    except GoogleDriveConnectorError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e

    ws_id = resolve_user_workspace(db, current_user.id, None)
    modified_time: Optional[str] = None
    try:
        meta = client.get_file_metadata(request.file_id, credentials=creds)
        modified_time = meta.modified_time
    except Exception:
        pass

    res = _sync_single_drive_file(
        db=db,
        owner_id=current_user.id,
        workspace_id=ws_id,
        drive_file_id=request.file_id,
        drive_modified_time=modified_time,
        strategy=request.strategy,
        chunk_size=request.chunk_size or settings.DEFAULT_CHUNK_SIZE,
        chunk_overlap=request.chunk_overlap if request.chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP,
        client=client,
        credentials=creds,
        ingestion=ingestion,
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )
    if res.status == "error":
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=res.error_message or "Import failed.")
    return res


@router.post("/batch-import", response_model=GoogleDriveBatchImportResponse, summary="Batch import Drive files (Picker or Browser)")
async def batch_import_drive_files(
    request: GoogleDriveBatchImportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    client: GoogleDriveClient = Depends(get_google_drive_client),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> GoogleDriveBatchImportResponse:
    settings = get_settings()
    drive_row = _get_or_create_drive_record(db, current_user.id)
    try:
        creds = _resolve_creds_for_user(db, client, drive_row)
    except GoogleDriveConnectorError as e:
        raise HTTPException(status_code=e.status_code, detail=e.message) from e

    ws_id = resolve_user_workspace(
        db, current_user.id, request.workspace_id, strict=bool(request.workspace_id)
    )
    eff_chunk_size = request.chunk_size or settings.DEFAULT_CHUNK_SIZE
    eff_chunk_overlap = request.chunk_overlap if request.chunk_overlap is not None else settings.DEFAULT_CHUNK_OVERLAP

    if request.file_ids:
        target_ids = request.file_ids
        mod_map: Dict[str, Optional[str]] = {}
    else:
        files = client.list_files(folder_id=request.folder_id or "root", credentials=creds)
        target_ids = [f.id for f in files if f.is_supported]
        mod_map = {f.id: f.modified_time for f in files}

    batch_job = create_ingestion_job(
        owner_id=current_user.id,
        workspace_id=ws_id,
        source_type="google_drive",
        source_name=f"Google Drive Import ({len(target_ids)} files)",
        source_ref_id=request.folder_id or "batch",
        chunking_strategy=request.strategy,
        embedding_model=getattr(embedder, "model_name", None) or settings.EMBEDDING_MODEL_NAME,
        files_total=len(target_ids),
        message=f"Importing {len(target_ids)} Google Drive file(s)...",
        status="running",
        current_stage="receiving",
    )
    batch_job_id = batch_job["id"]
    batch_chunks = 0
    batch_cancelled = False

    results: List[GoogleDriveImportResult] = []
    for idx, fid in enumerate(target_ids):
        if is_job_cancel_requested(batch_job_id):
            batch_cancelled = True
            break
        res_item = _sync_single_drive_file(
            db=db,
            owner_id=current_user.id,
            workspace_id=ws_id,
            drive_file_id=fid,
            drive_modified_time=mod_map.get(fid),
            strategy=request.strategy,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_chunk_overlap,
            client=client,
            credentials=creds,
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            unified_job_id=batch_job_id,
            file_index=idx,
            files_total=max(1, len(target_ids)),
            prior_chunks=batch_chunks,
        )
        results.append(res_item)
        if res_item.ingestion is not None:
            batch_chunks += int(res_item.ingestion.total_chunks or 0)
        update_ingestion_job(
            batch_job_id,
            files_processed=idx + 1,
            files_succeeded=sum(1 for r in results if r.status == "success"),
            files_skipped=sum(1 for r in results if r.status == "skipped"),
            files_failed=sum(1 for r in results if r.status == "error"),
            total_chunks=batch_chunks,
            embeddings_generated=batch_chunks,
            indexed_vectors=batch_chunks,
            total_vectors=batch_chunks,
            item_update={
                "key": fid,
                "name": res_item.filename or fid,
                "status": "completed" if res_item.status == "success" else ("skipped" if res_item.status == "skipped" else "failed"),
                "chunks": int(res_item.ingestion.total_chunks or 0) if res_item.ingestion else 0,
                "error": res_item.error_message,
            },
        )

    batch = _aggregate_batch_response(results)
    final_batch_status = (
        "cancelled"
        if batch_cancelled
        else ("completed" if batch.failed_imports == 0 else ("partially_completed" if batch.successful_imports > 0 else "failed"))
    )
    update_ingestion_job(
        batch_job_id,
        status=final_batch_status,
        stage="cancelled" if batch_cancelled else "finalizing",
        files_processed=len(results),
        files_succeeded=sum(1 for r in results if r.status == "success"),
        files_skipped=sum(1 for r in results if r.status == "skipped"),
        files_failed=batch.failed_imports,
        total_chunks=batch.total_chunks_created,
        embeddings_generated=batch.total_chunks_created,
        indexed_vectors=batch.total_chunks_created,
        total_vectors=batch.total_chunks_created,
        message=f"Imported {batch.successful_imports}/{batch.total_requested} Drive file(s) ({batch.total_chunks_created} chunks).",
        force=True,
    )
    drive_row.discovered_count = len(target_ids)
    drive_row.indexed_count = (
        db.query(DocumentRecord)
        .filter(
            DocumentRecord.owner_id == current_user.id,
            DocumentRecord.source == "google_drive",
            DocumentRecord.status == "completed",
            DocumentRecord.is_deleted.is_(False),
        )
        .count()
    )
    drive_row.last_sync_at = datetime.now(timezone.utc)
    drive_row.last_sync_status = "completed" if batch.failed_imports == 0 else "partially_completed"
    db.commit()
    return batch
