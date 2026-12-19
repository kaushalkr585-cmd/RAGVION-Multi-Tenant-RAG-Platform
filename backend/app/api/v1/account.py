"""Database-backed Account Profile, Theme/RAG Preferences, Avatar Management, Drive Session & Account Deletion."""

from datetime import datetime, timezone
import hashlib
import mimetypes
from pathlib import Path
import re
import time
from typing import Optional
import uuid
from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
import httpx
from sqlalchemy.orm import Session

from app.api.deps import get_bm25_index, get_vector_store
from app.core.config import get_settings
from app.core.security import clear_auth_cookies, get_current_user, record_audit_event
from app.db.database import get_db
from app.db.models import DocumentRecord, DriveIntegrationRecord, User, UserPreference, UserSession
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.services.document_ingestion import delete_stored_file
from app.schemas.account import (
    DeleteAccountResponse,
    GoogleDriveConnectRequest,
    GoogleDriveConnectionState,
    RagvionPreferences,
    UserAccountState,
)

router = APIRouter(prefix="/account", tags=["Account & Settings"])

AVATARS_DIR = Path(__file__).resolve().parents[3] / "data" / "avatars"
MAX_AVATAR_BYTES = 5 * 1024 * 1024  # 5 MB
_ALLOWED_AVATAR_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _detect_image_extension(data: bytes, content_type: Optional[str]) -> Optional[str]:
    """Validate image magic bytes and return safe file extension."""
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if content_type and content_type.lower() in _ALLOWED_AVATAR_TYPES:
        return None
    return None


def _cleanup_local_avatars(user_id: str) -> None:
    """Remove any previously persisted local avatar files for a user."""
    if not AVATARS_DIR.exists():
        return
    for old_file in AVATARS_DIR.glob(f"{user_id}_*"):
        try:
            if old_file.is_file():
                old_file.unlink()
        except OSError:
            pass


def _cloudinary_signature(params: dict[str, str], api_secret: str) -> str:
    sorted_pairs = "&".join(f"{k}={params[k]}" for k in sorted(params))
    # Cloudinary's signature protocol requires SHA-1; this is not used as a
    # security primitive for application data.
    return hashlib.sha1(
        f"{sorted_pairs}{api_secret}".encode("utf-8"), usedforsecurity=False
    ).hexdigest()


async def _upload_to_cloudinary(
    user_id: str, data: bytes, content_type: str, ext: str
) -> Optional[str]:
    """Upload user avatar to Cloudinary when credentials are configured."""
    settings = get_settings()
    if not (
        settings.CLOUDINARY_CLOUD_NAME
        and settings.CLOUDINARY_API_KEY
        and settings.CLOUDINARY_API_SECRET
    ):
        return None

    timestamp = str(int(time.time()))
    public_id = f"ragvion/avatars/{user_id}"
    sign_params = {
        "invalidate": "true",
        "overwrite": "true",
        "public_id": public_id,
        "timestamp": timestamp,
    }
    signature = _cloudinary_signature(sign_params, settings.CLOUDINARY_API_SECRET)
    url = f"https://api.cloudinary.com/v1_1/{settings.CLOUDINARY_CLOUD_NAME}/image/upload"

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                data={
                    **sign_params,
                    "api_key": settings.CLOUDINARY_API_KEY,
                    "signature": signature,
                },
                files={"file": (f"{user_id}{ext}", data, content_type)},
            )
        if resp.status_code == 200:
            payload = resp.json()
            secure_url = payload.get("secure_url")
            if isinstance(secure_url, str) and len(secure_url) <= 512:
                return secure_url
    except Exception:
        return None
    return None


async def _destroy_cloudinary_avatar(user_id: str, current_url: Optional[str]) -> None:
    """Best-effort removal of Cloudinary-hosted avatar on delete."""
    settings = get_settings()
    if not (
        current_url
        and "res.cloudinary.com" in current_url
        and settings.CLOUDINARY_CLOUD_NAME
        and settings.CLOUDINARY_API_KEY
        and settings.CLOUDINARY_API_SECRET
    ):
        return

    timestamp = str(int(time.time()))
    public_id = f"ragvion/avatars/{user_id}"
    sign_params = {
        "invalidate": "true",
        "public_id": public_id,
        "timestamp": timestamp,
    }
    signature = _cloudinary_signature(sign_params, settings.CLOUDINARY_API_SECRET)
    url = f"https://api.cloudinary.com/v1_1/{settings.CLOUDINARY_CLOUD_NAME}/image/destroy"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            await client.post(
                url,
                data={
                    **sign_params,
                    "api_key": settings.CLOUDINARY_API_KEY,
                    "signature": signature,
                },
            )
    except Exception:
        pass


def _build_account_state(user: User, db: Session) -> UserAccountState:
    settings = get_settings()
    prefs_row = db.query(UserPreference).filter(UserPreference.user_id == user.id).first()
    if not prefs_row:
        prefs_row = UserPreference(user_id=user.id)
        db.add(prefs_row)
        db.commit()
        db.refresh(prefs_row)

    drive_row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == user.id).first()
    if not drive_row:
        drive_row = DriveIntegrationRecord(
            owner_id=user.id,
            connected=False,
            auth_mode="oauth",
            folder_id="",
            last_sync_status="idle",
        )
        db.add(drive_row)
        db.commit()
        db.refresh(drive_row)

    raw_accent = getattr(prefs_row, "accent_color", None)
    accent_val = (
        str(raw_accent).strip().upper()
        if isinstance(raw_accent, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", raw_accent.strip())
        else "#F1F1F1"
    )
    prefs = RagvionPreferences(
        theme=prefs_row.theme if prefs_row.theme in ("light", "dark") else "light",
        accent_color=accent_val,
        default_retrieval_strategy=prefs_row.default_retrieval_strategy,
        default_query_mode=prefs_row.default_query_mode,
        default_chunking_strategy=prefs_row.default_chunking_strategy,
        default_chunk_size=prefs_row.default_chunk_size,
        default_top_k=prefs_row.default_top_k,
        knowledge_mode=(
            getattr(prefs_row, "knowledge_mode", None)
            if getattr(prefs_row, "knowledge_mode", None)
            in ("strict_document", "hybrid_knowledge", "general_ai")
            else "hybrid_knowledge"
        ),
        enable_guardrails=prefs_row.enable_guardrails,
        mask_pii_in_traces=prefs_row.mask_pii_in_traces,
        enable_streaming=prefs_row.enable_streaming,
        participate_ab_tests=prefs_row.participate_ab_tests,
    )

    scopes_list = [s for s in (drive_row.granted_scopes or "").split() if s]
    picker_key = settings.GOOGLE_PICKER_API_KEY or settings.GOOGLE_API_KEY
    has_oauth_tokens = bool(drive_row.encrypted_access_token or drive_row.encrypted_refresh_token)
    has_drive_scope = any(s.startswith("https://www.googleapis.com/auth/drive") for s in scopes_list)
    missing_drive_scope = bool(
        not settings.GOOGLE_DRIVE_MOCK_MODE
        and drive_row.auth_mode != "service_account"
        and has_oauth_tokens
        and not has_drive_scope
    )
    is_drive_connected = bool(
        drive_row.connected
        and not drive_row.token_revoked
        and (
            settings.GOOGLE_DRIVE_MOCK_MODE
            or (has_oauth_tokens and not missing_drive_scope)
            or drive_row.auth_mode == "service_account"
        )
    )
    drive_state = GoogleDriveConnectionState(
        connected=is_drive_connected,
        account_email=drive_row.service_email,
        account_name=drive_row.google_user_name,
        avatar_url=drive_row.google_avatar_url,
        folder_id=drive_row.folder_id or (settings.GOOGLE_DRIVE_FOLDER_ID if drive_row.auth_mode == "service_account" else ""),
        mode="mock" if settings.GOOGLE_DRIVE_MOCK_MODE else "live",
        granted_scopes=scopes_list,
        picker_configured=bool(picker_key and settings.GOOGLE_CLIENT_ID),
        needs_reauth=bool(drive_row.token_revoked or missing_drive_scope),
        sync_status=drive_row.last_sync_status,
        last_sync_at=drive_row.last_sync_at.isoformat() if drive_row.last_sync_at else None,
        discovered_count=drive_row.discovered_count,
        indexed_count=drive_row.indexed_count,
        skipped_count=drive_row.skipped_count,
        failed_count=drive_row.failed_count,
        last_error=drive_row.last_error,
        connected_at=drive_row.connected_at.isoformat() if drive_row.connected_at else None,
    )

    provider = user.auth_provider if user.auth_provider in ("google_oauth", "email", "guest") else "email"
    return UserAccountState(
        signed_in=True,
        user_id=user.id,
        name=user.name,
        email=user.email,
        auth_provider=provider,
        avatar_url=user.avatar_url,
        google_drive=drive_state,
        preferences=prefs,
        updated_at=user.updated_at.isoformat() if user.updated_at else datetime.now(timezone.utc).isoformat(),
    )


@router.get("/profile", response_model=UserAccountState, summary="Get active account & settings")
async def get_account_profile(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserAccountState:
    return _build_account_state(current_user, db)


@router.post("/gdrive/connect", response_model=UserAccountState, summary="Connect / configure Google Drive folder")
async def connect_google_drive(
    payload: GoogleDriveConnectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserAccountState:
    drive_row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == current_user.id).first()
    if not drive_row:
        drive_row = DriveIntegrationRecord(owner_id=current_user.id)
        db.add(drive_row)
    drive_row.connected = True
    drive_row.service_email = payload.account_email
    drive_row.folder_id = payload.folder_id or get_settings().GOOGLE_DRIVE_FOLDER_ID or ""
    drive_row.last_sync_status = "connected"
    record_audit_event(
        db,
        action="gdrive.connect",
        resource_type="connector",
        user_id=current_user.id,
        details={"folder_id": drive_row.folder_id},
    )
    db.commit()
    return _build_account_state(current_user, db)


@router.post("/gdrive/disconnect", response_model=UserAccountState, summary="Disconnect Google Drive & wipe tokens")
async def disconnect_google_drive(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserAccountState:
    drive_row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == current_user.id).first()
    if drive_row:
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
            action="gdrive.disconnect",
            resource_type="connector",
            user_id=current_user.id,
        )
        db.commit()
    return _build_account_state(current_user, db)


@router.put("/preferences", response_model=UserAccountState, summary="Save Ragvion & theme preferences")
async def update_preferences(
    prefs: RagvionPreferences,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserAccountState:
    prefs_row = db.query(UserPreference).filter(UserPreference.user_id == current_user.id).first()
    if not prefs_row:
        prefs_row = UserPreference(user_id=current_user.id)
        db.add(prefs_row)

    prefs_row.theme = prefs.theme
    prefs_row.accent_color = prefs.accent_color
    prefs_row.default_retrieval_strategy = prefs.default_retrieval_strategy
    prefs_row.default_query_mode = prefs.default_query_mode
    prefs_row.default_chunking_strategy = prefs.default_chunking_strategy
    prefs_row.default_chunk_size = prefs.default_chunk_size
    prefs_row.default_top_k = prefs.default_top_k
    prefs_row.knowledge_mode = prefs.knowledge_mode
    prefs_row.enable_guardrails = prefs.enable_guardrails
    prefs_row.mask_pii_in_traces = prefs.mask_pii_in_traces
    prefs_row.enable_streaming = prefs.enable_streaming
    prefs_row.participate_ab_tests = prefs.participate_ab_tests
    db.commit()
    return _build_account_state(current_user, db)


@router.post("/avatar", response_model=UserAccountState, summary="Upload or update user profile picture")
async def upload_user_avatar(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserAccountState:
    buf = bytearray()
    while True:
        chunk = await file.read(256 * 1024)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > MAX_AVATAR_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Profile picture must be 5 MB or smaller.",
            )
    data = bytes(buf)
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )

    ext = _detect_image_extension(data, file.content_type)
    if not ext:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image format. Please upload a PNG, JPEG, WebP, or GIF image.",
        )

    content_type = file.content_type or mimetypes.types_map.get(ext, "image/png")
    settings = get_settings()

    uploaded_url = await _upload_to_cloudinary(current_user.id, data, content_type, ext)
    if uploaded_url:
        _cleanup_local_avatars(current_user.id)
        new_avatar_url = uploaded_url
    else:
        AVATARS_DIR.mkdir(parents=True, exist_ok=True)
        _cleanup_local_avatars(current_user.id)
        filename = f"{current_user.id}_{uuid.uuid4().hex[:8]}{ext}"
        dest = AVATARS_DIR / filename
        dest.write_bytes(data)
        new_avatar_url = f"{settings.API_V1_STR}/account/avatar/file/{filename}"

    current_user.avatar_url = new_avatar_url
    record_audit_event(
        db,
        action="account.avatar_updated",
        resource_type="user",
        user_id=current_user.id,
        details={"source": "cloudinary" if uploaded_url else "local"},
    )
    db.commit()
    db.refresh(current_user)
    return _build_account_state(current_user, db)


@router.get("/avatar/file/{filename}", summary="Serve locally stored user profile picture")
async def get_local_avatar_file(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", filename):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
    base_dir = AVATARS_DIR.resolve()
    target = (base_dir / filename).resolve()
    if target.parent != base_dir or not target.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Avatar not found.")
    media_type, _ = mimetypes.guess_type(target.name)
    return FileResponse(
        path=target,
        media_type=media_type or "image/png",
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@router.delete("/avatar", response_model=UserAccountState, summary="Remove user profile picture")
async def remove_user_avatar(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserAccountState:
    old_url = current_user.avatar_url
    _cleanup_local_avatars(current_user.id)
    await _destroy_cloudinary_avatar(current_user.id, old_url)

    current_user.avatar_url = None
    record_audit_event(
        db,
        action="account.avatar_removed",
        resource_type="user",
        user_id=current_user.id,
    )
    db.commit()
    db.refresh(current_user)
    return _build_account_state(current_user, db)


@router.delete(
    "",
    response_model=DeleteAccountResponse,
    status_code=status.HTTP_200_OK,
    summary="Delete account and erase all tenant documents, vectors & sessions",
)
async def delete_account(
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> DeleteAccountResponse:
    uid = current_user.id
    _cleanup_local_avatars(uid)
    await _destroy_cloudinary_avatar(uid, current_user.avatar_url)
    stored_document_paths = [
        path
        for (path,) in db.query(DocumentRecord.storage_path)
        .filter(DocumentRecord.owner_id == uid)
        .all()
        if path
    ]
    vector_store.delete_by_user(uid)
    removed_bm25 = bm25_index.delete_by_user(uid)

    db.query(UserSession).filter(UserSession.user_id == uid).delete()
    record_audit_event(
        db,
        action="account.delete",
        resource_type="user",
        user_id=uid,
        ip_address=request.client.host if request.client else None,
    )
    db.delete(current_user)
    db.commit()
    for storage_path in stored_document_paths:
        delete_stored_file(storage_path)
    clear_auth_cookies(response)

    return DeleteAccountResponse(
        status="deleted",
        deleted_user_id=uid,
        vectors_purged=True,
        bm25_chunks_removed=removed_bm25,
    )
