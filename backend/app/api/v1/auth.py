"""Real Authentication & Session Endpoints (Email/Password, Google OAuth2, Refresh, Reset)."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import (
    REFRESH_COOKIE_NAME,
    clear_auth_cookies,
    create_access_token,
    create_oauth_state_token,
    generate_opaque_token,
    get_current_user,
    hash_password,
    hash_token,
    rate_limiter,
    record_audit_event,
    set_auth_cookies,
    verify_oauth_state_token,
    verify_password,
)
from app.db.database import get_db
from app.db.models import (
    DriveIntegrationRecord,
    User,
    UserPreference,
    UserSession,
    Workspace,
)
from app.schemas.auth import (
    AuthenticatedUserDTO,
    AuthTokenResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    GoogleOAuthCallbackRequest,
    LoginRequest,
    MessageResponse,
    RegisterRequest,
    ResetPasswordRequest,
    VerifyEmailRequest,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _ensure_user_defaults(db: Session, user: User) -> str:
    """Create default Workspace, Preferences, and Drive record for a newly created user."""
    ws = (
        db.query(Workspace)
        .filter(Workspace.owner_id == user.id, Workspace.is_deleted.is_(False))
        .first()
    )
    if not ws:
        ws = Workspace(
            owner_id=user.id,
            name="Default Knowledge Base",
            description="Primary Ragvion workspace",
            config_json={},
        )
        db.add(ws)
        db.flush()

    pref = db.query(UserPreference).filter(UserPreference.user_id == user.id).first()
    if not pref:
        db.add(UserPreference(user_id=user.id))

    drive = (
        db.query(DriveIntegrationRecord)
        .filter(DriveIntegrationRecord.owner_id == user.id)
        .first()
    )
    if not drive:
        db.add(
            DriveIntegrationRecord(
                owner_id=user.id,
                workspace_id=ws.id,
                connected=False,
                auth_mode="oauth",
                folder_id="",
                last_sync_status="idle",
            )
        )
    db.commit()
    return ws.id


def _issue_session(
    db: Session,
    response: Response,
    user: User,
    request: Request,
    verification_preview: Optional[str] = None,
    redirect_to: Optional[str] = None,
) -> AuthTokenResponse:
    settings = get_settings()
    default_ws_id = _ensure_user_defaults(db, user)

    access_token = create_access_token(user_id=user.id, email=user.email)
    refresh_raw = generate_opaque_token(40)
    session_row = UserSession(
        user_id=user.id,
        refresh_token_hash=hash_token(refresh_raw),
        expires_at=datetime.now(timezone.utc) + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
        user_agent=(request.headers.get("user-agent") or "")[:250],
    )
    db.add(session_row)
    db.commit()

    set_auth_cookies(response, access_token=access_token, refresh_token=refresh_raw)

    return AuthTokenResponse(
        access_token=access_token,
        refresh_token=refresh_raw,
        expires_in_seconds=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user=AuthenticatedUserDTO(
            id=user.id,
            name=user.name,
            email=user.email,
            auth_provider=user.auth_provider,
            avatar_url=user.avatar_url,
            is_verified=user.is_verified,
            default_workspace_id=default_ws_id,
        ),
        verification_token_preview=verification_preview if settings.APP_ENV != "production" else None,
        redirect_to=redirect_to,
    )


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Register a new user with bcrypt-hashed password and verification token."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(f"register:{client_ip}", max_requests=10, window_seconds=60)

    normalized_email = payload.email.lower().strip()
    existing = db.query(User).filter(User.email == normalized_email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    verify_token = generate_opaque_token(24)
    user = User(
        name=payload.name.strip(),
        email=normalized_email,
        password_hash=hash_password(payload.password),
        auth_provider="email",
        is_verified=False,
        verification_token=verify_token,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    record_audit_event(
        db=db,
        action="user.registered",
        resource_type="user",
        user_id=user.id,
        resource_id=user.id,
        ip_address=client_ip,
    )
    return _issue_session(db, response, user, request, verification_preview=verify_token)


@router.post("/login", response_model=AuthTokenResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate with email and password and return JWT + HttpOnly session cookies."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(f"login:{client_ip}", max_requests=12, window_seconds=60)

    normalized_email = payload.email.lower().strip()
    user = db.query(User).filter(User.email == normalized_email, User.is_active.is_(True)).first()
    if not user or not user.password_hash or not verify_password(payload.password, user.password_hash):
        record_audit_event(
            db=db,
            action="user.login_failed",
            resource_type="user",
            details={"email": normalized_email},
            ip_address=client_ip,
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    record_audit_event(
        db=db,
        action="user.login",
        resource_type="user",
        user_id=user.id,
        resource_id=user.id,
        ip_address=client_ip,
    )
    return _issue_session(db, response, user, request)


@router.post("/verify-email", response_model=MessageResponse)
async def verify_email(
    payload: VerifyEmailRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Mark a user account as email-verified via its verification token."""
    user = db.query(User).filter(User.verification_token == payload.token).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired email verification token.",
        )
    user.is_verified = True
    user.verification_token = None
    db.commit()
    return MessageResponse(status="verified", message="Email verified successfully.")


@router.post("/forgot-password", response_model=MessageResponse)
async def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Generate a time-limited password reset token."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(f"forgot:{client_ip}", max_requests=6, window_seconds=60)

    settings = get_settings()
    normalized_email = payload.email.lower().strip()
    user = db.query(User).filter(User.email == normalized_email, User.is_active.is_(True)).first()
    preview: Optional[str] = None
    if user:
        raw_reset = generate_opaque_token(24)
        user.reset_token = hash_token(raw_reset)
        user.reset_token_expires_at = datetime.now(timezone.utc) + timedelta(minutes=30)
        db.commit()
        if settings.APP_ENV != "production":
            preview = raw_reset

    return MessageResponse(
        status="accepted",
        message="If an account matches that email, a password reset instruction has been issued.",
        token_preview=preview,
    )


@router.post("/reset-password", response_model=MessageResponse)
async def reset_password(
    payload: ResetPasswordRequest,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Verify reset token, set new bcrypt password, and revoke active sessions."""
    hashed_reset = hash_token(payload.token)
    now = datetime.now(timezone.utc)
    user = db.query(User).filter(User.reset_token == hashed_reset).first()
    if not user or not user.reset_token_expires_at:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired reset token.")

    exp = user.reset_token_expires_at
    if exp.tzinfo is None:
        exp = exp.replace(tzinfo=timezone.utc)
    if exp < now:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Reset token has expired.")

    user.password_hash = hash_password(payload.new_password)
    user.reset_token = None
    user.reset_token_expires_at = None
    db.query(UserSession).filter(UserSession.user_id == user.id).update({"revoked": True})
    db.commit()
    return MessageResponse(status="reset", message="Password updated. Please sign in with your new password.")


@router.post("/change-password", response_model=MessageResponse)
async def change_password(
    payload: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Update password for an authenticated user."""
    if current_user.password_hash and not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")

    current_user.password_hash = hash_password(payload.new_password)
    db.commit()
    return MessageResponse(status="updated", message="Password changed successfully.")


@router.post("/refresh", response_model=AuthTokenResponse)
async def refresh_session(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Rotate refresh token and issue a fresh short-lived JWT access token."""
    body = {}
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            parsed_body = await request.json()
            body = parsed_body if isinstance(parsed_body, dict) else {}
        except Exception:
            body = {}
    candidates = list(dict.fromkeys(
        token for token in (body.get("refresh_token"), request.cookies.get(REFRESH_COOKIE_NAME))
        if isinstance(token, str) and token
    ))
    if not candidates:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing refresh token.")

    for raw_refresh in candidates:
        token_digest = hash_token(raw_refresh)
        sess = db.query(UserSession).filter(UserSession.refresh_token_hash == token_digest).first()
        if not sess or sess.revoked:
            continue
        exp = sess.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if exp < datetime.now(timezone.utc):
            continue
        user = db.query(User).filter(User.id == sess.user_id, User.is_active.is_(True)).first()
        if not user:
            continue
        # Conditional rotation makes a single-use refresh token safe under
        # concurrent requests from multiple tabs or browser clients.
        rotated = db.query(UserSession).filter(
            UserSession.id == sess.id,
            UserSession.revoked.is_(False),
        ).update({"revoked": True}, synchronize_session=False)
        if rotated != 1:
            continue
        db.commit()
        return _issue_session(db, response, user, request)
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session revoked, expired, or invalid.")


@router.post("/logout", response_model=MessageResponse)
async def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Invalidate refresh session and clear authentication cookies."""
    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    if not raw_refresh and request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = await request.json()
            raw_refresh = body.get("refresh_token") if isinstance(body, dict) else None
        except Exception:
            raw_refresh = None
    if raw_refresh:
        db.query(UserSession).filter(
            UserSession.refresh_token_hash == hash_token(raw_refresh)
        ).update({"revoked": True})
        db.commit()
    clear_auth_cookies(response)
    return MessageResponse(status="logged_out", message="Signed out cleanly.")


def _resolve_oauth_redirect_uri(requested_uri: Optional[str], settings) -> str:
    """Validate optional client redirect_uri against trusted frontend origins."""
    if not requested_uri:
        return settings.GOOGLE_OAUTH_REDIRECT_URI
    allowed_origins = {
        origin.strip().rstrip("/")
        for origin in (settings.CORS_ORIGINS or "").split(",")
        if origin.strip()
    }
    if settings.FRONTEND_URL:
        allowed_origins.add(settings.FRONTEND_URL.strip().rstrip("/"))
    for origin in allowed_origins:
        if requested_uri == f"{origin}/auth/callback":
            return requested_uri
    return settings.GOOGLE_OAUTH_REDIRECT_URI


@router.get("/google/url", response_model=Dict[str, str])
async def get_google_oauth_url(
    redirect_to: str = "/",
    redirect_uri: Optional[str] = None,
) -> Dict[str, str]:
    """Generate signed Google OAuth2 authorization URL using backend GOOGLE_CLIENT_ID."""
    settings = get_settings()
    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth is not configured on this server (missing GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET).",
        )

    safe_redirect_to = redirect_to if redirect_to.startswith("/") else "/"
    state = create_oauth_state_token(redirect_to=safe_redirect_to)
    target_redirect = _resolve_oauth_redirect_uri(redirect_uri, settings)
    query = urlencode(
        {
            "client_id": settings.GOOGLE_CLIENT_ID,
            "redirect_uri": target_redirect,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "offline",
            "prompt": "consent",
        }
    )
    full_auth_url = f"https://accounts.google.com/o/oauth2/v2/auth?{query}"
    return {
        "authorization_url": full_auth_url,
        "auth_url": full_auth_url,
        "state": state,
        "redirect_uri": target_redirect,
    }


@router.post("/google/callback", response_model=AuthTokenResponse)
async def google_oauth_callback(
    payload: GoogleOAuthCallbackRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Exchange Google authorization code for verified user profile & issue session."""
    settings = get_settings()
    if not settings.GOOGLE_CLIENT_ID or not settings.GOOGLE_CLIENT_SECRET:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google OAuth credentials are not configured.",
        )

    state_claims = verify_oauth_state_token(payload.state)
    safe_dest = state_claims.get("redirect_to")
    if not isinstance(safe_dest, str) or not safe_dest.startswith("/"):
        safe_dest = "/"
    target_redirect = _resolve_oauth_redirect_uri(payload.redirect_uri, settings)

    async with httpx.AsyncClient(timeout=15.0) as client:
        token_resp = await client.post(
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
                detail=f"Google OAuth token exchange failed: {token_resp.text}",
            )
        token_data = token_resp.json()
        google_access_token = token_data.get("access_token")
        if not google_access_token:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing Google access token.")

        userinfo_resp = await client.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {google_access_token}"},
        )
        if userinfo_resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Failed to fetch verified user profile from Google.",
            )
        profile: Dict[str, Any] = userinfo_resp.json()

    email = (profile.get("email") or "").lower().strip()
    if not email:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Google profile missing email.")

    google_sub = profile.get("sub")
    user = (
        db.query(User)
        .filter((User.google_sub == google_sub) | (User.email == email))
        .first()
    )
    if not user:
        user = User(
            name=profile.get("name") or email.split("@")[0],
            email=email,
            auth_provider="google_oauth",
            google_sub=google_sub,
            avatar_url=profile.get("picture"),
            is_verified=bool(profile.get("email_verified", True)),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    else:
        if google_sub and not user.google_sub:
            user.google_sub = google_sub
        if profile.get("picture"):
            user.avatar_url = profile.get("picture")
        user.is_verified = True
        db.commit()

    record_audit_event(
        db=db,
        action="user.google_oauth_login",
        resource_type="user",
        user_id=user.id,
        resource_id=user.id,
        ip_address=request.client.host if request.client else "unknown",
    )
    return _issue_session(db, response, user, request, redirect_to=safe_dest)


@router.get("/me", response_model=AuthenticatedUserDTO)
async def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AuthenticatedUserDTO:
    """Return currently authenticated user profile."""
    ws_id = _ensure_user_defaults(db, current_user)
    return AuthenticatedUserDTO(
        id=current_user.id,
        name=current_user.name,
        email=current_user.email,
        auth_provider=current_user.auth_provider,
        avatar_url=current_user.avatar_url,
        is_verified=current_user.is_verified,
        default_workspace_id=ws_id,
    )
