"""Real Authentication & Session Endpoints (Email/Password, Google OAuth2, Refresh, Reset)."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from uuid import uuid4
import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from google.auth.transport import requests as google_auth_requests
from google.oauth2 import id_token as google_id_token
import httpx
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import (
    AUTH_CSRF_COOKIE_NAME,
    REFRESH_COOKIE_NAME,
    clear_auth_cookies,
    create_access_token,
    create_oauth_state_token,
    decode_access_token,
    extract_bearer_or_cookie_token_with_source,
    generate_opaque_token,
    get_client_ip,
    get_current_user,
    hash_password,
    hash_token,
    rate_limiter,
    record_audit_event,
    sanitize_redirect_path,
    set_auth_cookies,
    validate_auth_csrf,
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
    redirect_to: Optional[str] = None,
    family_id: Optional[str] = None,
) -> AuthTokenResponse:
    settings = get_settings()
    default_ws_id = _ensure_user_defaults(db, user)

    refresh_raw = generate_opaque_token(40)
    session_family = family_id or str(uuid4())
    session_row = UserSession(
        user_id=user.id,
        refresh_token_hash=hash_token(refresh_raw),
        expires_at=datetime.now(timezone.utc) + timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS),
        family_id=session_family,
        user_agent=(request.headers.get("user-agent") or "")[:250],
    )
    db.add(session_row)
    db.flush()

    access_token = create_access_token(
        user_id=user.id,
        email=user.email,
        token_version=int(getattr(user, "token_version", 1) or 1),
        session_id=session_row.id,
    )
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
        redirect_to=redirect_to,
    )


@router.post("/register", response_model=AuthTokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Register a new user with bcrypt-hashed password and issue an active session immediately."""
    client_ip = get_client_ip(request)
    rate_limiter.check(f"register:{client_ip}", max_requests=10, window_seconds=60)

    normalized_email = payload.email.lower().strip()
    existing = db.query(User).filter(User.email == normalized_email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    pw_hash = await anyio.to_thread.run_sync(hash_password, payload.password)
    user = User(
        name=payload.name.strip(),
        email=normalized_email,
        password_hash=pw_hash,
        auth_provider="email",
        is_verified=False,
        verification_token=None,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc
    db.refresh(user)

    record_audit_event(
        db=db,
        action="user.registered",
        resource_type="user",
        user_id=user.id,
        resource_id=user.id,
        ip_address=client_ip,
    )
    return _issue_session(db, response, user, request)


@router.post("/login", response_model=AuthTokenResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate with email and password and return JWT + HttpOnly session cookies."""
    client_ip = get_client_ip(request)
    rate_limiter.check(f"login:{client_ip}", max_requests=12, window_seconds=60)

    normalized_email = payload.email.lower().strip()
    user = db.query(User).filter(User.email == normalized_email, User.is_active.is_(True)).first()
    pw_ok = False
    if user and user.password_hash:
        pw_ok = await anyio.to_thread.run_sync(verify_password, payload.password, user.password_hash)
    if not user or not pw_ok:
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


@router.post("/forgot-password", response_model=MessageResponse)
async def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Generate a time-limited password reset token."""
    client_ip = get_client_ip(request)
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

    user.password_hash = await anyio.to_thread.run_sync(hash_password, payload.new_password)
    user.token_version = int(getattr(user, "token_version", 1) or 1) + 1
    user.reset_token = None
    user.reset_token_expires_at = None
    db.query(UserSession).filter(UserSession.user_id == user.id).update({"revoked": True})
    db.commit()
    return MessageResponse(status="reset", message="Password updated. Please sign in with your new password.")


@router.post("/change-password", response_model=MessageResponse)
async def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Update password, revoke all prior sessions/JWTs, and rotate active browser session."""
    if current_user.password_hash:
        ok = await anyio.to_thread.run_sync(verify_password, payload.current_password, current_user.password_hash)
        if not ok:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")

    current_user.password_hash = await anyio.to_thread.run_sync(hash_password, payload.new_password)
    current_user.token_version = int(getattr(current_user, "token_version", 1) or 1) + 1
    db.query(UserSession).filter(UserSession.user_id == current_user.id).update({"revoked": True})
    record_audit_event(
        db=db,
        action="user.password_changed",
        resource_type="user",
        user_id=current_user.id,
        resource_id=current_user.id,
        ip_address=get_client_ip(request),
    )
    # Re-issue fresh session cookies for the caller only when authenticated via browser cookie
    _, tok_source = extract_bearer_or_cookie_token_with_source(request)
    if tok_source == "cookie":
        _issue_session(db, response, current_user, request)
    return MessageResponse(status="updated", message="Password changed successfully.")


@router.post("/refresh", response_model=AuthTokenResponse)
async def refresh_session(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Rotate refresh token, detect token reuse across session families, and issue fresh cookies."""
    body = {}
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            parsed_body = await request.json()
            body = parsed_body if isinstance(parsed_body, dict) else {}
        except Exception:
            body = {}
    body_refresh = body.get("refresh_token") if isinstance(body.get("refresh_token"), str) else None
    cookie_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    if body_refresh:
        # Never mix an unvalidated cookie refresh token into JSON-body refresh candidates.
        candidates = [body_refresh]
    elif cookie_refresh:
        validate_auth_csrf(request)
        candidates = [cookie_refresh]
    else:
        candidates = []
    if not candidates:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing refresh token.")

    revoked_candidate: Optional[UserSession] = None
    for raw_refresh in candidates:
        token_digest = hash_token(raw_refresh)
        sess = db.query(UserSession).filter(UserSession.refresh_token_hash == token_digest).first()
        if not sess:
            continue
        if sess.revoked:
            revoked_candidate = sess
            continue
        exp = sess.expires_at
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if exp < datetime.now(timezone.utc):
            continue
        user = db.query(User).filter(User.id == sess.user_id, User.is_active.is_(True)).first()
        if not user:
            continue
        # Conditional rotation makes a single-use refresh token safe under concurrent requests
        rotated = db.query(UserSession).filter(
            UserSession.id == sess.id,
            UserSession.revoked.is_(False),
        ).update({"revoked": True}, synchronize_session=False)
        if rotated != 1:
            revoked_candidate = sess
            continue
        db.commit()
        return _issue_session(
            db,
            response,
            user,
            request,
            family_id=getattr(sess, "family_id", None) or sess.id,
        )

    if revoked_candidate is not None:
        # Refresh token reuse detected -> revoke entire token family immediately
        fam_id = getattr(revoked_candidate, "family_id", "") or ""
        if fam_id:
            db.query(UserSession).filter(
                UserSession.user_id == revoked_candidate.user_id,
                UserSession.family_id == fam_id,
            ).update({"revoked": True}, synchronize_session=False)
        else:
            db.query(UserSession).filter(
                UserSession.user_id == revoked_candidate.user_id,
            ).update({"revoked": True}, synchronize_session=False)
        record_audit_event(
            db=db,
            action="user.refresh_reuse_detected",
            resource_type="user_session",
            user_id=revoked_candidate.user_id,
            resource_id=revoked_candidate.id,
            details={"family_id": fam_id},
            ip_address=get_client_ip(request),
        )
        clear_auth_cookies(response)

    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session revoked, expired, or invalid.")


@router.post("/logout", response_model=MessageResponse)
async def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Invalidate refresh session & access session ID and clear authentication cookies."""
    token, token_source = extract_bearer_or_cookie_token_with_source(request)
    cookie_refresh_present = bool(request.cookies.get(REFRESH_COOKIE_NAME))
    if token_source == "cookie" or (token_source != "bearer" and cookie_refresh_present):
        validate_auth_csrf(request)

    raw_refresh = request.cookies.get(REFRESH_COOKIE_NAME)
    if not raw_refresh and request.headers.get("content-type", "").startswith("application/json"):
        try:
            body = await request.json()
            raw_refresh = body.get("refresh_token") if isinstance(body, dict) else None
        except Exception:
            raw_refresh = None

    revoked_any = False
    if raw_refresh:
        db.query(UserSession).filter(
            UserSession.refresh_token_hash == hash_token(raw_refresh)
        ).update({"revoked": True})
        revoked_any = True

    if token:
        try:
            claims = decode_access_token(token)
            sid = claims.get("sid")
            uid = claims.get("sub")
            if sid and uid:
                db.query(UserSession).filter(
                    UserSession.id == sid, UserSession.user_id == uid
                ).update({"revoked": True})
                revoked_any = True
        except HTTPException:
            pass

    if revoked_any:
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


def _verify_google_id_token(id_token_str: str, client_id: str) -> Dict[str, Any]:
    """Verify Google OIDC ID token signature, issuer, audience, expiry, and email_verified."""
    try:
        claims = google_id_token.verify_oauth2_token(
            id_token_str,
            google_auth_requests.Request(),
            audience=client_id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Google ID token.",
        ) from exc

    if claims.get("iss") not in {"accounts.google.com", "https://accounts.google.com"}:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google ID token issuer.",
        )
    if claims.get("aud") != client_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Google ID token audience.",
        )
    if claims.get("email_verified") is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Google account email must be verified.",
        )
    if not claims.get("sub") or not claims.get("email"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Google ID token missing required identity claims.",
        )
    return dict(claims)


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

    safe_redirect_to = sanitize_redirect_path(redirect_to, default="/")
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
    safe_dest = sanitize_redirect_path(state_claims.get("redirect_to"), default="/")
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
                detail="Google OAuth token exchange failed.",
            )
        token_data = token_resp.json()
        raw_id_token = token_data.get("id_token")
        if not raw_id_token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing signed Google ID token.",
            )
        id_claims = await anyio.to_thread.run_sync(
            _verify_google_id_token, raw_id_token, settings.GOOGLE_CLIENT_ID
        )

        profile: Dict[str, Any] = dict(id_claims)
        google_access_token = token_data.get("access_token")
        if google_access_token:
            userinfo_resp = await client.get(
                "https://www.googleapis.com/oauth2/v3/userinfo",
                headers={"Authorization": f"Bearer {google_access_token}"},
            )
            if userinfo_resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Failed to fetch verified user profile from Google.",
                )
            userinfo: Dict[str, Any] = userinfo_resp.json()
            if userinfo.get("email_verified") is not True:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Google account email must be verified.",
                )
            if userinfo.get("sub") != id_claims.get("sub"):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Google identity claim mismatch.",
                )
            profile.update(userinfo)

    email = (profile.get("email") or "").lower().strip()
    if not email or profile.get("email_verified") is not True:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Verified email address is required for Google sign-in.",
        )

    google_sub = str(profile.get("sub") or "").strip()
    if not google_sub:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Google profile missing subject identifier.",
        )

    user = db.query(User).filter(User.google_sub == google_sub).first()
    if not user:
        user_by_email = db.query(User).filter(User.email == email).first()
        if user_by_email:
            if user_by_email.google_sub and user_by_email.google_sub != google_sub:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Email is already linked to a different Google account.",
                )
            user = user_by_email

    if not user:
        user = User(
            name=profile.get("name") or email.split("@")[0],
            email=email,
            auth_provider="google_oauth",
            google_sub=google_sub,
            avatar_url=profile.get("picture"),
            is_verified=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    else:
        if not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is inactive.",
            )
        if not user.google_sub:
            if not user.is_verified:
                # Prevent pre-account takeover: drop attacker-set unverified password and revoke prior sessions.
                user.password_hash = None
                user.auth_provider = "google_oauth"
                user.token_version = int(getattr(user, "token_version", 0) or 0) + 1
                db.query(UserSession).filter(UserSession.user_id == user.id).update(
                    {"revoked": True}, synchronize_session=False
                )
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
