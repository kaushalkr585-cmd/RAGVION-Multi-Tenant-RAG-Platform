"""Production Security, Password Hashing, JWT Session Management, and Rate Limiting."""

from collections import OrderedDict, defaultdict, deque
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import re
import secrets
from threading import Lock
import time
from typing import Any, Deque, Dict, Optional
from urllib.parse import unquote, urlparse

import bcrypt
from cryptography.fernet import Fernet, InvalidToken
import jwt
from fastapi import Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.database import SessionLocal, get_db
from app.db.models import AuditLogRecord, RateLimitRecord, User, UserSession

ACCESS_COOKIE_NAME = "ragvion_access_token"
REFRESH_COOKIE_NAME = "ragvion_refresh_token"
AUTH_CSRF_COOKIE_NAME = "ragvion_csrf_token"
GUEST_SESSION_COOKIE_NAME = "ragvion_guest_session"
GUEST_CSRF_COOKIE_NAME = "ragvion_guest_csrf"
_GUEST_ID_PATTERN = re.compile(r"^guest_[a-zA-Z0-9_-]{8,56}$")


def hash_password(password: str) -> str:
    """Hash a plaintext password securely with bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify plaintext password against stored bcrypt hash."""
    if not hashed_password:
        return False
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


def hash_token(token: str) -> str:
    """Compute SHA-256 hex digest of an opaque refresh/reset token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_opaque_token(nbytes: int = 32) -> str:
    """Generate a cryptographically secure random URL-safe token."""
    return secrets.token_urlsafe(nbytes)


def create_access_token(
    user_id: str,
    email: str,
    *,
    token_version: int = 1,
    session_id: Optional[str] = None,
) -> str:
    """Create a short-lived signed JWT access token bound to token_version & session_id."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "sub": user_id,
        "email": email,
        "type": "access",
        "tv": int(token_version or 1),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)).timestamp()),
    }
    if session_id:
        payload["sid"] = session_id
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def get_client_ip(request: Request) -> str:
    """Extract client IP safely, preferring proxy-set X-Real-IP and rightmost X-Forwarded-For hop."""
    x_real = (request.headers.get("x-real-ip") or "").strip()
    if x_real:
        return x_real[:64]
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        # Reverse proxies append the connecting client IP; the leftmost entry is client-spoofable.
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        if hops:
            return hops[-1][:64]
    return request.client.host if request.client else "unknown"


def sanitize_redirect_path(target: Optional[str], default: str = "/") -> str:
    """Validate and normalize an internal relative redirect path, rejecting open redirects."""
    if not isinstance(target, str):
        return default
    raw = target.strip()
    if not raw:
        return default
    # Reject control characters and backslashes before or after URL decoding
    decoded = unquote(raw)
    for candidate in (raw, decoded):
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
            return default
        if "\\" in candidate:
            return default
        if not candidate.startswith("/") or candidate.startswith("//"):
            return default
    parsed = urlparse(raw)
    if parsed.scheme or parsed.netloc:
        return default
    if not parsed.path.startswith("/") or parsed.path.startswith("//"):
        return default
    return raw


def _get_fernet() -> Fernet:
    """Derive deterministic Fernet symmetric encryption key for stored OAuth tokens."""
    settings = get_settings()
    if settings.DRIVE_TOKEN_ENCRYPTION_KEY:
        secret = settings.DRIVE_TOKEN_ENCRYPTION_KEY
    else:
        secret = f"ragvion-drive-fernet-v1:{settings.JWT_SECRET_KEY}"
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_oauth_token(plaintext: Optional[str]) -> Optional[str]:
    """Encrypt an OAuth access/refresh token for database storage."""
    if not plaintext:
        return None
    return _get_fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_oauth_token(ciphertext: Optional[str]) -> Optional[str]:
    """Decrypt a stored OAuth token, returning None if missing or tampered."""
    if not ciphertext:
        return None
    try:
        return _get_fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except (InvalidToken, Exception):
        return None


def create_oauth_state_token(
    redirect_to: str = "/",
    purpose: str = "login",
    user_id: Optional[str] = None,
) -> str:
    """Create a short-lived signed state JWT to guard against OAuth CSRF."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "nonce": secrets.token_hex(16),
        "redirect_to": redirect_to,
        "purpose": purpose,
        "type": "oauth_state",
        "exp": int((now + timedelta(minutes=15)).timestamp()),
    }
    if user_id:
        payload["user_id"] = user_id
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def verify_oauth_state_token(state_token: str) -> Dict[str, Any]:
    """Validate OAuth state JWT and ensure it is genuine and unexpired."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            state_token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
        if payload.get("type") != "oauth_state":
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid OAuth state type.")
        return payload
    except jwt.PyJWTError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired OAuth state parameter.",
        ) from e


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and validate an access JWT."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
        if payload.get("type") != "access" or not payload.get("sub"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid access token claims.",
            )
        return payload
    except jwt.ExpiredSignatureError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access token has expired. Please refresh or sign in again.",
        ) from e
    except jwt.PyJWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate authentication credentials.",
        ) from e


def set_auth_cookies(
    response: Response,
    access_token: str,
    refresh_token: str,
    csrf_token: Optional[str] = None,
) -> str:
    """Attach HttpOnly SameSite cookies plus double-submit CSRF cookie onto response."""
    settings = get_settings()
    is_prod = settings.APP_ENV == "production"
    csrf = csrf_token or secrets.token_urlsafe(24)
    response.set_cookie(
        key=ACCESS_COOKIE_NAME,
        value=access_token,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
    )
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=refresh_token,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        path="/",
    )
    response.set_cookie(
        key=AUTH_CSRF_COOKIE_NAME,
        value=csrf,
        httponly=False,
        secure=is_prod,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
        path="/",
    )
    return csrf


def clear_auth_cookies(response: Response) -> None:
    """Remove session and CSRF cookies on logout or account deletion."""
    response.delete_cookie(key=ACCESS_COOKIE_NAME, path="/")
    response.delete_cookie(key=REFRESH_COOKIE_NAME, path="/")
    response.delete_cookie(key=AUTH_CSRF_COOKIE_NAME, path="/")


def generate_guest_session_id() -> str:
    """Generate a high-entropy server-side ephemeral guest session identifier."""
    return f"guest_{secrets.token_hex(12)}"


def _guest_signing_key() -> bytes:
    settings = get_settings()
    return hashlib.sha256(
        f"ragvion-guest-session-v1:{settings.JWT_SECRET_KEY}".encode("utf-8")
    ).digest()


def create_guest_session_token(
    guest_id: str, ttl_minutes: Optional[int] = None
) -> tuple[str, int]:
    """Create an HMAC-SHA256 signed guest session token with explicit expiry."""
    if not _GUEST_ID_PATTERN.match(guest_id or ""):
        raise ValueError("Invalid guest session identifier format.")
    ttl = ttl_minutes or get_settings().GUEST_DOC_TTL_MINUTES
    exp_ts = int(time.time()) + (int(ttl) * 60)
    payload = f"guest:{guest_id}:{exp_ts}".encode("utf-8")
    sig = hmac.new(_guest_signing_key(), payload, hashlib.sha256).hexdigest()
    return f"{guest_id}.{exp_ts}.{sig}", exp_ts


def verify_guest_session_token(token: str) -> str:
    """Verify HMAC signature and expiry of a guest session token."""
    raw = (token or "").strip()
    parts = raw.split(".")
    if len(parts) != 3:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid guest session token.",
        )
    guest_id, exp_str, provided_sig = parts
    if not _GUEST_ID_PATTERN.match(guest_id) or not exp_str.isdigit() or not provided_sig:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid guest session token.",
        )
    payload = f"guest:{guest_id}:{exp_str}".encode("utf-8")
    expected_sig = hmac.new(_guest_signing_key(), payload, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected_sig, provided_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid guest session signature.",
        )
    if int(exp_str) < int(time.time()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Guest session has expired. Please start a new session.",
        )
    return guest_id


def set_guest_session_cookies(
    response: Response,
    guest_id: str,
    csrf_token: Optional[str] = None,
    ttl_minutes: Optional[int] = None,
) -> tuple[int, str]:
    """Attach HttpOnly signed guest session cookie and CSRF token cookie."""
    settings = get_settings()
    is_prod = settings.APP_ENV == "production"
    ttl = ttl_minutes or settings.GUEST_DOC_TTL_MINUTES
    signed_token, exp_ts = create_guest_session_token(guest_id, ttl_minutes=ttl)
    csrf = csrf_token or secrets.token_urlsafe(24)
    max_age = int(ttl) * 60
    response.set_cookie(
        key=GUEST_SESSION_COOKIE_NAME,
        value=signed_token,
        httponly=True,
        secure=is_prod,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=GUEST_CSRF_COOKIE_NAME,
        value=csrf,
        httponly=False,
        secure=is_prod,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    return exp_ts, csrf


def clear_guest_session_cookies(response: Response) -> None:
    """Clear guest session and CSRF cookies."""
    response.delete_cookie(key=GUEST_SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(key=GUEST_CSRF_COOKIE_NAME, path="/")


def _allowed_origin_set(request: Request) -> set[str]:
    settings = get_settings()
    origins: set[str] = set()
    for raw in [*(settings.CORS_ORIGINS or "").split(","), settings.FRONTEND_URL]:
        cleaned = raw.strip().rstrip("/")
        if cleaned:
            origins.add(cleaned.lower())
    host = request.headers.get("host")
    if host:
        origins.add(f"{request.url.scheme}://{host}".lower())
    return origins


def validate_origin_for_cookie_mutation(request: Request) -> None:
    """Reject cross-origin cookie-authenticated mutations from untrusted Origin/Referer/Fetch-Site."""
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site cookie-authenticated request blocked.",
        )
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if not origin:
        referer = (request.headers.get("referer") or "").strip()
        if referer:
            parsed_ref = urlparse(referer)
            if parsed_ref.scheme and parsed_ref.netloc:
                origin = f"{parsed_ref.scheme}://{parsed_ref.netloc}"
    if origin and origin.lower() not in _allowed_origin_set(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Origin not allowed for cookie-authenticated request.",
        )


def validate_guest_csrf(request: Request) -> None:
    """Enforce Origin and double-submit CSRF token validation on guest mutations."""
    if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
        return
    validate_origin_for_cookie_mutation(request)
    session_cookie = request.cookies.get(GUEST_SESSION_COOKIE_NAME)
    if session_cookie:
        csrf_cookie = (request.cookies.get(GUEST_CSRF_COOKIE_NAME) or "").strip()
        header_csrf = (request.headers.get("X-Guest-CSRF") or "").strip()
        if not csrf_cookie or not header_csrf or not hmac.compare_digest(csrf_cookie, header_csrf):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid or missing guest CSRF token.",
            )


def validate_auth_csrf(request: Request) -> None:
    """Enforce Origin and double-submit CSRF validation on cookie-authenticated mutations."""
    if request.method.upper() in {"GET", "HEAD", "OPTIONS"}:
        return
    validate_origin_for_cookie_mutation(request)
    csrf_cookie = (request.cookies.get(AUTH_CSRF_COOKIE_NAME) or "").strip()
    header_csrf = (request.headers.get("X-CSRF-Token") or "").strip()
    if not csrf_cookie or not header_csrf or not hmac.compare_digest(csrf_cookie, header_csrf):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token.",
        )


def extract_bearer_or_cookie_token_with_source(request: Request) -> tuple[Optional[str], str]:
    """Return (token, source) where source is 'bearer', 'cookie', or 'none'."""
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip(), "bearer"
    cookie_token = request.cookies.get(ACCESS_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip(), "cookie"
    return None, "none"


def extract_bearer_or_cookie_token(request: Request) -> Optional[str]:
    """Read JWT token from Authorization Bearer header or HttpOnly cookie."""
    token, _ = extract_bearer_or_cookie_token_with_source(request)
    return token


def _authenticate_user_in_session(request: Request, db: Session) -> User:
    """Authenticate request against DB within the given session."""
    token, token_source = extract_bearer_or_cookie_token_with_source(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in to access Ragvion.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if token_source == "cookie":
        validate_auth_csrf(request)

    payload = decode_access_token(token)
    user_id = payload["sub"]
    user = db.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account not found or inactive.",
        )
    token_tv = int(payload.get("tv", 1) or 1)
    user_tv = int(getattr(user, "token_version", 1) or 1)
    if token_tv != user_tv:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been invalidated by a security update. Please sign in again.",
        )
    session_id = payload.get("sid")
    if session_id:
        sess = (
            db.query(UserSession.id, UserSession.revoked)
            .filter(UserSession.id == session_id, UserSession.user_id == user_id)
            .first()
        )
        if not sess or sess.revoked:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session has been revoked. Please sign in again.",
            )
    return user


def get_current_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    """Strict authentication dependency validating JWT, token_version, session revocation, and CSRF."""
    return _authenticate_user_in_session(request, db)


def get_current_user_detached(request: Request) -> User:
    """Short-lived authentication dependency for long-lived SSE endpoints (never holds QueuePool slot)."""
    with SessionLocal() as db:
        user = _authenticate_user_in_session(request, db)
        db.expunge(user)
        return user


def record_audit_event(
    db: Session,
    action: str,
    resource_type: str,
    user_id: Optional[str] = None,
    resource_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    ip_address: Optional[str] = None,
) -> None:
    """Persist security and operational audit event."""
    entry = AuditLogRecord(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details_json=details or {},
        ip_address=ip_address,
    )
    db.add(entry)
    db.commit()


class DistributedRateLimiter:
    """Thread-safe + SQL-backed fixed/sliding-window rate limiter shared across containers."""

    def __init__(self) -> None:
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._max_local_buckets: int = 4096
        self._lock = Lock()
        self._force_enable: bool = False
        self._last_db_prune_ts: float = 0.0

    def _check_db_bucket(
        self,
        key: str,
        *,
        max_requests: int,
        window_seconds: int,
        now_ts: float,
    ) -> Optional[bool]:
        """Atomically increment shared persistent counter across worker processes."""
        from sqlalchemy import update as sa_update
        from sqlalchemy.exc import IntegrityError

        bucket_key = key[:155]
        cutoff_ts = now_ts - window_seconds
        try:
            with SessionLocal() as db:
                # Best-effort periodic cleanup of expired rows to bound table growth
                if (now_ts - self._last_db_prune_ts) >= 300.0:
                    self._last_db_prune_ts = now_ts
                    db.query(RateLimitRecord).filter(
                        RateLimitRecord.window_start < (now_ts - 3600.0)
                    ).delete(synchronize_session=False)
                    db.commit()

                for _ in range(3):
                    # Case 1: Active window still has room -> atomic conditional increment
                    inc = db.execute(
                        sa_update(RateLimitRecord)
                        .where(
                            RateLimitRecord.bucket_key == bucket_key,
                            RateLimitRecord.window_start > cutoff_ts,
                            RateLimitRecord.count < max_requests,
                        )
                        .values(count=RateLimitRecord.count + 1)
                        .execution_options(synchronize_session=False)
                    )
                    if inc.rowcount == 1:
                        db.commit()
                        return True

                    # Case 2: Window expired -> atomic reset to 1
                    reset = db.execute(
                        sa_update(RateLimitRecord)
                        .where(
                            RateLimitRecord.bucket_key == bucket_key,
                            RateLimitRecord.window_start <= cutoff_ts,
                        )
                        .values(window_start=now_ts, count=1)
                        .execution_options(synchronize_session=False)
                    )
                    if reset.rowcount == 1:
                        db.commit()
                        return True

                    # Case 3: Row already exists and is active & at/above limit
                    exists = (
                        db.query(RateLimitRecord.count)
                        .filter(RateLimitRecord.bucket_key == bucket_key)
                        .first()
                    )
                    if exists is not None:
                        return False

                    # Case 4: Row does not exist yet -> insert (retry loop handles concurrent race)
                    try:
                        db.add(
                            RateLimitRecord(
                                bucket_key=bucket_key,
                                window_start=now_ts,
                                count=1,
                            )
                        )
                        db.commit()
                        return True
                    except IntegrityError:
                        db.rollback()
                        continue
                return False
        except Exception:
            return None

    def check(
        self,
        key: str,
        max_requests: int = 20,
        window_seconds: int = 60,
        *,
        enforce_in_tests: bool = False,
    ) -> None:
        settings = get_settings()
        if settings.APP_ENV == "testing" and not enforce_in_tests and not self._force_enable:
            return

        now = datetime.now(timezone.utc).timestamp()
        if getattr(settings, "RATE_LIMIT_BACKEND", "database") == "database":
            db_allowed = self._check_db_bucket(
                key,
                max_requests=max_requests,
                window_seconds=window_seconds,
                now_ts=now,
            )
            if db_allowed is False:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please wait before retrying.",
                )

        cutoff = now - window_seconds
        with self._lock:
            if key not in self._buckets and len(self._buckets) >= self._max_local_buckets:
                stale_keys = [k for k, dq in self._buckets.items() if not dq or dq[-1] < cutoff]
                for sk in stale_keys[: max(64, len(self._buckets) - self._max_local_buckets + 1)]:
                    self._buckets.pop(sk, None)
                if len(self._buckets) >= self._max_local_buckets:
                    oldest_key = next(iter(self._buckets))
                    self._buckets.pop(oldest_key, None)
            q = self._buckets[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please wait before retrying.",
                )
            q.append(now)


InMemoryRateLimiter = DistributedRateLimiter
rate_limiter = DistributedRateLimiter()
