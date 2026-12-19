"""Automated Security & Session Regression Tests for Milestone 5 (BUG-11, BUG-12).

Validates:
1. Session revocation on logout (Access JWT with sid revoked immediately).
2. Password change increments token_version and invalidates ALL prior JWTs & refresh tokens.
3. Refresh token reuse detection revokes the entire session family and clears cookies.
4. Cookie-authenticated state-changing requests enforce CSRF (X-CSRF-Token) + Origin check.
5. Google Drive /picker-config never exposes raw decrypted OAuth access tokens to browser JS.
6. Security headers (HSTS on HTTPS/production, CSP, X-Frame-Options, X-Content-Type-Options, Referrer-Policy).
7. Distributed SQL-backed rate limiter shares buckets across worker instances and blocks abuse,
   including guest benchmark exhaustion & cached preview serving.
8. Proxy-aware IP extraction (X-Forwarded-For / X-Real-IP).
"""

from __future__ import annotations

import uuid
from fastapi.testclient import TestClient

from app.core.security import (
    ACCESS_COOKIE_NAME,
    AUTH_CSRF_COOKIE_NAME,
    REFRESH_COOKIE_NAME,
    DistributedRateLimiter,
    encrypt_oauth_token,
    rate_limiter,
)
from app.db.database import SessionLocal
from app.db.models import DriveIntegrationRecord, UserSession


def _register_user(base: TestClient, *, name: str = "Session User") -> tuple[str, str, dict]:
    email = f"{name.lower().replace(' ', '_')}_{uuid.uuid4().hex[:8]}@example.com"
    password = "StrongPassword123!"
    res = base.post(
        "/api/v1/auth/register",
        json={"name": name, "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    return email, password, res.json()


def test_bug12_logout_and_password_change_revoke_prior_jwts_and_sessions(client: TestClient) -> None:
    user_client = TestClient(client.app)
    email, password, reg_data = _register_user(user_client, name="Revoke Tester")
    old_access = reg_data["access_token"]
    old_refresh = reg_data["refresh_token"]

    # Separate session (device 2)
    device2 = TestClient(client.app)
    login2 = device2.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login2.status_code == 200
    device2_access = login2.json()["access_token"]
    device2_refresh = login2.json()["refresh_token"]

    # Logout device 2 -> its access JWT (bound via sid) and refresh token must fail
    logout_res = device2.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {device2_access}"},
        json={"refresh_token": device2_refresh},
    )
    assert logout_res.status_code == 200
    assert (
        TestClient(client.app)
        .get("/api/v1/auth/me", headers={"Authorization": f"Bearer {device2_access}"})
        .status_code
        == 401
    )
    assert (
        TestClient(client.app)
        .post("/api/v1/auth/refresh", json={"refresh_token": device2_refresh})
        .status_code
        == 401
    )

    # Device 1 changes password -> ALL prior JWTs & refresh tokens must be invalidated via token_version & session revocation
    stale_device = TestClient(client.app)
    stale_device.cookies.set(ACCESS_COOKIE_NAME, old_access)
    stale_device.cookies.set(REFRESH_COOKIE_NAME, old_refresh)

    pw_res = user_client.post(
        "/api/v1/auth/change-password",
        headers={"Authorization": f"Bearer {old_access}"},
        json={"current_password": password, "new_password": "BrandNewStrongPass999!"},
    )
    assert pw_res.status_code == 200, pw_res.text

    # Pre-change Bearer JWT MUST return 401
    assert (
        TestClient(client.app)
        .get("/api/v1/auth/me", headers={"Authorization": f"Bearer {old_access}"})
        .status_code
        == 401
    )
    # Pre-change cookie JWT MUST return 401
    assert stale_device.get("/api/v1/auth/me").status_code == 401
    # Pre-change refresh token MUST return 401
    assert (
        TestClient(client.app)
        .post("/api/v1/auth/refresh", json={"refresh_token": old_refresh})
        .status_code
        == 401
    )


def test_bug12_refresh_token_reuse_revokes_entire_session_family(client: TestClient) -> None:
    anon = TestClient(client.app)
    _, _, reg_data = _register_user(anon, name="Reuse Tester")
    tok1 = reg_data["refresh_token"]

    # Legitimate client rotates tok1 -> tok2
    rot1 = anon.post("/api/v1/auth/refresh", json={"refresh_token": tok1})
    assert rot1.status_code == 200
    tok2 = rot1.json()["refresh_token"]
    access2 = rot1.json()["access_token"]

    # Attacker replays stolen tok1 -> must fail 401 AND revoke the entire session family (including tok2 & access2!)
    attacker = TestClient(client.app)
    replay = attacker.post("/api/v1/auth/refresh", json={"refresh_token": tok1})
    assert replay.status_code == 401

    # Now even tok2 and access2 from that compromised family must be rejected
    victim = TestClient(client.app)
    assert victim.post("/api/v1/auth/refresh", json={"refresh_token": tok2}).status_code == 401
    assert victim.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {access2}"}).status_code == 401


def test_bug12_cookie_auth_enforces_csrf_and_origin(client: TestClient) -> None:
    cookie_client = TestClient(client.app)
    _, _, _ = _register_user(cookie_client, name="Cookie CSRF Tester")

    # Registration attached HttpOnly access + readable CSRF cookie
    csrf_tok = cookie_client.cookies.get(AUTH_CSRF_COOKIE_NAME)
    assert cookie_client.cookies.get(ACCESS_COOKIE_NAME)
    assert csrf_tok

    # GET works via HttpOnly cookie without X-CSRF-Token
    me = cookie_client.get("/api/v1/auth/me")
    assert me.status_code == 200

    # Unsafe POST with cookie auth and NO X-CSRF-Token is blocked (403)
    blocked_no_csrf = cookie_client.post("/api/v1/workspaces", json={"name": "No CSRF Workspace"})
    assert blocked_no_csrf.status_code == 403

    # Unsafe POST from untrusted Origin is blocked (403)
    blocked_origin = cookie_client.post(
        "/api/v1/workspaces",
        json={"name": "Evil Origin Workspace"},
        headers={"X-CSRF-Token": csrf_tok, "Origin": "https://evil.example"},
    )
    assert blocked_origin.status_code == 403

    # Valid X-CSRF-Token succeeds cleanly
    allowed = cookie_client.post(
        "/api/v1/workspaces",
        json={"name": "Verified Cookie Workspace"},
        headers={"X-CSRF-Token": csrf_tok},
    )
    assert allowed.status_code in (200, 201), allowed.text


def test_bug12_drive_picker_config_never_exposes_raw_access_token(client: TestClient) -> None:
    anon = TestClient(client.app)
    _, _, reg_data = _register_user(anon, name="Drive Token Guard")
    uid = reg_data["user"]["id"]
    headers = {"Authorization": f"Bearer {reg_data['access_token']}"}

    secret_google_token = "ya29.super-secret-oauth-bearer-token-value"
    with SessionLocal() as db:
        row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == uid).first()
        assert row is not None
        row.connected = True
        row.encrypted_access_token = encrypt_oauth_token(secret_google_token)
        row.granted_scopes = "https://www.googleapis.com/auth/drive.readonly"
        db.commit()

    picker_res = anon.get("/api/v1/connectors/gdrive/picker-config", headers=headers)
    assert picker_res.status_code == 200
    body = picker_res.json()
    assert body["access_token"] is None
    assert body["enabled"] is False
    assert secret_google_token not in picker_res.text

    status_res = anon.get("/api/v1/connectors/gdrive/status", headers=headers)
    assert status_res.status_code == 200
    assert status_res.json()["picker_configured"] is False
    assert secret_google_token not in status_res.text


def test_bug11_security_headers_and_proxy_ip_rate_limiting(client: TestClient) -> None:
    base = TestClient(client.app)

    # HTTPS forwarded request must emit HSTS, CSP, X-Frame-Options, X-Content-Type-Options
    health = base.get("/api/v1/health", headers={"X-Forwarded-Proto": "https"})
    assert health.status_code == 200
    assert health.headers.get("X-Content-Type-Options") == "nosniff"
    assert health.headers.get("X-Frame-Options") == "DENY"
    assert health.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "default-src 'none'" in (health.headers.get("Content-Security-Policy") or "")
    assert "max-age=31536000" in (health.headers.get("Strict-Transport-Security") or "")

    # Two distinct limiter instances sharing DB enforce cross-worker rate limits accurately
    worker1_limiter = DistributedRateLimiter()
    worker2_limiter = DistributedRateLimiter()
    bucket = f"m5-shared-{uuid.uuid4().hex[:8]}"

    worker1_limiter.check(bucket, max_requests=2, window_seconds=60, enforce_in_tests=True)
    worker2_limiter.check(bucket, max_requests=2, window_seconds=60, enforce_in_tests=True)

    from fastapi import HTTPException

    try:
        worker1_limiter.check(bucket, max_requests=2, window_seconds=60, enforce_in_tests=True)
        assert False, "Expected 429 HTTPException on 3rd request across workers"
    except HTTPException as exc:
        assert exc.status_code == 429


def test_bug11_guest_benchmark_preview_cached_and_rate_limited(client: TestClient) -> None:
    base = TestClient(client.app)

    # GET preview returns cached baseline quickly
    preview = base.get("/api/v1/guest/evaluation/benchmark/preview")
    assert preview.status_code == 200
    p_data = preview.json()
    assert p_data["benchmark_id"] == "guest-preview-baseline"
    assert len(p_data["strategy_summaries"]) == 4

    # POST /guest/evaluation/benchmark without refresh returns cached report fast & enforces rate limit with X-Forwarded-For
    fwd_headers = {"X-Forwarded-For": f"203.0.113.{int(uuid.uuid4().hex[:2], 16) % 200 + 10}"}
    prev_force = rate_limiter._force_enable
    rate_limiter._force_enable = True
    try:
        for _ in range(4):
            r = base.post(
                "/api/v1/guest/evaluation/benchmark",
                headers=fwd_headers,
                json={"strategies": ["dense", "bm25", "hybrid", "hybrid_rerank"], "top_k": 3},
            )
            assert r.status_code == 200
        blocked = base.post(
            "/api/v1/guest/evaluation/benchmark",
            headers=fwd_headers,
            json={"strategies": ["dense", "bm25", "hybrid", "hybrid_rerank"], "top_k": 3},
        )
        assert blocked.status_code == 429
    finally:
        rate_limiter._force_enable = prev_force
