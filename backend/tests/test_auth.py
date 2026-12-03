"""Authentication, Token Rotation, Password Reset, OAuth Validation & Security Tests."""

from fastapi.testclient import TestClient


def test_unauthenticated_requests_blocked(client: TestClient) -> None:
    anon = TestClient(client.app)
    for path in [
        "/api/v1/account/profile",
        "/api/v1/workspaces",
        "/api/v1/documents",
        "/api/v1/chat/conversations",
        "/api/v1/evaluation/datasets",
        "/api/v1/observability/stats",
        "/api/v1/experiments",
    ]:
        res = anon.get(path)
        assert res.status_code == 401, f"Expected 401 for {path}, got {res.status_code}"


def test_register_login_verify_refresh_reset_and_logout(client: TestClient) -> None:
    anon = TestClient(client.app)
    email = "auth_flow@example.com"
    password = "InitialPassword123!"

    # 1. Register
    reg = anon.post(
        "/api/v1/auth/register",
        json={"name": "Auth Tester", "email": email, "password": password},
    )
    assert reg.status_code == 201
    reg_data = reg.json()
    assert reg_data["access_token"]
    assert reg_data["user"]["email"] == email
    assert reg_data.get("verification_token_preview")

    # Duplicate email rejected
    dup = anon.post(
        "/api/v1/auth/register",
        json={"name": "Dup", "email": email, "password": password},
    )
    assert dup.status_code == 409

    # 2. Verify email
    v_token = reg_data["verification_token_preview"]
    ver = anon.post("/api/v1/auth/verify-email", json={"token": v_token})
    assert ver.status_code == 200
    assert ver.json()["status"] == "verified"

    # 3. Wrong password rejected
    bad_login = anon.post("/api/v1/auth/login", json={"email": email, "password": "WrongPassword!"})
    assert bad_login.status_code == 401

    # 4. Valid login sets cookies + Bearer token
    login = anon.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    login_data = login.json()
    headers = {"Authorization": f"Bearer {login_data['access_token']}"}

    me = anon.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == email
    assert me.json()["is_verified"] is True

    # 5. Refresh token rotation
    refresh = anon.post("/api/v1/auth/refresh", json={"refresh_token": login_data["refresh_token"]})
    assert refresh.status_code == 200
    new_access = refresh.json()["access_token"]
    assert new_access

    # A stale cookie must not override a newer refresh token held by the client.
    anon.cookies.set("ragvion_refresh_token", login_data["refresh_token"])
    refreshed_with_latest_body = anon.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": refresh.json()["refresh_token"]},
    )
    assert refreshed_with_latest_body.status_code == 200

    # Old refresh token cannot be reused (test on fresh client without rotated cookie)
    fresh_anon = TestClient(client.app)
    reuse = fresh_anon.post("/api/v1/auth/refresh", json={"refresh_token": login_data["refresh_token"]})
    assert reuse.status_code == 401

    # 6. Forgot password + reset password
    forgot = anon.post("/api/v1/auth/forgot-password", json={"email": email})
    assert forgot.status_code == 200
    reset_tok = forgot.json().get("token_preview")
    assert reset_tok

    new_pw = "UpdatedStrongPass456!"
    reset = anon.post("/api/v1/auth/reset-password", json={"token": reset_tok, "new_password": new_pw})
    assert reset.status_code == 200

    # New password works, old fails
    assert anon.post("/api/v1/auth/login", json={"email": email, "password": password}).status_code == 401
    relogin = anon.post("/api/v1/auth/login", json={"email": email, "password": new_pw})
    assert relogin.status_code == 200

    # 7. Google OAuth state validation rejects tampered callback state
    bad_oauth = anon.post("/api/v1/auth/google/callback", json={"code": "fake_code", "state": "tampered-state"})
    assert bad_oauth.status_code == 400
