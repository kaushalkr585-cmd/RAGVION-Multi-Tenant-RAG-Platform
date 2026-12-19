"""Shared authentication helper for backend integration tests."""

from typing import Dict, Tuple
from uuid import uuid4
from fastapi.testclient import TestClient


def register_and_login(
    client: TestClient,
    email: str | None = None,
    password: str = "StrongPass123!",
    name: str = "Test User",
) -> Tuple[str, Dict[str, str]]:
    """Register a user via /auth/register and return (user_id, auth_headers)."""
    target_email = email or f"user_{uuid4().hex[:8]}@example.com"
    reg_res = client.post(
        "/api/v1/auth/register",
        json={"name": name, "email": target_email, "password": password},
    )
    if reg_res.status_code == 409:
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": target_email, "password": password},
        )
        assert login_res.status_code == 200, login_res.text
        data = login_res.json()
    else:
        assert reg_res.status_code == 201, reg_res.text
        data = reg_res.json()

    token = data["access_token"]
    user_id = data["user"]["id"]
    headers = {"Authorization": f"Bearer {token}"}
    return user_id, headers


def create_guest_session(
    client: TestClient,
    *,
    new: bool = True,
) -> Tuple[str, Dict[str, str]]:
    """Establish a cryptographically signed guest session cookie on client and return (guest_id, csrf_headers)."""
    res = client.post(f"/api/v1/guest/session?new={'true' if new else 'false'}")
    assert res.status_code == 200, res.text
    data = res.json()
    csrf_headers = {"X-Guest-CSRF": data["csrf_token"]}
    client.headers.update(csrf_headers)
    return data["guest_session_id"], csrf_headers
