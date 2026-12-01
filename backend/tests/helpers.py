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
