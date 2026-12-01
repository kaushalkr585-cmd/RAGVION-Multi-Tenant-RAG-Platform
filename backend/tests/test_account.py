"""Tests for Account, Authentication, Google Drive Session, Preferences & Delete Endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.helpers import register_and_login


@pytest.fixture
def test_client() -> TestClient:
    return TestClient(create_app())


def test_account_signin_signout_preferences_and_delete(test_client: TestClient) -> None:
    # 1. Register & Sign in
    uid, headers = register_and_login(test_client, name="Kushal Dev")
    prof_res = test_client.get("/api/v1/account/profile", headers=headers)
    assert prof_res.status_code == 200
    assert prof_res.json()["user_id"] == uid
    assert prof_res.json()["signed_in"] is True

    # 2. Update preferences (dark mode + semantic chunking)
    prefs = {
        "theme": "dark",
        "default_retrieval_strategy": "hybrid",
        "default_query_mode": "decompose",
        "default_chunking_strategy": "semantic",
        "default_chunk_size": 600,
        "default_top_k": 5,
        "enable_guardrails": True,
        "mask_pii_in_traces": True,
        "enable_streaming": True,
        "participate_ab_tests": False,
    }
    pref_res = test_client.put("/api/v1/account/preferences", json=prefs, headers=headers)
    assert pref_res.status_code == 200
    assert pref_res.json()["preferences"]["theme"] == "dark"

    # 3. Google Drive disconnect & reconnect
    disc_res = test_client.post("/api/v1/account/gdrive/disconnect", headers=headers)
    assert disc_res.status_code == 200
    assert disc_res.json()["google_drive"]["connected"] is False

    conn_res = test_client.post(
        "/api/v1/account/gdrive/connect",
        json={"account_email": "kushal@gmail.com", "folder_id": "folder_astro"},
        headers=headers,
    )
    assert conn_res.status_code == 200
    assert conn_res.json()["google_drive"]["connected"] is True

    # 4. Logout & re-check
    out_res = test_client.post("/api/v1/auth/logout", headers=headers)
    assert out_res.status_code == 200

    # Re-login to delete account
    uid2, headers2 = register_and_login(test_client, name="Delete Candidate")
    del_res = test_client.delete("/api/v1/account", headers=headers2)
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"
    assert del_res.json()["deleted_user_id"] == uid2
