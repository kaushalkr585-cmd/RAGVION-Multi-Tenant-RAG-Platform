"""Tests for Guest Mode Isolation, Zero Persistence Privacy, OAuth URL Repair & Password Policy."""

import io
import time
from fastapi.testclient import TestClient

from app.api.v1 import guest as guest_module
from app.db.database import SessionLocal
from app.db.models import (
    AuditLogRecord,
    Conversation,
    DocumentRecord,
    MessageRecord,
    TraceLogRecord,
    User,
)


def test_google_oauth_url_returns_valid_authorization_url(client: TestClient) -> None:
    """Ensure /auth/google/url always includes authorization_url pointing to accounts.google.com."""
    anon = TestClient(client.app)
    res = anon.get("/api/v1/auth/google/url?redirect_to=/workspace")
    if res.status_code == 200:
        data = res.json()
        assert data["authorization_url"].startswith("https://accounts.google.com/o/oauth2/v2/auth?")
        assert data["auth_url"] == data["authorization_url"]
        assert "undefined" not in data["authorization_url"]
        assert data["state"]
    else:
        assert res.status_code == 503


def test_password_complexity_enforced(client: TestClient) -> None:
    anon = TestClient(client.app)
    for weak in ["12345678", "onlyletters", "short1"]:
        res = anon.post(
            "/api/v1/auth/register",
            json={"name": "Weak PW", "email": "weak@example.com", "password": weak},
        )
        assert res.status_code == 422


def test_guest_mode_zero_db_persistence_and_isolation(client: TestClient) -> None:
    """Verify Guest uploads & streaming chat never write any conversation/document/trace/audit rows."""
    from tests.helpers import create_guest_session

    anon = TestClient(client.app)
    gid, _ = create_guest_session(anon)

    with SessionLocal() as db:
        before_users = db.query(User).count()
        before_convs = db.query(Conversation).count()
        before_msgs = db.query(MessageRecord).count()
        before_docs = db.query(DocumentRecord).count()
        before_traces = db.query(TraceLogRecord).count()
        before_audits = db.query(AuditLogRecord).count()

    # 1. Guest uploads temporary document
    up = anon.post(
        f"/api/v1/guest/documents/upload?guest_session_id={gid}",
        files={"file": ("temp_guest.txt", io.BytesIO(b"Ephemeral guest solar eclipse data: totality lasts 4 minutes."), "text/plain")},
    )
    assert up.status_code == 201
    assert up.json()["total_chunks"] >= 1

    # 2. Guest streams question over temporary doc
    stream = anon.post(
        "/api/v1/guest/chat/stream",
        json={
            "guest_session_id": gid,
            "message": "How long does totality last?",
            "strategy": "hybrid",
            "query_mode": "direct",
            "top_k": 2,
        },
    )
    assert stream.status_code == 200
    assert "event: token" in stream.text
    assert "event: sources" in stream.text
    assert "temp_guest.txt" in stream.text
    assert "event: done" in stream.text

    # 3. Verify ZERO SQL DB rows written for guest activity
    with SessionLocal() as db:
        assert db.query(User).count() == before_users
        assert db.query(Conversation).count() == before_convs
        assert db.query(MessageRecord).count() == before_msgs
        assert db.query(DocumentRecord).count() == before_docs
        assert db.query(TraceLogRecord).count() == before_traces
        assert db.query(AuditLogRecord).count() == before_audits

    # 4. Authenticated user MUST NOT retrieve guest's temporary document
    leak_check = client.post(
        "/api/v1/retrieval/search",
        json={"query": "solar eclipse totality", "strategy": "hybrid", "top_k": 5},
    )
    assert leak_check.status_code == 200
    assert all(r["filename"] != "temp_guest.txt" for r in leak_check.json()["results"])

    # 5. TTL expiration purges guest vectors automatically
    guest_module._GUEST_SESSION_EXPIRY[gid] = time.time() - 10
    anon2 = TestClient(client.app)
    gid2, _ = create_guest_session(anon2)
    clean_stream = anon2.post(
        "/api/v1/guest/chat/stream",
        json={
            "guest_session_id": gid2,
            "message": "Explain Hybrid Retrieval",
            "strategy": "hybrid",
            "query_mode": "direct",
        },
    )
    assert clean_stream.status_code == 200
    assert gid not in guest_module._GUEST_SESSION_EXPIRY
