"""Milestone 1 P0 Regression Tests: Multi-Tenant & Guest Isolation.

Covers:
- BUG-01: ExperimentManager cross-tenant disclosure, overwrite, and deletion.
- BUG-02: Guest & BM25 cross-tenant and demo document deletion.
- BUG-02B: Cryptographically signed guest sessions, expiry, CSRF, and anti-impersonation.
"""

import io
import time
from fastapi.testclient import TestClient
import pytest

from app.api.deps import get_bm25_index
from app.core.security import (
    GUEST_SESSION_COOKIE_NAME,
    create_guest_session_token,
)
from app.main import app
from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.document import TextChunk
from tests.helpers import create_guest_session, register_and_login


def _custom_experiment_payload(exp_id: str, name: str = "Tenant A Custom Exp") -> dict:
    return {
        "experiment_id": exp_id,
        "name": name,
        "description": "Confidential tenant experiment",
        "status": "active",
        "variants": [
            {
                "name": "arm_control",
                "description": "Control",
                "retrieval_strategy": "hybrid",
                "top_k": 4,
                "traffic_weight": 0.5,
                "is_control": True,
            },
            {
                "name": "arm_challenger",
                "description": "Challenger",
                "retrieval_strategy": "hybrid_rerank",
                "top_k": 4,
                "traffic_weight": 0.5,
                "is_control": False,
            },
        ],
    }


def test_bug01_experiment_cross_tenant_isolation(client: TestClient) -> None:
    """Tenant A's experiments cannot be listed, read, overwritten, or deleted by Tenant B."""
    base = TestClient(client.app)
    _, headers_a = register_and_login(base, name="Tenant A")
    _, headers_b = register_and_login(base, name="Tenant B")

    exp_id = "tenant_a_secret_exp"
    create_a = base.post(
        "/api/v1/experiments",
        json=_custom_experiment_payload(exp_id, name="Tenant A Original"),
        headers=headers_a,
    )
    assert create_a.status_code == 201, create_a.text

    # Tenant B cannot list Tenant A's experiment
    list_b = base.get("/api/v1/experiments", headers=headers_b)
    assert list_b.status_code == 200
    ids_b = {e["experiment_id"] for e in list_b.json()}
    assert exp_id not in ids_b
    assert "rag_retrieval_v1" in ids_b

    # Tenant B cannot retrieve, assign, or report on Tenant A's experiment
    assert base.get(f"/api/v1/experiments/{exp_id}", headers=headers_b).status_code == 404
    assert base.get(f"/api/v1/experiments/{exp_id}/assignment", headers=headers_b).status_code == 404
    assert base.get(f"/api/v1/experiments/{exp_id}/report", headers=headers_b).status_code == 404

    # Tenant B cannot overwrite Tenant A's experiment ID
    overwrite_b = base.post(
        "/api/v1/experiments",
        json=_custom_experiment_payload(exp_id, name="Hijacked By B"),
        headers=headers_b,
    )
    assert overwrite_b.status_code == 409

    # Tenant B cannot delete Tenant A's experiment
    del_b = base.delete(f"/api/v1/experiments/{exp_id}", headers=headers_b)
    assert del_b.status_code == 404

    # Tenant A still sees, updates, and deletes its own experiment
    get_a = base.get(f"/api/v1/experiments/{exp_id}", headers=headers_a)
    assert get_a.status_code == 200
    assert get_a.json()["name"] == "Tenant A Original"

    update_a = base.post(
        "/api/v1/experiments",
        json=_custom_experiment_payload(exp_id, name="Tenant A Updated"),
        headers=headers_a,
    )
    assert update_a.status_code == 201
    assert update_a.json()["name"] == "Tenant A Updated"

    # Built-in templates remain immutable
    assert (
        base.post(
            "/api/v1/experiments",
            json=_custom_experiment_payload("rag_retrieval_v1", name="Overwrite Builtin"),
            headers=headers_a,
        ).status_code
        == 403
    )
    assert base.delete("/api/v1/experiments/rag_retrieval_v1", headers=headers_a).status_code == 403

    # Legitimate owner can delete their own experiment
    del_a = base.delete(f"/api/v1/experiments/{exp_id}", headers=headers_a)
    assert del_a.status_code == 200
    assert base.get(f"/api/v1/experiments/{exp_id}", headers=headers_a).status_code == 404


def test_bug02_bm25_delete_requires_ownership_and_blocks_cross_tenant_or_demo_wipe(
    client: TestClient,
) -> None:
    """BM25 deletion requires user_id ownership and blocks cross-tenant/demo deletion."""
    bm25 = BM25Index()
    bm25.index_chunks(
        [
            TextChunk(
                chunk_id="chunk-a-1",
                document_id="tenant_a_doc",
                text="Secret Tenant A launch protocol alpha-99.",
                chunk_index=0,
                page_number=1,
                char_count=41,
                metadata={"user_id": "tenant_a", "workspace_id": "ws_a", "filename": "a.txt"},
            ),
            TextChunk(
                chunk_id="chunk-b-1",
                document_id="tenant_a_doc",
                text="Tenant B unrelated note.",
                chunk_index=0,
                page_number=1,
                char_count=24,
                metadata={"user_id": "tenant_b", "workspace_id": "ws_b", "filename": "b.txt"},
            ),
        ]
    )

    with pytest.raises(ValueError):
        bm25.delete_by_document("tenant_a_doc", user_id="")

    # Tenant B attempt only removes Tenant B's own chunks, never Tenant A's
    removed_by_b = bm25.delete_by_document("tenant_a_doc", user_id="tenant_b")
    assert removed_by_b == 1
    assert bm25.has_document("tenant_a_doc")
    assert len(bm25.search("alpha-99", top_k=2, user_id="tenant_a")) == 1

    # API-level: Tenant A uploads document; Guest B & Tenant B cannot wipe it
    base = TestClient(client.app)
    _, headers_a = register_and_login(base, name="Doc Owner A")
    _, headers_b = register_and_login(base, name="Doc Attacker B")

    up_a = base.post(
        "/api/v1/documents/upload",
        headers=headers_a,
        files={"file": ("secret_bm25.txt", io.BytesIO(b"Confidential keyword ZEBRA-7712."), "text/plain")},
    )
    assert up_a.status_code == 201
    doc_a_id = up_a.json()["document_id"]

    guest_b = TestClient(client.app)
    _, guest_b_csrf = create_guest_session(guest_b)
    assert guest_b.delete(f"/api/v1/guest/documents/{doc_a_id}", headers=guest_b_csrf).status_code == 404
    assert guest_b.delete(
        "/api/v1/guest/documents/demo-ragvion-overview", headers=guest_b_csrf
    ).status_code == 403
    assert base.delete(f"/api/v1/documents/{doc_a_id}", headers=headers_b).status_code == 404

    # Tenant A's document remains searchable via BM25
    search_a = base.post(
        "/api/v1/retrieval/search",
        headers=headers_a,
        json={"query": "ZEBRA-7712", "strategy": "bm25", "top_k": 5},
    )
    assert search_a.status_code == 200
    assert any(r["document_id"] == doc_a_id for r in search_a.json()["results"])

    # Legitimate owner A can delete their document
    assert base.delete(f"/api/v1/documents/{doc_a_id}", headers=headers_a).status_code == 200
    active_bm25 = (app.dependency_overrides.get(get_bm25_index) or get_bm25_index)()
    assert not active_bm25.has_document(doc_a_id)


def test_bug02b_signed_guest_sessions_prevent_impersonation_and_tampering(
    client: TestClient,
) -> None:
    """Tampered, expired, mismatched, or unsigned guest sessions are rejected; valid guest mode works."""
    guest_a = TestClient(client.app)
    gid_a, csrf_a = create_guest_session(guest_a)

    # Upload a document as Guest A
    up_a = guest_a.post(
        "/api/v1/guest/documents/upload",
        headers=csrf_a,
        files={"file": ("guest_secret.txt", io.BytesIO(b"Guest A private passphrase PHOENIX-42."), "text/plain")},
    )
    assert up_a.status_code == 201, up_a.text
    doc_a_id = up_a.json()["document_id"]

    # 1. Anonymous user trying to impersonate Guest A via query/body without signed cookie is rejected
    anon = TestClient(client.app)
    assert anon.get(f"/api/v1/guest/documents/{doc_a_id}/preview?guest_session_id={gid_a}").status_code == 401
    assert anon.delete(f"/api/v1/guest/documents/{doc_a_id}?guest_session_id={gid_a}").status_code == 401
    assert (
        anon.post(
            "/api/v1/guest/chat/stream",
            json={"guest_session_id": gid_a, "message": "What is the passphrase?", "document_id": doc_a_id},
        ).status_code
        == 401
    )

    # 2. Tampered cookie signature or modified session ID is rejected
    tampered = TestClient(client.app)
    raw_cookie = guest_a.cookies.get(GUEST_SESSION_COOKIE_NAME)
    assert raw_cookie is not None
    parts = raw_cookie.split(".")
    parts[0] = "guest_forgedvictim001"
    tampered.cookies.set(GUEST_SESSION_COOKIE_NAME, ".".join(parts))
    assert tampered.get(f"/api/v1/guest/documents/{doc_a_id}/preview").status_code == 401
    assert tampered.post("/api/v1/guest/session").status_code == 401

    # 3. Expired cookie is rejected on resource endpoints and safely renewed with a new ID on POST /session
    expired_token, _ = create_guest_session_token(gid_a, ttl_minutes=-1)
    expired_client = TestClient(client.app)
    expired_client.cookies.set(GUEST_SESSION_COOKIE_NAME, expired_token)
    assert expired_client.get(f"/api/v1/guest/documents/{doc_a_id}/preview").status_code == 401
    renewed = expired_client.post("/api/v1/guest/session")
    assert renewed.status_code == 200
    assert renewed.json()["guest_session_id"] != gid_a

    # 4. Guest B with their own valid signed cookie cannot access or delete Guest A's doc
    guest_b = TestClient(client.app)
    gid_b, csrf_b = create_guest_session(guest_b)
    assert guest_b.get(f"/api/v1/guest/documents/{doc_a_id}/preview").status_code == 404
    assert guest_b.get(f"/api/v1/guest/documents/{doc_a_id}/content").status_code == 404
    assert guest_b.delete(f"/api/v1/guest/documents/{doc_a_id}", headers=csrf_b).status_code == 404
    # Passing Guest A's ID with Guest B's cookie fails with 403 mismatch
    assert (
        guest_b.post(
            "/api/v1/guest/chat/stream",
            headers=csrf_b,
            json={"guest_session_id": gid_a, "message": "Read Guest A doc"},
        ).status_code
        == 403
    )

    # 5. CSRF enforcement on cookie-authenticated mutations
    assert guest_a.delete(f"/api/v1/guest/documents/{doc_a_id}", headers={"X-Guest-CSRF": "wrong-csrf"}).status_code == 403
    assert (
        guest_a.delete(
            f"/api/v1/guest/documents/{doc_a_id}",
            headers={**csrf_a, "Origin": "https://evil.example"},
        ).status_code
        == 403
    )

    # 6. Legitimate Guest A chat, demo query, and delete still work
    chat_a = guest_a.post(
        "/api/v1/guest/chat/stream",
        headers=csrf_a,
        json={"message": "What is the private passphrase?", "document_id": doc_a_id, "strategy": "hybrid"},
    )
    assert chat_a.status_code == 200
    assert "guest_secret.txt" in chat_a.text

    demo_chat = guest_b.post(
        "/api/v1/guest/chat/stream",
        headers=csrf_b,
        json={"message": "What embedding model does Ragvion use?", "include_demo_knowledge": True},
    )
    assert demo_chat.status_code == 200
    assert "event: done" in demo_chat.text

    del_a = guest_a.delete(f"/api/v1/guest/documents/{doc_a_id}", headers=csrf_a)
    assert del_a.status_code == 200
    assert guest_a.get(f"/api/v1/guest/documents/{doc_a_id}/preview").status_code == 404
