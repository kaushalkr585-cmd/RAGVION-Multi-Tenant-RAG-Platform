"""Multi-Tenant Authorization & Data Isolation Security Tests."""

import io
from fastapi.testclient import TestClient

from tests.helpers import register_and_login


def test_cross_tenant_isolation_across_all_resources(client: TestClient) -> None:
    base = TestClient(client.app)
    _, headers_a = register_and_login(base, name="Tenant A")
    _, headers_b = register_and_login(base, name="Tenant B")

    # Tenant A creates workspace, uploads secret document, and creates a chat thread
    ws_a = base.post("/api/v1/workspaces", json={"name": "Secret Vault A"}, headers=headers_a).json()["id"]
    up_a = base.post(
        f"/api/v1/documents/upload?workspace_id={ws_a}",
        headers=headers_a,
        files={"file": ("secret_a.txt", io.BytesIO(b"Project Helios launch code is 9942-ALPHA."), "text/plain")},
    )
    assert up_a.status_code == 201
    doc_a = up_a.json()["document_id"]

    chat_a = base.post(
        "/api/v1/chat/completions",
        headers=headers_a,
        json={"message": "What is the Project Helios launch code?"},
    )
    assert chat_a.status_code == 200
    conv_a = chat_a.json()["conversation_id"]
    trace_a = chat_a.json()["trace_id"]

    # Tenant B MUST NOT read Tenant A's document status, delete it, list it, or search it
    assert base.get(f"/api/v1/documents/{doc_a}/status", headers=headers_b).status_code == 404
    assert base.delete(f"/api/v1/documents/{doc_a}", headers=headers_b).status_code == 404
    assert all(d["document_id"] != doc_a for d in base.get("/api/v1/documents", headers=headers_b).json())

    search_b = base.post(
        "/api/v1/retrieval/search",
        headers=headers_b,
        json={"query": "Project Helios 9942-ALPHA", "strategy": "hybrid", "top_k": 5},
    ).json()
    assert search_b["results"] == []

    # Tenant B MUST NOT access Tenant A's conversation or trace
    assert base.get(f"/api/v1/chat/conversations/{conv_a}", headers=headers_b).status_code == 404
    assert base.get(f"/api/v1/chat/conversations/{conv_a}/messages", headers=headers_b).status_code == 404
    assert base.get(f"/api/v1/observability/traces/{trace_a}", headers=headers_b).status_code == 404
    assert base.patch(f"/api/v1/workspaces/{ws_a}", json={"name": "Hijacked"}, headers=headers_b).status_code == 404
