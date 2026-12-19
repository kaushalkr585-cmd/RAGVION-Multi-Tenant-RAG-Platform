"""Regression tests for Hybrid Context-Aware Suggestion System."""

from __future__ import annotations

import io
import json
from typing import Any, List, Optional

from fastapi.testclient import TestClient

from app.api.deps import get_llm_client
from app.db.database import SessionLocal
from app.db.models import DocumentRecord
from app.generation.groq_client import GroqLLMClient
from app.intelligence.router import QueryRouter
from app.main import app
from app.services.document_suggestions import clear_suggestion_cache
from tests.helpers import register_and_login


class _SpySuggestionLLM(GroqLLMClient):
    """Spy LLM client recording prompt invocations and returning deterministic JSON questions."""

    def __init__(self, responses: Optional[List[Any]] = None) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.calls: int = 0
        self.last_prompt: str = ""
        self._responses = list(responses) if responses is not None else []

    @property
    def is_live(self) -> bool:
        return True

    async def generate_prompt(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        model_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
    ) -> str:
        self.calls += 1
        self.last_prompt = prompt
        if self._responses:
            nxt = self._responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            if isinstance(nxt, list):
                return json.dumps(nxt)
            return str(nxt)
        return json.dumps(
            [
                "What latency benchmarks are reported across the uploaded documents?",
                "How does the hybrid retrieval pipeline combine dense and sparse scores?",
                "Which failure modes and limitations are highlighted in the report?",
                "What architectural trade-offs are documented for workspace isolation?",
            ]
        )


def test_empty_state_predefined_questions_route_to_general_chat() -> None:
    """All 9 Empty-State questions must route to general_chat without triggering retrieval."""
    empty_state_questions = [
        # RAG & Document Intelligence
        "How does Retrieval-Augmented Generation (RAG) work?",
        "Why is hybrid search better than dense retrieval?",
        "What is Reciprocal Rank Fusion (RRF)?",
        # AI & LLM Exploration
        "How do large language models understand context?",
        "What is the difference between embeddings and tokens?",
        "How does an AI agent differ from a traditional chatbot?",
        # Discover Ragvion
        "How can Ragvion help me analyze multiple research papers?",
        "How does document-grounded question answering work?",
        "What can I do with Ragvion's document intelligence?",
    ]

    router = QueryRouter()
    for question in empty_state_questions:
        decision = router.classify(question, has_user_documents=False)
        assert decision.mode == "general_chat", f"Expected general_chat for {question!r}, got {decision.mode}"
        assert decision.skip_retrieval is True, f"Expected skip_retrieval for {question!r}"
        assert decision.explicit_doc_intent is False, f"Expected explicit_doc_intent=False for {question!r}"

    # Grounded document question with active documents routes cleanly to RAG
    rag_decision = router.classify(
        "Extract statistics and numerical findings from my uploaded financial report.",
        has_user_documents=True,
    )
    assert rag_decision.mode == "rag"
    assert rag_decision.skip_retrieval is False


def test_authenticated_document_suggestions_lifecycle_and_caching(client: TestClient) -> None:
    """Verify EMPTY -> ignore PROCESSING -> READY -> cached -> selection change -> DELETE -> EMPTY."""
    clear_suggestion_cache()
    spy_llm = _SpySuggestionLLM()
    app.dependency_overrides[get_llm_client] = lambda: spy_llm

    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]

    # 1. EMPTY initially
    empty_res = client.post("/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4})
    assert empty_res.status_code == 200
    assert empty_res.json()["state"] == "empty"
    assert empty_res.json()["document_count"] == 0
    assert empty_res.json()["suggestions"] == []
    assert spy_llm.calls == 0

    # 2. Still EMPTY while a document row is processing (never generate prematurely)
    with SessionLocal() as db:
        owner_id = client.get("/api/v1/account/profile").json()["user_id"]
        pending_doc = DocumentRecord(
            id="doc-processing-only",
            owner_id=owner_id,
            workspace_id=ws_id,
            filename="indexing_in_progress.pdf",
            file_type="pdf",
            file_size_bytes=2048,
            sha256_hash="pending-hash",
            source="local",
            status="extracting",
            progress_pct=45,
        )
        db.add(pending_doc)
        db.commit()

    processing_res = client.post(
        "/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4}
    )
    assert processing_res.status_code == 200
    assert processing_res.json()["state"] == "empty"
    assert spy_llm.calls == 0

    # 3. Upload completed document -> READY with grounded prompt context
    doc1_content = (
        b"# Asterloop Q4 Telemetry Report\n\n"
        b"Mean retrieval recall reached 95.0% using hybrid RRF and cross-encoder reranking.\n"
        b"Limitations include memory growth on unsharded single-node Qdrant collections.\n"
    )
    up1 = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        files={"file": ("asterloop_q4_report.md", io.BytesIO(doc1_content), "text/markdown")},
    )
    assert up1.status_code == 201
    doc1_id = up1.json()["document_id"]

    ready_res = client.post(
        "/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4}
    )
    assert ready_res.status_code == 200
    data1 = ready_res.json()
    assert data1["state"] == "ready"
    assert data1["document_count"] == 1
    assert data1["cached"] is False
    assert 3 <= len(data1["suggestions"]) <= 5
    assert spy_llm.calls == 1
    assert "asterloop_q4_report.md" in spy_llm.last_prompt

    # 4. Subsequent request / page reload reuses cache with 0 repeat LLM calls
    cached_res = client.post(
        "/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4}
    )
    assert cached_res.status_code == 200
    data2 = cached_res.json()
    assert data2["state"] == "ready"
    assert data2["cached"] is True
    assert data2["fingerprint"] == data1["fingerprint"]
    assert data2["suggestions"] == data1["suggestions"]
    assert spy_llm.calls == 1

    # 5. force_refresh regenerates via LLM
    refresh_res = client.post(
        "/api/v1/documents/suggestions",
        json={"workspace_id": ws_id, "count": 4, "force_refresh": True},
    )
    assert refresh_res.status_code == 200
    assert refresh_res.json()["cached"] is False
    assert spy_llm.calls == 2

    # 6. Upload second doc -> fingerprint changes -> cache invalidated -> generates multi-doc set
    up2 = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        files={"file": ("budget_2027.csv", io.BytesIO(b"quarter,spend_usd\nQ1,42000\nQ2,51000\n"), "text/csv")},
    )
    assert up2.status_code == 201
    doc2_id = up2.json()["document_id"]

    two_docs_res = client.post(
        "/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4}
    )
    assert two_docs_res.status_code == 200
    data_two = two_docs_res.json()
    assert data_two["document_count"] == 2
    assert data_two["cached"] is False
    assert data_two["fingerprint"] != data1["fingerprint"]
    assert spy_llm.calls == 3

    # 7. Active selection subset -> hits doc1-only cache fingerprint cleanly
    subset_res = client.post(
        "/api/v1/documents/suggestions",
        json={"workspace_id": ws_id, "document_ids": [doc1_id], "count": 4},
    )
    assert subset_res.status_code == 200
    assert subset_res.json()["document_count"] == 1

    # 8. Delete all active docs -> immediately returns EMPTY
    assert client.delete(f"/api/v1/documents/{doc1_id}").status_code == 200
    assert client.delete(f"/api/v1/documents/{doc2_id}").status_code == 200

    after_del = client.post(
        "/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4}
    )
    assert after_del.status_code == 200
    assert after_del.json()["state"] == "empty"
    assert after_del.json()["document_count"] == 0
    assert after_del.json()["suggestions"] == []


def test_document_suggestions_error_fallback_is_not_cached(client: TestClient) -> None:
    """When LLM fails, return graceful metadata fallback in error state without caching the failure."""
    clear_suggestion_cache()
    spy_llm = _SpySuggestionLLM(
        responses=[
            RuntimeError("Groq 503 upstream timeout"),
            [
                "What security controls are listed in policy_overview.txt?",
                "How frequently are encryption keys rotated according to policy_overview.txt?",
                "Which compliance frameworks are referenced in policy_overview.txt?",
            ],
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: spy_llm

    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]
    up = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        files={"file": ("policy_overview.txt", io.BytesIO(b"Security controls and compliance frameworks: All encryption keys rotate every 90 days under SOC2 Type II."), "text/plain")},
    )
    assert up.status_code == 201

    err_res = client.post("/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4})
    assert err_res.status_code == 200
    err_data = err_res.json()
    assert err_data["state"] == "error"
    assert err_data["cached"] is False
    assert err_data["error"]
    assert 3 <= len(err_data["suggestions"]) <= 4
    assert any("policy_overview.txt" in q for q in err_data["suggestions"])
    assert spy_llm.calls == 1

    # Retry succeeds and must not serve the prior failed state from cache
    retry_res = client.post("/api/v1/documents/suggestions", json={"workspace_id": ws_id, "count": 4})
    assert retry_res.status_code == 200
    retry_data = retry_res.json()
    assert retry_data["state"] == "ready"
    assert retry_data["cached"] is False
    assert spy_llm.calls == 2
    assert retry_data["suggestions"][0].startswith("What security controls")


def test_document_suggestions_tenant_and_workspace_isolation(client: TestClient) -> None:
    """Ensure suggestions strictly honor tenant and workspace ownership boundaries."""
    clear_suggestion_cache()
    base = TestClient(client.app)
    _, headers_a = register_and_login(base, name="Suggestion Tenant A")
    _, headers_b = register_and_login(base, name="Suggestion Tenant B")

    ws_a1 = base.post("/api/v1/workspaces", json={"name": "Vault A1"}, headers=headers_a).json()["id"]
    ws_a2 = base.post("/api/v1/workspaces", json={"name": "Vault A2"}, headers=headers_a).json()["id"]

    up_a1 = base.post(
        f"/api/v1/documents/upload?workspace_id={ws_a1}",
        headers=headers_a,
        files={"file": ("secret_a1.txt", io.BytesIO(b"Confidential Apollo-99 launch cadence details."), "text/plain")},
    )
    assert up_a1.status_code == 201
    doc_a1 = up_a1.json()["document_id"]

    # Tenant B trying to inspect Tenant A's workspace_id and document_id is strictly rejected (404 workspace isolation)
    leak_attempt = base.post(
        "/api/v1/documents/suggestions",
        headers=headers_b,
        json={"workspace_id": ws_a1, "document_ids": [doc_a1], "count": 4},
    )
    assert leak_attempt.status_code == 404

    # Same user's empty second workspace ws_a2 must not receive ws_a1 suggestions
    ws_a2_res = base.post(
        "/api/v1/documents/suggestions",
        headers=headers_a,
        json={"workspace_id": ws_a2, "document_ids": [doc_a1], "count": 4},
    )
    assert ws_a2_res.status_code == 200
    assert ws_a2_res.json()["state"] == "empty"
    assert ws_a2_res.json()["suggestions"] == []


def test_guest_document_suggestions_isolation_and_lifecycle(client: TestClient) -> None:
    """Guest suggestions stay strictly scoped per guest session ID and reset on delete."""
    from tests.helpers import create_guest_session

    clear_suggestion_cache()
    spy_llm = _SpySuggestionLLM()
    app.dependency_overrides[get_llm_client] = lambda: spy_llm

    client_a = TestClient(client.app)
    client_b = TestClient(client.app)
    guest_a, _ = create_guest_session(client_a)
    guest_b, _ = create_guest_session(client_b)

    # Empty initially
    res0 = client_a.post("/api/v1/guest/documents/suggestions", json={"guest_session_id": guest_a})
    assert res0.status_code == 200
    assert res0.json()["state"] == "empty"

    # Upload guest doc
    up = client_a.post(
        f"/api/v1/guest/documents/upload?guest_session_id={guest_a}&strategy=recursive",
        files={"file": ("guest_notes.txt", io.BytesIO(b"Hybrid BM25 plus vector search achieves higher recall."), "text/plain")},
    )
    assert up.status_code == 201
    guest_doc_id = up.json()["document_id"]

    # Ready + cached
    res1 = client_a.post(
        "/api/v1/guest/documents/suggestions",
        json={"guest_session_id": guest_a, "document_ids": [guest_doc_id]},
    )
    assert res1.status_code == 200
    assert res1.json()["state"] == "ready"
    assert res1.json()["cached"] is False
    assert spy_llm.calls == 1

    res2 = client_a.post(
        "/api/v1/guest/documents/suggestions",
        json={"guest_session_id": guest_a, "document_ids": [guest_doc_id]},
    )
    assert res2.status_code == 200
    assert res2.json()["cached"] is True
    assert spy_llm.calls == 1

    # Guest B cannot access Guest A's document suggestions
    cross_guest = client_b.post(
        "/api/v1/guest/documents/suggestions",
        json={"guest_session_id": guest_b, "document_ids": [guest_doc_id]},
    )
    assert cross_guest.status_code == 200
    assert cross_guest.json()["state"] == "empty"
    assert cross_guest.json()["suggestions"] == []

    # Deleting removes doc and returns Guest A immediately to EMPTY
    del_res = client_a.delete(
        f"/api/v1/guest/documents/{guest_doc_id}?guest_session_id={guest_a}"
    )
    assert del_res.status_code == 200

    res3 = client_a.post(
        "/api/v1/guest/documents/suggestions",
        json={"guest_session_id": guest_a},
    )
    assert res3.status_code == 200
    assert res3.json()["state"] == "empty"
    assert res3.json()["suggestions"] == []
