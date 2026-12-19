"""Integration and regression tests for Evidence-Grounded Suggested Questions & Answer Consistency.

Covers single-document, multi-document comparison, numerical extraction, answerability
filtering, stale/deleted/reindexed document handling, multi-tenant/workspace isolation,
guest mode end-to-end flow, manual comparison decomposition, and quantitative metrics
(answerability rate, retrieval success rate, citation accuracy, unsupported suggestion rate).
"""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

from app.api.deps import get_llm_client, get_vector_store
from app.core.errors import VectorStoreError
from app.db.database import SessionLocal
from app.db.models import DocumentChunkRecord, DocumentRecord
from app.generation.groq_client import GroqLLMClient
from app.intelligence.query_transform import heuristic_decompose_query
from app.main import app
from app.services.document_suggestions import (
    DocumentContextInput,
    ChunkSnippet,
    clear_suggestion_cache,
    generate_document_suggestions,
    validate_suggestion_answerability,
)
from tests.helpers import register_and_login


def _parse_sse_events(body: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_raw = ""
        for ln in block.splitlines():
            if ln.startswith("event:"):
                ev_name = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                data_raw = ln.split(":", 1)[1].strip()
        if data_raw:
            try:
                events.append({"event": ev_name, "data": json.loads(data_raw)})
            except Exception:
                events.append({"event": ev_name, "data": data_raw})
    return events


class _ComparisonEvidenceLLM(GroqLLMClient):
    """Deterministic live-style LLM mock returning grounded JSON suggestions & comparative answers."""

    def __init__(self, candidate_payloads: Optional[List[Dict[str, Any]]] = None) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.candidate_payloads = candidate_payloads or []
        self.prompt_calls = 0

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
        self.prompt_calls += 1
        if "Decompose" in prompt:
            q_line = [ln for ln in prompt.splitlines() if ln.startswith("Question:")]
            raw_q = q_line[0].replace("Question:", "").strip() if q_line else prompt
            return "\n".join(heuristic_decompose_query(raw_q))
        return json.dumps(self.candidate_payloads)

    async def generate(
        self,
        query: str,
        context_chunks,
        history=None,
    ) -> str:
        parts: List[str] = []
        async for tok in self.generate_stream(query=query, context_chunks=context_chunks, history=history):
            parts.append(tok)
        return "".join(parts)

    async def generate_stream(
        self,
        query: str,
        context_chunks,
        history=None,
        timing_callback=None,
    ):
        # Emit grounded factual sentences referencing exact numbers & filenames from supplied chunks
        clauses: List[str] = []
        for idx, chunk in enumerate(context_chunks, start=1):
            snippet = " ".join(chunk.text.strip().split())
            clauses.append(f"From {chunk.filename} (Page {chunk.page_number or 1}): {snippet} [{idx}]")
        yield " ".join(clauses) if clauses else "The uploaded documents do not contain enough evidence."

    async def generate_conversational_gap_stream(
        self,
        query: str,
        history=None,
        available_filenames=None,
    ):
        yield f"Insufficient verified evidence in available documents for: {query[:120]}"

    async def generate_conversational_gap(
        self,
        query: str,
        history=None,
        available_filenames=None,
    ) -> str:
        return f"Insufficient verified evidence in available documents for: {query[:120]}"

    async def generate_general(
        self,
        query: str,
        history=None,
        system_prompt_override: Optional[str] = None,
    ) -> str:
        return f"General AI knowledge: {query[:120]}"

    async def generate_general_fallback(
        self,
        query: str,
        history=None,
        available_filenames=None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        return f"General AI knowledge: {query[:120]}"


def _upload_text_doc(client: TestClient, ws_id: str, filename: str, text: str) -> str:
    res = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        files={"file": (filename, io.BytesIO(text.encode("utf-8")), "text/markdown")},
    )
    assert res.status_code == 201, res.text
    return res.json()["document_id"]


def test_answerability_validator_blocks_unsupported_and_partial_comparisons() -> None:
    """Comparison validation rejects missing numbers, partial comparisons, and fabricated policies."""
    sec_ctx = DocumentContextInput(
        document_id="doc-sec",
        filename="05_security_and_data_handling.md",
        file_type="md",
        chunk_count=1,
        chunking_strategy="recursive",
        chunks=[
            ChunkSnippet(
                chunk_id="chunk-sec-1",
                document_id="doc-sec",
                filename="05_security_and_data_handling.md",
                chunk_index=0,
                page_number=1,
                section=None,
                text="Security & Data Handling Policy: Support attachments follow a 180-day retention rule before automated purge.",
            )
        ],
    )
    prod_ctx = DocumentContextInput(
        document_id="doc-prod",
        filename="02_product.md",
        file_type="md",
        chunk_count=1,
        chunking_strategy="recursive",
        chunks=[
            ChunkSnippet(
                chunk_id="chunk-prod-1",
                document_id="doc-prod",
                filename="02_product.md",
                chunk_index=0,
                page_number=2,
                section=None,
                text="Product Onboarding Guide: Standard deployment requires a 2-4 week implementation timeline with dedicated engineering.",
            )
        ],
    )

    # 1. Fully supported two-doc numerical comparison -> ANSWERABLE
    valid = validate_suggestion_answerability(
        question="How does the 180-day retention rule in Security & Data Handling compare to the 2-4 week implementation timeline in Product?",
        contexts=[sec_ctx, prod_ctx],
        supporting_chunk_ids=["chunk-sec-1", "chunk-prod-1"],
        comparison_components=[
            "180-day retention rule in Security & Data Handling",
            "2-4 week implementation timeline in Product",
        ],
    )
    assert valid.answerability == "ANSWERABLE"
    assert valid.is_comparison is True
    assert set(valid.document_ids) == {"doc-sec", "doc-prod"}
    assert set(valid.chunk_ids) == {"chunk-sec-1", "chunk-prod-1"}

    # 2. Comparison where ONE component is fabricated ("90-day SLA credit") -> PARTIALLY_ANSWERABLE (must not be shown as ANSWERABLE)
    partial = validate_suggestion_answerability(
        question="How does the 180-day retention rule in Security & Data Handling compare to the 90-day SLA credit refund?",
        contexts=[sec_ctx, prod_ctx],
        supporting_chunk_ids=["chunk-sec-1"],
        comparison_components=[
            "180-day retention rule in Security & Data Handling",
            "90-day SLA credit refund",
        ],
    )
    assert partial.answerability in ("PARTIALLY_ANSWERABLE", "UNANSWERABLE")
    assert partial.answerability != "ANSWERABLE"

    # 3. Single-document numerical extraction -> ANSWERABLE
    single_num = validate_suggestion_answerability(
        question="What is the 180-day retention rule for support attachments?",
        contexts=[sec_ctx],
        supporting_chunk_ids=["chunk-sec-1"],
    )
    assert single_num.answerability == "ANSWERABLE"
    assert single_num.evidence[0].page_number == 1

    # 4. Completely unsupported -> UNANSWERABLE
    unsupported = validate_suggestion_answerability(
        question="What cryptographic quantum key exchange curve is mandated for orbital satellites?",
        contexts=[sec_ctx, prod_ctx],
    )
    assert unsupported.answerability == "UNANSWERABLE"


def test_end_to_end_multi_doc_comparison_suggestion_and_manual_query(client: TestClient) -> None:
    """Generate suggestion -> click via SSE + /completions -> verify BOTH docs & numerical facts retrieved and cited."""
    clear_suggestion_cache()
    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]

    sec_doc_id = _upload_text_doc(
        client,
        ws_id,
        "security_and_data_handling.md",
        (
            "# Security & Data Handling\n\n"
            "Support attachments and encrypted telemetry logs follow a strict 180-day retention rule "
            "before scheduled deletion."
        ),
    )
    prod_doc_id = _upload_text_doc(
        client,
        ws_id,
        "product_onboarding.md",
        (
            "# Product Rollout\n\n"
            "Enterprise deployments complete within a 2-4 week implementation timeline covering SSO setup "
            "and workspace migration."
        ),
    )

    with SessionLocal() as db:
        sec_chunk = (
            db.query(DocumentChunkRecord)
            .filter(DocumentChunkRecord.document_id == sec_doc_id)
            .first()
        )
        prod_chunk = (
            db.query(DocumentChunkRecord)
            .filter(DocumentChunkRecord.document_id == prod_doc_id)
            .first()
        )
        assert sec_chunk is not None and prod_chunk is not None
        sec_cid, prod_cid = sec_chunk.id, prod_chunk.id

    comp_question = (
        "How does the 180-day retention rule in Security & Data Handling compare "
        "to the 2-4 week implementation timeline in Product?"
    )
    mock_llm = _ComparisonEvidenceLLM(
        candidate_payloads=[
            {
                "question": comp_question,
                "supporting_chunk_ids": [sec_cid, prod_cid],
                "comparison_components": [
                    "180-day retention rule in Security & Data Handling",
                    "2-4 week implementation timeline in Product",
                ],
            },
            {
                # Unsupported hallucinated question MUST be filtered out!
                "question": "Compare the 99.999% uptime penalty rebate to the 12-hour onsite hardware replacement SLA.",
                "supporting_chunk_ids": [sec_cid],
                "comparison_components": [
                    "99.999% uptime penalty rebate",
                    "12-hour onsite hardware replacement SLA",
                ],
            },
            {
                "question": "What 180-day retention rule applies to support attachments?",
                "supporting_chunk_ids": [sec_cid],
                "comparison_components": [],
            },
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: mock_llm

    try:
        # 1. Generate evidence-grounded suggestions across the 2 active documents
        sug_res = client.post(
            "/api/v1/documents/suggestions",
            json={
                "workspace_id": ws_id,
                "document_ids": [sec_doc_id, prod_doc_id],
                "count": 4,
            },
        )
        assert sug_res.status_code == 200, sug_res.text
        sug_data = sug_res.json()
        assert sug_data["state"] == "ready"
        assert comp_question in sug_data["suggestions"]
        assert all("99.999%" not in q for q in sug_data["suggestions"])

        grounded = sug_data["grounded_suggestions"]
        assert len(grounded) == len(sug_data["suggestions"])
        comp_item = next(g for g in grounded if g["question"] == comp_question)
        assert comp_item["answerability"] == "ANSWERABLE"
        assert set(comp_item["document_ids"]) == {sec_doc_id, prod_doc_id}
        assert set(comp_item["chunk_ids"]) == {sec_cid, prod_cid}

        # 2. Click suggestion -> /chat/stream with multi-doc scope & provenance
        conv_res = client.post("/api/v1/chat/conversations", json={"title": "Comparison Click", "workspace_id": ws_id})
        conv_id = conv_res.json()["id"]

        stream_res = client.post(
            "/api/v1/chat/stream",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": comp_item["question"],
                "document_ids": [sec_doc_id, prod_doc_id],
                "suggestion_evidence": {
                    "document_ids": comp_item["document_ids"],
                    "chunk_ids": comp_item["chunk_ids"],
                    "components": comp_item["components"],
                },
                "strategy": "hybrid_rerank",
                "query_mode": "rewrite",
                "top_k": 4,
            },
        )
        assert stream_res.status_code == 200
        events = _parse_sse_events(stream_res.text)
        sources_evt = next(e for e in events if e["event"] == "sources")
        meta_evt = next(e for e in events if e["event"] == "metadata")
        answer_text = "".join(e["data"].get("delta", "") for e in events if e["event"] == "token")

        retrieved_doc_ids = {s["document_id"] for s in sources_evt["data"]["sources"]}
        assert {sec_doc_id, prod_doc_id}.issubset(retrieved_doc_ids)
        assert "180-day" in answer_text
        assert "2-4 week" in answer_text
        assert len(sources_evt["data"]["citations"]) >= 2
        assert meta_evt["data"]["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"

        # 3. Manually typed identical comparison question WITHOUT suggestion_evidence (default rewrite mode)
        manual_res = client.post(
            "/api/v1/chat/completions",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": comp_question,
                "document_ids": [sec_doc_id, prod_doc_id],
                "strategy": "hybrid_rerank",
                "query_mode": "rewrite",
                "top_k": 4,
            },
        )
        assert manual_res.status_code == 200
        manual_data = manual_res.json()
        manual_doc_ids = {s["document_id"] for s in manual_data["sources"]}
        assert {sec_doc_id, prod_doc_id}.issubset(manual_doc_ids)
        assert manual_data["guardrails"]["unsupported_question"] is False
        assert manual_data["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"

        # 4. With 2 active documents selected, Ragvion capability / general knowledge questions
        # must still route to general_chat rather than wrongly locking onto documents
        gen_res = client.post(
            "/api/v1/chat/completions",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": "How does Ragvion's hybrid retrieval pipeline work?",
                "document_ids": [sec_doc_id, prod_doc_id],
            },
        )
        assert gen_res.status_code == 200
        assert gen_res.json()["conversation_mode"] == "general_chat"
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_partial_comparison_manual_query_succeeds_without_false_refusal(client: TestClient) -> None:
    """When one comparison side exists and the other does not, manual comparison query answers the supported side transparently."""
    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]
    sec_doc_id = _upload_text_doc(
        client,
        ws_id,
        "retention_only.md",
        "Support attachments follow a 180-day retention rule under SOC2 compliance.",
    )
    mock_llm = _ComparisonEvidenceLLM()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        conv_res = client.post("/api/v1/chat/conversations", json={"title": "Partial Compare", "workspace_id": ws_id})
        conv_id = conv_res.json()["id"]
        res = client.post(
            "/api/v1/chat/completions",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": "How does the 180-day retention rule compare to the quantum telemetry rebate schedule?",
                "document_ids": [sec_doc_id],
                "strategy": "hybrid",
                "query_mode": "rewrite",
                "top_k": 4,
            },
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["guardrails"]["unsupported_question"] is False
        assert "180-day" in payload["answer"]
        assert len(payload["citations"]) >= 1
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_deleted_reindexed_and_stale_chunk_provenance_handling(client: TestClient) -> None:
    """Deleted or reindexed docs must be flagged cleanly; stale chunks must never be trusted."""
    clear_suggestion_cache()
    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]
    doc_id = _upload_text_doc(
        client,
        ws_id,
        "ephemeral_policy.md",
        "All API keys rotate automatically every 30 days under policy SEC-09.",
    )
    with SessionLocal() as db:
        chunk_row = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).first()
        assert chunk_row is not None
        stale_chunk_id = chunk_row.id

    mock_llm = _ComparisonEvidenceLLM()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        conv_id = client.post("/api/v1/chat/conversations", json={"title": "Stale Check", "workspace_id": ws_id}).json()["id"]

        # 1. Reindexed case: delete chunk row and simulate replacement chunk ID on same doc
        with SessionLocal() as db:
            row = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.id == stale_chunk_id).first()
            assert row is not None
            db.delete(row)
            db.commit()

        reindex_res = client.post(
            "/api/v1/chat/stream",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": "Explain the 30 days API key rotation rule.",
                "document_ids": [doc_id],
                "suggestion_evidence": {
                    "document_ids": [doc_id],
                    "chunk_ids": [stale_chunk_id],
                    "components": [],
                },
                "strategy": "hybrid",
                "query_mode": "rewrite",
            },
        )
        assert reindex_res.status_code == 200
        reindex_meta = next(e for e in _parse_sse_events(reindex_res.text) if e["event"] == "metadata")["data"]
        assert "suggestion_evidence:stale_or_missing" in reindex_meta["execution_trace"]

        # 2. Deleted document case -> transparent explanation + no hallucinated answer
        del_res = client.delete(f"/api/v1/documents/{doc_id}")
        assert del_res.status_code == 200

        deleted_res = client.post(
            "/api/v1/chat/stream",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": "Explain the 30 days API key rotation rule.",
                "document_ids": [doc_id],
                "suggestion_evidence": {
                    "document_ids": [doc_id],
                    "chunk_ids": [stale_chunk_id],
                    "components": [],
                },
                "strategy": "hybrid",
                "query_mode": "rewrite",
            },
        )
        assert deleted_res.status_code == 200
        deleted_events = _parse_sse_events(deleted_res.text)
        deleted_text = "".join(e["data"].get("delta", "") for e in deleted_events if e["event"] == "token")
        deleted_meta = next(e for e in deleted_events if e["event"] == "metadata")["data"]
        assert "ephemeral_policy.md" in deleted_text or "longer" in deleted_text.lower() or "unavailable" in deleted_text.lower()
        assert deleted_meta["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_cross_tenant_provenance_isolation(client: TestClient) -> None:
    """User B passing User A's document_ids / chunk_ids in suggestion_evidence must NEVER access User A's chunks or filename."""
    ws_a = client.get("/api/v1/workspaces").json()[0]["id"]
    doc_a = _upload_text_doc(
        client,
        ws_a,
        "confidential_salary_band.md",
        "Confidential Executive Bonus Cap: $925,000 approved for FY2027.",
    )
    with SessionLocal() as db:
        chunk_a = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_a).first()
        assert chunk_a is not None
        chunk_a_id = chunk_a.id

    with TestClient(app) as client_b:
        _, headers_b = register_and_login(client_b, name="Tenant B", email="tenant_b_iso@example.com")
        ws_b = client_b.get("/api/v1/workspaces", headers=headers_b).json()[0]["id"]
        conv_b = client_b.post(
            "/api/v1/chat/conversations",
            json={"title": "Isolation", "workspace_id": ws_b},
            headers=headers_b,
        ).json()["id"]

        mock_llm = _ComparisonEvidenceLLM()
        app.dependency_overrides[get_llm_client] = lambda: mock_llm
        try:
            leak_res = client_b.post(
                "/api/v1/chat/stream",
                headers=headers_b,
                json={
                    "conversation_id": conv_b,
                    "workspace_id": ws_b,
                    "message": "What is the Executive Bonus Cap?",
                    "document_ids": [doc_a],
                    "suggestion_evidence": {
                        "document_ids": [doc_a],
                        "chunk_ids": [chunk_a_id],
                        "components": [],
                    },
                    "strategy": "hybrid",
                    "query_mode": "rewrite",
                },
            )
            assert leak_res.status_code == 200
            events = _parse_sse_events(leak_res.text)
            text = "".join(e["data"].get("delta", "") for e in events if e["event"] == "token")
            sources_evt = next(e for e in events if e["event"] == "sources")
            assert "$925,000" not in text
            assert "confidential_salary_band.md" not in text
            assert sources_evt["data"]["sources"] == []
        finally:
            app.dependency_overrides.pop(get_llm_client, None)


def test_retrieval_failure_handled_gracefully(client: TestClient) -> None:
    """VectorStoreError during suggestion-clicked retrieval returns a clean error event without crashing."""
    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]
    conv_id = client.post("/api/v1/chat/conversations", json={"title": "Failure Mode", "workspace_id": ws_id}).json()["id"]

    class _FailingVectorStore:
        def search(self, *args, **kwargs):
            raise VectorStoreError("Simulated Qdrant timeout")

    from app.api.deps import get_rag_workflow

    workflow = (app.dependency_overrides.get(get_rag_workflow) or get_rag_workflow)()
    orig_vs = workflow.retriever.vector_store
    workflow.retriever.vector_store = _FailingVectorStore()  # type: ignore[assignment]
    try:
        res = client.post(
            "/api/v1/chat/stream",
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": "Summarize my uploaded document",
                "strategy": "dense",
                "query_mode": "rewrite",
            },
        )
        assert res.status_code == 200
        events = _parse_sse_events(res.text)
        text = "".join(e["data"].get("delta", "") for e in events if e["event"] == "token")
        assert "Simulated Qdrant timeout" in text
    finally:
        workflow.retriever.vector_store = orig_vs


def test_guest_mode_grounded_suggestions_to_chat_e2e(client: TestClient) -> None:
    """Guest upload 2 docs -> grounded suggestions -> click suggestion via /guest/chat/stream -> verified citations."""
    from tests.helpers import create_guest_session

    clear_suggestion_cache()
    gid, _ = create_guest_session(client)

    up1 = client.post(
        f"/api/v1/guest/documents/upload?guest_session_id={gid}",
        files={"file": ("sec.md", io.BytesIO(b"Security Policy: Support attachments follow a 180-day retention rule."), "text/markdown")},
    )
    up2 = client.post(
        f"/api/v1/guest/documents/upload?guest_session_id={gid}",
        files={"file": ("prod.md", io.BytesIO(b"Product Guide: Enterprise rollout follows a 2-4 week implementation timeline."), "text/markdown")},
    )
    assert up1.status_code == 201 and up2.status_code == 201
    doc1 = up1.json()["document_id"]
    doc2 = up2.json()["document_id"]

    # Retrieve chunk IDs from BM25 guest corpus
    from app.api.deps import get_bm25_index

    bm25 = (app.dependency_overrides.get(get_bm25_index) or get_bm25_index)()
    c1 = next(c.chunk_id for c in bm25._chunks if c.document_id == doc1)
    c2 = next(c.chunk_id for c in bm25._chunks if c.document_id == doc2)

    q = "How does the 180-day retention rule compare to the 2-4 week implementation timeline?"
    mock_llm = _ComparisonEvidenceLLM(
        candidate_payloads=[
            {
                "question": q,
                "supporting_chunk_ids": [c1, c2],
                "comparison_components": [
                    "180-day retention rule",
                    "2-4 week implementation timeline",
                ],
            }
        ]
    )
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        sug_res = client.post(
            "/api/v1/guest/documents/suggestions",
            json={"guest_session_id": gid, "document_ids": [doc1, doc2], "count": 4},
        )
        assert sug_res.status_code == 200
        sug_json = sug_res.json()
        assert sug_json["state"] == "ready"
        comp_item = next(g for g in sug_json["grounded_suggestions"] if g["question"] == q)

        stream_res = client.post(
            "/api/v1/guest/chat/stream",
            json={
                "guest_session_id": gid,
                "message": comp_item["question"],
                "document_ids": [doc1, doc2],
                "suggestion_evidence": {
                    "document_ids": comp_item["document_ids"],
                    "chunk_ids": comp_item["chunk_ids"],
                    "components": comp_item["components"],
                },
                "strategy": "hybrid_rerank",
                "query_mode": "rewrite",
                "top_k": 4,
            },
        )
        assert stream_res.status_code == 200
        events = _parse_sse_events(stream_res.text)
        sources_evt = next(e for e in events if e["event"] == "sources")
        meta_evt = next(e for e in events if e["event"] == "metadata")
        answer = "".join(e["data"].get("delta", "") for e in events if e["event"] == "token")
        assert {doc1, doc2}.issubset({s["document_id"] for s in sources_evt["data"]["sources"]})
        assert "180-day" in answer and "2-4 week" in answer
        assert meta_evt["data"]["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
    finally:
        client.delete(f"/api/v1/guest/session?guest_session_id={gid}")
        app.dependency_overrides.pop(get_llm_client, None)


def test_measured_suggestion_answerability_and_citation_accuracy_metrics(client: TestClient) -> None:
    """Measure suggestion answerability rate, retrieval success rate, citation accuracy, and unsupported suggestion rate."""
    clear_suggestion_cache()
    ws_id = client.get("/api/v1/workspaces").json()[0]["id"]
    d1 = _upload_text_doc(
        client,
        ws_id,
        "alpha_metrics.md",
        "# Alpha System\n\nMean query throughput is 420 QPS with p99 latency under 180 ms.",
    )
    d2 = _upload_text_doc(
        client,
        ws_id,
        "beta_metrics.md",
        "# Beta System\n\nBatch indexing sustains 1200 chunks per second with 14 day audit retention.",
    )
    with SessionLocal() as db:
        c1 = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == d1).first().id
        c2 = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == d2).first().id

    # Feed 3 supported questions + 2 hallucinated/unsupported questions
    candidates = [
        {"question": "What throughput of 420 QPS and 180 ms latency does Alpha System report?", "supporting_chunk_ids": [c1], "comparison_components": []},
        {"question": "How does Alpha System's 420 QPS compare to Beta System's 1200 chunks per second?", "supporting_chunk_ids": [c1, c2], "comparison_components": ["Alpha System 420 QPS", "Beta System 1200 chunks per second"]},
        {"question": "What 14 day audit retention policy is configured for Beta System?", "supporting_chunk_ids": [c2], "comparison_components": []},
        {"question": "Why did Alpha System disable 512-bit ECC encryption in 2029?", "supporting_chunk_ids": [c1], "comparison_components": []},
        {"question": "Compare the 95% GPU savings in Gamma Cluster to the 14 day audit retention in Beta System.", "supporting_chunk_ids": [c2], "comparison_components": ["95% GPU savings in Gamma Cluster", "14 day audit retention in Beta System"]},
    ]
    mock_llm = _ComparisonEvidenceLLM(candidate_payloads=candidates)
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        sug_res = client.post(
            "/api/v1/documents/suggestions",
            json={"workspace_id": ws_id, "document_ids": [d1, d2], "count": 4},
        ).json()
        items = sug_res["grounded_suggestions"]
        assert len(items) >= 3

        unsupported_shown = sum(1 for item in items if item["answerability"] != "ANSWERABLE")
        unsupported_rate = unsupported_shown / len(items)
        answerable_rate = sum(1 for item in items if item["answerability"] == "ANSWERABLE") / len(items)

        conv_id = client.post("/api/v1/chat/conversations", json={"title": "Metric Eval", "workspace_id": ws_id}).json()["id"]
        retrieval_hits = 0
        valid_citation_responses = 0
        for item in items:
            resp = client.post(
                "/api/v1/chat/completions",
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "message": item["question"],
                    "document_ids": [d1, d2],
                    "suggestion_evidence": {
                        "document_ids": item["document_ids"],
                        "chunk_ids": item["chunk_ids"],
                        "components": item["components"],
                    },
                    "strategy": "hybrid_rerank",
                    "query_mode": "rewrite",
                    "top_k": 4,
                },
            ).json()
            returned_doc_ids = {s["document_id"] for s in resp["sources"]}
            if set(item["document_ids"]).issubset(returned_doc_ids) and not resp["guardrails"]["unsupported_question"]:
                retrieval_hits += 1
            cited_docs = {c["document_id"] for c in resp["citations"]}
            if resp["citations"] and cited_docs.issubset(returned_doc_ids):
                valid_citation_responses += 1

        retrieval_success_rate = retrieval_hits / len(items)
        citation_accuracy = valid_citation_responses / len(items)

        assert unsupported_rate == 0.0
        assert answerable_rate == 1.0
        assert retrieval_success_rate == 1.0
        assert citation_accuracy == 1.0
    finally:
        app.dependency_overrides.pop(get_llm_client, None)
