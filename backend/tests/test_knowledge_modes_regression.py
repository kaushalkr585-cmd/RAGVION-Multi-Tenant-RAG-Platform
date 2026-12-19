"""Comprehensive regression test suite for Ragvion's 3 Knowledge Modes (Phase 6 & 7)."""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_llm_client
from app.core.knowledge_mode import (
    filter_history_for_general_ai,
    is_insufficient_evidence_answer,
    is_pure_insufficient_evidence_answer,
    knowledge_mode_trace_label,
    normalize_knowledge_mode,
)
from app.generation.groq_client import GroqLLMClient
from app.guardrails.relevance import EvidenceAssessment, UNSUPPORTED_REFUSAL_MESSAGE
from app.intelligence.router import QueryRouter
from app.main import app
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.guardrails import RetrievedDocumentReference
from tests.helpers import register_and_login


class _ModeAwareMockLLM(GroqLLMClient):
    """Test double validating system prompts, history filtering, and mode isolation."""

    def __init__(self, emit_insufficient_in_rag: bool = False) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.emit_insufficient_in_rag = emit_insufficient_in_rag
        self.calls: List[Dict[str, Any]] = []

    @property
    def is_live(self) -> bool:
        return True

    async def generate_general(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
    ) -> str:
        self.calls.append(
            {
                "method": "generate_general",
                "query": query,
                "history": list(history or []),
                "system_prompt_override": system_prompt_override,
            }
        )
        return "Jeanne Calment is widely documented as the oldest verified person to have lived (122 years)."

    async def generate_general_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
    ):
        self.calls.append(
            {
                "method": "generate_general_stream",
                "query": query,
                "history": list(history or []),
                "system_prompt_override": system_prompt_override,
            }
        )
        yield "Jeanne Calment is documented as having consumed olive oil, dark chocolate, and staying physically active."

    async def generate_general_fallback(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        self.calls.append(
            {
                "method": "generate_general_fallback",
                "query": query,
                "history": list(history or []),
                "available_filenames": available_filenames,
                "fallback_reason": fallback_reason,
            }
        )
        return (
            "Your uploaded documents did not contain evidence for this question. "
            "General AI knowledge: Jeanne Calment lived to 122 years and famously favored olive oil and cycling."
        )

    async def generate_general_fallback_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        timing_callback=None,
    ):
        text = await self.generate_general_fallback(
            query=query,
            history=history,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
        )
        for part in text.split(" "):
            yield part + " "

    async def generate(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
    ) -> str:
        self.calls.append(
            {
                "method": "generate",
                "query": query,
                "hybrid_mode": hybrid_mode,
                "allow_hybrid_fallback": allow_hybrid_fallback,
                "chunk_count": len(context_chunks),
            }
        )
        if self.emit_insufficient_in_rag:
            return (
                "INSUFFICIENT_EVIDENCE: The provided documents do not contain any information "
                "about this topic in the retrieved passages."
            )
        if hybrid_mode:
            snippet = " ".join((context_chunks[0].text or "").split())[:100]
            return (
                f"Document evidence states: {snippet} [Source 1].\n\n"
                "General AI knowledge: Complementary context helps clarify broader design tradeoffs."
            )
        snippet = " ".join((context_chunks[0].text or "").split())[:120]
        return f"According to {context_chunks[0].filename}, {snippet} [Source 1]."

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
    ):
        text = await self.generate(
            query=query,
            context_chunks=context_chunks,
            history=history,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
        )
        for tok in text.split(" "):
            yield tok + " "

    async def generate_conversational_gap(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
    ) -> str:
        self.calls.append({"method": "generate_conversational_gap", "query": query})
        return "INSUFFICIENT_EVIDENCE: The provided documents do not contain relevant information."

    async def generate_conversational_gap_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
    ):
        yield await self.generate_conversational_gap(query=query, history=history, available_filenames=available_filenames)


def _parse_sse(raw: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_raw = line.split(":", 1)[1].strip()
        if data_raw:
            events.append({"event": ev, "data": json.loads(data_raw)})
    return events


def _upload_sample_doc(client: TestClient, headers: Dict[str, str], ws_id: str) -> str:
    res = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        headers=headers,
        files={
            "file": (
                "asterloop_architecture.md",
                io.BytesIO(
                    b"Asterloop P1 production outages require a 15-minute triage SLA and 99.95% uptime commitment."
                ),
                "text/markdown",
            )
        },
    )
    assert res.status_code == 201
    return res.json()["document_id"]


def test_canonical_normalization_and_history_scrubbing() -> None:
    assert normalize_knowledge_mode("hybrid") == "hybrid_knowledge"
    assert normalize_knowledge_mode("HYBRID_KNOWLEDGE") == "hybrid_knowledge"
    assert normalize_knowledge_mode("strict") == "strict_document"
    assert normalize_knowledge_mode("STRICT_DOCUMENT") == "strict_document"
    assert normalize_knowledge_mode("GENERAL_AI") == "general_ai"
    assert knowledge_mode_trace_label("strict_document") == "STRICT_DOCUMENT"
    assert knowledge_mode_trace_label("hybrid") == "HYBRID"
    assert knowledge_mode_trace_label("general_ai") == "GENERAL_AI"

    refusal_text = (
        "INSUFFICIENT_EVIDENCE: The provided documents do not contain any information "
        "about whether she shared a specific diet or exercise routine."
    )
    assert is_insufficient_evidence_answer(refusal_text) is True
    assert is_pure_insufficient_evidence_answer(refusal_text) is True
    assert (
        is_pure_insufficient_evidence_answer(
            "Uploaded documents do not cover this.\n\nGeneral AI knowledge: Jeanne Calment favored olive oil."
        )
        is False
    )

    history = [
        ChatMessage(role="user", content="Who was the oldest living person?"),
        ChatMessage(role="assistant", content=refusal_text),
        ChatMessage(role="user", content="Tell me more about her."),
    ]
    scrubbed = filter_history_for_general_ai(history)
    assert len(scrubbed) == 2
    assert all("INSUFFICIENT_EVIDENCE" not in m.content for m in scrubbed)


def test_router_enforces_strict_zero_docs_general_and_hybrid_followup() -> None:
    r = QueryRouter()

    # General AI mode ALWAYS bypasses retrieval, even with selected docs & explicit doc wording
    gen_dec = r.classify(
        "Summarize what the uploaded PDF says about photosynthesis",
        has_user_documents=True,
        selected_document=True,
        knowledge_mode="general_ai",
    )
    assert gen_dec.skip_retrieval is True
    assert gen_dec.mode == "general_chat"

    # Strict Document mode ALWAYS runs retrieval and disables fallback EVEN with 0 documents
    strict_zero = r.classify(
        "What is photosynthesis?",
        has_user_documents=False,
        knowledge_mode="strict_document",
    )
    assert strict_zero.skip_retrieval is False
    assert strict_zero.allow_general_fallback is False
    assert strict_zero.reason == "strict_document_mode"

    # Follow-up pronouns like she/her preserve conversation continuity AND allow Hybrid fallback
    assert r.needs_conversation_context("Did she share any specific diet or exercise routine?") is True
    hy_fu = r.classify(
        "Did she share any specific diet or exercise routine?",
        has_user_documents=True,
        selected_document=True,
        cached_last_mode="rag",
        is_llm_live=True,
        knowledge_mode="hybrid_knowledge",
    )
    assert hy_fu.skip_retrieval is False
    assert hy_fu.uses_conversation_context is True
    assert hy_fu.allow_general_fallback is True


def test_group1_general_ai_mode_bypasses_retrieval_and_strips_prior_refusals(client: TestClient) -> None:
    _, headers = register_and_login(client, name="General Mode Tester")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    mock_llm = _ModeAwareMockLLM()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        # 1. Zero uploaded documents -> direct general answer, zero retrieval
        with patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_ret:
            res_empty = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Who was the oldest living person?",
                    "knowledge_mode": "general_ai",
                },
            )
            mock_ret.assert_not_called()
        assert res_empty.status_code == 200
        d1 = res_empty.json()
        assert d1["knowledge_mode_used"] == "general_ai"
        assert d1["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"
        assert d1["guardrails"]["unsupported_question"] is False
        assert "knowledge_mode:GENERAL_AI" in d1["execution_trace"]

        # 2. Upload irrelevant PDF + select document_id -> still bypasses retrieval, ignores doc validation,
        #    scrubs prior INSUFFICIENT_EVIDENCE turn, and keeps "she" conversation context!
        doc_id = _upload_sample_doc(client, headers, ws_id)
        prior_refusal = (
            "INSUFFICIENT_EVIDENCE: The provided documents do not contain any information "
            "about whether she shared a specific diet or exercise routine."
        )
        with (
            patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_ret,
            patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as mock_gate,
        ):
            stream_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "message": "Did she share any specific diet or exercise routine?",
                    "knowledge_mode": "general_ai",
                    "history": [
                        {"role": "user", "content": "Who was the oldest living person?"},
                        {"role": "assistant", "content": prior_refusal},
                    ],
                },
            )
            mock_ret.assert_not_called()
            mock_gate.assert_not_called()
        assert stream_res.status_code == 200
        events = _parse_sse(stream_res.text)
        body = "".join(e["data"].get("delta", "") for e in events if e["event"] == "token")
        meta = next(e for e in events if e["event"] == "metadata")["data"]
        assert "INSUFFICIENT_EVIDENCE" not in body
        assert "Jeanne Calment" in body
        assert "[Source" not in body
        assert meta["knowledge_mode_used"] == "general_ai"
        assert meta["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
        assert meta["guardrails"]["unsupported_question"] is False
        assert "knowledge_mode:GENERAL_AI" in meta["execution_trace"]
        assert "document_validation:skipped" in meta["execution_trace"]

        # Verify LLM call got scrubbed history (kept Turn 1 user entity, dropped INSUFFICIENT_EVIDENCE assistant text)
        gen_call = next(c for c in mock_llm.calls if c["method"] == "generate_general_stream")
        assert gen_call["system_prompt_override"] is not None
        assert "NEVER refuse with `INSUFFICIENT_EVIDENCE`" in gen_call["system_prompt_override"]
        assert [m.content for m in gen_call["history"]] == ["Who was the oldest living person?"]
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_group2_strict_document_mode_zero_docs_and_irrelevant_docs(client: TestClient) -> None:
    _, headers = register_and_login(client, name="Strict Mode Tester")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    mock_llm = _ModeAwareMockLLM()
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        # 1. Strict Document Mode + 0 uploaded documents -> must return INSUFFICIENT_EVIDENCE, never General AI
        zero_res = client.post(
            "/api/v1/chat/stream",
            headers=headers,
            json={
                "workspace_id": ws_id,
                "message": "What is photosynthesis?",
                "knowledge_mode": "strict_document",
            },
        )
        assert zero_res.status_code == 200
        zero_meta = next(e for e in _parse_sse(zero_res.text) if e["event"] == "metadata")["data"]
        assert zero_meta["knowledge_mode_used"] == "strict_document"
        assert zero_meta["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"
        assert zero_meta["guardrails"]["unsupported_question"] is True
        assert zero_meta["provenance"]["general_knowledge_used"] is False
        assert "knowledge_mode:STRICT_DOCUMENT" in zero_meta["execution_trace"]

        # Guest empty Strict Document Mode also enforces INSUFFICIENT_EVIDENCE cleanly
        from tests.helpers import create_guest_session

        guest_client = TestClient(app)
        strict_gid, _ = create_guest_session(guest_client)
        guest_strict = guest_client.post(
            "/api/v1/guest/chat/stream",
            json={
                "guest_session_id": strict_gid,
                "message": "What is photosynthesis?",
                "knowledge_mode": "strict_document",
                "include_demo_knowledge": False,
            },
        )
        assert guest_strict.status_code == 200
        g_meta = next(e for e in _parse_sse(guest_strict.text) if e["event"] == "metadata")["data"]
        assert g_meta["knowledge_mode_used"] == "strict_document"
        assert g_meta["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"
        assert g_meta["guardrails"]["unsupported_question"] is True
        assert g_meta["provenance"]["answer_source"] == "INSUFFICIENT_EVIDENCE"

        # 2. Upload document: supported question -> DOCUMENT_GROUNDED with citation; unrelated -> INSUFFICIENT_EVIDENCE
        doc_id = _upload_sample_doc(client, headers, ws_id)
        sup_res = client.post(
            "/api/v1/chat/completions",
            headers=headers,
            json={
                "workspace_id": ws_id,
                "document_id": doc_id,
                "message": "What uptime commitment and triage SLA apply to P1 outages?",
                "knowledge_mode": "strict_document",
                "query_mode": "direct",
            },
        )
        assert sup_res.status_code == 200
        sup_json = sup_res.json()
        assert sup_json["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
        assert len(sup_json["citations"]) >= 1
        assert "knowledge_mode:STRICT_DOCUMENT" in sup_json["execution_trace"]

        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as mock_gate:
            mock_gate.return_value = EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=0.2,
                semantic_relevance=0.2,
                evidence_coverage=0.1,
                context_completeness=0.1,
                checked_document_references=[RetrievedDocumentReference(filename="asterloop_architecture.md", chunk_count=1)],
                reason="Topic absent from uploaded document.",
            )
            unsup_res = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "message": "Who was the oldest living person?",
                    "knowledge_mode": "strict_document",
                    "query_mode": "direct",
                },
            )
        assert unsup_res.status_code == 200
        unsup_json = unsup_res.json()
        assert unsup_json["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"
        assert unsup_json["guardrails"]["unsupported_question"] is True
        assert unsup_json["citations"] == []
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_group3_hybrid_post_generation_recovery_prevents_stuck_insufficiency(client: TestClient) -> None:
    """Even if marginal chunks clear RelevanceGate and RAG synthesis refuses, Hybrid Mode recovers to General AI."""
    _, headers = register_and_login(client, name="Hybrid Recovery Tester")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    doc_id = _upload_sample_doc(client, headers, ws_id)

    marginal_chunk = RetrievedChunk(
        chunk_id="marginal-1",
        document_id=doc_id,
        text="Asterloop P1 production outages require a 15-minute triage SLA.",
        score=0.55,
        dense_score=0.55,
        filename="asterloop_architecture.md",
        page_number=1,
        chunk_index=0,
        retrieval_method="dense",
    )
    mock_assessment = EvidenceAssessment(
        surviving_chunks=[marginal_chunk],
        evidence_level="sufficient",
        is_supported=True,
        retrieval_relevance=0.55,
        semantic_relevance=0.55,
        evidence_coverage=0.5,
        context_completeness=0.5,
        checked_document_references=[RetrievedDocumentReference(filename="asterloop_architecture.md", chunk_count=1)],
    )

    refusing_rag_llm = _ModeAwareMockLLM(emit_insufficient_in_rag=True)
    app.dependency_overrides[get_llm_client] = lambda: refusing_rag_llm
    try:
        # 1. SSE Stream path recovery
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence", return_value=mock_assessment):
            sse_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "message": "Did she share any specific diet or exercise routine?",
                    "knowledge_mode": "hybrid",  # Also exercises "hybrid" alias normalization!
                    "query_mode": "direct",
                },
            )
        assert sse_res.status_code == 200
        events = _parse_sse(sse_res.text)
        text = "".join(e["data"].get("delta", "") for e in events if e["event"] == "token")
        meta = next(e for e in events if e["event"] == "metadata")["data"]
        assert "General AI knowledge:" in text
        assert "Jeanne Calment" in text
        assert meta["knowledge_mode_used"] == "hybrid_knowledge"
        assert meta["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"
        assert meta["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
        assert meta["provenance"]["general_knowledge_used"] is True
        assert "knowledge_mode:HYBRID" in meta["execution_trace"]

        # 2. Non-streaming LangGraph path recovery
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence", return_value=mock_assessment):
            comp_res = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "message": "Who was the oldest living person?",
                    "knowledge_mode": "HYBRID",
                    "query_mode": "direct",
                },
            )
        assert comp_res.status_code == 200
        cjson = comp_res.json()
        assert cjson["knowledge_mode_used"] == "hybrid_knowledge"
        assert cjson["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"
        assert cjson["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
        assert "Jeanne Calment" in cjson["answer"]
        assert "knowledge_mode:HYBRID" in cjson["execution_trace"]
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_group4_mode_switching_retry_refresh_and_concurrency(client: TestClient) -> None:
    _, headers = register_and_login(client, name="Switch Sequence Tester")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    doc_id = _upload_sample_doc(client, headers, ws_id)
    conv_id = client.post(
        "/api/v1/chat/conversations",
        headers=headers,
        json={"title": "Mode Switching Sequence", "workspace_id": ws_id},
    ).json()["id"]

    mock_llm = _ModeAwareMockLLM(emit_insufficient_in_rag=True)
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        # Step 1-2: Default Hybrid Mode on general question -> falls back cleanly
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as gate_mock:
            gate_mock.return_value = EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=0.2,
                semantic_relevance=0.2,
                evidence_coverage=0.05,
                context_completeness=0.05,
                checked_document_references=[RetrievedDocumentReference(filename="asterloop_architecture.md", chunk_count=1)],
                reason="Off-topic for uploaded PDF.",
            )
            r1 = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "message": "Who was the oldest living person?",
                    "knowledge_mode": "hybrid_knowledge",
                    "query_mode": "direct",
                },
            )
            assert gate_mock.called
        m1 = next(e for e in _parse_sse(r1.text) if e["event"] == "metadata")["data"]
        assert m1["knowledge_mode_used"] == "hybrid_knowledge"
        assert m1["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"

        # Step 3-4: Switch to Strict Document Mode on same question -> INSUFFICIENT_EVIDENCE
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as gate_strict:
            gate_strict.return_value = EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=0.2,
                semantic_relevance=0.2,
                evidence_coverage=0.05,
                context_completeness=0.05,
                checked_document_references=[RetrievedDocumentReference(filename="asterloop_architecture.md", chunk_count=1)],
                reason="Off-topic for uploaded PDF.",
            )
            r2 = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "message": "Who was the oldest living person?",
                    "knowledge_mode": "strict_document",
                    "query_mode": "direct",
                },
            )
        m2 = next(e for e in _parse_sse(r2.text) if e["event"] == "metadata")["data"]
        assert m2["knowledge_mode_used"] == "strict_document"
        assert m2["provenance"]["answer_source"] == "INSUFFICIENT_EVIDENCE"

        # Step 5-6: Switch to General AI Mode (and persist preference as page refresh does) -> General AI without retrieval
        prefs = client.get("/api/v1/account/profile", headers=headers).json()["preferences"]
        put_pref = client.put(
            "/api/v1/account/preferences",
            headers=headers,
            json={**prefs, "knowledge_mode": "general_ai"},
        )
        assert put_pref.status_code == 200
        assert put_pref.json()["preferences"]["knowledge_mode"] == "general_ai"

        # Simulate retry/refresh where request uses persisted general_ai (or omits override)
        msgs = client.get(f"/api/v1/chat/conversations/{conv_id}/messages", headers=headers).json()
        last_user_id = next(m["id"] for m in reversed(msgs) if m["role"] == "user")
        with patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_ret:
            r3 = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "replace_message_id": last_user_id,
                    "message": "Who was the oldest living person?",
                },
            )
            mock_ret.assert_not_called()
        m3 = next(e for e in _parse_sse(r3.text) if e["event"] == "metadata")["data"]
        assert m3["knowledge_mode_used"] == "general_ai"
        assert m3["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"

        # Step 7-8: Switch back to Hybrid Knowledge Mode & ask document question -> grounded with citation
        good_llm = _ModeAwareMockLLM(emit_insufficient_in_rag=False)
        app.dependency_overrides[get_llm_client] = lambda: good_llm
        r4 = client.post(
            "/api/v1/chat/completions",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "document_id": doc_id,
                "message": "What triage SLA and uptime commitment apply to P1 outages?",
                "knowledge_mode": "hybrid_knowledge",
                "query_mode": "direct",
            },
        )
        assert r4.status_code == 200
        d4 = r4.json()
        assert d4["knowledge_mode_used"] == "hybrid_knowledge"
        assert d4["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
        assert len(d4["citations"]) >= 1

        # Step 9: Guest mode with general_ai + active uploaded guest doc bypasses retrieval completely
        from tests.helpers import create_guest_session

        guest_iso_client = TestClient(app)
        iso_gid, _ = create_guest_session(guest_iso_client)
        guest_up = guest_iso_client.post(
            f"/api/v1/guest/documents/upload?guest_session_id={iso_gid}",
            files={"file": ("policy.txt", io.BytesIO(b"P1 outages target 15m SLA."), "text/plain")},
        )
        assert guest_up.status_code == 201
        g_doc_id = guest_up.json()["document_id"]
        with patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_g_ret:
            guest_gen = guest_iso_client.post(
                "/api/v1/guest/chat/stream",
                json={
                    "guest_session_id": iso_gid,
                    "document_id": g_doc_id,
                    "message": "Who was the oldest living person?",
                    "knowledge_mode": "general_ai",
                },
            )
            mock_g_ret.assert_not_called()
        assert guest_gen.status_code == 200
        g_gen_meta = next(e for e in _parse_sse(guest_gen.text) if e["event"] == "metadata")["data"]
        assert g_gen_meta["knowledge_mode_used"] == "general_ai"
        assert g_gen_meta["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


@pytest.mark.asyncio
async def test_concurrent_requests_never_leak_knowledge_mode_across_coroutines() -> None:
    """Concurrent LangGraph invocations in strict, hybrid, and general modes stay strictly isolated."""
    from app.api.deps import (
        get_bm25_index,
        get_conversation_memory,
        get_embedding_provider,
        get_hybrid_retriever,
        get_input_guardrail,
        get_observability_service,
        get_output_guardrail,
        get_query_router,
        get_query_transformer,
        get_rag_workflow,
        get_relevance_gate,
        get_reranker,
        get_vector_store,
    )

    retriever = get_hybrid_retriever(
        vector_store=get_vector_store(),
        embedder=get_embedding_provider(),
        bm25_index=get_bm25_index(),
        reranker=get_reranker(),
    )
    mock_llm = _ModeAwareMockLLM(emit_insufficient_in_rag=True)
    workflow = get_rag_workflow(
        retriever=retriever,
        llm=mock_llm,
        transformer=get_query_transformer(llm=mock_llm),
        memory=get_conversation_memory(),
        input_guard=get_input_guardrail(),
        relevance_gate=get_relevance_gate(),
        output_guard=get_output_guardrail(),
        observability=get_observability_service(),
        router=get_query_router(),
    )

    with patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_ret:
        mock_ret.return_value = MagicMock(
            results=[],
            metrics=MagicMock(embed_latency_ms=1.0, dense_latency_ms=1.0, bm25_latency_ms=0.0, rerank_latency_ms=0.0),
        )
        strict_task = workflow.ainvoke(
            {
                "query": "Who was the oldest living person?",
                "conversation_id": "conc-strict",
                "user_id": "conc-user",
                "knowledge_mode": "strict_document",
                "has_user_documents": True,
                "generation_llm": mock_llm,
            }
        )
        general_task = workflow.ainvoke(
            {
                "query": "Who was the oldest living person?",
                "conversation_id": "conc-general",
                "user_id": "conc-user",
                "knowledge_mode": "general_ai",
                "has_user_documents": True,
                "generation_llm": mock_llm,
            }
        )
        hybrid_task = workflow.ainvoke(
            {
                "query": "Who was the oldest living person?",
                "conversation_id": "conc-hybrid",
                "user_id": "conc-user",
                "knowledge_mode": "hybrid_knowledge",
                "has_user_documents": True,
                "generation_llm": mock_llm,
            }
        )
        res_strict, res_general, res_hybrid = await asyncio.gather(
            strict_task, general_task, hybrid_task
        )

    assert res_strict["guardrail_report"].response_mode == "INSUFFICIENT_EVIDENCE"
    assert res_general["guardrail_report"].response_mode == "GENERAL_KNOWLEDGE"
    assert res_hybrid["guardrail_report"].response_mode == "GENERAL_KNOWLEDGE"
    assert "knowledge_mode:STRICT_DOCUMENT" in res_strict["execution_trace"]
    assert "knowledge_mode:GENERAL_AI" in res_general["execution_trace"]
    assert "knowledge_mode:HYBRID" in res_hybrid["execution_trace"]
