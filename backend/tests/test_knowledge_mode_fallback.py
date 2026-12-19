"""Tests for Source-Aware General AI Knowledge Fallback, Response Provenance & 3 Knowledge Modes."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.deps import get_llm_client
from app.evaluation.metrics import RAGMetricsEvaluator
from app.generation.groq_client import GroqLLMClient
from app.generation.prompt_templates import (
    GENERAL_FALLBACK_SYSTEM_PROMPT,
    HYBRID_GROUNDING_PROMPT,
)
from app.guardrails.relevance import RelevanceGate, UNSUPPORTED_REFUSAL_MESSAGE
from app.intelligence.router import QueryRouter
from app.main import app
from app.schemas.chat import RetrievedChunk
from tests.helpers import register_and_login


class _FallbackRecordingLLM(GroqLLMClient):
    """Test double that records which generation mode fired without external network calls."""

    def __init__(self, partial_hybrid: bool = False) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.partial_hybrid = partial_hybrid
        self.calls: List[str] = []

    @property
    def is_live(self) -> bool:
        return True

    async def generate_general(
        self,
        query: str,
        history=None,
        system_prompt_override: Optional[str] = None,
    ) -> str:
        self.calls.append("generate_general")
        return "Direct general AI knowledge answer without searching uploaded files."

    async def generate_general_stream(
        self,
        query: str,
        history=None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
    ):
        self.calls.append("generate_general_stream")
        yield "Direct general AI knowledge answer without searching uploaded files."

    async def generate_general_fallback(
        self,
        query: str,
        history=None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        self.calls.append("generate_general_fallback")
        low = query.lower()
        if any(k in low for k in ("retention", "sla", "uptime", "contract", "policy", "quota")):
            return (
                "The actual organization-specific value or policy cannot be verified from your uploaded documents. "
                "General AI knowledge: organizations typically define explicit SLA and retention schedules internally [Source 1]."
            )
        return (
            "Your uploaded documents did not contain sufficient evidence for this question. "
            "General AI knowledge: TCP ensures reliable ordered packet delivery, whereas UDP trades reliability for low latency."
        )

    async def generate_general_fallback_stream(
        self,
        query: str,
        history=None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        timing_callback=None,
    ):
        self.calls.append("generate_general_fallback_stream")
        text = await self.generate_general_fallback(
            query=query,
            history=history,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
        )
        for token in text.split(" "):
            yield token + " "

    async def generate(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history=None,
        hybrid_mode: bool = False,
    ) -> str:
        self.calls.append("generate_hybrid" if hybrid_mode else "generate_rag")
        if hybrid_mode or self.partial_hybrid:
            snippet = " ".join((context_chunks[0].text or "").split())[:120]
            return (
                f"According to the uploaded file, {snippet} [Source 1].\n\n"
                "General AI knowledge: Additional architectural context suggests monitoring throughput separately."
            )
        snippet = " ".join((context_chunks[0].text or "").split())[:140]
        return f"Grounded in {context_chunks[0].filename}: {snippet} [Source 1]."

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history=None,
        timing_callback=None,
        hybrid_mode: bool = False,
    ):
        self.calls.append("generate_hybrid_stream" if hybrid_mode else "generate_rag_stream")
        text = await self.generate(
            query=query,
            context_chunks=context_chunks,
            history=history,
            hybrid_mode=hybrid_mode,
        )
        for token in text.split(" "):
            yield token + " "

    async def generate_conversational_gap(
        self,
        query: str,
        history=None,
        available_filenames=None,
    ) -> str:
        self.calls.append("generate_conversational_gap")
        return "The uploaded documents do not contain enough evidence to answer this question."

    async def generate_conversational_gap_stream(
        self,
        query: str,
        history=None,
        available_filenames=None,
    ):
        self.calls.append("generate_conversational_gap_stream")
        yield "The uploaded documents do not contain enough evidence to answer this question."


def _parse_sse(raw: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data = ""
        for ln in block.splitlines():
            if ln.startswith("event:"):
                ev = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                data = ln.split(":", 1)[1].strip()
        if data:
            try:
                out.append({"event": ev, "data": json.loads(data)})
            except Exception:
                pass
    return out


def test_evidence_decision_engine_uses_multi_criteria_not_score_only() -> None:
    """High raw similarity score with zero topic/noun alignment must not pass blindly."""
    gate = RelevanceGate()
    mismatched_chunk = [
        RetrievedChunk(
            chunk_id="c-mismatch",
            document_id="d1",
            text="Quarterly office supplies budget allocates $450 for printer ink.",
            score=0.39,
            dense_score=0.39,
            filename="office_supplies.txt",
            page_number=2,
            chunk_index=0,
            retrieval_method="dense",
        )
    ]
    res = gate.assess_evidence(
        query="What SLA uptime credit and latency penalty apply to enterprise clusters?",
        chunks=mismatched_chunk,
    )
    assert res.is_supported is False
    assert res.evidence_level == "insufficient"
    assert res.evidence_coverage < 0.35
    assert len(res.checked_document_references) == 1
    assert res.checked_document_references[0].filename == "office_supplies.txt"
    assert res.checked_document_references[0].page_numbers == [2]


def test_prompts_enforce_org_policy_verification_notice_and_zero_fake_citations() -> None:
    assert "CANNOT be verified from the uploaded documents" in GENERAL_FALLBACK_SYSTEM_PROMPT
    assert "ZERO `[Source N]`" in GENERAL_FALLBACK_SYSTEM_PROMPT
    assert "General AI knowledge:" in HYBRID_GROUNDING_PROMPT


def test_three_knowledge_modes_routing_contract() -> None:
    router = QueryRouter()
    # 1. Hybrid Knowledge (default): always runs retrieval first when documents are active
    hybrid = router.classify(
        "What is the SLA response time?",
        has_user_documents=True,
        is_llm_live=True,
        knowledge_mode="hybrid_knowledge",
    )
    assert hybrid.skip_retrieval is False
    assert hybrid.allow_general_fallback is True

    # 2. Strict Document Mode: always runs retrieval first and disables general fallback
    strict = router.classify(
        "What is the SLA response time?",
        has_user_documents=True,
        is_llm_live=True,
        knowledge_mode="strict_document",
    )
    assert strict.skip_retrieval is False
    assert strict.allow_general_fallback is False

    # 3. General AI Mode: bypasses retrieval directly
    gen = router.classify(
        "What is the SLA response time?",
        has_user_documents=True,
        is_llm_live=True,
        knowledge_mode="general_ai",
    )
    assert gen.skip_retrieval is True
    assert gen.mode == "general_chat"


def test_account_preferences_persist_knowledge_mode_with_hybrid_default(client: TestClient) -> None:
    _, headers = register_and_login(client, name="Pref Mode User")
    prof = client.get("/api/v1/account/profile", headers=headers)
    assert prof.status_code == 200
    prefs = prof.json()["preferences"]
    assert prefs["knowledge_mode"] == "hybrid_knowledge"

    upd = client.put(
        "/api/v1/account/preferences",
        headers=headers,
        json={**prefs, "knowledge_mode": "strict_document"},
    )
    assert upd.status_code == 200
    assert upd.json()["preferences"]["knowledge_mode"] == "strict_document"


def test_end_to_end_retrieval_first_fallback_provenance_history_and_guest(client: TestClient) -> None:
    """Verify DOCUMENT_GROUNDED, GENERAL_KNOWLEDGE fallback, HYBRID, INSUFFICIENT_EVIDENCE, SSE & history."""
    _, headers = register_and_login(client, name="Fallback E2E")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    up = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        headers=headers,
        files={
            "file": (
                "platform_specs.md",
                io.BytesIO(
                    b"Asterloop P1 incidents receive a 15-minute triage SLA and 99.95% monthly uptime commitment."
                ),
                "text/markdown",
            )
        },
    )
    assert up.status_code == 201

    conv_id = client.post(
        "/api/v1/chat/conversations",
        headers=headers,
        json={"title": "Provenance Flow", "workspace_id": ws_id},
    ).json()["id"]

    recording_llm = _FallbackRecordingLLM()
    app.dependency_overrides[get_llm_client] = lambda: recording_llm
    try:
        # A. Answered by document -> DOCUMENT_GROUNDED (SSE stream)
        grounded_res = client.post(
            "/api/v1/chat/stream",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "message": "What uptime commitment and triage SLA apply to P1 incidents?",
                "knowledge_mode": "hybrid_knowledge",
                "strategy": "hybrid_rerank",
                "query_mode": "direct",
            },
        )
        assert grounded_res.status_code == 200
        g_events = _parse_sse(grounded_res.text)
        g_meta = next(e for e in g_events if e["event"] == "metadata")["data"]
        assert g_meta["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
        assert g_meta["provenance"]["answer_source"] == "DOCUMENT_GROUNDED"
        assert g_meta["provenance"]["evidence_available"] is True
        assert g_meta["provenance"]["general_knowledge_used"] is False
        assert len(g_meta["citations"]) >= 1

        # B. Unanswered org-policy question in Hybrid Knowledge Mode:
        #    MUST search documents first, then trigger GENERAL_KNOWLEDGE fallback,
        #    NEVER fabricate citations, and explicitly warn value cannot be verified!
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as mock_assess:
            from app.guardrails.relevance import EvidenceAssessment
            from app.schemas.guardrails import RetrievedDocumentReference

            mock_assess.return_value = EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=0.22,
                semantic_relevance=0.2,
                evidence_coverage=0.1,
                context_completeness=0.1,
                checked_document_references=[
                    RetrievedDocumentReference(filename="platform_specs.md", chunk_count=1)
                ],
                reason="Uploaded documents lack retention policy for support attachments.",
            )
            fb_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "message": "What is the maximum retention period for support attachments?",
                    "knowledge_mode": "hybrid_knowledge",
                    "strategy": "hybrid_rerank",
                    "query_mode": "direct",
                },
            )
        assert fb_res.status_code == 200
        assert mock_assess.called
        fb_events = _parse_sse(fb_res.text)
        fb_text = "".join(e["data"].get("delta", "") for e in fb_events if e["event"] == "token")
        fb_meta = next(e for e in fb_events if e["event"] == "metadata")["data"]
        assert "cannot be verified from your uploaded documents" in fb_text.lower()
        assert "[Source" not in fb_text  # Citations strictly sanitized even if mock emitted [Source 1]!
        assert fb_meta["citations"] == []
        assert fb_meta["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"
        assert fb_meta["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
        assert fb_meta["provenance"]["knowledge_mode"] == "hybrid_knowledge"
        assert fb_meta["provenance"]["evidence_available"] is False
        assert fb_meta["provenance"]["general_knowledge_used"] is True
        assert fb_meta["provenance"]["fallback_reason"]
        assert fb_meta["provenance"]["retrieved_document_references"][0]["filename"] == "platform_specs.md"

        # C. Same question under Strict Document Mode MUST return INSUFFICIENT_EVIDENCE
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as mock_assess_strict:
            from app.guardrails.relevance import EvidenceAssessment
            from app.schemas.guardrails import RetrievedDocumentReference

            mock_assess_strict.return_value = EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=0.22,
                semantic_relevance=0.2,
                evidence_coverage=0.1,
                context_completeness=0.1,
                checked_document_references=[
                    RetrievedDocumentReference(filename="platform_specs.md", chunk_count=1)
                ],
                reason="Strict evidence requirement not met.",
            )
            strict_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "message": "What is the maximum retention period for support attachments?",
                    "knowledge_mode": "strict_document",
                    "strategy": "hybrid_rerank",
                    "query_mode": "direct",
                },
            )
        assert strict_res.status_code == 200
        strict_meta = next(e for e in _parse_sse(strict_res.text) if e["event"] == "metadata")["data"]
        assert strict_meta["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"
        assert strict_meta["provenance"]["answer_source"] == "INSUFFICIENT_EVIDENCE"
        assert strict_meta["provenance"]["general_knowledge_used"] is False

        # D. Partial evidence in Hybrid Knowledge Mode produces HYBRID provenance
        with patch("app.guardrails.relevance.RelevanceGate.assess_evidence") as mock_assess_hybrid:
            from app.guardrails.relevance import EvidenceAssessment
            from app.schemas.guardrails import RetrievedDocumentReference

            sample_chunk = RetrievedChunk(
                chunk_id="c-partial",
                document_id=up.json()["document_id"],
                text="Asterloop P1 incidents receive a 15-minute triage SLA.",
                score=0.75,
                dense_score=0.68,
                filename="platform_specs.md",
                page_number=1,
                chunk_index=0,
                retrieval_method="dense",
            )
            mock_assess_hybrid.return_value = EvidenceAssessment(
                surviving_chunks=[sample_chunk],
                evidence_level="partial",
                is_supported=True,
                retrieval_relevance=0.75,
                semantic_relevance=0.68,
                evidence_coverage=0.4,
                context_completeness=0.45,
                checked_document_references=[
                    RetrievedDocumentReference(filename="platform_specs.md", page_numbers=[1], chunk_count=1)
                ],
                reason="Partial document coverage complemented with general context.",
            )
            hybrid_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "message": "How do P1 SLA rules compare with general observability practices?",
                    "knowledge_mode": "hybrid_knowledge",
                    "strategy": "hybrid_rerank",
                    "query_mode": "direct",
                },
            )
        assert hybrid_res.status_code == 200
        hy_meta = next(e for e in _parse_sse(hybrid_res.text) if e["event"] == "metadata")["data"]
        assert hy_meta["guardrails"]["response_mode"] == "HYBRID"
        assert hy_meta["provenance"]["answer_source"] == "HYBRID"
        assert hy_meta["provenance"]["evidence_available"] is True
        assert hy_meta["provenance"]["general_knowledge_used"] is True
        assert len(hy_meta["citations"]) >= 1

        # E. Persisted conversation history retains exact provenance & knowledge_mode_used
        hist_res = client.get(f"/api/v1/chat/conversations/{conv_id}/messages", headers=headers)
        assert hist_res.status_code == 200
        assistant_msgs = [m for m in hist_res.json() if m["role"] == "assistant"]
        sources_in_history = [m["provenance"]["answer_source"] for m in assistant_msgs if m.get("provenance")]
        assert sources_in_history == [
            "DOCUMENT_GROUNDED",
            "GENERAL_KNOWLEDGE",
            "INSUFFICIENT_EVIDENCE",
            "HYBRID",
        ]

        # F. Guest mode preserves general_ai direct mode & provenance cleanly
        from tests.helpers import create_guest_session

        guest_sid, _ = create_guest_session(client)
        guest_res = client.post(
            "/api/v1/guest/chat/stream",
            json={
                "guest_session_id": guest_sid,
                "message": "Explain CAP theorem briefly.",
                "knowledge_mode": "general_ai",
            },
        )
        assert guest_res.status_code == 200
        guest_meta = next(e for e in _parse_sse(guest_res.text) if e["event"] == "metadata")["data"]
        assert guest_meta["knowledge_mode_used"] == "general_ai"
        assert guest_meta["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
        assert guest_meta["provenance"]["fallback_reason"] == "user_selected_general_ai_mode"
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_evaluation_metrics_distinguish_modes_and_never_penalize_strict_insufficiency() -> None:
    """Strict INSUFFICIENT_EVIDENCE abstentions, clean General fallback, HYBRID, and attribution errors are distinguished."""
    metrics = RAGMetricsEvaluator()
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="P1 incidents have a 15 minute triage SLA.",
            score=0.9,
            filename="sla.md",
            page_number=1,
            chunk_index=0,
        )
    ]

    # 1. Strict INSUFFICIENT_EVIDENCE with empty contexts must NOT score 0.0 faithfulness
    f_ins = metrics.evaluate_faithfulness(
        question="What is our backup retention policy?",
        answer=UNSUPPORTED_REFUSAL_MESSAGE,
        contexts=[],
        response_mode="INSUFFICIENT_EVIDENCE",
        expect_abstention=True,
    )
    a_ins = metrics.evaluate_abstention_accuracy(
        answer=UNSUPPORTED_REFUSAL_MESSAGE,
        response_mode="INSUFFICIENT_EVIDENCE",
        expect_abstention=True,
        knowledge_mode="strict_document",
    )
    c_ins = metrics.evaluate_citation_accuracy(
        answer=UNSUPPORTED_REFUSAL_MESSAGE,
        retrieved_chunks=[],
        response_mode="INSUFFICIENT_EVIDENCE",
    )
    assert f_ins.score == 1.0 and a_ins.score == 1.0 and c_ins.score == 1.0
    assert (
        metrics.classify_response_outcome(
            response_mode="INSUFFICIENT_EVIDENCE",
            faithfulness_score=f_ins.score,
            citation_score=c_ins.score,
            abstention_score=a_ins.score,
        )
        == "correct_insufficient_evidence"
    )

    # 2. Appropriate General AI fallback without fake citations
    fb_answer = (
        "The uploaded documents do not specify your organization's retention policy. "
        "General AI knowledge: organizations typically align retention schedules with legal requirements."
    )
    f_fb = metrics.evaluate_faithfulness(
        question="What is our backup retention policy?",
        answer=fb_answer,
        contexts=[],
        response_mode="GENERAL_KNOWLEDGE",
        expect_abstention=True,
    )
    a_fb = metrics.evaluate_abstention_accuracy(
        answer=fb_answer,
        response_mode="GENERAL_KNOWLEDGE",
        expect_abstention=True,
        knowledge_mode="hybrid_knowledge",
    )
    c_fb = metrics.evaluate_citation_accuracy(
        answer=fb_answer,
        retrieved_chunks=[],
        response_mode="GENERAL_KNOWLEDGE",
    )
    assert f_fb.score == 1.0 and a_fb.score == 1.0 and c_fb.score == 1.0
    assert (
        metrics.classify_response_outcome(
            response_mode="GENERAL_KNOWLEDGE",
            faithfulness_score=f_fb.score,
            citation_score=c_fb.score,
            abstention_score=a_fb.score,
        )
        == "appropriate_general_fallback"
    )

    # 3. HYBRID answer with misplaced citation inside General AI knowledge -> incorrect_source_attribution
    bad_hybrid = (
        "P1 incidents have a 15 minute triage SLA [Source 1].\n\n"
        "General AI knowledge: Triage workflows scale linearly [Source 1]."
    )
    c_bad_hy = metrics.evaluate_citation_accuracy(
        answer=bad_hybrid,
        retrieved_chunks=chunks,
        response_mode="HYBRID",
    )
    assert c_bad_hy.score == 0.0
    assert (
        metrics.classify_response_outcome(
            response_mode="HYBRID",
            faithfulness_score=0.9,
            citation_score=c_bad_hy.score,
            abstention_score=1.0,
        )
        == "incorrect_source_attribution"
    )
