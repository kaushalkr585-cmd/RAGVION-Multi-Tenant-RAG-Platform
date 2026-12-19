"""Regression tests for response grounding classification, badge provenance, and casual chat routing."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.deps import get_llm_client
from app.core.mode_policy import (
    MODE_POLICIES,
    build_mode_telemetry,
    evaluate_mode_policy_compliance,
)
from app.generation.groq_client import GroqLLMClient
from app.intelligence.provenance import resolve_response_classification
from app.intelligence.router import is_pure_casual_conversation
from app.main import app
from app.retrieval.hybrid import HybridRetriever
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.retrieval import RetrievalMetrics, RetrievalResponse
from tests.helpers import register_and_login


class _ClassificationTestLLM(GroqLLMClient):
    """Deterministic live-mode LLM double for provenance and grounding tests."""

    def __init__(self) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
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
                "system_prompt_override": system_prompt_override,
            }
        )
        low = query.lower()
        if "ragvion" in low or "hello" in low or "good" in low or "thank" in low:
            return "Hello! Glad to help—what would you like to explore today?"
        return "Python is a high-level programming language supporting recursion and multiple paradigms."

    async def generate_general_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
    ):
        yield await self.generate_general(
            query=query,
            history=history,
            system_prompt_override=system_prompt_override,
        )

    async def generate_general_fallback(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        self.calls.append({"method": "generate_general_fallback", "query": query})
        return (
            "The uploaded documents do not cover that topic.\n\n"
            "General AI knowledge: That topic falls outside the indexed workspace files."
        )

    async def generate_general_fallback_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        timing_callback=None,
    ):
        yield await self.generate_general_fallback(
            query=query,
            history=history,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
        )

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
                "chunk_count": len(context_chunks),
            }
        )
        if not context_chunks:
            return "INSUFFICIENT_EVIDENCE: No passages available."
        if "elon musk" in query.lower() or "president of mars" in query.lower():
            return "INSUFFICIENT_EVIDENCE: The provided documents do not mention this entity."
        if hybrid_mode or "compare" in query.lower():
            return (
                "Asterloop requires a 15-minute triage SLA and 99.95% enterprise uptime [Source 1].\n\n"
                "General AI knowledge: Industry incident frameworks also use automated paging escalation."
            )
        return "Asterloop mandates a 15-minute triage SLA and 99.95% uptime for enterprise P1 outages [Source 1]."

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
    ):
        yield await self.generate(
            query=query,
            context_chunks=context_chunks,
            history=history,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
        )

    async def generate_conversational_gap(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        strict_mode: bool = False,
    ) -> str:
        return "INSUFFICIENT_EVIDENCE: The uploaded documents do not contain information about this question."

    async def generate_conversational_gap_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        strict_mode: bool = False,
    ):
        yield await self.generate_conversational_gap(
            query=query,
            history=history,
            available_filenames=available_filenames,
            strict_mode=strict_mode,
        )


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


def _upload_policy_doc(client: TestClient, headers: Dict[str, str], ws_id: str) -> str:
    res = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}&async_process=false",
        headers=headers,
        files={
            "file": (
                "asterloop_sla.md",
                io.BytesIO(
                    b"Asterloop P1 production outages require a 15-minute triage SLA "
                    b"and 99.95% uptime commitment for enterprise customers."
                ),
                "text/markdown",
            )
        },
    )
    assert res.status_code in (200, 201), res.text
    return res.json()["document_id"]


def test_casual_conversation_detector_precision() -> None:
    """Casual greetings match accurately while substantive questions never false-trigger."""
    for casual in (
        "good ragvion",
        "Good Ragvion",
        "nice ragvion",
        "thank you ragvion",
        "hello ragvion",
        "good evening!",
        "you are helpful",
    ):
        assert is_pure_casual_conversation(casual) is True

    for substantive in (
        "Who is Elon Musk?",
        "What is Python?",
        "Explain the four stages of RAG from my PDF.",
        "Good summary, now compare this with good ragvion architecture in the PDF",
    ):
        assert is_pure_casual_conversation(substantive) is False


def test_uncited_rag_response_cannot_fake_document_grounded() -> None:
    """Uncited non-JSON answers under RAG never return document_grounded provenance."""
    resp_type, ground_status, legacy_mode = resolve_response_classification(
        knowledge_mode="strict_document",
        conversation_mode="rag",
        unsupported_question=False,
        source_types=[],
        verified_document_citations=[],
        answer="This claim has no document citation or source support.",
        evidence_available=True,
        retrieval_performed=True,
        strict_json_grounded=False,
    )
    assert resp_type == "insufficient_evidence"
    assert ground_status == "insufficient"
    assert legacy_mode == "INSUFFICIENT_EVIDENCE"

    json_type, json_ground, json_legacy = resolve_response_classification(
        knowledge_mode="strict_document",
        conversation_mode="rag",
        unsupported_question=False,
        source_types=[],
        verified_document_citations=[],
        answer='{"sla_minutes": 15}',
        evidence_available=True,
        retrieval_performed=True,
        strict_json_grounded=True,
    )
    assert json_type == "document_grounded"
    assert json_ground == "grounded"
    assert json_legacy == "DOCUMENT_GROUNDED"


def test_casual_conversation_trace_telemetry_compliant() -> None:
    """Casual conversation route under strict_document and hybrid_knowledge passes compliance."""
    for km in ("strict_document", "hybrid_knowledge"):
        telemetry = build_mode_telemetry(
            policy=MODE_POLICIES[km],
            retrieval_executed=False,
            dense_search_executed=False,
            bm25_executed=False,
            reranking_executed=False,
            document_context_injected=False,
            evidence_gate_executed=False,
            evidence_sufficiency="not_applicable",
            generation_route="casual_conversation",
            fallback_executed=False,
            fallback_type="none",
            citations_enabled=False,
            response_format="text",
            total_latency_ms=25.0,
            has_workspace_documents=True,
            strategy="hybrid_rerank",
            citations_count=0,
            response_mode="GENERAL_KNOWLEDGE",
            response_type="general_conversation",
            grounding_status="not_required",
        )
        comp = evaluate_mode_policy_compliance(telemetry)
        assert comp["status"] == "passed", comp


def test_reproduced_good_ragvion_under_strict_mode_and_persistence() -> None:
    """Reproduced bug: 'good ragvion' in strict_document must emit general_conversation, not document_grounded."""
    fake_llm = _ClassificationTestLLM()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    try:
        with TestClient(app) as client:
            _, headers = register_and_login(client)
            ws_res = client.get("/api/v1/workspaces", headers=headers)
            assert ws_res.status_code == 200, ws_res.text
            ws_id = ws_res.json()[0]["id"]
            doc_id = _upload_policy_doc(client, headers, ws_id)

            conv_res = client.post(
                "/api/v1/chat/conversations",
                headers=headers,
                json={"title": "Badge Regression", "workspace_id": ws_id},
            )
            assert conv_res.status_code in (200, 201)
            conv_id = conv_res.json()["id"]

            # 1. Streamed "good ragvion" in strict_document mode with attached document
            stream_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "good ragvion",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "knowledge_mode": "strict_document",
                    "strategy": "hybrid_rerank",
                    "query_mode": "rewrite",
                    "top_k": 4,
                },
            )
            assert stream_res.status_code == 200
            events = _parse_sse(stream_res.text)
            tokens = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
            meta = next(e["data"] for e in events if e["event"] == "metadata")

            assert "INSUFFICIENT_EVIDENCE" not in tokens
            assert meta["selected_knowledge_mode"] == "document_grounded"
            assert meta["response_type"] == "general_conversation"
            assert meta["grounding_status"] == "not_required"
            assert meta["retrieval_performed"] is False
            assert meta["citations"] == []
            assert meta["provenance"]["selected_knowledge_mode"] == "document_grounded"
            assert meta["provenance"]["response_type"] == "general_conversation"
            assert meta["provenance"]["grounding_status"] == "not_required"
            assert meta["provenance"]["retrieval_performed"] is False
            assert meta["mode_telemetry"]["generation_route"] == "casual_conversation"
            assert meta["policy_compliance"]["status"] == "passed"

            # 2. Reloaded persisted messages preserve general_conversation classification
            hist_res = client.get(
                f"/api/v1/chat/conversations/{conv_id}/messages",
                headers=headers,
            )
            assert hist_res.status_code == 200
            msgs = hist_res.json()
            asst_msg = [m for m in msgs if m["role"] == "assistant"][-1]
            assert asst_msg["selected_knowledge_mode"] == "document_grounded"
            assert asst_msg["response_type"] == "general_conversation"
            assert asst_msg["grounding_status"] == "not_required"
            assert asst_msg["retrieval_performed"] is False
            assert asst_msg["citations"] == []

            # 3. Non-streaming /chat/completions matches the exact contract too
            comp_res = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "message": "Good Ragvion",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "knowledge_mode": "strict_document",
                    "strategy": "hybrid_rerank",
                    "query_mode": "rewrite",
                    "top_k": 4,
                },
            )
            assert comp_res.status_code == 200
            comp_body = comp_res.json()
            assert comp_body["selected_knowledge_mode"] == "document_grounded"
            assert comp_body["response_type"] == "general_conversation"
            assert comp_body["grounding_status"] == "not_required"
            assert comp_body["retrieval_performed"] is False
            assert comp_body["citations"] == []

            # 4-8: Patch retrieval scores deterministically for offline testing embedder
            def _fake_search(self, query: str, strategy: str = "hybrid_rerank", *args: Any, **kwargs: Any) -> RetrievalResponse:
                stage_cb = kwargs.get("stage_callback")
                if stage_cb:
                    from datetime import datetime, timezone
                    now = datetime.now(timezone.utc)
                    stage_cb(name="Vector Search", start_time=now, end_time=now, duration_ms=1.2)
                    stage_cb(name="BM25 Retrieval", start_time=now, end_time=now, duration_ms=0.8)
                    stage_cb(name="Reciprocal Rank Fusion", start_time=now, end_time=now, duration_ms=0.2)
                    stage_cb(name="Cross-Encoder Reranking", start_time=now, end_time=now, duration_ms=0.5)
                q_low = (query or "").lower()
                if "elon musk" in q_low or "president of mars" in q_low:
                    results = [
                        RetrievedChunk(
                            chunk_id="chk-low-1",
                            document_id=doc_id,
                            text="Asterloop P1 production outages require a 15-minute triage SLA and 99.95% uptime commitment for enterprise customers.",
                            score=0.12,
                            dense_score=0.08,
                            bm25_score=0.05,
                            filename="asterloop_sla.md",
                            page_number=1,
                            chunk_index=0,
                            retrieval_method="hybrid_rerank",
                        )
                    ]
                else:
                    results = [
                        RetrievedChunk(
                            chunk_id="chk-sla-1",
                            document_id=doc_id,
                            text="Asterloop P1 production outages require a 15-minute triage SLA and 99.95% uptime commitment for enterprise customers.",
                            score=0.96,
                            dense_score=0.89,
                            bm25_score=0.91,
                            filename="asterloop_sla.md",
                            page_number=1,
                            chunk_index=0,
                            retrieval_method="hybrid_rerank",
                        )
                    ]
                return RetrievalResponse(
                    query=query,
                    strategy=strategy,
                    results=results,
                    metrics=RetrievalMetrics(
                        strategy=strategy,
                        total_candidates_considered=len(results),
                        returned_count=len(results),
                        latency_ms=2.7,
                        embed_latency_ms=0.4,
                        dense_latency_ms=1.2,
                        bm25_latency_ms=0.8,
                        rerank_latency_ms=0.5,
                        dense_search_executed=True,
                        bm25_executed=True,
                        reranking_executed=True,
                    ),
                )

            with patch.object(HybridRetriever, "search_with_metrics", new=_fake_search):
                # 4. Real document question in strict_document emits document_grounded + citations
                doc_stream = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "What is the Asterloop triage SLA in the document?",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "strict_document",
                        "strategy": "hybrid_rerank",
                        "query_mode": "rewrite",
                        "top_k": 4,
                    },
                )
                assert doc_stream.status_code == 200
                doc_meta = next(e["data"] for e in _parse_sse(doc_stream.text) if e["event"] == "metadata")
                assert doc_meta["selected_knowledge_mode"] == "document_grounded"
                assert doc_meta["response_type"] == "document_grounded"
                assert doc_meta["grounding_status"] == "grounded"
                assert doc_meta["retrieval_performed"] is True
                assert len(doc_meta["citations"]) >= 1

                # 5. Unrelated entity in strict_document emits insufficient_evidence
                insuff_stream = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "Who is Elon Musk?",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "strict_document",
                        "strategy": "hybrid_rerank",
                        "query_mode": "rewrite",
                        "top_k": 4,
                    },
                )
                assert insuff_stream.status_code == 200
                insuff_meta = next(e["data"] for e in _parse_sse(insuff_stream.text) if e["event"] == "metadata")
                assert insuff_meta["selected_knowledge_mode"] == "document_grounded"
                assert insuff_meta["response_type"] == "insufficient_evidence"
                assert insuff_meta["grounding_status"] == "insufficient"
                assert insuff_meta["retrieval_performed"] is True
                assert insuff_meta["citations"] == []

                # 6. General AI mode emits general_ai without retrieval
                gen_stream = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "What is Python?",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "general_ai",
                        "strategy": "hybrid_rerank",
                        "query_mode": "rewrite",
                        "top_k": 4,
                    },
                )
                assert gen_stream.status_code == 200
                gen_meta = next(e["data"] for e in _parse_sse(gen_stream.text) if e["event"] == "metadata")
                assert gen_meta["selected_knowledge_mode"] == "general_ai"
                assert gen_meta["response_type"] == "general_ai"
                assert gen_meta["grounding_status"] == "not_required"
                assert gen_meta["retrieval_performed"] is False
                assert gen_meta["citations"] == []

                # 7. Hybrid grounded response emits hybrid_grounded + citations
                hyb_stream = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "Compare Asterloop SLA in the document with standard engineering practices",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "hybrid_knowledge",
                        "strategy": "hybrid_rerank",
                        "query_mode": "rewrite",
                        "top_k": 4,
                    },
                )
                assert hyb_stream.status_code == 200
                hyb_meta = next(e["data"] for e in _parse_sse(hyb_stream.text) if e["event"] == "metadata")
                assert hyb_meta["selected_knowledge_mode"] == "hybrid_ai"
                assert hyb_meta["response_type"] == "hybrid_grounded"
                assert hyb_meta["grounding_status"] == "hybrid"
                assert hyb_meta["retrieval_performed"] is True
                assert len(hyb_meta["citations"]) >= 1

                # 8. Hybrid fallback when documents lack evidence emits general_ai
                fb_stream = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "Who is the President of Mars?",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "hybrid_knowledge",
                        "strategy": "hybrid_rerank",
                        "query_mode": "rewrite",
                        "top_k": 4,
                    },
                )
                assert fb_stream.status_code == 200
                fb_meta = next(e["data"] for e in _parse_sse(fb_stream.text) if e["event"] == "metadata")
                assert fb_meta["selected_knowledge_mode"] == "hybrid_ai"
                assert fb_meta["response_type"] == "general_ai"
                assert fb_meta["grounding_status"] == "not_required"
                assert fb_meta["citations"] == []
    finally:
        app.dependency_overrides.clear()


def test_guest_stream_good_ragvion_under_strict_mode() -> None:
    """Guest SSE endpoint classifies 'good ragvion' as general_conversation even under strict_document."""
    fake_llm = _ClassificationTestLLM()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    try:
        from tests.helpers import create_guest_session

        with TestClient(app) as client:
            gid, _ = create_guest_session(client)
            res = client.post(
                "/api/v1/guest/chat/stream",
                json={
                    "message": "good ragvion",
                    "guest_session_id": gid,
                    "knowledge_mode": "strict_document",
                    "strategy": "hybrid_rerank",
                    "query_mode": "rewrite",
                    "top_k": 4,
                    "include_demo_knowledge": True,
                },
            )
            assert res.status_code == 200
            events = _parse_sse(res.text)
            meta = next(e["data"] for e in events if e["event"] == "metadata")
            assert meta["selected_knowledge_mode"] == "document_grounded"
            assert meta["response_type"] == "general_conversation"
            assert meta["grounding_status"] == "not_required"
            assert meta["retrieval_performed"] is False
            assert meta["citations"] == []
    finally:
        app.dependency_overrides.clear()
