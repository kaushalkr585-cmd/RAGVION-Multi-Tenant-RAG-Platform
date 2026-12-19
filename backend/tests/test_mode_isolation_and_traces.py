"""Comprehensive Mode Isolation, Policy Validation, and Eval & Traces Telemetry Tests."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_llm_client, get_observability_service
from app.retrieval.hybrid import HybridRetriever
from app.core.mode_policy import (
    ACCEPTED_MODE_ALIASES,
    MODE_POLICIES,
    build_mode_telemetry,
    evaluate_mode_policy_compliance,
    parse_knowledge_mode_strict,
    resolve_mode_policy,
    sanitize_history_for_mode,
    strip_general_knowledge_from_strict_answer,
)
from app.generation.groq_client import GroqLLMClient
from app.guardrails.relevance import UNSUPPORTED_REFUSAL_MESSAGE
from app.main import app
from app.schemas.chat import ChatMessage, RetrievedChunk
from tests.helpers import register_and_login


class _RogueStrictIsolationLLM(GroqLLMClient):
    """Test double that intentionally attempts General AI leakage when asked for gap/stream."""

    def __init__(self, *, attempt_leak_in_gap: bool = False) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.attempt_leak_in_gap = attempt_leak_in_gap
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
                "history": [m.model_dump() for m in (history or [])],
                "system_prompt_override": system_prompt_override,
            }
        )
        if "json" in query.lower():
            return json.dumps({"answer": "Python recursion calls itself with a base case."})
        return "Elon Musk is an entrepreneur associated with SpaceX and Tesla."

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
        self.calls.append(
            {
                "method": "generate_general_fallback",
                "query": query,
                "history": [m.model_dump() for m in (history or [])],
                "available_filenames": available_filenames,
                "fallback_reason": fallback_reason,
            }
        )
        return (
            "The uploaded documents do not mention Elon Musk.\n\n"
            "General AI knowledge: Elon Musk is the CEO of Tesla and SpaceX."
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
        yield text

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
                "history": [m.model_dump() for m in (history or [])],
            }
        )
        snippet = " ".join((context_chunks[0].text or "").split())[:100]
        if hybrid_mode:
            return (
                f"Document evidence states: {snippet} [Source 1].\n\n"
                "General AI knowledge: Additional engineering context explains SLA targets."
            )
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
        self.calls.append(
            {
                "method": "generate_conversational_gap",
                "query": query,
                "strict_mode": strict_mode,
                "history": [m.model_dump() for m in (history or [])],
            }
        )
        if self.attempt_leak_in_gap:
            return (
                "INSUFFICIENT_EVIDENCE: The uploaded documents do not mention Elon Musk.\n\n"
                "General AI knowledge: Elon Musk is the founder of SpaceX and Tesla."
            )
        return "INSUFFICIENT_EVIDENCE: The provided documents do not contain information about this question."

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


def _upload_doc(client: TestClient, headers: Dict[str, str], ws_id: str) -> str:
    res = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        headers=headers,
        files={
            "file": (
                "asterloop_policy.md",
                io.BytesIO(
                    b"Asterloop P1 production outages require a 15-minute triage SLA "
                    b"and 99.95% uptime commitment for enterprise customers."
                ),
                "text/markdown",
            )
        },
    )
    assert res.status_code == 201
    return res.json()["document_id"]


def test_mode_policy_registry_validation_and_history_sanitization() -> None:
    assert set(MODE_POLICIES.keys()) == {"strict_document", "hybrid_knowledge", "general_ai"}
    assert ACCEPTED_MODE_ALIASES["strict_docs"] == "strict_document"
    assert ACCEPTED_MODE_ALIASES["hybrid"] == "hybrid_knowledge"
    assert ACCEPTED_MODE_ALIASES["general_ai"] == "general_ai"

    assert parse_knowledge_mode_strict("strict_docs") == "strict_document"
    assert parse_knowledge_mode_strict("hybrid") == "hybrid_knowledge"
    assert parse_knowledge_mode_strict("general_ai") == "general_ai"
    with pytest.raises(ValueError):
        parse_knowledge_mode_strict("super_permissive_mode")

    # Unknown non-empty string safely resolves to non-permissive strict_document
    safe_fallback = resolve_mode_policy("totally_unknown_mode")
    assert safe_fallback.mode == "strict_document"
    assert safe_fallback.general_ai_enabled is False

    # Omitted default uses hybrid_knowledge
    assert resolve_mode_policy(None).mode == "hybrid_knowledge"

    mixed_history = [
        ChatMessage(role="user", content="Who is Elon Musk?"),
        ChatMessage(
            role="assistant",
            content="INSUFFICIENT_EVIDENCE: The uploaded docs have no bio.\n\nGeneral AI knowledge: Elon Musk runs SpaceX [Source 1].",
        ),
        ChatMessage(role="user", content="What does the policy say about outages?"),
        ChatMessage(role="assistant", content="Outages require 15-minute triage [Source 1]."),
    ]

    strict_hist = sanitize_history_for_mode(mixed_history, MODE_POLICIES["strict_document"])
    assert all("General AI knowledge:" not in m.content for m in strict_hist)
    assert any("15-minute triage" in m.content for m in strict_hist)

    general_hist = sanitize_history_for_mode(mixed_history, MODE_POLICIES["general_ai"])
    assert all("INSUFFICIENT_EVIDENCE" not in m.content for m in general_hist)
    assert all("[Source 1]" not in m.content for m in general_hist)

    stripped, leaked = strip_general_knowledge_from_strict_answer(
        "The uploaded files lack this topic.\n\nGeneral AI knowledge: SpaceX launches rockets.",
        UNSUPPORTED_REFUSAL_MESSAGE,
    )
    assert leaked is True
    assert "SpaceX" not in stripped
    assert UNSUPPORTED_REFUSAL_MESSAGE in stripped or "do not" in stripped.lower()


def test_mode_policy_compliance_violation_detection() -> None:
    # 1. Strict Docs compliant
    strict_ok = build_mode_telemetry(
        policy=MODE_POLICIES["strict_document"],
        retrieval_executed=True,
        dense_search_executed=True,
        bm25_executed=True,
        reranking_executed=True,
        document_context_injected=True,
        evidence_gate_executed=True,
        evidence_sufficiency="sufficient",
        generation_route="strict_rag",
        fallback_executed=False,
        fallback_type="none",
        citations_enabled=True,
        response_format="text",
        total_latency_ms=120.0,
        has_workspace_documents=True,
        strategy="hybrid_rerank",
        citations_count=1,
        response_mode="DOCUMENT_GROUNDED",
    )
    comp_strict_ok = evaluate_mode_policy_compliance(strict_ok)
    assert comp_strict_ok["status"] == "passed"
    assert comp_strict_ok["violations"] == []

    # 2. Critical: Strict Docs with General AI leak / fallback
    strict_leak = dict(strict_ok)
    strict_leak["fallback_executed"] = True
    strict_leak["general_ai_leak_detected"] = True
    comp_strict_leak = evaluate_mode_policy_compliance(strict_leak)
    assert comp_strict_leak["status"] == "critical"
    assert comp_strict_leak["critical_count"] >= 2

    # 3. Critical: General AI executing retrieval / injecting chunks / showing doc warning
    general_leak = build_mode_telemetry(
        policy=MODE_POLICIES["general_ai"],
        retrieval_executed=True,
        dense_search_executed=True,
        bm25_executed=False,
        reranking_executed=False,
        document_context_injected=True,
        evidence_gate_executed=True,
        evidence_sufficiency="insufficient",
        generation_route="general_ai_direct",
        fallback_executed=False,
        fallback_type="none",
        citations_enabled=True,
        response_format="text",
        total_latency_ms=50.0,
        has_workspace_documents=True,
        citations_count=1,
        response_mode="INSUFFICIENT_EVIDENCE",
        document_warnings_present=True,
    )
    comp_gen_leak = evaluate_mode_policy_compliance(general_leak)
    assert comp_gen_leak["status"] == "critical"
    codes = {v["code"] for v in comp_gen_leak["violations"]}
    assert {
        "general_ai_retrieval_executed",
        "general_ai_search_stage_executed",
        "general_ai_document_context_injected",
        "general_ai_insufficient_evidence_warning",
        "general_ai_citations_present",
    }.issubset(codes)

    # 4. Critical: Hybrid silently skipping retrieval when documents exist
    hybrid_skip = build_mode_telemetry(
        policy=MODE_POLICIES["hybrid_knowledge"],
        retrieval_executed=False,
        dense_search_executed=False,
        bm25_executed=False,
        reranking_executed=False,
        document_context_injected=False,
        evidence_gate_executed=False,
        evidence_sufficiency="not_applicable",
        generation_route="hybrid_no_docs_general",
        fallback_executed=False,
        fallback_type="none",
        citations_enabled=False,
        response_format="text",
        total_latency_ms=30.0,
        has_workspace_documents=True,
        response_mode="GENERAL_KNOWLEDGE",
    )
    comp_hyb_skip = evaluate_mode_policy_compliance(hybrid_skip)
    assert comp_hyb_skip["status"] == "critical"

    # 5. Warning: Incomplete metadata
    incomplete = dict(strict_ok)
    incomplete.pop("bm25_executed")
    comp_warn = evaluate_mode_policy_compliance(incomplete)
    assert comp_warn["status"] == "warning"
    assert comp_warn["violations"][0]["code"] == "incomplete_trace_metadata"


def test_http_schema_rejects_invalid_knowledge_mode_and_accepts_canonical_ids() -> None:
    client = TestClient(app)
    _, headers = register_and_login(client)

    bad = client.post(
        "/api/v1/chat/stream",
        headers=headers,
        json={"message": "hello", "knowledge_mode": "invalid_permissive"},
    )
    assert bad.status_code == 422

    from tests.helpers import create_guest_session

    guest_sid, _ = create_guest_session(client)
    bad_guest = client.post(
        "/api/v1/guest/chat/stream",
        json={"guest_session_id": guest_sid, "message": "hello", "knowledge_mode": "invalid_mode"},
    )
    assert bad_guest.status_code == 422


def test_end_to_end_tests_1_to_7_and_observability_traces_filtering() -> None:
    client = TestClient(app)
    _, headers = register_and_login(client)
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]
    doc_id = _upload_doc(client, headers, ws_id)

    mock_llm = _RogueStrictIsolationLLM(attempt_leak_in_gap=True)
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    try:
        # Clear existing in-memory & global traces to keep assertions deterministic
        obs = get_observability_service()
        obs._in_memory_traces.clear()

        conv_res = client.post(
            "/api/v1/chat/conversations",
            headers=headers,
            json={"title": "Mode Isolation Suite", "workspace_id": ws_id},
        )
        assert conv_res.status_code in (200, 201)
        conv_id = conv_res.json()["id"]

        # TEST 1: Strict Docs + Insufficient Evidence (even when rogue LLM attempts General AI leak!)
        res1 = client.post(
            "/api/v1/chat/stream",
            headers=headers,
            json={
                "message": "Who is Elon Musk?",
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "document_id": doc_id,
                "knowledge_mode": "strict_docs",
                "strategy": "hybrid_rerank",
            },
        )
        assert res1.status_code == 200
        ev1 = _parse_sse(res1.text)
        ans1 = "".join(e["data"]["delta"] for e in ev1 if e["event"] == "token")
        meta1 = [e["data"] for e in ev1 if e["event"] == "metadata"][0]
        assert "SpaceX" not in ans1
        assert "INSUFFICIENT_EVIDENCE" in ans1 or "do not" in ans1.lower()
        assert meta1["provenance"]["answer_source"] == "INSUFFICIENT_EVIDENCE"
        assert meta1["mode_telemetry"]["canonical_mode"] == "strict_document"
        assert meta1["mode_telemetry"]["policy_id"] == "strict_docs"
        assert meta1["mode_telemetry"]["retrieval_executed"] is True
        assert meta1["mode_telemetry"]["evidence_gate_executed"] is True
        assert meta1["mode_telemetry"]["fallback_executed"] is False
        assert meta1["mode_telemetry"]["general_ai_leak_detected"] is True  # Caught & stripped rogue LLM output!
        assert meta1["policy_compliance"]["status"] == "critical"  # Telemetry honestly surfaces rogue LLM leak attempt

        # Reset leak flag to simulate well-behaved live LLM for remaining tests
        mock_llm.attempt_leak_in_gap = False

        # TEST 2: Strict Docs + Sufficient Evidence
        res2 = client.post(
            "/api/v1/chat/stream",
            headers=headers,
            json={
                "message": "What is Asterloop P1 outage triage SLA and uptime commitment?",
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "document_id": doc_id,
                "knowledge_mode": "strict_docs",
                "strategy": "hybrid_rerank",
            },
        )
        assert res2.status_code == 200
        ev2 = _parse_sse(res2.text)
        ans2 = "".join(e["data"]["delta"] for e in ev2 if e["event"] == "token")
        meta2 = [e["data"] for e in ev2 if e["event"] == "metadata"][0]
        assert "15-minute" in ans2
        assert meta2["provenance"]["answer_source"] == "DOCUMENT_GROUNDED"
        assert meta2["mode_telemetry"]["retrieval_executed"] is True
        assert meta2["mode_telemetry"]["document_context_injected"] is True
        assert meta2["mode_telemetry"]["fallback_executed"] is False
        assert meta2["mode_telemetry"]["citations_enabled"] is True
        assert meta2["policy_compliance"]["status"] == "passed"

        # TEST 3 & 4: General AI + Uploaded/Attached PDF (retrieval MUST NOT run!)
        with patch.object(
            HybridRetriever,
            "search_with_metrics",
            autospec=True,
            side_effect=AssertionError("General AI must not execute retrieval"),
        ) as spy_search:
            res3 = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Provide a JSON answer explaining Python recursion.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "document_id": doc_id,
                    "document_ids": [doc_id],
                    "knowledge_mode": "general_ai",
                    "strategy": "hybrid_rerank",
                },
            )
            assert res3.status_code == 200
            assert spy_search.call_count == 0
        ev3 = _parse_sse(res3.text)
        ans3 = "".join(e["data"]["delta"] for e in ev3 if e["event"] == "token")
        meta3 = [e["data"] for e in ev3 if e["event"] == "metadata"][0]
        assert "recursion" in ans3.lower()
        assert "INSUFFICIENT_EVIDENCE" not in ans3
        assert meta3["citations"] == []
        assert meta3["mode_telemetry"]["canonical_mode"] == "general_ai"
        assert meta3["mode_telemetry"]["retrieval_executed"] is False
        assert meta3["mode_telemetry"]["dense_search_executed"] is False
        assert meta3["mode_telemetry"]["bm25_executed"] is False
        assert meta3["mode_telemetry"]["reranking_executed"] is False
        assert meta3["mode_telemetry"]["document_context_injected"] is False
        assert meta3["mode_telemetry"]["fallback_executed"] is False
        assert meta3["mode_telemetry"]["citations_enabled"] is False
        assert meta3["mode_telemetry"]["generation_route"] == "general_ai_direct"
        assert meta3["policy_compliance"]["status"] == "passed"

        # Verify General AI history excluded prior [Source 1] & INSUFFICIENT_EVIDENCE markers
        gen_call = [c for c in mock_llm.calls if c["method"] == "generate_general"][-1]
        assert all("[Source 1]" not in m["content"] and "INSUFFICIENT_EVIDENCE" not in m["content"] for m in gen_call["history"])

        # TEST 5: Hybrid + Relevant PDF Evidence
        res5 = client.post(
            "/api/v1/chat/completions",
            headers=headers,
            json={
                "message": "What uptime commitment does Asterloop make?",
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "document_id": doc_id,
                "knowledge_mode": "hybrid",
                "strategy": "hybrid_rerank",
            },
        )
        assert res5.status_code == 200
        body5 = res5.json()
        assert "99.95%" in body5["answer"]
        assert body5["mode_telemetry"]["canonical_mode"] == "hybrid_knowledge"
        assert body5["mode_telemetry"]["retrieval_executed"] is True
        assert body5["mode_telemetry"]["document_context_injected"] is True
        assert body5["policy_compliance"]["status"] == "passed"

        # TEST 6: Hybrid + Insufficient Evidence -> retrieves first, then falls back to General AI
        res6 = client.post(
            "/api/v1/chat/stream",
            headers=headers,
            json={
                "message": "Who is Elon Musk?",
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "document_id": doc_id,
                "knowledge_mode": "hybrid",
                "strategy": "hybrid_rerank",
            },
        )
        assert res6.status_code == 200
        ev6 = _parse_sse(res6.text)
        ans6 = "".join(e["data"]["delta"] for e in ev6 if e["event"] == "token")
        meta6 = [e["data"] for e in ev6 if e["event"] == "metadata"][0]
        assert "SpaceX" in ans6 or "Tesla" in ans6
        assert meta6["mode_telemetry"]["retrieval_executed"] is True
        assert meta6["mode_telemetry"]["evidence_gate_executed"] is True
        assert meta6["mode_telemetry"]["fallback_executed"] is True
        assert meta6["policy_compliance"]["status"] == "passed"

        # TEST 7: Switch back to Strict Docs mid-conversation -> prior General AI turns MUST NOT leak!
        res7 = client.post(
            "/api/v1/chat/stream",
            headers=headers,
            json={
                "message": "Who is the CEO of SpaceX?",
                "conversation_id": conv_id,
                "workspace_id": ws_id,
                "document_id": doc_id,
                "knowledge_mode": "strict_docs",
                "strategy": "hybrid_rerank",
            },
        )
        assert res7.status_code == 200
        ev7 = _parse_sse(res7.text)
        ans7 = "".join(e["data"]["delta"] for e in ev7 if e["event"] == "token")
        meta7 = [e["data"] for e in ev7 if e["event"] == "metadata"][0]
        assert "INSUFFICIENT_EVIDENCE" in ans7 or "do not" in ans7.lower()
        assert "Tesla" not in ans7
        assert meta7["mode_telemetry"]["fallback_executed"] is False
        assert meta7["policy_compliance"]["status"] == "passed"
        gap_call = [c for c in mock_llm.calls if c["method"] == "generate_conversational_gap"][-1]
        assert gap_call["strict_mode"] is True
        assert all("SpaceX" not in m["content"] and "General AI knowledge:" not in m["content"] for m in gap_call["history"])

        # Observability Trace Persistence across DB reload + Filter API verification
        obs._in_memory_traces.clear()  # Force reload from persisted DB rows!
        all_traces = client.get("/api/v1/observability/traces?limit=20", headers=headers)
        assert all_traces.status_code == 200
        all_rows = all_traces.json()
        assert len(all_rows) >= 5
        assert all(row.get("mode_telemetry") is not None for row in all_rows)
        assert all(row.get("policy_compliance") is not None for row in all_rows)

        only_general = client.get(
            "/api/v1/observability/traces?mode=general_ai", headers=headers
        ).json()
        assert len(only_general) >= 1
        assert all(
            (t["mode_telemetry"].get("canonical_mode") or t["mode_telemetry"]["selected_mode"]) == "general_ai"
            for t in only_general
        )

        only_fallback = client.get(
            "/api/v1/observability/traces?fallback_executed=true", headers=headers
        ).json()
        assert len(only_fallback) >= 1
        assert all(t["mode_telemetry"]["fallback_executed"] is True for t in only_fallback)

        only_critical = client.get(
            "/api/v1/observability/traces?compliance=critical", headers=headers
        ).json()
        assert len(only_critical) >= 1
        assert all(t["policy_compliance"]["status"] == "critical" for t in only_critical)
    finally:
        app.dependency_overrides.clear()
