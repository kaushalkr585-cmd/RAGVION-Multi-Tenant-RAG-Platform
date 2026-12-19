"""Comprehensive regression tests for Conversational RAG Intelligence, Follow-ups & Dynamic JSON (Scenarios A-K)."""

from __future__ import annotations

import asyncio
import io
import json
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi.testclient import TestClient

from app.api.deps import get_llm_client
from app.core.knowledge_mode import is_insufficient_evidence_answer
from app.generation.groq_client import GroqLLMClient
from app.guardrails.citations import CitationExtractor
from app.guardrails.output_guard import (
    OutputGuardrail,
    sanitize_non_document_citations,
    strip_citations_from_stream,
)
from app.guardrails.relevance import RelevanceGate
from app.intelligence.query_transform import QueryTransformer
from app.intelligence.response_intelligence import (
    analyze_response_intent,
    extract_and_validate_json,
    validate_or_repair_json,
)
from app.intelligence.router import QueryRouter
from app.main import app
from app.schemas.chat import ChatMessage, RetrievedChunk
from tests.helpers import register_and_login


class _ConversationalScenarioLLM(GroqLLMClient):
    """Scripted live LLM test double exercising multi-turn RAG, JSON validation/repair, and modes."""

    def __init__(self, emit_malformed_json_first: bool = False) -> None:
        super().__init__(api_key="test-conversational-key")
        self.allow_offline_mock = False
        self.emit_malformed_json_first = emit_malformed_json_first
        self.json_repair_calls = 0
        self.recorded_calls: List[Dict[str, Any]] = []

    @property
    def is_live(self) -> bool:
        return True

    async def generate_prompt(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        model_override: Optional[str] = None,
        max_tokens: Optional[int] = None,
        timeout: float = 15.0,
    ) -> str:
        self.recorded_calls.append({"method": "generate_prompt", "prompt": prompt[:200]})
        if "Standalone Search Query:" in prompt:
            latest_part = prompt.split("Latest User Message:")[-1].lower()
            history_part = prompt.split("Latest User Message:")[0].lower()
            if "detailed explanation" in latest_part or "in detail" in latest_part or "why do we need" in latest_part:
                if "chunking" in history_part:
                    return "RAG chunking purpose and benefits"
                return "structured output definition and benefits"
            if "practical example" in latest_part or "python" in latest_part:
                if "chunking" in history_part:
                    return "RAG chunking Python example"
                return "structured output practical example"
            return latest_part.replace("standalone search query:", "").strip() or "structured output"
        return "structured output"

    async def generate_general(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        self.recorded_calls.append(
            {
                "method": "generate_general",
                "query": query,
                "history_len": len(history or []),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "format_directive": format_directive,
            }
        )
        low = query.lower()
        if "malformed output to fix" in low or "validation error" in low:
            self.json_repair_calls += 1
            return json.dumps(
                {
                    "title": "Structured Output Architecture Guide",
                    "author": None,
                    "publication_year": None,
                    "main_topics": ["Structured Output", "JSON Schema Validation"],
                }
            )
        if "rest" in low and "graphql" in low:
            return (
                "| Feature | REST | GraphQL |\n"
                "|---|---|---|\n"
                "| Data Fetching | Multiple endpoints | Single query endpoint |\n"
                "| Over-fetching | Common | Avoided via field selection |"
            )
        return "General conversational answer continuing from context."

    async def generate_general_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> AsyncIterator[str]:
        text = await self.generate_general(
            query=query,
            history=history,
            system_prompt_override=system_prompt_override,
            temperature=temperature,
            max_tokens=max_tokens,
            format_directive=format_directive,
        )
        for part in text.split(" "):
            yield part + " "

    async def generate_general_fallback(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        self.recorded_calls.append({"method": "generate_general_fallback", "query": query})
        return (
            "Your uploaded documents did not contain sufficient details. "
            "General AI knowledge: Here is the requested explanation and Python example:\n"
            "```python\nchunks = [text[i:i+500] for i in range(0, len(text), 450)]\n```"
        )

    async def generate_general_fallback_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
        timing_callback=None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> AsyncIterator[str]:
        text = await self.generate_general_fallback(
            query=query,
            history=history,
            available_filenames=available_filenames,
            fallback_reason=fallback_reason,
            temperature=temperature,
            max_tokens=max_tokens,
            format_directive=format_directive,
        )
        for part in text.split(" "):
            yield part + " "

    async def generate_conversational_gap(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
    ) -> str:
        self.recorded_calls.append({"method": "generate_conversational_gap", "query": query})
        return (
            "INSUFFICIENT_EVIDENCE: The uploaded documents do not specify the requested detail "
            f"for '{query[:80]}'."
        )

    async def generate_conversational_gap_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
    ) -> AsyncIterator[str]:
        text = await self.generate_conversational_gap(
            query=query,
            history=history,
            available_filenames=available_filenames,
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
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        self.recorded_calls.append(
            {
                "method": "generate",
                "query": query,
                "history_len": len(history or []),
                "chunks": len(context_chunks),
                "hybrid_mode": hybrid_mode,
                "allow_hybrid_fallback": allow_hybrid_fallback,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "format_directive": format_directive,
            }
        )
        low = query.lower()
        if "who published" in low:
            return "INSUFFICIENT_EVIDENCE: The uploaded document does not specify the publisher."

        if "extract all main topics" in low and "json" in low:
            return json.dumps(
                [
                    {
                        "topic": "Structured Output",
                        "explanation": "Forces responses into machine-parseable schemas without commentary.",
                    },
                    {
                        "topic": "RAG Chunking",
                        "explanation": "Splits long documents into 500 character overlapping segments for retrieval.",
                    },
                ]
            )

        if "title" in low and "json" in low:
            if self.emit_malformed_json_first:
                # Deliberately return invalid wrapped JSON to exercise validator + repair loop
                return '```json\n{"title": "Structured Output Architecture Guide", "author": null, bad_trailing\n```'
            return json.dumps(
                {
                    "title": "Structured Output Architecture Guide",
                    "author": None,
                    "publication_year": None,
                    "main_topics": ["Structured Output", "JSON Schema Validation", "RAG Chunking"],
                }
            )

        if "fastapi" in low or "simple words" in low:
            return (
                "Structured output forces responses into machine-parseable schemas without extra commentary [Source 1].\n\n"
                "General AI knowledge:\n"
                "In FastAPI, define a Pydantic `BaseModel` schema for response serialization:\n"
                "```python\nitems = [1, 2, 3]\n```"
            )

        if "python" in low and ("chunk" in low or any("chunk" in (m.content or "").lower() for m in (history or []))):
            return (
                "Chunking splits text into 500-character segments with 50-character overlap [Source 1].\n\n"
                "Illustrative example:\n"
                "```python\ndef chunk_text(text: str, size: int = 500, overlap: int = 50):\n"
                "    indices = [0, 1, 2]\n"
                "    return [text[i:i + size] for i in range(0, len(text), size - overlap)]\n"
                "```"
            )

        if "why do we need" in low:
            return (
                "We need chunking so dense vector and sparse retrieval operate over focused passages "
                "of 500 characters rather than exceeding context limits [Source 1]."
            )

        if "detailed" in low or "explain it in detail" in low:
            return (
                "### Structured Output Overview\n"
                "Structured output guarantees predictable schema compliance and reliable downstream parsing [Source 1].\n\n"
                "### Why It Matters\n"
                "Without schema enforcement, automated parsers break when prose wraps values. Note: the document does not specify a proprietary benchmark number."
            )

        if "practical example" in low:
            return (
                "Structured output forces responses into machine-parseable schemas and guarantees schema compliance [Source 1].\n\n"
                "Illustrative example:\n"
                '```json\n{"status": "ok", "scores": [1, 2, 3]}\n```'
            )

        return "Structured output enforces schema compliance and machine-parseable responses [Source 1]."

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        hybrid_mode: bool = False,
        allow_hybrid_fallback: bool = False,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> AsyncIterator[str]:
        answer = await self.generate(
            query=query,
            context_chunks=context_chunks,
            history=history,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
            temperature=temperature,
            max_tokens=max_tokens,
            format_directive=format_directive,
        )
        for token in answer.split(" "):
            yield token + " "


def _parse_sse(raw_body: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        evt_name = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                evt_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_raw = line[len("data:"):].strip()
        if data_raw:
            events.append({"event": evt_name, "data": json.loads(data_raw)})
    return events


def test_response_intent_detection_and_retrieval_query_stripping() -> None:
    s_json = analyze_response_intent(
        "Extract document title, author, publication year, and main topics in JSON."
    )
    assert s_json.strict_json_only is True
    assert s_json.format_kind == "json"
    assert s_json.json_root == "object"
    assert s_json.is_metadata_or_structure_query is True
    assert "title" in s_json.requested_json_fields
    assert "json" not in s_json.retrieval_query.lower()

    s_arr = analyze_response_intent("Extract all main topics in JSON with short explanations.")
    assert s_arr.strict_json_only is True
    assert s_arr.json_root == "array"

    s_det = analyze_response_intent(
        "Explain it in detail.",
        history=[{"role": "user", "content": "What does the document say about structured output?"}],
    )
    assert s_det.wants_detailed is True
    assert s_det.is_follow_up_instruction is True
    assert s_det.recommended_max_tokens >= 3072


def test_router_followups_and_table_format_do_not_break_fallback() -> None:
    router = QueryRouter()
    hist = [
        ChatMessage(role="user", content="What does the document say about structured output?"),
        ChatMessage(role="assistant", content="Structured output enforces schema compliance [Source 1]."),
    ]
    for followup in (
        "Give me a detailed explanation.",
        "Explain it in detail.",
        "Why do we need it?",
        "Give me an example in Python.",
        "Return JSON.",
    ):
        dec = router.classify(
            followup,
            history=hist,
            has_user_documents=True,
            cached_last_mode="rag",
            is_llm_live=True,
            knowledge_mode="hybrid_knowledge",
        )
        assert dec.uses_conversation_context is True
        assert dec.skip_retrieval is False

    # Pure formatting "as a table" must not block Hybrid fallback
    table_dec = router.classify(
        "Compare REST vs GraphQL as a table.",
        has_user_documents=True,
        is_llm_live=True,
        knowledge_mode="hybrid_knowledge",
    )
    assert table_dec.allow_general_fallback is True


def test_query_rewriter_and_relevance_gate_handle_followups_and_json_metadata() -> None:
    transformer = QueryTransformer()
    hist = [
        ChatMessage(role="user", content="What is structured output?"),
        ChatMessage(role="assistant", content="Structured output forces valid JSON schemas."),
    ]
    rewritten = asyncio.run(transformer.rewrite_query("Give me a detailed explanation.", hist))
    assert "structured output" in rewritten.lower()

    gate = RelevanceGate()
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Document Title: Structured Output Architecture Guide. Main topics cover JSON validation and RAG chunking.",
            score=0.52,
            dense_score=0.52,
            filename="guide.txt",
            chunk_index=0,
            retrieval_method="dense",
        )
    ]
    ass = gate.assess_evidence(
        "Extract document title, author, publication year, and main topics in JSON.",
        chunks,
    )
    assert ass.is_supported is True
    assert len(ass.surviving_chunks) == 1


def test_output_guard_json_code_arrays_and_insufficiency_checks() -> None:
    # Partial missing note inside a cited substantive answer must NOT mark whole answer insufficient
    partial_rich = (
        "### Structured Output Overview\n"
        "Structured output guarantees reliable JSON formatting for APIs [Source 1]. "
        "It enforces schemas cleanly across downstream parsers and prevents malformed text responses from breaking pipelines [Source 1].\n\n"
        "Note: The uploaded document does not specify an exact latency benchmark."
    )
    assert is_insufficient_evidence_answer(partial_rich) is False

    # Real short refusal still triggers
    assert is_insufficient_evidence_answer("The uploaded documents do not specify the retention period.") is True

    # Bare JSON arrays and code arrays must survive citation stripping untouched
    json_payload = '{\n  "ids": [1, 2, 3],\n  "title": "Guide"\n}'
    assert sanitize_non_document_citations(json_payload) == json_payload

    md_code = "Here is Python [Source 1]:\n```python\narr = [1, 2, 3]\n```\nDone."
    cleaned_code = sanitize_non_document_citations(md_code)
    assert "arr = [1, 2, 3]" in cleaned_code
    assert "[Source 1]" not in cleaned_code

    async def _collect_stream() -> str:
        async def _src():
            yield "Result "
            yield "[Source 1] "
            yield ":\n```python\nvals = [1, 2, 3]\n```"

        parts = []
        async for t in strip_citations_from_stream(_src()):
            parts.append(t)
        return "".join(parts)

    streamed = asyncio.run(_collect_stream())
    assert "vals = [1, 2, 3]" in streamed
    assert "[Source 1]" not in streamed

    # OutputGuardrail with allow_elaboration allows cited explanation + illustrative code block
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Structured output constrains generation to typed JSON schema keys.",
            score=0.85,
            filename="guide.txt",
            chunk_index=0,
        )
    ]
    guard = OutputGuardrail()
    cited_example = (
        "Structured output constrains generation to typed JSON keys for automated pipelines [Source 1].\n\n"
        "Illustrative example:\n"
        '```python\npayload = {"numbers": [1, 2, 3]}\n```'
    )
    res, cits = guard.validate(cited_example, chunks, allow_elaboration=True)
    assert res.is_grounded is True
    assert len(cits) == 1
    assert CitationExtractor.extract_citations_detailed(json_payload, chunks)[0] == []


def test_json_deterministic_and_llm_repair_pipeline() -> None:
    spec = analyze_response_intent("Extract title, author, year, and main topics in JSON.")
    fenced = 'Sure! Here is the JSON:\n```json\n{"title": "Doc", "author": None, "topics": ["RAG"],}\n```[Source 1]'
    det = extract_and_validate_json(fenced, spec)
    assert det.is_valid is True
    assert json.loads(det.normalized_text) == {"title": "Doc", "author": None, "topics": ["RAG"]}

    llm = _ConversationalScenarioLLM()
    repaired = asyncio.run(
        validate_or_repair_json(
            raw_text='```json\n{"title": "Doc", broken\n```',
            query="Extract title, author, publication year, and main topics in JSON.",
            spec=spec,
            llm_client=llm,
        )
    )
    assert repaired.is_valid is True
    assert llm.json_repair_calls == 1
    parsed = json.loads(repaired.normalized_text)
    assert parsed["author"] is None
    assert parsed["publication_year"] is None


def test_end_to_end_scenarios_a_through_k() -> None:
    """Verify Scenarios A-K end-to-end across completions, SSE streaming, persistence, and modes."""
    fake_llm = _ConversationalScenarioLLM()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    try:
        with TestClient(app) as client:
            _, headers = register_and_login(client, email="conv_scenarios@example.com")
            ws_res = client.post(
                "/api/v1/workspaces",
                json={"name": "Conversational Scenarios Vault"},
                headers=headers,
            )
            assert ws_res.status_code in (200, 201), ws_res.text
            ws_id = ws_res.json()["id"]
            doc_text = (
                "Title: Structured Output Architecture Guide\n\n"
                "Structured output forces responses into machine-parseable schemas without extra commentary. "
                "It prevents brittle regex parsing errors and guarantees schema compliance in automated pipelines.\n\n"
                "RAG Chunking uses recursive chunking defaulting to 500 characters per chunk with 50 characters overlap "
                "so dense vector and BM25 retrieval operate cleanly over focused document passages."
            )
            up = client.post(
                f"/api/v1/documents/upload?strategy=recursive&chunk_size=500&workspace_id={ws_id}",
                headers=headers,
                files={
                    "file": (
                        "architecture_guide.txt",
                        io.BytesIO(doc_text.encode("utf-8")),
                        "text/plain",
                    )
                },
            )
            assert up.status_code in (200, 201, 202), up.text

            # Scenario A + B + C: Multi-turn detailed explanation and practical example in strict_document
            r_a = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "What does the document say about structured output?",
                    "knowledge_mode": "strict_document",
                },
            )
            assert r_a.status_code == 200, r_a.text
            da = r_a.json()
            conv_id = da["conversation_id"]
            assert da["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
            assert len(da["citations"]) >= 1

            r_b = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "conversation_id": conv_id,
                    "message": "Explain it in detail.",
                    "knowledge_mode": "strict_document",
                },
            )
            assert r_b.status_code == 200, r_b.text
            db = r_b.json()
            assert db["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
            assert "Structured Output Overview" in db["answer"]

            r_c = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "conversation_id": conv_id,
                    "message": "Give me a practical example.",
                    "knowledge_mode": "strict_document",
                },
            )
            assert r_c.status_code == 200, r_c.text
            dc = r_c.json()
            assert dc["guardrails"]["response_mode"] in ("DOCUMENT_GROUNDED", "HYBRID")
            assert '"scores": [1, 2, 3]' in dc["answer"]

            # Scenario D: Document metadata JSON extraction (null for absent author/year)
            r_d = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Extract document title, author, publication year, and main topics in JSON.",
                    "knowledge_mode": "strict_document",
                },
            )
            assert r_d.status_code == 200, r_d.text
            dd = r_d.json()
            parsed_d = json.loads(dd["answer"])
            assert parsed_d["title"] == "Structured Output Architecture Guide"
            assert parsed_d["author"] is None
            assert parsed_d["publication_year"] is None

            # Scenario E: Dynamic JSON array via SSE /chat/stream
            with client.stream(
                "POST",
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Extract all main topics in JSON with short explanations.",
                    "knowledge_mode": "strict_document",
                },
            ) as stream_res:
                assert stream_res.status_code == 200
                evts_e = _parse_sse("".join(stream_res.iter_text()))
            tokens_e = "".join(e["data"]["delta"] for e in evts_e if e["event"] == "token")
            parsed_e = json.loads(tokens_e)
            assert isinstance(parsed_e, list) and len(parsed_e) == 2

            # Scenario F: General AI Mode REST vs GraphQL table
            r_f = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Compare REST vs GraphQL as a table.",
                    "knowledge_mode": "general_ai",
                },
            )
            assert r_f.status_code == 200, r_f.text
            df = r_f.json()
            assert df["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"
            assert "| REST | GraphQL |" in df["answer"]

            # Scenario G: Hybrid Knowledge Mode (document facts + General AI FastAPI example)
            r_g = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Explain structured output in simple words and give a FastAPI example.",
                    "knowledge_mode": "hybrid_knowledge",
                },
            )
            assert r_g.status_code == 200, r_g.text
            dg = r_g.json()
            assert dg["guardrails"]["response_mode"] == "HYBRID"
            assert "General AI knowledge:" in dg["answer"]
            assert "items = [1, 2, 3]" in dg["answer"]

            # Scenario H: Missing document-specific attribute stays honest
            r_h = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Who published this document?",
                    "knowledge_mode": "strict_document",
                },
            )
            assert r_h.status_code == 200, r_h.text
            dh = r_h.json()
            assert dh["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"

            # Scenario I + J: 3-turn multi-turn conversation + mode switching persistence
            r_i1 = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "What is RAG chunking?",
                    "knowledge_mode": "strict_document",
                    "variant_override": "challenger_rerank",
                },
            )
            c_multi = r_i1.json()["conversation_id"]
            r_i2 = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "conversation_id": c_multi,
                    "message": "Why do we need it?",
                    "knowledge_mode": "hybrid_knowledge",
                    "variant_override": "challenger_rerank",
                },
            )
            assert r_i2.status_code == 200
            assert "500 characters" in r_i2.json()["answer"]

            r_i3 = client.post(
                "/api/v1/chat/completions",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "conversation_id": c_multi,
                    "message": "Give an example in Python.",
                    "knowledge_mode": "hybrid_knowledge",
                    "variant_override": "challenger_rerank",
                },
            )
            assert r_i3.status_code == 200
            assert "indices = [0, 1, 2]" in r_i3.json()["answer"]

            # Scenario K: Streaming malformed JSON triggers automatic validator + repair before emission
            fake_llm.emit_malformed_json_first = True
            with client.stream(
                "POST",
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "Extract document title, author, publication year, and main topics in JSON.",
                    "knowledge_mode": "strict_document",
                },
            ) as s_k:
                assert s_k.status_code == 200
                evts_k = _parse_sse("".join(s_k.iter_text()))
            tokens_k = "".join(e["data"]["delta"] for e in evts_k if e["event"] == "token")
            parsed_k = json.loads(tokens_k)
            assert parsed_k["title"] == "Structured Output Architecture Guide"
            assert parsed_k["author"] is None
            assert fake_llm.json_repair_calls >= 1

            # Verify Guest /chat/stream strict JSON repair & follow-up path as well
            from tests.helpers import create_guest_session

            guest_sid, _ = create_guest_session(client)
            g_up = client.post(
                f"/api/v1/guest/documents/upload?guest_session_id={guest_sid}&strategy=recursive",
                files={
                    "file": (
                        "guest_guide.txt",
                        io.BytesIO(doc_text.encode("utf-8")),
                        "text/plain",
                    )
                },
            )
            assert g_up.status_code == 201, g_up.text
            g_doc_id = g_up.json()["document_id"]
            with client.stream(
                "POST",
                "/api/v1/guest/chat/stream",
                json={
                    "guest_session_id": guest_sid,
                    "message": "Extract document title, author, publication year, and main topics in JSON.",
                    "knowledge_mode": "strict_document",
                    "document_ids": [g_doc_id],
                    "strategy": "hybrid_rerank",
                },
            ) as g_stream:
                assert g_stream.status_code == 200
                evts_g = _parse_sse("".join(g_stream.iter_text()))
            tokens_g = "".join(e["data"]["delta"] for e in evts_g if e["event"] == "token")
            parsed_g = json.loads(tokens_g)
            assert parsed_g["title"] == "Structured Output Architecture Guide"
            assert parsed_g["author"] is None
    finally:
        app.dependency_overrides.clear()
