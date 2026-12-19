"""End-to-end tests for Intent-Aware Generation, Response Normalization, Pydantic v2, Fallbacks, Quality Evaluation & 56-case Benchmark."""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.deps import get_llm_client
from app.evaluation.response_quality import ResponseQualityEvaluator
from app.evaluation.response_quality_benchmark import (
    compare_benchmark_reports,
    get_response_quality_benchmark,
    run_response_quality_benchmark,
)
from app.generation.groq_client import GroqLLMClient
from app.intelligence.response_intelligence import (
    analyze_response_intent,
    build_format_directive,
    resolve_response_intent_with_llm,
)
from app.intelligence.response_normalizer import (
    UnexpectedJsonStreamGuard,
    normalize_response,
)
from app.main import app
from app.retrieval.hybrid import HybridRetriever
from app.schemas.chat import AssistantResponse, ChatMessage, RetrievedChunk
from app.schemas.retrieval import RetrievalMetrics, RetrievalResponse
from tests.helpers import register_and_login


class _ResponseQualityScenarioLLM(GroqLLMClient):
    """Test double simulating natural prose, Pydantic v2 tutorials, comparisons, JSON, and edge failures."""

    def __init__(self, *, mode: str = "normal") -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.mode = mode  # "normal" | "unexpected_json" | "malformed_json" | "empty" | "envelope"
        self.calls: List[Dict[str, Any]] = []

    @property
    def is_live(self) -> bool:
        return True

    async def generate_general(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ) -> str:
        self.calls.append(
            {
                "method": "generate_general",
                "query": query,
                "format_directive": format_directive,
                "history_len": len(history or []),
            }
        )
        if self.mode == "empty":
            return "   "
        if self.mode == "malformed_json":
            return '{"topic": "Pydantic", "broken": '
        if self.mode == "envelope":
            return json.dumps(
                {
                    "content": "### Envelope Answer\n\nUnwrapped safely from internal structure.",
                    "format": "markdown",
                    "intent": "explanation",
                }
            )
        if self.mode == "unexpected_json":
            return json.dumps(
                {
                    "pydantic_overview": "Pydantic validates Python models cleanly using type hints.",
                    "conversion": "from pydantic import BaseModel\n\nclass User(BaseModel):\n    name: str\n\nprint(User(name='Ada').model_dump_json())",
                }
            )

        q = query.lower()
        if format_directive and "STRICT JSON" in format_directive:
            return json.dumps({"answer": "Pydantic validates schemas cleanly", "format": "v2"})
        if "teach me" in q:
            return (
                "### Step 1: Defining Your First Pydantic Model\n\n"
                "Start by subclassing `BaseModel`.\n\n"
                "```python\nfrom pydantic import BaseModel\n\nclass Student(BaseModel):\n    name: str\n    age: int = 18\n\ns = Student(name='Kaushal')\nprint(s.model_dump())\n```"
            )
        if "compare" in q and "dataclass" in q:
            return (
                "| Feature | Pydantic `BaseModel` | `@dataclass` |\n"
                "|---|---|---|\n"
                "| Runtime validation | Yes | No |\n"
                "| JSON serialization | `.model_dump_json()` | `json.dumps(asdict(...))` |\n\n"
                "Choose `BaseModel` for external API inputs and `dataclass` for internal value objects."
            )
        if "create a pydantic model" in q or "student" in q:
            return (
                "```python\nfrom pydantic import BaseModel, Field\n\n"
                "class Student(BaseModel):\n"
                "    name: str\n"
                "    age: int = Field(default=18, ge=5)\n\n"
                "student = Student(name='Kaushal')\n"
                "print(student.model_dump())\n"
                "print(student.model_dump_json())\n```"
            )
        if "pydantic" in q and ("default" in q or "coerce" in q or "json/dict" in q):
            return (
                "### Pydantic Overview & Core Features\n\n"
                "Pydantic validates and parses data using Python type hints.\n\n"
                "### Basic Example & Serialization (Pydantic v2)\n\n"
                "```python\nfrom typing import Optional\nfrom pydantic import BaseModel, Field\n\n"
                "class Product(BaseModel):\n"
                "    title: str\n"
                "    price: float = 10.0\n"
                "    tag: Optional[str] = None\n"
                "    sku: str = Field(..., pattern=r'^[A-Z0-9]{4,10}$')\n\n"
                "item = Product(title='Notebook', price='19.5', sku='AB12')\n"
                "print(item.model_dump())\n"
                "print(item.model_dump_json())\n```\n\n"
                "### How Each Feature Works\n"
                "- **Default values & Optional fields:** `price: float = 10.0` provides a default and `Optional[str] = None` accepts omitted or `None` values.\n"
                "- **Type coercion & Builtin validation:** `'19.5'` coerces safely to `19.5` while regex constraints reject malformed SKUs.\n"
                "- **Dict / JSON conversion:** Use `model_dump()` for dictionaries and `model_dump_json()` for JSON strings."
            )
        if history and ("example" in q or "explain" in q):
            return "Following up on our earlier discussion, here is a deeper explanation with context preserved."
        return "Type coercion automatically converts compatible inputs like `'123'` into `123` for `int` fields."

    async def generate_general_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        format_directive: Optional[str] = None,
    ):
        full = await self.generate_general(
            query=query,
            history=history,
            system_prompt_override=system_prompt_override,
            temperature=temperature,
            max_tokens=max_tokens,
            format_directive=format_directive,
        )
        # Emit chunk-by-chunk (20-char slices) to exercise streaming guards cleanly
        for i in range(0, len(full), 20):
            yield full[i : i + 20]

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
        if format_directive and "STRICT JSON" in format_directive:
            return json.dumps({"summary": "180 days retention", "sla_minutes": 15})
        if hybrid_mode:
            return (
                "Your policy mandates a 180-day attachment retention period [Source 1].\n\n"
                "General AI knowledge:\nAutomated lifecycle hooks are standard practice to enforce deletion windows reliably."
            )
        if "summarize" in query.lower():
            return "### Document Summary\n\n- Support attachments are retained for **180 days** [Source 1]."
        return "Attachments are retained for **180 calendar days** under enterprise security rules [Source 1]."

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
    ):
        full = await self.generate(
            query=query,
            context_chunks=context_chunks,
            history=history,
            hybrid_mode=hybrid_mode,
            allow_hybrid_fallback=allow_hybrid_fallback,
            temperature=temperature,
            max_tokens=max_tokens,
            format_directive=format_directive,
        )
        for i in range(0, len(full), 20):
            yield full[i : i + 20]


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


def test_reproduced_pydantic_prompt_intent_never_triggers_strict_json() -> None:
    """Reproduced bug prompt mentions 'convert to json/dict' as a topic and MUST classify as Markdown explanation."""
    reproduced_prompt = (
        "Basic example\n"
        "Default values\n"
        "Optional fields\n"
        "Coerce\n"
        "Builtin validation\n"
        "Field Function -> default values, constraints, description, regex expressions\n"
        "Returns pydantic object -> convert to json/dict explain me all of these"
    )
    spec = analyze_response_intent(reproduced_prompt)
    assert spec.strict_json_only is False
    assert spec.response_format == "markdown"
    assert spec.intent_category == "explanation"
    assert spec.topic_count >= 7
    assert spec.mentions_pydantic is True

    directive = build_format_directive(spec, knowledge_mode="hybrid_knowledge")
    assert "STRICT JSON" not in directive
    assert "model_dump()" in directive and "model_dump_json()" in directive


def test_intent_classification_covers_all_pedagogical_and_json_intents() -> None:
    assert analyze_response_intent("Explain Pydantic default values.").intent_category == "explanation"
    assert analyze_response_intent("Teach me Pydantic from scratch.").intent_category == "teaching"
    assert analyze_response_intent("Summarize this document.").intent_category == "summarization"
    cmp_spec = analyze_response_intent("Compare BaseModel and dataclass.")
    assert cmp_spec.intent_category == "comparison"
    assert cmp_spec.format_kind == "table"
    assert analyze_response_intent("Create a Pydantic model for a student.").intent_category == "code_generation"
    assert analyze_response_intent("What is type coercion?").intent_category == "question_answering"

    json_spec = analyze_response_intent("Return this answer in JSON.")
    assert json_spec.strict_json_only is True
    assert json_spec.response_format == "json"
    assert json_spec.intent_category == "explicit_json"

    assert analyze_response_intent("good ragvion").intent_category == "casual_conversation"


def test_llm_disambiguation_called_only_for_ambiguous_json_queries() -> None:
    import asyncio

    class _AmbiguousJudgeLLM:
        is_live = True
        model = "fake-fast"
        fast_model = "fake-fast"
        calls = 0

        async def generate_prompt(self, prompt: str, **kwargs: Any) -> str:
            self.calls += 1
            return '{"response_format": "markdown", "intent": "explanation"}'

    judge = _AmbiguousJudgeLLM()
    # Unambiguous query -> 0 extra LLM calls
    clear = asyncio.run(resolve_response_intent_with_llm("Explain Pydantic default values.", llm_client=judge))
    assert clear.response_format == "markdown"
    assert judge.calls == 0

    # Ambiguous phrasing ("How do I return JSON from FastAPI?") -> invokes lightweight fast disambiguator
    ambig = asyncio.run(resolve_response_intent_with_llm("How do I return JSON from FastAPI?", llm_client=judge))
    assert ambig.response_format == "markdown"
    assert judge.calls == 1


def test_response_normalizer_and_streaming_guard_handle_envelopes_malformed_and_empty() -> None:
    # 1. Valid Markdown stays Markdown
    md_spec = analyze_response_intent("Explain Pydantic default values.")
    res_ok = normalize_response("### Heading\n\nClear prose.", md_spec)
    assert isinstance(res_ok, AssistantResponse)
    assert res_ok.format == "markdown"
    assert res_ok.content == "### Heading\n\nClear prose."

    # 2. Internal envelope accidentally returned on Markdown request -> unwrapped cleanly
    res_env = normalize_response('{"content": "### Unwrapped", "format": "markdown", "intent": "explanation"}', md_spec)
    assert res_env.format == "markdown"
    assert res_env.content == "### Unwrapped"
    assert res_env.metadata["normalized"] is True

    # 3. Topic-keyed JSON object (like screenshot) -> converted into readable Markdown headings + fenced Python
    res_topics = normalize_response(
        json.dumps(
            {
                "pydantic_overview": "Validates models cleanly.",
                "basic_example": "from pydantic import BaseModel\nclass User(BaseModel):\n    name: str\nprint(User(name='A').model_dump())",
            }
        ),
        md_spec,
    )
    assert res_topics.format == "markdown"
    assert "### Pydantic Overview" in res_topics.content
    assert "```python" in res_topics.content
    assert not res_topics.content.lstrip().startswith("{")

    # 4. Malformed JSON under Markdown -> recovers text cleanly without crashing
    res_bad = normalize_response('{"coercion": "Converts types.", "validation": "Runs checks.', md_spec)
    assert res_bad.format == "markdown"
    assert "Converts types." in res_bad.content
    assert res_bad.metadata["fallback_used"] is True

    # 5. Missing/empty output -> controlled fallback
    res_empty = normalize_response("   ", md_spec)
    assert res_empty.format == "markdown"
    assert res_empty.metadata["fallback_used"] is True
    assert len(res_empty.content) > 20

    # 6. Explicit JSON invalid -> controlled fallback instead of stack traces
    json_spec = analyze_response_intent("Return this answer in JSON.")
    res_bad_json = normalize_response("{invalid_json", json_spec)
    assert res_bad_json.metadata["fallback_used"] is True

    # 7. UnexpectedJsonStreamGuard: 0 delay for normal Markdown, buffers only leading '{'
    g_md = UnexpectedJsonStreamGuard(enabled=True)
    assert g_md.feed("### Hello ") == "### Hello "
    assert g_md.feed("world") == "world"
    assert g_md.buffering is False

    g_json = UnexpectedJsonStreamGuard(enabled=True)
    assert g_json.feed('{"pydantic": ') is None
    assert g_json.feed('"overview"}') is None
    assert g_json.buffering is True
    assert g_json.drain_buffered() == '{"pydantic": "overview"}'


def test_response_quality_evaluator_checks_ast_pydantic_v2_and_completeness() -> None:
    evaluator = ResponseQualityEvaluator()
    good_code = (
        "### Pydantic Model\n\n"
        "```python\nfrom pydantic import BaseModel\n\nclass Student(BaseModel):\n    name: str\n    age: int = 18\n\nprint(Student(name='Kaushal').model_dump())\n```\n\n"
        "### JSON Conversion\n\n"
        "```python\nprint(Student(name='Kaushal').model_dump_json())\n```"
    )
    good = evaluator.evaluate_response(
        query="Create a Pydantic model for a student.",
        content=good_code,
        response_format="markdown",
        knowledge_mode="general_ai",
    )
    assert good.passed is True
    assert good.formatting == 1.0
    assert good.code_correctness == 1.0

    # Deprecated v1 + syntax error should lower code correctness and flag issues
    bad_code = "```python\nclass Student(BaseModel\n    print(s.dict())\n```"
    bad = evaluator.evaluate_response(
        query="Create a Pydantic model for a student.",
        content=bad_code,
        response_format="markdown",
        knowledge_mode="general_ai",
    )
    assert bad.code_correctness is not None and bad.code_correctness < 0.7
    assert any("syntax" in iss.lower() for iss in bad.issues)


def test_56_case_regression_benchmark_and_baseline_comparison() -> None:
    benchmark = get_response_quality_benchmark()
    assert len(benchmark) >= 50

    report = run_response_quality_benchmark()
    assert report["total_cases"] >= 50
    assert report["intent_accuracy"] >= 0.95, f"Low intent accuracy: {report}"
    assert report["format_accuracy"] == 1.0, f"Format mismatch found: {report}"
    assert report["pass_rate"] >= 0.95, f"Benchmark failures: {[r for r in report['results'] if not r['passed']]}"

    comp = compare_benchmark_reports(report, report)
    assert comp["regressions"] == []
    assert comp["pass_rate_delta"] == 0.0


def test_end_to_end_streaming_persistence_and_fallback_scenarios() -> None:
    """Verify full API contract for explain, teach, compare, code gen, explicit JSON, RAG, hybrid, follow-up, and edge failures."""
    llm = _ResponseQualityScenarioLLM(mode="normal")
    app.dependency_overrides[get_llm_client] = lambda: llm
    try:
        with TestClient(app) as client:
            _, headers = register_and_login(client)
            ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]

            up = client.post(
                f"/api/v1/documents/upload?workspace_id={ws_id}&async_process=false",
                headers=headers,
                files={
                    "file": (
                        "security_retention.md",
                        io.BytesIO(b"Enterprise attachments have a 180 calendar days retention limit and 15 minute P1 SLA."),
                        "text/markdown",
                    )
                },
            )
            assert up.status_code in (200, 201)
            doc_id = up.json()["document_id"]
            conv_id = client.post(
                "/api/v1/chat/conversations",
                headers=headers,
                json={"title": "Quality Suite", "workspace_id": ws_id},
            ).json()["id"]

            # 1. Stream reproduced Pydantic explanation -> markdown, Pydantic v2, progressive tokens, persisted on refresh
            pydantic_prompt = (
                "Basic example\nDefault values\nOptional fields\nCoerce\nBuiltin validation\n"
                "Field Function -> default values, constraints, description, regex expressions\n"
                "Returns pydantic object -> convert to json/dict explain me all of these"
            )
            res_p = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": pydantic_prompt,
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            assert res_p.status_code == 200
            ev_p = _parse_sse(res_p.text)
            toks_p = "".join(e["data"]["delta"] for e in ev_p if e["event"] == "token")
            meta_p = next(e["data"] for e in ev_p if e["event"] == "metadata")
            assert not toks_p.lstrip().startswith("{")
            assert "model_dump()" in toks_p and "model_dump_json()" in toks_p
            assert meta_p["response_format"] == "markdown"
            assert meta_p["response_intent"] == "explanation"
            assert meta_p["quality_evaluation"]["passed"] is True

            # Refresh / persistence preserves response_format & content
            hist = client.get(f"/api/v1/chat/conversations/{conv_id}/messages", headers=headers).json()
            last_asst = [m for m in hist if m["role"] == "assistant"][-1]
            assert last_asst["response_format"] == "markdown"
            assert last_asst["response_intent"] == "explanation"
            assert "model_dump()" in last_asst["content"]

            # 2. Explicit JSON request returns valid JSON
            res_j = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Return this answer in JSON.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            ev_j = _parse_sse(res_j.text)
            toks_j = "".join(e["data"]["delta"] for e in ev_j if e["event"] == "token")
            meta_j = next(e["data"] for e in ev_j if e["event"] == "metadata")
            assert json.loads(toks_j)["format"] == "v2"
            assert meta_j["response_format"] == "json"
            assert meta_j["response_intent"] == "explicit_json"

            # 3. Document-grounded & hybrid RAG preserve citations and quality evaluation
            def _mock_search(self, query: str, strategy: str = "hybrid_rerank", *args: Any, **kwargs: Any) -> RetrievalResponse:
                chunk = RetrievedChunk(
                    chunk_id="chk-ret-1",
                    document_id=doc_id,
                    text="Enterprise attachments have a 180 calendar days retention limit and 15 minute P1 SLA.",
                    score=0.95,
                    dense_score=0.88,
                    bm25_score=0.90,
                    filename="security_retention.md",
                    page_number=1,
                    chunk_index=0,
                    retrieval_method="hybrid_rerank",
                )
                return RetrievalResponse(
                    query=query,
                    strategy=strategy,
                    results=[chunk],
                    metrics=RetrievalMetrics(
                        strategy=strategy,
                        total_candidates_considered=1,
                        returned_count=1,
                        latency_ms=2.0,
                        dense_search_executed=True,
                        bm25_executed=True,
                        reranking_executed=True,
                    ),
                )

            with patch.object(HybridRetriever, "search_with_metrics", new=_mock_search):
                res_doc = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "Summarize this document.",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "strict_document",
                    },
                )
                meta_doc = next(e["data"] for e in _parse_sse(res_doc.text) if e["event"] == "metadata")
                assert meta_doc["response_type"] == "document_grounded"
                assert meta_doc["response_format"] == "markdown"
                assert meta_doc["response_intent"] == "summarization"
                assert len(meta_doc["citations"]) >= 1

            # 4. Unexpected JSON returned by LLM during Markdown request is unwrapped cleanly before stream delivery
            llm.mode = "unexpected_json"
            res_unexp = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Explain Pydantic default values.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            ev_unexp = _parse_sse(res_unexp.text)
            toks_unexp = "".join(e["data"]["delta"] for e in ev_unexp if e["event"] == "token")
            meta_unexp = next(e["data"] for e in ev_unexp if e["event"] == "metadata")
            assert not toks_unexp.lstrip().startswith("{")
            assert "### Pydantic Overview" in toks_unexp
            assert meta_unexp["response_format"] == "markdown"

            # 5. Empty LLM output produces controlled non-empty fallback
            llm.mode = "empty"
            res_empty = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "What is type coercion?",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            ev_empty = _parse_sse(res_empty.text)
            toks_empty = "".join(e["data"]["delta"] for e in ev_empty if e["event"] == "token")
            assert len(toks_empty.strip()) > 20

            # 6. Malformed JSON on explicit JSON request returns controlled fallback without 500
            llm.mode = "malformed_json"
            res_badj = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Return this answer in JSON.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            assert res_badj.status_code == 200
            toks_badj = "".join(e["data"]["delta"] for e in _parse_sse(res_badj.text) if e["event"] == "token")
            assert len(toks_badj.strip()) > 10

            # 7. Teaching, Comparison, Code Generation, Hybrid RAG, Follow-up, and Guest SSE Parity
            llm.mode = "normal"
            res_teach = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Teach me Pydantic from scratch.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            ev_teach = _parse_sse(res_teach.text)
            meta_teach = next(e["data"] for e in ev_teach if e["event"] == "metadata")
            assert meta_teach["response_intent"] == "teaching"
            assert meta_teach["response_format"] == "markdown"

            res_cmp = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Compare BaseModel and dataclass.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            ev_cmp = _parse_sse(res_cmp.text)
            toks_cmp = "".join(e["data"]["delta"] for e in ev_cmp if e["event"] == "token")
            meta_cmp = next(e["data"] for e in ev_cmp if e["event"] == "metadata")
            assert meta_cmp["response_intent"] == "comparison"
            assert "|" in toks_cmp

            res_code = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Create a Pydantic model for a student.",
                    "conversation_id": conv_id,
                    "workspace_id": ws_id,
                    "knowledge_mode": "general_ai",
                },
            )
            ev_code = _parse_sse(res_code.text)
            toks_code = "".join(e["data"]["delta"] for e in ev_code if e["event"] == "token")
            meta_code = next(e["data"] for e in ev_code if e["event"] == "metadata")
            assert meta_code["response_intent"] == "code_generation"
            assert "model_dump()" in toks_code and "```python" in toks_code

            with patch.object(HybridRetriever, "search_with_metrics", new=_mock_search):
                res_hybrid = client.post(
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "message": "What is the attachment retention policy and industry practice?",
                        "conversation_id": conv_id,
                        "workspace_id": ws_id,
                        "document_id": doc_id,
                        "knowledge_mode": "hybrid_knowledge",
                    },
                )
                meta_hybrid = next(e["data"] for e in _parse_sse(res_hybrid.text) if e["event"] == "metadata")
                assert meta_hybrid["response_type"] == "hybrid_grounded"
                assert meta_hybrid["response_format"] == "markdown"

            from tests.helpers import create_guest_session

            gid, _ = create_guest_session(client)
            res_guest = client.post(
                "/api/v1/guest/chat/stream",
                json={
                    "message": pydantic_prompt,
                    "guest_session_id": gid,
                    "knowledge_mode": "general_ai",
                },
            )
            assert res_guest.status_code == 200
            ev_guest = _parse_sse(res_guest.text)
            toks_guest = "".join(e["data"]["delta"] for e in ev_guest if e["event"] == "token")
            meta_guest = next(e["data"] for e in ev_guest if e["event"] == "metadata")
            assert not toks_guest.lstrip().startswith("{")
            assert meta_guest["response_format"] == "markdown"
            assert meta_guest["response_intent"] == "explanation"
    finally:
        app.dependency_overrides.clear()
