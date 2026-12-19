"""Comprehensive Automated Tests for Conversational Context & Historical Citation Resolution.

Covers all 12 production scenarios:
1. Exact reproduced bug (`file.pdf` p. 114 -> "You retrieve this answer from which page number?")
   with 0 retrieval calls and 0 unnecessary LLM calls
2. Source document & passage location lookup
3. Multiple citations (`p. 12` & `p. 114` and `[2]` lookup)
4. Conversational follow-up elaboration ("Explain that in simpler words") retaining historical sources
5. Independent new question (Path C) triggering normal retrieval without context pollution
6. Ambiguous multi-turn reference (Path D) triggering clarification without guessing
7. Missing historical citation metadata handled honestly without inventing `page 1`
8. Cross-conversation isolation
9. Multi-tenant & workspace isolation (DB scoping + injected citation defense)
10. SSE streaming + `/chat/completions` + Guest endpoint + SQLite reload persistence
11. Strict Document, Hybrid Knowledge, and General AI mode compatibility & trace compliance
12. Query transformation reference resolution & emphatic `"??"` non-decomposition
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.deps import get_hybrid_retriever, get_llm_client, get_rag_workflow
from app.db.database import SessionLocal
from app.db.models import Conversation, DocumentRecord, MessageRecord
from app.generation.groq_client import GroqLLMClient
from app.intelligence.conversation_context import resolve_conversation_context
from app.intelligence.graph import RAGWorkflowOrchestrator
from app.intelligence.query_transform import (
    QueryTransformer,
    detect_comparison_or_compound_query,
)
from app.main import app
from app.retrieval.hybrid import HybridRetriever
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.guardrails import CitationItem
from app.schemas.retrieval import RetrievalMetrics, RetrievalResponse
from tests.helpers import register_and_login


def _parse_sse(raw_text: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    current_event = "message"
    data_lines: List[str] = []
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].strip())
        elif line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                try:
                    parsed = json.loads(payload)
                except Exception:
                    parsed = {"raw": payload}
                events.append({"event": current_event, "data": parsed})
                current_event = "message"
                data_lines = []
    if data_lines:
        payload = "\n".join(data_lines)
        try:
            parsed = json.loads(payload)
        except Exception:
            parsed = {"raw": payload}
        events.append({"event": current_event, "data": parsed})
    return events


class _SpyLLM(GroqLLMClient):
    """Test double that tracks all LLM invocations and streams deterministic grounded text."""

    def __init__(self) -> None:
        super().__init__(api_key="test-key")
        self.allow_offline_mock = False
        self.calls: List[Dict[str, Any]] = []

    @property
    def is_live(self) -> bool:
        return True

    async def generate_stream(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
    ):
        self.calls.append(
            {
                "method": "generate_stream",
                "query": query,
                "chunk_count": len(context_chunks),
                "history_len": len(history or []),
            }
        )
        if "retention" in query.lower():
            yield "Enterprise retention schedules specify a 90-day log retention window [1]."
        elif "simpler" in query.lower():
            yield "In simple terms, generation means an LLM uses the given context to produce a response [1]."
        else:
            yield "Yes, language-model generation is essentially the same process that LLMs perform [1]."

    async def generate(
        self,
        query: str,
        context_chunks: List[RetrievedChunk],
        history: Optional[List[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
    ) -> str:
        self.calls.append(
            {
                "method": "generate",
                "query": query,
                "chunk_count": len(context_chunks),
                "history_len": len(history or []),
            }
        )
        if "simpler" in query.lower():
            return "In simple terms, language-model generation means the LLM writes an answer from the context given to it [1]."
        return "Yes, language-model generation is essentially the same process that LLMs perform [1]."

    async def generate_general(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        system_prompt_override: Optional[str] = None,
    ) -> str:
        self.calls.append({"method": "generate_general", "query": query})
        return "General AI response without document citations."

    async def generate_general_stream(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        timing_callback=None,
        system_prompt_override: Optional[str] = None,
    ):
        yield await self.generate_general(
            query=query, history=history, system_prompt_override=system_prompt_override
        )

    async def generate_general_fallback(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        available_filenames: Optional[List[str]] = None,
        fallback_reason: Optional[str] = None,
    ) -> str:
        self.calls.append({"method": "generate_general_fallback", "query": query})
        return "General fallback answer."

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

    async def generate_prompt(
        self,
        prompt: str,
        temperature: float = 0.0,
        model_override: Optional[str] = None,
        max_tokens: int = 256,
        timeout: float = 10.0,
    ) -> str:
        self.calls.append({"method": "generate_prompt", "prompt": prompt[:80]})
        if "Rewrite" in prompt or "Standalone Query" in prompt:
            return "Explain language-model generation in RAG in simpler words"
        return "[]"


class _SpyRetriever:
    """Test retriever double recording every retrieval call and returning controlled page chunks."""

    def __init__(
        self,
        chunks: Optional[List[RetrievedChunk]] = None,
        *,
        default_doc_id: Optional[str] = None,
    ) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.chunks = (
            list(chunks)
            if chunks is not None
            else [
                RetrievedChunk(
                    chunk_id="chunk-p114",
                    document_id=default_doc_id or f"doc-{uuid4().hex[:10]}",
                    text="Generation - Generation is the final step where a Large Language Model (LLM) uses the user's query and the retrieved & augmented context to generate a response. 14. RAG Page 114.",
                    score=1.06,
                    dense_score=0.91,
                    bm25_score=0.88,
                    rerank_score=1.06,
                    filename="file.pdf",
                    page_number=114,
                    chunk_index=14,
                    retrieval_method="cross_encoder",
                )
            ]
        )

    def search_with_metrics(
        self,
        query: str,
        top_k: int = 4,
        strategy: str = "hybrid",
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
        stage_callback=None,
    ) -> RetrievalResponse:
        self.calls.append(
            {
                "query": query,
                "strategy": strategy,
                "top_k": top_k,
                "user_id": user_id,
                "workspace_id": workspace_id,
                "document_id": document_id,
                "document_ids": document_ids,
            }
        )
        return RetrievalResponse(
            query=query,
            strategy=strategy,  # type: ignore[arg-type]
            results=list(self.chunks),
            metrics=RetrievalMetrics(
                strategy=strategy,  # type: ignore[arg-type]
                total_candidates_considered=len(self.chunks),
                returned_count=len(self.chunks),
                latency_ms=6.8,
                embed_latency_ms=1.2,
                dense_latency_ms=2.1,
                bm25_latency_ms=1.0,
                rerank_latency_ms=2.5,
                dense_search_executed=strategy in ("dense", "hybrid", "hybrid_rerank"),
                bm25_executed=strategy in ("bm25", "hybrid", "hybrid_rerank"),
                reranking_executed=(strategy == "hybrid_rerank"),
            ),
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        strategy: str = "hybrid",
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        return self.search_with_metrics(
            query=query,
            top_k=top_k,
            strategy=strategy,
            document_id=document_id,
            document_ids=document_ids,
            user_id=user_id,
            workspace_id=workspace_id,
            score_threshold=score_threshold,
        ).results

    def retrieve(self, *args, **kwargs) -> RetrievalResponse:
        return self.search_with_metrics(*args, **kwargs)


def _seed_cited_turn(
    *,
    owner_id: str,
    workspace_id: str,
    conversation_id: str,
    citations: List[Dict[str, Any]],
    sources: Optional[List[Dict[str, Any]]] = None,
    user_text: str = "Is it similar to LLMs?",
    assistant_text: str = "Yes, language-model generation is essentially the same process that LLMs perform [1].",
    response_mode: str = "DOCUMENT_GROUNDED",
    knowledge_mode: str = "hybrid_knowledge",
) -> str:
    with SessionLocal() as db:
        conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
        if conv is None:
            conv = Conversation(
                id=conversation_id,
                owner_id=owner_id,
                workspace_id=workspace_id,
                title=user_text[:60],
            )
            db.add(conv)
            db.flush()

        for cit in citations:
            doc_id = cit.get("document_id")
            if doc_id and db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first() is None:
                db.add(
                    DocumentRecord(
                        id=doc_id,
                        owner_id=owner_id,
                        workspace_id=workspace_id,
                        filename=cit.get("filename", "file.pdf"),
                        file_type="pdf",
                        file_size_bytes=2048,
                        sha256_hash=f"hash-{doc_id}",
                        chunk_count=1,
                        status="completed",
                        progress_pct=100,
                    )
                )

        t0 = datetime.now(timezone.utc)
        db.add(
            MessageRecord(
                conversation_id=conversation_id,
                owner_id=owner_id,
                role="user",
                content=user_text,
                created_at=t0,
            )
        )
        asst = MessageRecord(
            conversation_id=conversation_id,
            owner_id=owner_id,
            role="assistant",
            content=assistant_text,
            sources_json=sources or [],
            citations_json=citations,
            guardrails_json={
                "response_mode": response_mode,
                "knowledge_mode_used": knowledge_mode,
                "conversation_mode": "rag" if citations else "general_chat",
                "provenance": {"answer_source": response_mode, "knowledge_mode": knowledge_mode},
            },
            created_at=t0 + timedelta(microseconds=1),
        )
        db.add(asst)
        db.commit()
        db.refresh(asst)
        return asst.id


def _get_me_and_workspace(client) -> tuple[str, str]:
    me = client.get("/api/v1/auth/me")
    assert me.status_code == 200
    uid = me.json()["id"]
    ws_resp = client.get("/api/v1/workspaces")
    assert ws_resp.status_code == 200
    ws_items = ws_resp.json()
    ws_id = ws_items[0]["id"] if ws_items else ""
    return uid, ws_id


def test_case_1_and_10_reproduced_page_lookup_zero_retrieval_and_db_reload(client):
    """Case 1 & 10: 'Is it similar to LLMs?' -> file.pdf p.114 -> 'You retrieve this answer from which page number?'
    resolves deterministically without retrieval/LLM calls and persists across reload."""
    uid, ws_id = _get_me_and_workspace(client)
    doc_id = f"doc-case1-{uuid4().hex[:8]}"
    spy_llm = _SpyLLM()
    spy_retriever = _SpyRetriever(default_doc_id=doc_id)
    spy_workflow = RAGWorkflowOrchestrator(retriever=spy_retriever, llm=spy_llm)  # type: ignore[arg-type]

    app.dependency_overrides[get_hybrid_retriever] = lambda: spy_retriever
    app.dependency_overrides[get_llm_client] = lambda: spy_llm
    app.dependency_overrides[get_rag_workflow] = lambda: spy_workflow

    conv_resp = client.post(
        "/api/v1/chat/conversations",
        json={"title": "LLM Similarity", "workspace_id": ws_id},
    )
    assert conv_resp.status_code in (200, 201)
    conv_id = conv_resp.json()["id"]

    # Register owned document in DB
    with SessionLocal() as db:
        db.add(
            DocumentRecord(
                id=doc_id,
                owner_id=uid,
                workspace_id=ws_id,
                filename="file.pdf",
                file_type="pdf",
                file_size_bytes=4096,
                sha256_hash=f"hash-{doc_id}",
                chunk_count=1,
                status="completed",
                progress_pct=100,
            )
        )
        db.commit()

    # Turn 1: live RAG SSE response producing citation to file.pdf, page 114
    r1 = client.post(
        "/api/v1/chat/stream",
        json={
            "conversation_id": conv_id,
            "workspace_id": ws_id,
            "message": "Is it similar to LLMs?",
            "strategy": "hybrid_rerank",
            "query_mode": "rewrite",
            "knowledge_mode": "hybrid_knowledge",
        },
    )
    assert r1.status_code == 200
    ev1 = _parse_sse(r1.text)
    meta1 = [e["data"] for e in ev1 if e["event"] == "metadata"][-1]
    assert len(meta1["citations"]) == 1
    assert meta1["citations"][0]["filename"] == "file.pdf"
    assert meta1["citations"][0]["page_number"] == 114
    assert len(spy_retriever.calls) == 1
    assert len(spy_llm.calls) >= 1

    # Reset counters strictly before Turn 2!
    spy_retriever.calls.clear()
    spy_llm.calls.clear()

    # Turn 2: exact reproduced bug query WITH stripped client-side history (no citations on request!)
    # Tests that backend DB hydration restores the citation metadata and resolves deterministically.
    r2 = client.post(
        "/api/v1/chat/stream",
        json={
            "conversation_id": conv_id,
            "workspace_id": ws_id,
            "message": "you retrieve this answer from which page number ??",
            "history": [
                {"role": "user", "content": "Is it similar to LLMs?"},
                {
                    "role": "assistant",
                    "content": "Yes, language-model generation is essentially the same process that LLMs perform.",
                },
            ],
            "strategy": "hybrid_rerank",
            "query_mode": "rewrite",
            "knowledge_mode": "hybrid_knowledge",
        },
    )
    assert r2.status_code == 200
    ev2 = _parse_sse(r2.text)
    toks2 = "".join(e["data"]["delta"] for e in ev2 if e["event"] == "token")
    meta2 = [e["data"] for e in ev2 if e["event"] == "metadata"][-1]

    # Exact grounded answer with ZERO retrieval and ZERO LLM calls
    assert toks2 == "The previous answer was retrieved from page 114 of file.pdf."
    assert "INSUFFICIENT_EVIDENCE" not in toks2
    assert len(spy_retriever.calls) == 0, "Historical citation lookup must not trigger retrieval"
    assert len(spy_llm.calls) == 0, "Deterministic page lookup must not call LLM"

    # Assertions on persisted citations & LangGraph trace entries
    assert meta2["citations"][0]["filename"] == "file.pdf"
    assert meta2["citations"][0]["page_number"] == 114
    assert meta2["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"
    assert meta2["policy_compliance"]["status"] == "passed"

    trace_str = "\n".join(meta2["execution_trace"])
    assert "conversation_history_loaded:" in trace_str
    assert "conversation_reference_detected:true" in trace_str
    assert "reference_type_identified:historical_citation_lookup" in trace_str
    assert "historical_citations_loaded:count=1" in trace_str
    assert "citation_metadata_validated:valid" in trace_str
    assert "citation_lookup_completed:resolved" in trace_str
    assert "conversational_context_injected:true" in trace_str
    assert "retrieval_skipped_reason:historical_citation_lookup" in trace_str
    assert "conversation_context:omitted" not in trace_str
    assert "query_rewrite_skipped:self_contained_query" not in trace_str
    assert "comparison_decompose:2" not in trace_str

    # Simulate browser reload via GET /conversations/{conv_id}/messages
    msg_list = client.get(f"/api/v1/chat/conversations/{conv_id}/messages")
    assert msg_list.status_code == 200
    rows = msg_list.json()
    assert len(rows) == 4
    assert rows[1]["citations"][0]["page_number"] == 114
    assert rows[3]["content"] == "The previous answer was retrieved from page 114 of file.pdf."
    assert rows[3]["citations"][0]["filename"] == "file.pdf"
    assert rows[3]["citations"][0]["page_number"] == 114


def test_case_2_source_document_and_passage_location_lookup(client):
    """Case 2: 'Which document did you get this from?' & 'Where in the file was that mentioned?'"""
    uid, ws_id = _get_me_and_workspace(client)
    spy_llm = _SpyLLM()
    spy_retriever = _SpyRetriever()
    spy_workflow = RAGWorkflowOrchestrator(retriever=spy_retriever, llm=spy_llm)  # type: ignore[arg-type]
    app.dependency_overrides[get_rag_workflow] = lambda: spy_workflow
    app.dependency_overrides[get_llm_client] = lambda: spy_llm

    conv_id = uuid4().hex
    doc_id = f"doc-case2-{uuid4().hex[:8]}"
    _seed_cited_turn(
        owner_id=uid,
        workspace_id=ws_id,
        conversation_id=conv_id,
        citations=[
            {
                "citation_index": 1,
                "chunk_id": "ch-114",
                "document_id": doc_id,
                "filename": "file.pdf",
                "page_number": 114,
                "quote_snippet": "Generation is the final step where an LLM receives augmented context.",
                "score": 1.06,
                "retrieval_method": "cross_encoder",
            }
        ],
    )

    resp = client.post(
        "/api/v1/chat/completions",
        json={
            "conversation_id": conv_id,
            "workspace_id": ws_id,
            "message": "Where in the file was that mentioned?",
            "knowledge_mode": "hybrid_knowledge",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "page 114 of file.pdf" in body["answer"]
    assert "Generation is the final step" in body["answer"]
    assert len(spy_retriever.calls) == 0
    assert len(spy_llm.calls) == 0


def test_case_3_multiple_citations_and_specific_index_lookup():
    """Case 3: Multiple citations across p. 12 & p. 114 and targeted citation [2] query."""
    history = [
        ChatMessage(role="user", content="Compare indexing and generation in RAG"),
        ChatMessage(
            role="assistant",
            content="Indexing chunks documents into Qdrant [1], while generation synthesizes outputs via an LLM [2].",
            response_mode="DOCUMENT_GROUNDED",
            citations=[
                CitationItem(
                    citation_index=1,
                    chunk_id="c-12",
                    document_id="d1",
                    filename="file.pdf",
                    page_number=12,
                    quote_snippet="Indexing splits files into semantic chunks and stores 384-dim embeddings.",
                    score=0.92,
                ),
                CitationItem(
                    citation_index=2,
                    chunk_id="c-114",
                    document_id="d1",
                    filename="file.pdf",
                    page_number=114,
                    quote_snippet="Generation is the final step where an LLM produces the response.",
                    score=1.06,
                ),
            ],
        ),
    ]

    res_all = resolve_conversation_context(
        query="Which pages did you cite?",
        history=history,
    )
    assert res_all.reference_type == "historical_citation_lookup"
    assert res_all.skip_retrieval is True
    assert res_all.deterministic_answer == "The previous answer was retrieved from pages 12 and 114 of file.pdf."

    res_idx2 = resolve_conversation_context(
        query="Which page is citation [2] from?",
        history=history,
    )
    assert res_idx2.reference_type == "historical_citation_lookup"
    assert res_idx2.deterministic_answer == "The previous answer was retrieved from page 114 of file.pdf."
    assert len(res_idx2.historical_citations) == 1
    assert res_idx2.historical_citations[0].page_number == 114


def test_case_4_previous_explanation_followup_retains_historical_sources(client):
    """Case 4: 'Explain that in simpler words' enters Path B, rewrites with context, runs retrieval,
    retains Turn 1's file.pdf p.114 passage, and preserves citations without INSUFFICIENT_EVIDENCE."""
    uid, ws_id = _get_me_and_workspace(client)
    spy_llm = _SpyLLM()
    # Even if new search returns nothing for vague query wording, historical source retention ensures grounded elaboration!
    empty_retriever = _SpyRetriever(chunks=[])
    empty_retriever.chunks = []
    spy_workflow = RAGWorkflowOrchestrator(retriever=empty_retriever, llm=spy_llm)  # type: ignore[arg-type]

    app.dependency_overrides[get_hybrid_retriever] = lambda: empty_retriever
    app.dependency_overrides[get_llm_client] = lambda: spy_llm
    app.dependency_overrides[get_rag_workflow] = lambda: spy_workflow

    conv_id = uuid4().hex
    doc_id = f"doc-case4-{uuid4().hex[:8]}"
    _seed_cited_turn(
        owner_id=uid,
        workspace_id=ws_id,
        conversation_id=conv_id,
        citations=[
            {
                "citation_index": 1,
                "chunk_id": "ch-114",
                "document_id": doc_id,
                "filename": "file.pdf",
                "page_number": 114,
                "quote_snippet": "Generation is the final step where an LLM receives augmented context to produce a response.",
                "score": 1.06,
                "retrieval_method": "cross_encoder",
            }
        ],
    )

    resp = client.post(
        "/api/v1/chat/stream",
        json={
            "conversation_id": conv_id,
            "workspace_id": ws_id,
            "message": "Explain that in simpler words",
            "strategy": "hybrid_rerank",
            "query_mode": "rewrite",
            "knowledge_mode": "strict_document",
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    answer = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    meta = [e["data"] for e in events if e["event"] == "metadata"][-1]

    assert "INSUFFICIENT_EVIDENCE" not in answer
    assert len(empty_retriever.calls) == 1
    assert meta["citations"][0]["filename"] == "file.pdf"
    assert meta["citations"][0]["page_number"] == 114
    trace_str = "\n".join(meta["execution_trace"])
    assert "reference_type_identified:previous_response_followup" in trace_str
    assert "conversational_context_injected:true" in trace_str
    assert "historical_sources_retained:count=1" in trace_str


def test_case_5_independent_new_question_triggers_normal_retrieval(client):
    """Case 5: Independent new question resolves as Path C (independent_query) and retrieves cleanly."""
    uid, ws_id = _get_me_and_workspace(client)
    doc_id = f"doc-case5-{uuid4().hex[:8]}"
    retention_chunk = RetrievedChunk(
        chunk_id="ch-ret-9",
        document_id=doc_id,
        text="Enterprise retention schedules specify a 90-day log retention window.",
        score=0.95,
        filename="file.pdf",
        page_number=9,
        chunk_index=0,
        retrieval_method="hybrid_rerank",
    )
    spy_llm = _SpyLLM()
    spy_retriever = _SpyRetriever(chunks=[retention_chunk])
    spy_workflow = RAGWorkflowOrchestrator(retriever=spy_retriever, llm=spy_llm)  # type: ignore[arg-type]

    app.dependency_overrides[get_hybrid_retriever] = lambda: spy_retriever
    app.dependency_overrides[get_llm_client] = lambda: spy_llm
    app.dependency_overrides[get_rag_workflow] = lambda: spy_workflow

    conv_id = uuid4().hex
    _seed_cited_turn(
        owner_id=uid,
        workspace_id=ws_id,
        conversation_id=conv_id,
        citations=[
            {
                "citation_index": 1,
                "chunk_id": "ch-114",
                "document_id": doc_id,
                "filename": "file.pdf",
                "page_number": 114,
                "quote_snippet": "Generation step",
                "score": 1.0,
            }
        ],
    )

    resp = client.post(
        "/api/v1/chat/stream",
        json={
            "conversation_id": conv_id,
            "workspace_id": ws_id,
            "message": "What is the enterprise retention window in file.pdf?",
            "strategy": "hybrid_rerank",
            "query_mode": "rewrite",
            "knowledge_mode": "hybrid_knowledge",
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    meta = [e["data"] for e in events if e["event"] == "metadata"][-1]

    assert len(spy_retriever.calls) == 1
    assert meta["citations"][0]["page_number"] == 9
    trace_str = "\n".join(meta["execution_trace"])
    assert "reference_type_identified:independent_query" in trace_str
    assert "conversation_reference_detected:false" in trace_str
    assert "retrieval_required:independent_query" in trace_str


def test_case_6_ambiguous_multiturn_reference_asks_clarification():
    """Case 6: Ambiguous reference over multiple cited turns triggers Path D clarification without guessing."""
    history = [
        ChatMessage(role="user", content="What is dense search?"),
        ChatMessage(
            role="assistant",
            content="Dense search uses vector embeddings [1].",
            message_id="msg-a1",
            response_mode="DOCUMENT_GROUNDED",
            citations=[
                CitationItem(
                    citation_index=1,
                    chunk_id="c1",
                    document_id="d1",
                    filename="file.pdf",
                    page_number=12,
                    quote_snippet="Dense vector search computes cosine similarity.",
                    score=0.95,
                )
            ],
        ),
        ChatMessage(role="user", content="What is generation in RAG?"),
        ChatMessage(
            role="assistant",
            content="Generation produces the final answer using retrieved context [1].",
            message_id="msg-a2",
            response_mode="DOCUMENT_GROUNDED",
            citations=[
                CitationItem(
                    citation_index=1,
                    chunk_id="c2",
                    document_id="d2",
                    filename="notes.pdf",
                    page_number=45,
                    quote_snippet="Generation is the final LLM step.",
                    score=0.99,
                )
            ],
        ),
    ]

    res = resolve_conversation_context(
        query="Which page did you get that earlier answer from?",
        history=history,
    )
    assert res.reference_type == "ambiguous_reference"
    assert res.skip_retrieval is True
    assert res.retrieval_skipped_reason == "ambiguous_reference_clarification"
    assert res.deterministic_answer is not None
    assert "Multiple previous responses in this conversation could match" in res.deterministic_answer
    assert "file.pdf p.12" in res.deterministic_answer
    assert "notes.pdf p.45" in res.deterministic_answer
    assert "The previous answer was retrieved from page" not in res.deterministic_answer


def test_case_7_missing_citation_metadata_does_not_fabricate_page():
    """Case 7: Missing historical citations honestly report unavailability and NEVER invent page 1."""
    history_no_meta = [
        ChatMessage(role="user", content="Summarize the architecture."),
        ChatMessage(
            role="assistant",
            content="The platform uses a multi-stage RAG pipeline.",
            citations=[],
            sources=[],
            response_mode="DOCUMENT_GROUNDED",
        ),
    ]
    res = resolve_conversation_context(
        query="You retrieve this answer from which page number?",
        history=history_no_meta,
    )
    assert res.reference_type == "historical_citation_lookup"
    assert res.skip_retrieval is True
    assert res.citation_metadata_valid is False
    assert res.insufficient_evidence_reason == "missing_historical_citation_metadata"
    assert "page 1" not in (res.deterministic_answer or "").lower()
    assert "does not contain persisted citation metadata" in (res.deterministic_answer or "")
    assert "insufficient_evidence_reason:missing_historical_citation_metadata" in res.trace_events

    # Filename exists, but page_number is None -> must not fabricate p.1!
    history_no_page = [
        ChatMessage(role="user", content="What format is supported?"),
        ChatMessage(
            role="assistant",
            content="CSV files are supported [1].",
            response_mode="DOCUMENT_GROUNDED",
            citations=[
                CitationItem(
                    citation_index=1,
                    chunk_id="c-csv",
                    document_id="doc-csv",
                    filename="data.csv",
                    page_number=None,
                    quote_snippet="Supported format: CSV",
                    score=0.9,
                )
            ],
        ),
    ]
    res_no_page = resolve_conversation_context(
        query="Which page number was that retrieved from?",
        history=history_no_page,
    )
    assert "data.csv" in (res_no_page.deterministic_answer or "")
    assert "page number metadata is not recorded" in (res_no_page.deterministic_answer or "")
    assert "page 1" not in (res_no_page.deterministic_answer or "").lower()


def test_case_8_cross_conversation_isolation(client):
    """Case 8: Conversation B cannot resolve citations from Conversation A."""
    uid, ws_id = _get_me_and_workspace(client)
    conv_a = uuid4().hex
    conv_b = uuid4().hex
    _seed_cited_turn(
        owner_id=uid,
        workspace_id=ws_id,
        conversation_id=conv_a,
        citations=[
            {
                "citation_index": 1,
                "chunk_id": "ch-secret-a",
                "document_id": "doc-secret-a",
                "filename": "secret_a.pdf",
                "page_number": 88,
                "quote_snippet": "Confidential A",
                "score": 1.0,
            }
        ],
    )
    with SessionLocal() as db:
        db.add(
            Conversation(
                id=conv_b,
                owner_id=uid,
                workspace_id=ws_id,
                title="Separate Chat B",
            )
        )
        db.commit()

    resp = client.post(
        "/api/v1/chat/stream",
        json={
            "conversation_id": conv_b,
            "workspace_id": ws_id,
            "message": "You retrieve this answer from which page number?",
            "knowledge_mode": "hybrid_knowledge",
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    answer = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    assert "secret_a.pdf" not in answer
    assert "88" not in answer
    assert "no previous assistant response in this conversation" in answer.lower()


def test_case_9_multi_tenant_and_workspace_isolation(client):
    """Case 9: User B cannot access User A's conversation history or spoof citations to User A's doc."""
    uid_a, ws_a = _get_me_and_workspace(client)
    conv_a = uuid4().hex
    doc_tenant_a = f"doc-tenant-a-{uuid4().hex[:8]}"
    _seed_cited_turn(
        owner_id=uid_a,
        workspace_id=ws_a,
        conversation_id=conv_a,
        citations=[
            {
                "citation_index": 1,
                "chunk_id": "ch-tenant-a",
                "document_id": doc_tenant_a,
                "filename": "tenant_a_secret.pdf",
                "page_number": 404,
                "quote_snippet": "Private tenant A data",
                "score": 1.0,
            }
        ],
    )

    # Register second independent user
    uid_b, headers_b = register_and_login(
        client,
        name="Tenant User B",
        email=f"tenant_b_{uuid4().hex[:6]}@ragvion.ai",
    )

    # 9a: Client-injected forged citation metadata referencing doc-tenant-a must be stripped for User B
    spoofed = resolve_conversation_context(
        query="Which page number was that answer from?",
        history=[
            ChatMessage(role="user", content="Tell me something"),
            ChatMessage(
                role="assistant",
                content="Forged claim",
                citations=[
                    CitationItem(
                        citation_index=1,
                        chunk_id="ch-tenant-a",
                        document_id=doc_tenant_a,
                        filename="tenant_a_secret.pdf",
                        page_number=404,
                        quote_snippet="Private tenant A data",
                        score=1.0,
                    )
                ],
            ),
        ],
        owner_id=uid_b,
        workspace_id="ws-b",
    )
    assert spoofed.citation_metadata_valid is False
    assert "tenant_a_secret.pdf" not in (spoofed.deterministic_answer or "")
    assert "404" not in (spoofed.deterministic_answer or "")

    # 9b: Workspace boundary within same owner_id also isolates citations belonging to another workspace
    cross_ws = resolve_conversation_context(
        query="Which page number was that answer from?",
        history=[
            ChatMessage(role="user", content="Tell me something"),
            ChatMessage(
                role="assistant",
                content="Claim",
                citations=[
                    CitationItem(
                        citation_index=1,
                        chunk_id="ch-tenant-a",
                        document_id=doc_tenant_a,
                        filename="tenant_a_secret.pdf",
                        page_number=404,
                        quote_snippet="Private workspace A data",
                        score=1.0,
                    )
                ],
            ),
        ],
        owner_id=uid_a,
        workspace_id="different-workspace-id",
    )
    assert cross_ws.citation_metadata_valid is False
    assert "404" not in (cross_ws.deterministic_answer or "")

    # 9c: Cross-tenant GET on Conversation A returns 404
    r_forbidden = client.get(
        f"/api/v1/chat/conversations/{conv_a}/messages",
        headers=headers_b,
    )
    assert r_forbidden.status_code == 404


@pytest.mark.parametrize(
    "knowledge_mode",
    ["strict_document", "hybrid_knowledge", "general_ai"],
)
def test_case_11_knowledge_mode_compatibility(client, knowledge_mode: str):
    """Case 11: Historical page citation lookup resolves consistently and passes compliance in all 3 modes."""
    uid, ws_id = _get_me_and_workspace(client)
    spy_llm = _SpyLLM()
    spy_retriever = _SpyRetriever()
    spy_workflow = RAGWorkflowOrchestrator(retriever=spy_retriever, llm=spy_llm)  # type: ignore[arg-type]
    app.dependency_overrides[get_hybrid_retriever] = lambda: spy_retriever
    app.dependency_overrides[get_llm_client] = lambda: spy_llm
    app.dependency_overrides[get_rag_workflow] = lambda: spy_workflow

    conv_id = uuid4().hex
    doc_id = f"doc-case11-{knowledge_mode}-{uuid4().hex[:6]}"
    _seed_cited_turn(
        owner_id=uid,
        workspace_id=ws_id,
        conversation_id=conv_id,
        citations=[
            {
                "citation_index": 1,
                "chunk_id": "ch-114",
                "document_id": doc_id,
                "filename": "file.pdf",
                "page_number": 114,
                "quote_snippet": "Generation step text.",
                "score": 1.06,
            }
        ],
    )

    resp = client.post(
        "/api/v1/chat/stream",
        json={
            "conversation_id": conv_id,
            "workspace_id": ws_id,
            "message": "You retrieve this answer from which page number?",
            "knowledge_mode": knowledge_mode,
        },
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    answer = "".join(e["data"]["delta"] for e in events if e["event"] == "token")
    meta = [e["data"] for e in events if e["event"] == "metadata"][-1]

    assert answer == "The previous answer was retrieved from page 114 of file.pdf."
    assert len(spy_retriever.calls) == 0
    assert len(spy_llm.calls) == 0
    assert meta["policy_compliance"]["status"] == "passed"

    # Also test Guest /chat/stream citation lookup cleanly
    from tests.helpers import create_guest_session

    guest_sid, _ = create_guest_session(client)
    g_resp = client.post(
        "/api/v1/guest/chat/stream",
        json={
            "guest_session_id": guest_sid,
            "message": "You retrieve this answer from which page number?",
            "knowledge_mode": knowledge_mode,
            "history": [
                {"role": "user", "content": "Is it similar to LLMs?"},
                {
                    "role": "assistant",
                    "content": "Yes, generation works like LLMs [1].",
                    "citations": [
                        {
                            "citation_index": 1,
                            "chunk_id": "ch-g-114",
                            "document_id": "doc-guest-pdf",
                            "filename": "file.pdf",
                            "page_number": 114,
                            "quote_snippet": "Generation works like LLMs.",
                            "score": 1.0,
                        }
                    ],
                },
            ],
        },
    )
    assert g_resp.status_code == 200
    g_events = _parse_sse(g_resp.text)
    g_ans = "".join(e["data"]["delta"] for e in g_events if e["event"] == "token")
    assert g_ans == "The previous answer was retrieved from page 114 of file.pdf."


@pytest.mark.asyncio
async def test_case_12_query_rewriting_and_emphatic_question_marks():
    """Case 12: Emphatic '??' never triggers compound decomposition, while reference follow-ups rewrite cleanly."""
    assert (
        detect_comparison_or_compound_query(
            "you retrieve this answer from which page number ??"
        )
        is False
    )
    assert (
        detect_comparison_or_compound_query("What is RAG?!! Really??")
        is False
    )
    assert (
        detect_comparison_or_compound_query(
            "How does dense search work? And how does BM25 scoring differ?"
        )
        is True
    )

    transformer = QueryTransformer(llm_client=GroqLLMClient(api_key=""))
    history = [
        ChatMessage(role="user", content="Is it similar to LLMs?"),
        ChatMessage(
            role="assistant",
            content="Yes, language-model generation is essentially the same process that LLMs perform.",
            citations=[
                CitationItem(
                    citation_index=1,
                    chunk_id="ch-114",
                    document_id="d1",
                    filename="file.pdf",
                    page_number=114,
                    quote_snippet="Generation is the final step.",
                    score=1.0,
                )
            ],
        ),
    ]

    rewritten_prov = await transformer.rewrite_query(
        "You retrieve this answer from which page number?",
        history,
    )
    assert "page" in rewritten_prov.lower() or "source" in rewritten_prov.lower()

    rewritten_elab = await transformer.rewrite_query(
        "Explain that in simpler words",
        history,
    )
    assert "Explain that in simpler words" in rewritten_elab
    assert "Is it similar to LLMs" in rewritten_elab
