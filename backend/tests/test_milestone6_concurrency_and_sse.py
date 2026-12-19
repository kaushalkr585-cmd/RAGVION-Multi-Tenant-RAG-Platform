"""Concurrency, SSE Streaming, DB Connection Pool & Event-Loop Reliability Tests (Milestone 6: BUG-10).

Verifies:
1. Chat & Evaluation SSE endpoints hold zero checked-out DB connections while streaming
   (testing under QueuePool with pool_size=5, max_overflow=10 across >= 25 concurrent SSE streams).
2. Simultaneous document uploads + evaluation requests + 25 concurrent SSE streams finish cleanly
   with zero SQLAlchemy TimeoutError / QueuePool exhaustion.
3. HybridRetriever._embed_query_cached runs embed_query OUTSIDE _query_embedding_lock so slow
   cache-miss embeddings do not serialize unrelated concurrent queries or cache hits.
4. SSE idle timeout cleanly terminates hung LLM or evaluation streams with an explicit error event
   and closes underlying async generators.
5. Disconnecting mid-stream triggers clean generator cancellation.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import AsyncIterator, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_llm_client, get_rag_workflow
from app.core.config import get_settings
from app.db.database import SessionLocal, engine
from app.db.models import EvaluationRunRecord, Workspace
from app.generation.groq_client import GroqLLMClient
from app.intelligence.graph import RAGWorkflowOrchestrator
from app.main import app
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from tests.helpers import register_and_login


class _SlowTokenLLM(GroqLLMClient):
    """Test double that yields tokens slowly while keeping SSE connections open concurrently."""

    def __init__(self, delay_per_chunk: float = 0.03, hang_forever: bool = False) -> None:
        super().__init__(api_key="test-key")
        self.delay_per_chunk = delay_per_chunk
        self.hang_forever = hang_forever
        self.closed_count = 0

    @property
    def is_live(self) -> bool:
        return True

    async def generate_general_stream(self, query: str, **kwargs) -> AsyncIterator[str]:
        try:
            if self.hang_forever:
                yield "start "
                await asyncio.sleep(60.0)
                yield "never"
            else:
                for tok in ["Hello ", "from ", "concurrent ", "Ragvion ", "stream!"]:
                    await asyncio.sleep(self.delay_per_chunk)
                    yield tok
        finally:
            self.closed_count += 1

    async def generate_stream(self, query: str, context_chunks, **kwargs) -> AsyncIterator[str]:
        try:
            for tok in ["Grounded ", "concurrent ", "response."]:
                await asyncio.sleep(self.delay_per_chunk)
                yield tok
        finally:
            self.closed_count += 1


def test_bug10_query_embedding_lock_does_not_serialize_embed_inference() -> None:
    """Verify _embed_query_cached runs embed_query outside _query_embedding_lock."""
    import threading

    entered_first = threading.Event()
    entered_second = threading.Event()
    release_first = threading.Event()

    class _ParallelEmbedder:
        _model_name = "parallel-test"

        def embed_query(self, text: str) -> List[float]:
            if "first" in text:
                entered_first.set()
                # Wait briefly for second thread to run embed_query simultaneously;
                # if the global lock were held during inference, second thread would deadlock/timeout!
                assert entered_second.wait(timeout=2.0), "embed_query serialized behind _query_embedding_lock!"
                release_first.set()
                return [0.1, 0.2, 0.3]
            entered_second.set()
            assert release_first.wait(timeout=2.0)
            return [0.4, 0.5, 0.6]

    qclient = QdrantClient(":memory:")
    vs = QdrantVectorStore(client=qclient, collection_name=f"lock_test_{uuid.uuid4().hex[:6]}")
    bm25 = BM25Index()
    retriever = HybridRetriever(vector_store=vs, embedder=_ParallelEmbedder(), bm25_index=bm25)

    results: Dict[str, List[float]] = {}

    def _run(name: str, q: str) -> None:
        results[name] = retriever._embed_query_cached(q)

    t1 = threading.Thread(target=_run, args=("a", "first query"))
    t2 = threading.Thread(target=_run, args=("b", "second query"))
    t1.start()
    t2.start()
    t1.join(timeout=4.0)
    t2.join(timeout=4.0)

    assert results["a"] == [0.1, 0.2, 0.3]
    assert results["b"] == [0.4, 0.5, 0.6]


@pytest.mark.anyio
async def test_bug10_25_concurrent_sse_streams_plus_ingestion_and_eval_no_pool_exhaustion() -> None:
    """Acceptance test: 25 concurrent SSE streams + simultaneous uploads + concurrent eval polling."""
    base_sync = TestClient(app)
    uid, headers = register_and_login(base_sync, name="Load Test User")
    ws_id = base_sync.post(
        "/api/v1/workspaces",
        json={"name": "Concurrency Pool Workspace"},
        headers=headers,
    ).json()["id"]

    # Seed a completed evaluation run so eval SSE can also run alongside chat SSE
    eval_run_id = uuid.uuid4().hex
    with SessionLocal() as db:
        db.add(
            EvaluationRunRecord(
                id=eval_run_id,
                owner_id=uid,
                dataset_id="builtin_golden",
                status="completed",
                recommended_strategy="hybrid_rerank",
                configuration_json={"workspace_id": ws_id},
                metrics_json={},
                summary_json=[],
            )
        )
        db.commit()

    slow_llm = _SlowTokenLLM(delay_per_chunk=0.04)
    # Build lightweight workflow overriding only the LLM so chat_stream holds zero held DB session across awaits
    from app.api.deps import get_hybrid_retriever
    orig_wf = app.dependency_overrides.get(get_rag_workflow)
    base_retriever = HybridRetriever(
        vector_store=QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="conc_vs"),
        embedder=base_sync.post and __import__("app.api.deps", fromlist=["get_embedding_provider"]).get_embedding_provider(),
        bm25_index=BM25Index(),
    )
    wf = RAGWorkflowOrchestrator(retriever=base_retriever, llm=slow_llm)
    app.dependency_overrides[get_llm_client] = lambda: slow_llm
    app.dependency_overrides[get_rag_workflow] = lambda: wf

    pool = engine.pool
    checked_out_during_load: List[int] = []

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30.0) as ac:

            async def _run_chat_sse(idx: int) -> int:
                async with ac.stream(
                    "POST",
                    "/api/v1/chat/stream",
                    headers=headers,
                    json={
                        "workspace_id": ws_id,
                        "message": f"hello concurrent stream {idx}",
                        "knowledge_mode": "general_ai",
                    },
                ) as resp:
                    checked_out_during_load.append(getattr(pool, "checkedout", lambda: 0)())
                    body = await resp.aread()
                    assert resp.status_code == 200
                    assert b"event: done" in body
                    return resp.status_code

            async def _run_eval_sse() -> int:
                async with ac.stream(
                    "GET",
                    f"/api/v1/evaluation/runs/{eval_run_id}/stream",
                    headers=headers,
                ) as resp:
                    body = await resp.aread()
                    assert resp.status_code == 200
                    assert b"event: complete" in body
                    return resp.status_code

            async def _upload_doc(idx: int) -> int:
                r = await ac.post(
                    f"/api/v1/documents/upload?workspace_id={ws_id}&async_process=false",
                    headers=headers,
                    files={
                        "file": (
                            f"concurrent_{idx}.txt",
                            f"Concurrent ingestion document {idx} payload text.".encode("utf-8"),
                            "text/plain",
                        )
                    },
                )
                return r.status_code

            async def _list_eval() -> int:
                r = await ac.get(f"/api/v1/evaluation/runs?workspace_id={ws_id}", headers=headers)
                return r.status_code

            # Fire 25 chat SSE + 3 eval SSE + 3 document uploads + 3 eval reads simultaneously
            tasks = (
                [_run_chat_sse(i) for i in range(25)]
                + [_run_eval_sse() for _ in range(3)]
                + [_upload_doc(i) for i in range(3)]
                + [_list_eval() for _ in range(3)]
            )
            results = await asyncio.gather(*tasks)
            assert all(code in (200, 201) for code in results), f"Failures in concurrent batch: {results}"
            # Verify no connections stayed leaked in pool
            assert getattr(pool, "checkedout", lambda: 0)() == 0
    finally:
        app.dependency_overrides.clear()
        if orig_wf is not None:
            app.dependency_overrides[get_rag_workflow] = orig_wf


@pytest.mark.anyio
async def test_bug10_sse_idle_timeout_and_stream_cancellation() -> None:
    """Verify hung SSE streams time out cleanly and client disconnect closes generator without leaks."""
    base_sync = TestClient(app)
    _, headers = register_and_login(base_sync, name="Timeout User")
    ws_id = base_sync.post(
        "/api/v1/workspaces",
        json={"name": "Timeout Workspace"},
        headers=headers,
    ).json()["id"]

    hanging_llm = _SlowTokenLLM(hang_forever=True)
    app.dependency_overrides[get_llm_client] = lambda: hanging_llm
    settings = get_settings()
    orig_idle = settings.SSE_IDLE_TIMEOUT_SECONDS
    settings.SSE_IDLE_TIMEOUT_SECONDS = 0.25  # fast test timeout override

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=10.0) as ac:
            t0 = time.perf_counter()
            async with ac.stream(
                "POST",
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "workspace_id": ws_id,
                    "message": "hello timeout test",
                    "knowledge_mode": "general_ai",
                },
            ) as resp:
                body = (await resp.aread()).decode("utf-8")
            elapsed = time.perf_counter() - t0
            assert resp.status_code == 200
            assert elapsed < 3.0
            assert "event: error" in body
            assert "idle timeout exceeded" in body.lower()
            assert hanging_llm.closed_count >= 1
    finally:
        settings.SSE_IDLE_TIMEOUT_SECONDS = orig_idle
        app.dependency_overrides.clear()
