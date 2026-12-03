"""Automated Unit & Integration Tests for Milestone 4: Advanced RAG and Query Intelligence.

Validates:
1. Coreference resolution and query rewriting.
2. Query decomposition into sub-queries.
3. Hypothetical Document Embeddings (HyDE) generation.
4. Step-back conceptual query generation.
5. Multi-query expansion and multi-retrieval RRF fusion.
6. ConversationMemoryManager sliding window context truncation.
7. LangGraph workflow orchestrator execution across all query modes.
8. REST endpoints: /api/v1/chat/transform and /api/v1/chat/completions with query intelligence.
"""

import uuid
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.deps import (
    get_bm25_index,
    get_conversation_memory,
    get_embedding_provider,
    get_hybrid_retriever,
    get_llm_client,
    get_query_transformer,
    get_rag_workflow,
    get_reranker,
    get_vector_store,
)
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import GroqLLMClient
from app.intelligence.graph import RAGWorkflowOrchestrator
from app.intelligence.memory import ConversationMemoryManager
from app.intelligence.multi_retrieval import MultiQueryRetriever
from app.intelligence.query_transform import QueryTransformer
from app.main import app
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.document import TextChunk


# --- Query Transformation Unit Tests ---

@pytest.mark.asyncio
async def test_query_rewrite_coreference():
    transformer = QueryTransformer()
    history = [
        ChatMessage(role="user", content="Tell me about PostgreSQL database architecture."),
        ChatMessage(role="assistant", content="PostgreSQL uses multi-version concurrency control (MVCC)."),
    ]
    query = "What is its default isolation level?"
    rewritten = await transformer.rewrite_query(query=query, history=history)

    assert "postgresql" in rewritten.lower() or "architecture" in rewritten.lower()
    assert len(rewritten) > len(query)


@pytest.mark.asyncio
async def test_query_rewrite_no_history():
    transformer = QueryTransformer()
    query = "Explain vector quantization in Qdrant."
    rewritten = await transformer.rewrite_query(query=query, history=[])
    assert rewritten == query


@pytest.mark.asyncio
async def test_query_decomposition():
    transformer = QueryTransformer()
    query = "Compare Qdrant versus Elasticsearch for vector search"
    sub_queries = await transformer.decompose_query(query)

    assert len(sub_queries) >= 2
    assert any("qdrant" in q.lower() for q in sub_queries)
    assert any("elasticsearch" in q.lower() for q in sub_queries)


@pytest.mark.asyncio
async def test_hyde_generation():
    transformer = QueryTransformer()
    query = "How does B-Tree indexing work in SQL databases?"
    hypo_doc = await transformer.generate_hyde(query)

    assert len(hypo_doc) > 30
    assert "sql" in hypo_doc.lower() or "b-tree" in hypo_doc.lower() or "indexing" in hypo_doc.lower()


@pytest.mark.asyncio
async def test_step_back_prompting():
    transformer = QueryTransformer()
    query = "Why did my FastAPI async thread block when calling a synchronous Qdrant client?"
    step_back = await transformer.generate_step_back_query(query)

    assert len(step_back) > 10
    assert "concept" in step_back.lower() or "principle" in step_back.lower() or "fastapi" in step_back.lower()


@pytest.mark.asyncio
async def test_multi_query_generation():
    transformer = QueryTransformer()
    query = "What is Reciprocal Rank Fusion?"
    variants = await transformer.generate_multi_queries(query, count=3)

    assert len(variants) >= 2
    assert variants[0] == query


# --- Conversation Memory Unit Tests ---

def test_conversation_memory_sliding_window():
    memory = ConversationMemoryManager(max_turns=2)
    conv_id = "test-session-123"

    memory.add_turn(conv_id, "User Q1", "Assistant A1")
    memory.add_turn(conv_id, "User Q2", "Assistant A2")
    history = memory.get_history(conv_id)
    assert len(history) == 4  # 2 turns * 2 = 4 messages

    # Add 3rd turn: should slide and retain only the last 2 turns (Q2, A2, Q3, A3)
    memory.add_turn(conv_id, "User Q3", "Assistant A3")
    history_after = memory.get_history(conv_id)
    assert len(history_after) == 4
    assert history_after[0].content == "User Q2"
    assert history_after[-1].content == "Assistant A3"

    memory.clear(conv_id)
    assert len(memory.get_history(conv_id)) == 0


# --- Multi-Query Retrieval Fusion Tests ---

@pytest.mark.asyncio
async def test_multi_query_retrieval_fusion():
    client_qdrant = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client_qdrant, collection_name="test_multi_q_m4")
    embedder = FastEmbedBGEProvider()
    bm25 = BM25Index()
    retriever = HybridRetriever(vector_store=vector_store, embedder=embedder, bm25_index=bm25)

    c1_id = str(uuid.uuid4())
    c2_id = str(uuid.uuid4())
    chunks = [
        TextChunk(chunk_id=c1_id, document_id="doc1", text="Kafka distributed log architecture.", chunk_index=0, char_count=35),
        TextChunk(chunk_id=c2_id, document_id="doc2", text="RabbitMQ AMQP message broker queueing.", chunk_index=0, char_count=39),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)
    bm25.index_chunks(chunks)

    multi_retriever = MultiQueryRetriever(hybrid_retriever=retriever)
    queries = ["Kafka streaming log", "RabbitMQ messaging queues"]
    fused_results = await multi_retriever.execute_multi_search(queries=queries, top_k=2)

    assert len(fused_results) == 2
    chunk_ids = {c.chunk_id for c in fused_results}
    assert c1_id in chunk_ids
    assert c2_id in chunk_ids


# --- LangGraph Workflow Orchestrator Tests ---

@pytest.mark.asyncio
async def test_langgraph_workflow_orchestration():
    client_qdrant = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client_qdrant, collection_name="test_graph_m4")
    embedder = FastEmbedBGEProvider()
    bm25 = BM25Index()
    reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    retriever = HybridRetriever(vector_store=vector_store, embedder=embedder, bm25_index=bm25, reranker=reranker)
    llm = GroqLLMClient(api_key="")  # Offline mock mode

    workflow = RAGWorkflowOrchestrator(
        retriever=retriever,
        llm=llm,
    )

    c_id = str(uuid.uuid4())
    chunks = [
        TextChunk(chunk_id=c_id, document_id="d1", text="LangGraph coordinates complex multi-actor agent workflows with state machines.", chunk_index=0, char_count=82),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)
    bm25.index_chunks(chunks)

    input_state = {
        "query": "How does LangGraph coordinate state?",
        "conversation_id": "test-graph-conv",
        "history": [],
        "strategy": "hybrid",
        "query_mode": "rewrite",
        "top_k": 2,
        "has_user_documents": True,
    }

    final_state = await workflow.ainvoke(input_state)

    assert "answer" in final_state
    assert len(final_state["answer"]) > 0
    assert len(final_state["retrieved_chunks"]) >= 1
    assert "query_intelligence:rewrite" in final_state["execution_trace"]
    assert any(step.startswith("retrieval:hybrid") for step in final_state["execution_trace"])
    assert "generation:grounded_synthesis" in final_state["execution_trace"]


# --- API Endpoint Integration Tests ---

@pytest.fixture
def test_app_client():
    client_qdrant = QdrantClient(":memory:")
    test_vector_store = QdrantVectorStore(client=client_qdrant, collection_name="test_api_m4")
    test_embedder = FastEmbedBGEProvider()
    test_bm25 = BM25Index()
    test_reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    test_retriever = HybridRetriever(
        vector_store=test_vector_store,
        embedder=test_embedder,
        bm25_index=test_bm25,
        reranker=test_reranker,
    )
    test_llm = GroqLLMClient(api_key="")
    test_transformer = QueryTransformer(llm_client=test_llm)
    test_memory = ConversationMemoryManager(max_turns=4)
    test_workflow = RAGWorkflowOrchestrator(
        retriever=test_retriever,
        llm=test_llm,
        transformer=test_transformer,
        memory=test_memory,
    )

    app.dependency_overrides[get_vector_store] = lambda: test_vector_store
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_bm25_index] = lambda: test_bm25
    app.dependency_overrides[get_reranker] = lambda: test_reranker
    app.dependency_overrides[get_hybrid_retriever] = lambda: test_retriever
    app.dependency_overrides[get_llm_client] = lambda: test_llm
    app.dependency_overrides[get_conversation_memory] = lambda: test_memory
    app.dependency_overrides[get_query_transformer] = lambda: test_transformer
    app.dependency_overrides[get_rag_workflow] = lambda: test_workflow

    from tests.helpers import register_and_login

    client = TestClient(app)
    _, headers = register_and_login(client)
    client.headers.update(headers)
    yield client

    app.dependency_overrides.clear()


def test_api_chat_transform_endpoint(test_app_client):
    resp = test_app_client.post("/api/v1/chat/transform?query=Compare Kafka vs RabbitMQ&mode=decompose")
    assert resp.status_code == 200
    data = resp.json()
    assert data["mode"] == "decompose"
    assert "sub_queries" in data
    assert len(data["sub_queries"]) >= 1


def test_api_chat_completions_with_query_intelligence(test_app_client):
    content = b"LangGraph enables developers to build reliable stateful agent workflows using graphs."
    files = {"file": ("graph_doc.txt", content, "text/plain")}
    test_app_client.post("/api/v1/documents/upload", files=files)

    chat_payload = {
        "message": "What does LangGraph enable?",
        "strategy": "hybrid",
        "query_mode": "rewrite",
        "top_k": 2,
    }
    resp = test_app_client.post("/api/v1/chat/completions", json=chat_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["query_mode_used"] == "rewrite"
    assert len(data["execution_trace"]) >= 3
    assert len(data["sources"]) >= 1
    assert "suggested_follow_ups" in data
