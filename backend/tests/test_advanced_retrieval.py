"""Automated Unit & Integration Tests for Milestone 3: Advanced Retrieval Engineering.

Validates:
1. BM25 Okapi lexical indexing, exact keyword retrieval, and document filtering.
2. Reciprocal Rank Fusion (RRF) mathematical combination and deduplication.
3. Cross-Encoder neural and heuristic candidate reranking.
4. HybridRetriever dispatching (Dense, BM25, Hybrid, Hybrid+Rerank).
5. Relevance score threshold gating.
6. REST endpoints: /api/v1/retrieval/search and /api/v1/retrieval/compare.
7. End-to-end Chat integration with multi-strategy retrieval.
"""

import uuid
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_hybrid_retriever,
    get_llm_client,
    get_reranker,
    get_vector_store,
)
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import GroqLLMClient
from app.main import app
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index, tokenize
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk


# --- BM25 Okapi Unit Tests ---

def test_bm25_tokenization():
    text = "Error CVE-2024-3094 detected in liblzma.x86_64!"
    tokens = tokenize(text)
    assert "error" in tokens
    assert "cve" in tokens
    assert "2024" in tokens
    assert "3094" in tokens
    assert "liblzma" in tokens


def test_bm25_exact_keyword_matching():
    bm25 = BM25Index()
    chunks = [
        TextChunk(
            chunk_id="chunk-1",
            document_id="doc-1",
            text="General networking architecture and TCP/IP stack configuration.",
            chunk_index=0,
            char_count=60,
        ),
        TextChunk(
            chunk_id="chunk-2",
            document_id="doc-1",
            text="Critical failure: error code ERR-AUTH-9099 database connection refused.",
            chunk_index=1,
            char_count=71,
        ),
        TextChunk(
            chunk_id="chunk-3",
            document_id="doc-2",
            text="Frontend user interface styling with CSS modules and Tailwind.",
            chunk_index=0,
            char_count=61,
        ),
    ]
    bm25.index_chunks(chunks)
    assert bm25.count() == 3

    # Query for exact alphanumeric error code
    results = bm25.search(query="ERR-AUTH-9099", top_k=2)
    assert len(results) >= 1
    assert results[0].chunk_id == "chunk-2"
    assert results[0].retrieval_method == "bm25"
    assert results[0].score > 0.0


def test_bm25_document_filter():
    bm25 = BM25Index()
    bm25.index_chunks([
        TextChunk(chunk_id="c1", document_id="doc-A", text="Kubernetes pod deployment", chunk_index=0, char_count=25),
        TextChunk(chunk_id="c2", document_id="doc-B", text="Kubernetes cluster setup", chunk_index=0, char_count=23),
        TextChunk(chunk_id="c3", document_id="doc-C", text="Relational database schema migration", chunk_index=0, char_count=36),
    ])

    results = bm25.search(query="Kubernetes", top_k=5, document_id="doc-B")
    assert len(results) == 1
    assert results[0].document_id == "doc-B"
    assert results[0].chunk_id == "c2"


# --- Reciprocal Rank Fusion Unit Tests ---

def test_reciprocal_rank_fusion_math():
    dense_results = [
        RetrievedChunk(chunk_id="A", document_id="d1", text="Chunk A", score=0.95, filename="f1.txt", chunk_index=0),
        RetrievedChunk(chunk_id="B", document_id="d1", text="Chunk B", score=0.88, filename="f1.txt", chunk_index=1),
        RetrievedChunk(chunk_id="C", document_id="d1", text="Chunk C", score=0.72, filename="f1.txt", chunk_index=2),
    ]

    sparse_results = [
        RetrievedChunk(chunk_id="B", document_id="d1", text="Chunk B", score=4.5, filename="f1.txt", chunk_index=1),
        RetrievedChunk(chunk_id="D", document_id="d1", text="Chunk D", score=3.2, filename="f1.txt", chunk_index=3),
        RetrievedChunk(chunk_id="A", document_id="d1", text="Chunk A", score=1.8, filename="f1.txt", chunk_index=0),
    ]

    # RRF with k=60:
    # A: 1/(60+1) [rank 1 in dense] + 1/(60+3) [rank 3 in sparse] = 1/61 + 1/63 ≈ 0.016393 + 0.015873 = 0.032266
    # B: 1/(60+2) [rank 2 in dense] + 1/(60+1) [rank 1 in sparse] = 1/62 + 1/61 ≈ 0.016129 + 0.016393 = 0.032522
    # B should beat A because B had rank 1 & 2 vs A's rank 1 & 3!
    fused = reciprocal_rank_fusion(ranked_lists=[dense_results, sparse_results], k=60)
    assert len(fused) == 4  # A, B, C, D
    assert fused[0].chunk_id == "B"
    assert fused[1].chunk_id == "A"
    assert fused[0].retrieval_method == "rrf"
    assert fused[0].score > fused[1].score


# --- Cross-Encoder Reranker Unit Tests ---

def test_cross_encoder_reranking():
    reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    chunks = [
        RetrievedChunk(chunk_id="c1", document_id="d1", text="Random noise about gardening and flowers.", score=0.5, filename="f.txt", chunk_index=0),
        RetrievedChunk(chunk_id="c2", document_id="d1", text="PostgreSQL relational database indexing and B-tree optimization.", score=0.5, filename="f.txt", chunk_index=1),
    ]
    query = "How does PostgreSQL indexing work?"
    reranked = reranker.rerank(query=query, chunks=chunks, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c2"
    expected_method = "heuristic_overlap" if reranker._fallback_mode else "cross_encoder"
    assert reranked[0].retrieval_method == expected_method


# --- HybridRetriever Multi-Strategy Orchestration Tests ---

def test_hybrid_retriever_all_strategies():
    # Setup isolated memory vector store and BM25 index
    client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client, collection_name="test_hybrid_milestone3")
    embedder = FastEmbedBGEProvider()
    bm25_index = BM25Index()
    reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)

    retriever = HybridRetriever(
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
        reranker=reranker,
    )

    id1 = str(uuid.uuid4())
    id2 = str(uuid.uuid4())
    chunks = [
        TextChunk(chunk_id=id1, document_id="doc1", text="FastAPI is an asynchronous web framework for Python.", chunk_index=0, char_count=52),
        TextChunk(chunk_id=id2, document_id="doc1", text="Specialized hardware code X-9000 accelerates neural tensor ops.", chunk_index=1, char_count=61),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)
    bm25_index.index_chunks(chunks)

    # Test Dense strategy
    dense_res = retriever.search(query="Python web development", strategy="dense", top_k=2)
    assert len(dense_res) >= 1
    assert dense_res[0].chunk_id == id1

    # Test BM25 strategy with exact SKU/model
    bm25_res = retriever.search(query="X-9000", strategy="bm25", top_k=2)
    assert len(bm25_res) >= 1
    assert bm25_res[0].chunk_id == id2

    # Test Hybrid strategy
    hybrid_res = retriever.search(query="FastAPI python", strategy="hybrid", top_k=2)
    assert len(hybrid_res) >= 1
    assert hybrid_res[0].retrieval_method == "rrf"

    # Test Hybrid + Rerank strategy
    rerank_res = retriever.search(query="FastAPI python", strategy="hybrid_rerank", top_k=2)
    assert len(rerank_res) >= 1
    expected_method = "heuristic_overlap" if retriever.reranker._fallback_mode else "cross_encoder"
    assert rerank_res[0].retrieval_method == expected_method


def test_retrieval_score_threshold_gating():
    client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client, collection_name="test_threshold_m3")
    embedder = FastEmbedBGEProvider()
    bm25_index = BM25Index()

    retriever = HybridRetriever(
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
    )

    tid = str(uuid.uuid4())
    chunks = [
        TextChunk(chunk_id=tid, document_id="d1", text="Deep learning and transformers in NLP.", chunk_index=0, char_count=39),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)

    # Query with impossible cutoff threshold (e.g. 0.99999)
    filtered = retriever.search(query="Deep learning", strategy="dense", top_k=5, score_threshold=0.99999)
    assert len(filtered) == 0


# --- API Endpoint Integration Tests ---

@pytest.fixture
def test_app_client():
    """Build test client with isolated in-memory components."""
    client_qdrant = QdrantClient(":memory:")
    test_vector_store = QdrantVectorStore(client=client_qdrant, collection_name="test_api_m3")
    test_embedder = FastEmbedBGEProvider()
    test_bm25 = BM25Index()
    test_reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    test_retriever = HybridRetriever(
        vector_store=test_vector_store,
        embedder=test_embedder,
        bm25_index=test_bm25,
        reranker=test_reranker,
    )
    test_llm = GroqLLMClient(api_key="")  # Offline mock mode

    app.dependency_overrides[get_vector_store] = lambda: test_vector_store
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_bm25_index] = lambda: test_bm25
    app.dependency_overrides[get_reranker] = lambda: test_reranker
    app.dependency_overrides[get_hybrid_retriever] = lambda: test_retriever
    app.dependency_overrides[get_llm_client] = lambda: test_llm

    from tests.helpers import register_and_login

    client = TestClient(app)
    _, headers = register_and_login(client)
    client.headers.update(headers)
    yield client

    app.dependency_overrides.clear()


def test_api_upload_indexes_both_dense_and_bm25(test_app_client):
    content = b"# Architecture Overview\nMicroservices communicate via gRPC and Kafka event brokers."
    files = {"file": ("arch.md", content, "text/markdown")}

    resp = test_app_client.post("/api/v1/documents/upload", files=files)
    assert resp.status_code == 201

    stats_resp = test_app_client.get("/api/v1/documents/stats")
    assert stats_resp.status_code == 200
    data = stats_resp.json()
    assert data["total_dense_vectors"] >= 1
    assert data["total_bm25_chunks"] >= 1


def test_api_retrieval_search_endpoint(test_app_client):
    content = b"Error code ERR-9941 indicates memory saturation on worker node."
    files = {"file": ("error.txt", content, "text/plain")}
    test_app_client.post("/api/v1/documents/upload", files=files)

    search_payload = {
        "query": "ERR-9941 memory saturation",
        "strategy": "hybrid",
        "top_k": 3,
    }
    resp = test_app_client.post("/api/v1/retrieval/search", json=search_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["strategy"] == "hybrid"
    assert len(data["results"]) >= 1
    assert data["metrics"]["latency_ms"] >= 0.0


def test_api_retrieval_compare_endpoint(test_app_client):
    content = b"Apache Kafka provides distributed event streaming with high throughput."
    files = {"file": ("kafka.txt", content, "text/plain")}
    test_app_client.post("/api/v1/documents/upload", files=files)

    resp = test_app_client.post("/api/v1/retrieval/compare?query=Kafka distributed streaming&top_k=2")
    assert resp.status_code == 200
    data = resp.json()
    assert "dense" in data["strategies"]
    assert "bm25" in data["strategies"]
    assert "hybrid" in data["strategies"]
    assert "hybrid_rerank" in data["strategies"]
    assert "overlap_analysis" in data
    assert "summary" in data


def test_api_chat_with_hybrid_rerank_strategy(test_app_client):
    content = b"Langfuse provides open source observability and tracing for LLM pipelines."
    files = {"file": ("observability.txt", content, "text/plain")}
    test_app_client.post("/api/v1/documents/upload", files=files)

    chat_payload = {
        "message": "What does Langfuse provide?",
        "strategy": "hybrid_rerank",
        "top_k": 2,
    }
    resp = test_app_client.post("/api/v1/chat/completions", json=chat_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["strategy_used"] == "hybrid_rerank"
    assert len(data["sources"]) >= 1
    # Test/offline environments run heuristic fallback and must label it honestly
    assert data["sources"][0]["retrieval_method"] in ("cross_encoder", "heuristic_overlap")
