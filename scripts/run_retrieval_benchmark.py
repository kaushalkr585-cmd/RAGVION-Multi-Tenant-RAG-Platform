"""CLI Benchmark Script for Milestone 3: Advanced Retrieval Engineering.

Benchmarks and compares Dense Semantic Search, BM25 Lexical Search,
Reciprocal Rank Fusion (Hybrid), and Cross-Encoder Reranking side-by-side.
"""

import sys
import os
import uuid

# Ensure backend root is on Python module path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from qdrant_client import QdrantClient
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.document import TextChunk


def run_benchmark():
    print("=" * 80)
    print(" MILESTONE 3: RETRIEVAL ENGINEERING BENCHMARK (Dense vs BM25 vs Hybrid vs Rerank)")
    print("=" * 80)

    # 1. Initialize isolated components
    print("\n[1/4] Initializing vector store, BM25 index, and models...")
    use_fast = "--fast" in sys.argv or "--heuristic" in sys.argv
    client = QdrantClient(":memory:")
    vector_store = QdrantVectorStore(client=client, collection_name="benchmark_retrieval_m3")
    embedder = FastEmbedBGEProvider()
    bm25_index = BM25Index()
    reranker = CrossEncoderReranker(lazy_load=False, offline_fallback=True, force_fallback=use_fast)

    retriever = HybridRetriever(
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
        reranker=reranker,
    )

    # 2. Build multi-domain evaluation corpus
    print("[2/4] Indexing multi-domain evaluation corpus...")
    corpus = [
        (
            "doc-auth",
            "Authentication service failure: error code ERR-AUTH-401 indicates expired JSON Web Token (JWT) signature in authorization header.",
        ),
        (
            "doc-net",
            "Transport Layer Security (TLS 1.3) handshake negotiation and cryptographic cipher suites for secure HTTPS connections.",
        ),
        (
            "doc-db",
            "PostgreSQL query optimization: B-Tree index structures, explain analyze execution plans, and vacuuming dead tuples.",
        ),
        (
            "doc-hardware",
            "Specialized hardware accelerator SKU ACC-NPU-9920 processes fp16 matrix multiplications at 450 TOPS with sub-watt power efficiency.",
        ),
        (
            "doc-observability",
            "Distributed tracing and observability: propagating OpenTelemetry traceparent context headers across microservice RPC boundaries.",
        ),
    ]

    chunks = []
    for doc_id, text in corpus:
        chunks.append(
            TextChunk(
                chunk_id=str(uuid.uuid4()),
                document_id=doc_id,
                text=text,
                chunk_index=0,
                char_count=len(text),
                metadata={"filename": f"{doc_id}.txt"},
            )
        )

    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)
    bm25_index.index_chunks(chunks)
    print(f"       Indexed {len(chunks)} passages into Qdrant and BM25.")

    # 3. Test queries designed to expose retriever differences
    test_queries = [
        ("Exact Code/SKU", "ACC-NPU-9920"),
        ("Conceptual/Synonym", "speeding up database queries and indexing"),
        ("Complex Technical Query", "JWT expired token error in auth header"),
    ]

    print("\n[3/4] Executing comparative retrieval queries...\n")

    for category, query in test_queries:
        print(f"--------------------------------------------------------------------------------")
        print(f"QUERY [{category}]: \"{query}\"")
        print(f"--------------------------------------------------------------------------------")

        comp = retriever.compare_strategies(query=query, top_k=2)

        header = f"{'Strategy':<16} | {'Top Chunk Doc':<15} | {'Score':<10} | {'Latency':<10} | {'Method':<12}"
        print(header)
        print("-" * len(header))

        for strat in ["dense", "bm25", "hybrid", "hybrid_rerank"]:
            item = comp.strategies[strat]
            if item.chunks:
                top_c = item.chunks[0]
                doc_name = top_c.document_id
                score_str = f"{top_c.score:.4f}"
                method = top_c.retrieval_method or strat
            else:
                doc_name = "None"
                score_str = "N/A"
                method = "none"
            print(f"{strat:<16} | {doc_name:<15} | {score_str:<10} | {item.latency_ms:>6.2f} ms | {method:<12}")

        overlap = comp.overlap_analysis
        print(f"\n   -> Dense vs BM25 Overlap: {overlap['dense_bm25_overlap_ratio'] * 100:.1f}%")
        print(f"   -> Top-1 Rank Agreement: {'YES' if overlap['rank_agreement_top_1'] else 'NO'}")
        print()

    print("=" * 80)
    print("[4/4] Retrieval Benchmark successfully completed!")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
