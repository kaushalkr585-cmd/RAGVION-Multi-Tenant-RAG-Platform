"""Automated RAG Evaluation and Strategy Benchmarking CLI.

Executes automated evaluation across all retrieval strategies (Dense, BM25, Hybrid, Hybrid+Rerank)
using the curated Golden Evaluation Dataset.
Computes and prints the RAG Triad (Faithfulness, Answer Relevance, Context Precision, Context Recall)
and generates an executive markdown comparison table.
"""

import os
import sys
from pathlib import Path

# Setup paths and environment
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))
os.environ["APP_ENV"] = "testing"
os.environ["GROQ_API_KEY"] = ""  # Trigger offline deterministic mode

from fastapi.testclient import TestClient
from app.main import create_app


def print_banner(text: str) -> None:
    print(f"\n{'=' * 85}\n  {text}\n{'=' * 85}")


def main() -> None:
    print_banner("Milestone 6: Automated RAGAS Evaluation Benchmark Runner")
    app = create_app()
    client = TestClient(app)

    # Step 1: Pre-index benchmark documents
    print("\n[Step 1] Ingesting Golden Evaluation Corpus into Qdrant & BM25...")
    rag_corpus = (
        "# Dense vs Sparse Retrieval in RAG Systems\n\n"
        "Sparse lexical retrieval (like BM25) indexes exact token matches using inverted word frequencies "
        "and document length normalization. Conversely, dense retrieval encodes text into continuous vector "
        "representations using neural embedding models to capture semantic similarity and synonyms.\n\n"
        "## Reciprocal Rank Fusion\n"
        "Dense cosine similarities and BM25 scores operate on entirely different mathematical scales. "
        "Reciprocal Rank Fusion normalizes purely by item ranking positions (1 / (k + rank)), creating an "
        "unbiased, scale-invariant consensus without manual score tuning.\n\n"
        "## Neural Cross-Encoder Reranking\n"
        "Bi-encoders embed queries and documents independently, missing token interactions. "
        "A Cross-Encoder feeds the query and document together through full transformer cross-attention, "
        "achieving significantly higher semantic precision at the cost of slight latency."
    )
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("rag_overview.txt", rag_corpus.encode("utf-8"), "text/plain")},
        params={"strategy": "recursive", "chunk_size": 280, "user_id": "default"},
    )
    print("Ingestion complete: Documents indexed into vector store and lexical inverted index.")

    # Step 2: Fetch Golden Dataset
    print("\n[Step 2] Loading Curated Golden Evaluation Dataset...")
    dataset_resp = client.get("/api/v1/evaluation/dataset")
    dataset = dataset_resp.json()
    print(f"Total Golden Samples Available: {len(dataset)}")
    for s in dataset:
        print(f"  • [{s['id']}] ({s['domain'].upper()} - {s['difficulty']}): {s['question'][:65]}...")

    # Step 3: Run Strategy Benchmark
    print("\n[Step 3] Running Automated Evaluation Benchmark across 4 Retrieval Strategies...")
    print("Strategies: Dense, BM25, Hybrid, Hybrid+Rerank")
    print("Metrics: Faithfulness, Answer Relevance, Context Precision, Context Recall, Semantic Similarity\n")

    benchmark_req = {
        "strategies": ["dense", "bm25", "hybrid", "hybrid_rerank"],
        "top_k": 3,
        "sample_ids": ["eval-rag-001", "eval-rag-002", "eval-rag-003"],
        "faithfulness_threshold": 0.65,
        "relevance_threshold": 0.65,
        "precision_threshold": 0.55,
        "recall_threshold": 0.55,
    }

    resp = client.post("/api/v1/evaluation/benchmark", json=benchmark_req)
    if resp.status_code != 200:
        print(f"Benchmark failed: {resp.text}")
        return

    data = resp.json()
    print(f"Benchmark Run ID: {data['benchmark_id']}")
    print(f"Recommended Strategy: {data['recommended_strategy'].upper()} 🏆\n")

    print_banner("Executive Benchmark Comparison Summary")
    print(data["summary_markdown_table"])

    print("\nDetailed Sample Highlights:")
    for res in data["detailed_results"][:4]:
        print(f"\n  • Sample [{res['sample_id']}] Strategy: {res['retrieval_strategy']}")
        print(f"    Faithfulness:       {res['faithfulness']:.3f}")
        print(f"    Answer Relevance:   {res['answer_relevance']:.3f}")
        print(f"    Context Precision:  {res['context_precision']:.3f}")
        print(f"    Context Recall:     {res['context_recall']:.3f}")
        print(f"    Semantic Sim:       {res['semantic_similarity']:.3f}")
        print(f"    Latency:            {res['latency_ms']} ms")

    print_banner("Milestone 6 Benchmark Complete!")


if __name__ == "__main__":
    main()
