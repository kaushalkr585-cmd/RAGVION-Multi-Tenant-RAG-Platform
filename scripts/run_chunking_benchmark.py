"""CLI Script to Execute and Display Quantitative Chunking Benchmark Results.

Usage:
    python scripts/run_chunking_benchmark.py
    python scripts/run_chunking_benchmark.py --file path/to/sample.pdf
"""

import argparse
import os
import sys

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from app.chunking.benchmark import ChunkingBenchmark
from app.ingestion.pipeline import IngestionPipeline


SAMPLE_BENCHMARK_TEXT = """# Advanced Neural Information Retrieval

## Section 1: Introduction to Semantic Representation
Dense vector embeddings map unstructured textual tokens into high-dimensional metric topologies.
Unlike sparse inverted indices that rely strictly on exact lexical token frequencies (such as BM25 Okapi),
dense encoders compute continuous distributed representations that capture latent semantic synonymy.
For instance, the phrase 'coronary thrombosis' projects closely to 'myocardial infarction' in medical vector spaces.

## Section 2: The Critical Role of Chunking Granularity
The spatial resolution of the retrieval system is heavily bounded by the chunking strategy.
If document passages are segmented too coarsely, individual semantic concepts suffer from topic dilution.
When multi-topic paragraphs are compressed into a single vector, the resulting dot product averages out specific factual signals.
Conversely, microscopic chunking loses necessary context, severing predicates from their subjects.

## Section 3: Hybrid Search and Fusion Mathematics
To achieve production-grade precision and recall, state-of-the-art RAG architectures utilize hybrid retrieval.
Sparse BM25 queries and dense HNSW nearest neighbor searches are executed concurrently.
The disparate ranked candidate lists are subsequently consolidated using Reciprocal Rank Fusion (RRF):
The mathematical formula for RRF is defined as the sum over rank positions shifted by a smoothing constant k=60.
Finally, a cross-encoder model applies deep all-to-all cross-attention across the candidates to eliminate false positives.
"""


def main():
    parser = argparse.ArgumentParser(description="Run Chunking Strategy Benchmark")
    parser.add_argument("--file", type=str, default=None, help="Path to document file to benchmark")
    parser.add_argument("--query", type=str, default="What is the formula for Reciprocal Rank Fusion?", help="Test query")
    args = parser.parse_args()

    ingestion = IngestionPipeline()

    if args.file and os.path.exists(args.file):
        with open(args.file, "rb") as f:
            file_bytes = f.read()
        filename = os.path.basename(args.file)
    else:
        file_bytes = SAMPLE_BENCHMARK_TEXT.encode("utf-8")
        filename = "Neural_Information_Retrieval_Benchmark.md"

    print(f"\n================================================================================")
    print(f"                   QUANTITATIVE CHUNKING BENCHMARK HARNESS                      ")
    print(f"================================================================================")
    print(f"Document: {filename} ({len(file_bytes)} bytes)")
    print(f"Test Query: '{args.query}'\n")

    document, page_texts = ingestion.process_file(file_bytes=file_bytes, filename=filename)
    
    report = ChunkingBenchmark.run_full_benchmark(
        document=document,
        page_texts=page_texts,
        chunk_size=400,
        chunk_overlap=40,
        test_query=args.query,
    )

    header = f"{'Strategy':<12} | {'Chunks':<6} | {'Mean Size':<10} | {'Std Dev':<8} | {'SIR (%)':<8} | {'Latency':<10} | {'Top Cosine'}"
    divider = "-" * len(header)
    print(header)
    print(divider)

    for r in report.strategies_evaluated:
        score_str = f"{r.top_retrieval_score:.4f}" if r.top_retrieval_score is not None else "N/A"
        print(
            f"{r.strategy.capitalize():<12} | {r.total_chunks:<6} | {r.mean_chunk_size:<10.1f} | "
            f"{r.std_chunk_size:<8.1f} | {r.sentence_integrity_ratio:<8.1f} | "
            f"{r.processing_time_ms:<7.2f} ms | {score_str}"
        )

    print(divider)
    print(f"\n[Summary Insights]:")
    print(f"  • Fastest Strategy:            {report.fastest_strategy.upper()}")
    print(f"  • Most Uniform Sizing:         {report.most_uniform_strategy.upper()}")
    print(f"  • Highest Sentence Integrity:  {report.highest_integrity_strategy.upper()}")
    print(f"================================================================================\n")


if __name__ == "__main__":
    main()
