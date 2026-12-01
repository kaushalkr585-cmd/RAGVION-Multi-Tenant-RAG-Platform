"""Chunking Benchmark Harness.

Executes quantitative comparisons across Fixed, Recursive, Semantic, and Agentic
chunking strategies, measuring size variance, sentence integrity, execution latency,
and retrieval score impact.
"""

import time
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, Field

from app.chunking.factory import ChunkingStrategy, get_chunker
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.document import Document, TextChunk


class StrategyBenchmarkResult(BaseModel):
    """Quantitative performance metrics for a single chunking strategy."""
    
    strategy: str
    total_chunks: int
    mean_chunk_size: float
    std_chunk_size: float
    min_chunk_size: int
    max_chunk_size: int
    sentence_integrity_ratio: float = Field(
        ..., description="Percentage of chunks starting and ending cleanly on natural sentence boundaries"
    )
    processing_time_ms: float
    sample_first_chunk: str
    top_retrieval_score: Optional[float] = None


class BenchmarkReport(BaseModel):
    """Comparative report across all evaluated chunking algorithms."""
    
    document_name: str
    document_length_chars: int
    strategies_evaluated: List[StrategyBenchmarkResult]
    fastest_strategy: str
    most_uniform_strategy: str
    highest_integrity_strategy: str


class ChunkingBenchmark:
    """Benchmark runner that quantitatively compares multiple chunking strategies."""

    SENTENCE_ENDINGS = (".", "!", "?", '."', '!"', '?"', "\n", "```")

    @classmethod
    def calculate_sentence_integrity(cls, chunks: List[TextChunk]) -> float:
        """Calculate the percentage of chunks that do not cut mid-sentence or mid-word."""
        if not chunks:
            return 0.0

        clean_count = 0
        for chunk in chunks:
            text = chunk.text.strip()
            if not text:
                continue
            
            # Starts with an uppercase character, quote, or list symbol
            starts_clean = text[0].isupper() or text[0] in ('"', "'", "#", "-", "*", "`", "[")
            
            # Ends with a recognized sentence-ending punctuation or code block terminator
            ends_clean = text.endswith(cls.SENTENCE_ENDINGS) or text[-1].isalnum() is False

            if starts_clean and ends_clean:
                clean_count += 1

        return round((clean_count / len(chunks)) * 100.0, 2)

    @classmethod
    def evaluate_strategy(
        cls,
        strategy: ChunkingStrategy,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        test_query: Optional[str] = None,
    ) -> StrategyBenchmarkResult:
        """Benchmark a single chunking algorithm against a sample document."""
        chunker = get_chunker(strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        
        start_time = time.perf_counter()
        chunks = chunker.chunk_document(document=document, page_texts=page_texts)
        duration_ms = (time.perf_counter() - start_time) * 1000.0

        if not chunks:
            return StrategyBenchmarkResult(
                strategy=strategy,
                total_chunks=0,
                mean_chunk_size=0.0,
                std_chunk_size=0.0,
                min_chunk_size=0,
                max_chunk_size=0,
                sentence_integrity_ratio=0.0,
                processing_time_ms=round(duration_ms, 2),
                sample_first_chunk="",
            )

        sizes = [c.char_count for c in chunks]
        mean_size = float(np.mean(sizes))
        std_size = float(np.std(sizes))
        min_size = int(np.min(sizes))
        max_size = int(np.max(sizes))

        sir = cls.calculate_sentence_integrity(chunks)
        sample = chunks[0].text[:120] + "..." if len(chunks[0].text) > 120 else chunks[0].text

        # Optional retrieval relevance test
        top_score = None
        if test_query:
            try:
                from qdrant_client import QdrantClient
                embedder = FastEmbedBGEProvider()
                client = QdrantClient(":memory:")
                store = QdrantVectorStore(client=client, collection_name=f"bench_{strategy}")
                vectors = embedder.embed_documents([c.text for c in chunks])
                store.upsert_chunks(chunks=chunks, vectors=vectors)
                
                query_vec = embedder.embed_query(test_query)
                results = store.search(query_vector=query_vec, top_k=1)
                if results:
                    top_score = round(results[0].score, 4)
            except Exception:
                top_score = None

        return StrategyBenchmarkResult(
            strategy=strategy,
            total_chunks=len(chunks),
            mean_chunk_size=round(mean_size, 2),
            std_chunk_size=round(std_size, 2),
            min_chunk_size=min_size,
            max_chunk_size=max_size,
            sentence_integrity_ratio=sir,
            processing_time_ms=round(duration_ms, 2),
            sample_first_chunk=sample,
            top_retrieval_score=top_score,
        )

    @classmethod
    def run_full_benchmark(
        cls,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
        strategies: Optional[List[ChunkingStrategy]] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        test_query: Optional[str] = None,
    ) -> BenchmarkReport:
        """Run all strategies against a document and generate comparative analysis."""
        target_strategies = strategies or ["fixed", "recursive", "semantic", "agentic"]
        results: List[StrategyBenchmarkResult] = []

        for strat in target_strategies:
            res = cls.evaluate_strategy(
                strategy=strat,
                document=document,
                page_texts=page_texts,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                test_query=test_query,
            )
            results.append(res)

        # Determine strategy winners
        fastest = min(results, key=lambda r: r.processing_time_ms).strategy
        most_uniform = min(results, key=lambda r: r.std_chunk_size).strategy
        highest_sir = max(results, key=lambda r: r.sentence_integrity_ratio).strategy

        return BenchmarkReport(
            document_name=document.metadata.filename,
            document_length_chars=len(document.text),
            strategies_evaluated=results,
            fastest_strategy=fastest,
            most_uniform_strategy=most_uniform,
            highest_integrity_strategy=highest_sir,
        )
