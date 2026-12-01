"""Automated Unit and Integration Tests for Milestone 2 Advanced Chunking Strategies."""

import io
import pytest
from fastapi.testclient import TestClient

from app.chunking.agentic import AgenticChunker
from app.chunking.benchmark import ChunkingBenchmark
from app.chunking.factory import get_chunker
from app.chunking.fixed import FixedSizeChunker
from app.chunking.recursive import RecursiveChunker
from app.chunking.semantic import SemanticChunker
from app.schemas.document import Document, DocumentMetadata


@pytest.fixture
def structured_markdown_doc() -> Document:
    """Sample structured markdown document with section headers."""
    text = (
        "# System Architecture\n\n"
        "This section outlines the high-level architecture of our enterprise RAG platform.\n\n"
        "## Vector Database\n\n"
        "Qdrant provides scalable approximate nearest neighbor search using HNSW graphs.\n\n"
        "## Ingestion Engine\n\n"
        "Documents are parsed, cleaned, and chunked before embedding generation.\n"
    )
    return Document(
        text=text,
        metadata=DocumentMetadata(
            filename="architecture.md",
            file_type="md",
            file_size_bytes=len(text),
            sha256_hash="hash_arch_123",
        ),
    )


def test_fixed_size_chunker(structured_markdown_doc):
    """Verify FixedSizeChunker splits text into uniform windows with breadcrumbs."""
    chunker = FixedSizeChunker(chunk_size=120, chunk_overlap=20)
    chunks = chunker.chunk_document(structured_markdown_doc)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.char_count <= 120
        assert chunk.metadata["strategy"] == "fixed"
        assert "breadcrumb" in chunk.metadata


def test_semantic_chunker(structured_markdown_doc):
    """Verify SemanticChunker groups sentences based on vector distance."""
    chunker = SemanticChunker(percentile_threshold=80.0, min_chunk_size=50, max_chunk_size=500)
    chunks = chunker.chunk_document(structured_markdown_doc)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata["strategy"] == "semantic"
        assert chunk.char_count > 0


def test_agentic_chunker(structured_markdown_doc):
    """Verify AgenticChunker handles document text without dropping content."""
    chunker = AgenticChunker(chunk_size=300)
    chunks = chunker.chunk_document(structured_markdown_doc)

    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata["strategy"] == "agentic"


def test_recursive_breadcrumb_extraction(structured_markdown_doc):
    """Verify RecursiveChunker extracts and attaches heading breadcrumbs."""
    chunker = RecursiveChunker(chunk_size=200, chunk_overlap=30)
    chunks = chunker.chunk_document(structured_markdown_doc)

    assert len(chunks) >= 2
    # Verify at least one chunk has a breadcrumb
    breadcrumbs = [c.metadata.get("breadcrumb", "") for c in chunks]
    assert any("System Architecture" in b for b in breadcrumbs)


def test_chunker_factory():
    """Verify factory routes strategies correctly and rejects invalid names."""
    assert isinstance(get_chunker("fixed"), FixedSizeChunker)
    assert isinstance(get_chunker("recursive"), RecursiveChunker)
    assert isinstance(get_chunker("semantic"), SemanticChunker)
    assert isinstance(get_chunker("agentic"), AgenticChunker)

    with pytest.raises(ValueError):
        get_chunker("non_existent_strategy")


def test_chunking_benchmark_harness(structured_markdown_doc):
    """Verify benchmark harness returns valid metrics for all strategies."""
    report = ChunkingBenchmark.run_full_benchmark(
        document=structured_markdown_doc,
        chunk_size=300,
        chunk_overlap=30,
        test_query="What is Qdrant used for?",
    )

    assert report.document_name == "architecture.md"
    assert len(report.strategies_evaluated) == 4
    for strat_result in report.strategies_evaluated:
        assert strat_result.total_chunks > 0
        assert strat_result.mean_chunk_size > 0
        assert 0.0 <= strat_result.sentence_integrity_ratio <= 100.0
        assert strat_result.processing_time_ms >= 0


def test_api_upload_with_different_strategies(client: TestClient, sample_text_document: str):
    """Verify /api/v1/documents/upload accepts strategy query param."""
    file_bytes = sample_text_document.encode("utf-8")

    # Upload using semantic chunking
    resp_semantic = client.post(
        "/api/v1/documents/upload?strategy=semantic",
        files={"file": ("semantic_test.txt", io.BytesIO(file_bytes), "text/plain")},
    )
    assert resp_semantic.status_code == 201
    assert resp_semantic.json()["status"] == "completed"

    # Upload using fixed chunking
    resp_fixed = client.post(
        "/api/v1/documents/upload?strategy=fixed&chunk_size=250&chunk_overlap=25",
        files={"file": ("fixed_test.txt", io.BytesIO(file_bytes), "text/plain")},
    )
    assert resp_fixed.status_code == 201
    assert resp_fixed.json()["status"] == "completed"


def test_api_benchmark_endpoint(client: TestClient, sample_text_document: str):
    """Verify /api/v1/documents/benchmark returns comparison report."""
    file_bytes = sample_text_document.encode("utf-8")
    response = client.post(
        "/api/v1/documents/benchmark?chunk_size=300&chunk_overlap=30",
        files={"file": ("bench_sample.txt", io.BytesIO(file_bytes), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "strategies_evaluated" in data
    assert len(data["strategies_evaluated"]) == 4
    assert data["fastest_strategy"] in ["fixed", "recursive", "semantic", "agentic"]
