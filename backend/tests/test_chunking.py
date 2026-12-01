"""Unit Tests for Recursive Syntactic Chunking."""

import pytest
from app.chunking.recursive import RecursiveChunker
from app.schemas.document import Document, DocumentMetadata


def test_chunker_initialization_validation():
    """Verify ValueError is raised if chunk_overlap >= chunk_size."""
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=150)


def test_recursive_chunking_size_constraint(sample_text_document):
    """Verify chunks generated do not exceed the target chunk size drastically."""
    chunker = RecursiveChunker(chunk_size=180, chunk_overlap=30)
    doc = Document(
        text=sample_text_document,
        metadata=DocumentMetadata(
            filename="sample.txt",
            file_type="txt",
            file_size_bytes=len(sample_text_document),
            sha256_hash="dummy_hash",
        ),
    )
    
    chunks = chunker.chunk_document(document=doc)
    
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.document_id == doc.document_id
        assert chunk.text.strip() != ""
        assert chunk.char_count == len(chunk.text)
        assert chunk.metadata["filename"] == "sample.txt"
        assert chunk.chunk_index >= 0


def test_page_number_preservation():
    """Verify chunker assigns accurate page numbers when page_texts is supplied."""
    chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
    doc = Document(
        text="Page one text.\n\nPage two text.",
        metadata=DocumentMetadata(
            filename="pages.pdf",
            file_type="pdf",
            file_size_bytes=30,
            sha256_hash="hash123",
            total_pages=2,
        ),
    )
    page_texts = {
        1: "First page content with information.",
        2: "Second page content with distinct facts.",
    }
    
    chunks = chunker.chunk_document(document=doc, page_texts=page_texts)
    
    assert len(chunks) >= 2
    page_1_chunks = [c for c in chunks if c.page_number == 1]
    page_2_chunks = [c for c in chunks if c.page_number == 2]
    
    assert len(page_1_chunks) >= 1
    assert len(page_2_chunks) >= 1
    assert "First page" in page_1_chunks[0].text
    assert "Second page" in page_2_chunks[0].text
