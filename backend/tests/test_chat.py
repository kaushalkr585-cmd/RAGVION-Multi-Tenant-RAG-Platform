"""Integration Tests for Question-Answering and Retrieval Endpoints."""

import io
import pytest
from fastapi.testclient import TestClient


def test_chat_completions_with_indexed_document(client: TestClient, sample_text_document: str):
    """Verify querying an indexed document retrieves relevant chunks and returns an answer."""
    # 1. Ingest document first
    file_bytes = sample_text_document.encode("utf-8")
    upload_resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("knowledge.txt", io.BytesIO(file_bytes), "text/plain")},
    )
    assert upload_resp.status_code == 201

    # 2. Query against indexed document
    chat_resp = client.post(
        "/api/v1/chat/completions",
        json={
            "message": "What is the difference between RAG and fine-tuning?",
            "top_k": 3,
        },
    )
    
    assert chat_resp.status_code == 200
    data = chat_resp.json()
    assert "answer" in data
    assert len(data["answer"]) > 0
    assert "sources" in data
    assert len(data["sources"]) > 0
    assert data["model"] is not None
    assert data["execution_time_ms"] > 0
    
    # Check that retrieved sources contain relevant keywords
    source_texts = " ".join([s["text"] for s in data["sources"]])
    assert "fine-tuning" in source_texts.lower() or "weights" in source_texts.lower()


def test_chat_stream_endpoint(client: TestClient, sample_text_document: str):
    """Verify Server-Sent Events (SSE) streaming endpoint yields token events."""
    # 1. Ingest document
    file_bytes = sample_text_document.encode("utf-8")
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("stream_doc.txt", io.BytesIO(file_bytes), "text/plain")},
    )

    # 2. Stream query
    response = client.post(
        "/api/v1/chat/stream",
        json={"message": "Explain hybrid retrieval and BM25", "top_k": 2},
    )
    
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    
    # Read streamed text lines
    content = response.text
    assert "event: token" in content
    assert "event: sources" in content
    assert "event: done" in content
