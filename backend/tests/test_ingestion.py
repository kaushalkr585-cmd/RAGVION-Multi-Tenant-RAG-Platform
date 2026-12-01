"""Integration Tests for Document Ingestion and Vector Indexing."""

import io
import pytest
from fastapi.testclient import TestClient


def test_upload_text_file(client: TestClient, sample_text_document: str):
    """Verify uploading a .txt file triggers extraction, chunking, and Qdrant indexing."""
    file_bytes = sample_text_document.encode("utf-8")
    
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("rag_overview.txt", io.BytesIO(file_bytes), "text/plain")},
    )
    
    assert response.status_code == 201
    data = response.json()
    assert data["filename"] == "rag_overview.txt"
    assert data["total_chunks"] > 0
    assert data["total_characters"] > 0
    assert data["duration_ms"] >= 0
    assert data["status"] == "completed"
    assert "document_id" in data


def test_upload_empty_file_rejected(client: TestClient):
    """Verify uploading an empty 0-byte file returns 400 Bad Request."""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.txt", io.BytesIO(b""), "text/plain")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_unsupported_file_extension(client: TestClient):
    """Verify uploading an unsupported file format (.exe, .csv) returns 400 error."""
    response = client.post(
        "/api/v1/documents/upload",
        files={"file": ("malicious.exe", io.BytesIO(b"MZ\x90\x00"), "application/octet-stream")},
    )
    assert response.status_code == 400
    detail = response.json().get("detail", "")
    assert "unsupported" in detail.lower()


def test_document_stats_after_upload(client: TestClient, sample_text_document: str):
    """Verify stats endpoint reflects newly indexed chunks."""
    file_bytes = sample_text_document.encode("utf-8")
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("stats_test.txt", io.BytesIO(file_bytes), "text/plain")},
    )
    
    stats_response = client.get("/api/v1/documents/stats")
    assert stats_response.status_code == 200
    stats = stats_response.json()
    assert stats["total_indexed_chunks"] > 0
