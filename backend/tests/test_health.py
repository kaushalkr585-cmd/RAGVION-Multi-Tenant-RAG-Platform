"""Integration Tests for API Health & Root Endpoints."""

import pytest
from fastapi.testclient import TestClient


def test_root_endpoint(client: TestClient):
    """Verify root GET / returns 200 OK and service metadata."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "operational"
    assert data["version"] == "1.0.0"
    assert data["docs"] == "/docs"


def test_health_check_endpoint(client: TestClient):
    """Verify /api/v1/health returns 200 OK with vector store metrics."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "environment" in data
    assert "groq_configured" in data
    assert "embedding_model" in data
    assert "total_indexed_chunks" in data
