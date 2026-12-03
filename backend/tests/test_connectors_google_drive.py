"""Unit and Integration Tests for Google Drive Connector (Milestone 5B).

Verifies:
1. Google Drive client discovery, metadata extraction, and supported extensions.
2. Binary file streaming and error handling on nonexistent files.
3. `/api/v1/connectors/gdrive/status` endpoint inspection.
4. `/api/v1/connectors/gdrive/files` directory discovery.
5. `/api/v1/connectors/gdrive/import` manual file download and RAG indexing.
6. End-to-end question answering on imported Google Drive documents (e.g. astronomy.pdf)
   verifying citations, relevance gating, and multi-tenant isolation.
7. Batch import functionality across multiple files.
"""

import pytest
from fastapi.testclient import TestClient

from app.connectors.google_drive import GoogleDriveClient, GoogleDriveConnectorError
from app.main import create_app


@pytest.fixture
def test_client() -> TestClient:
    from tests.helpers import register_and_login

    app = create_app()
    client = TestClient(app)
    _, headers = register_and_login(client)
    client.headers.update(headers)
    return client


@pytest.fixture
def gdrive_client() -> GoogleDriveClient:
    return GoogleDriveClient(mock_mode=True)


def test_google_drive_client_list_files(gdrive_client: GoogleDriveClient) -> None:
    """Verify discovery of files in Google Drive repository."""
    files = gdrive_client.list_files()
    assert len(files) >= 3

    filenames = [f.name for f in files]
    assert "astronomy.pdf" in filenames
    assert "quantum_computing.md" in filenames
    assert "telescope_firmware.bin" in filenames

    # Check supported flag
    bin_file = next(f for f in files if f.name == "telescope_firmware.bin")
    assert bin_file.is_supported is False

    pdf_file = next(f for f in files if f.name == "astronomy.pdf")
    assert pdf_file.is_supported is True


def test_google_drive_client_download(gdrive_client: GoogleDriveClient) -> None:
    """Verify downloading binary payloads from Google Drive."""
    filename, content = gdrive_client.download_file("gdrive-astronomy-101")
    assert filename == "astronomy.pdf"
    assert len(content) > 0
    assert content.startswith(b"%PDF")

    # Test nonexistent file exception
    with pytest.raises(GoogleDriveConnectorError):
        gdrive_client.download_file("nonexistent-file-id")


def test_connector_status_endpoint(test_client: TestClient) -> None:
    """Test GET /api/v1/connectors/gdrive/status."""
    response = test_client.get("/api/v1/connectors/gdrive/status")
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "google_drive"
    assert "mock_mode" in data
    assert data["status"] == "ready"


def test_list_drive_files_endpoint(test_client: TestClient) -> None:
    """Test GET /api/v1/connectors/gdrive/files."""
    response = test_client.get("/api/v1/connectors/gdrive/files")
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] >= 3
    assert any(f["id"] == "gdrive-astronomy-101" for f in data["files"])


def test_manual_import_and_query_flow(test_client: TestClient) -> None:
    """Test importing astronomy.pdf from Google Drive and querying it with LangGraph RAG."""
    from tests.helpers import register_and_login

    _, owner_headers = register_and_login(test_client, name="Astro Owner")
    _, stranger_headers = register_and_login(test_client, name="Stranger Tenant")

    import_payload = {
        "file_id": "gdrive-astronomy-101",
        "strategy": "recursive",
        "chunk_size": 300,
        "chunk_overlap": 30,
    }
    import_resp = test_client.post(
        "/api/v1/connectors/gdrive/import",
        json=import_payload,
        headers=owner_headers,
    )
    assert import_resp.status_code == 200
    data = import_resp.json()
    assert data["status"] == "success"
    assert data["filename"] == "astronomy.pdf"
    assert data["ingestion"]["total_chunks"] >= 2
    assert data["ingestion"]["status"] == "completed"

    # Step 2: Query the imported document via chat completion
    chat_payload = {
        "message": "What is an event horizon and what is Jupiter known for?",
        "strategy": "hybrid",
        "top_k": 3,
    }
    chat_resp = test_client.post(
        "/api/v1/chat/completions",
        json=chat_payload,
        headers=owner_headers,
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    assert chat_data["guardrails"]["unsupported_question"] is False
    assert len(chat_data["sources"]) > 0
    assert any(s["filename"] == "astronomy.pdf" for s in chat_data["sources"])
    assert any(c["filename"] == "astronomy.pdf" for c in chat_data["citations"])

    # Step 3: Multi-tenant verification (another user gets general chat, never this document)
    diff_resp = test_client.post(
        "/api/v1/chat/completions",
        json=chat_payload,
        headers=stranger_headers,
    )
    assert diff_resp.status_code == 200
    diff_data = diff_resp.json()
    assert len(diff_data["sources"]) == 0
    assert diff_data["citations"] == []
    assert diff_data["conversation_mode"] == "general_chat"
    assert diff_data["guardrails"]["unsupported_question"] is False


def test_batch_import_endpoint(test_client: TestClient) -> None:
    """Test importing multiple files in batch from Google Drive."""
    batch_payload = {
        "file_ids": ["gdrive-astronomy-101", "gdrive-quantum-202"],
        "strategy": "recursive",
        "user_id": "batch_user",
    }
    resp = test_client.post("/api/v1/connectors/gdrive/batch-import", json=batch_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requested"] == 2
    assert data["successful_imports"] == 2
    assert data["failed_imports"] == 0
    assert data["total_chunks_created"] >= 2
    assert len(data["results"]) == 2
