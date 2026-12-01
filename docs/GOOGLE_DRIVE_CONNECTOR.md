# Google Drive Cloud Connector (Milestone 5B)

## Overview
The **Google Drive Cloud Connector** enables the RAG pipeline to discover, inspect, and import external documents directly from Google Drive without manual file saving to local disk.

It bridges cloud storage into the unified RAG ingestion pipeline:
```
Google Drive (Remote)
      │
      ▼ (Streamed In-Memory Bytes)
IngestionPipeline (Validation -> SHA-256 Deduplication -> Format Parser -> TextCleaner)
      │
      ▼
Configurable Chunker (Recursive, Semantic, Fixed, Agentic)
      │
      ▼
FastEmbed BGE Embedding (~90MB RAM)
      │
      ├──> Qdrant Vector DB (HNSW Index + user_id Payload Filtering)
      └──> BM25 Okapi Lexical Index (In-memory + user_id Isolation)
```

---

## Key Features

1. **Streamed In-Memory Intake**:
   - Downloads binary streams directly into RAM (`io.BytesIO`), completely bypassing temporary plaintext files on disk for enhanced security and zero disk overhead.
2. **Dual Operation Mode (Free Tier & Offline Friendly)**:
   - **Production Mode**: Uses Google Cloud Service Account credentials (`GOOGLE_DRIVE_SERVICE_ACCOUNT_INFO`) or OAuth to query Google Drive v3 REST API.
   - **Mock Mode**: Automatically active when credentials are unset or `GOOGLE_DRIVE_MOCK_MODE=True`, allowing 100% offline development, testing, and continuous integration without Google API keys.
3. **Multi-Tenant Document Access Isolation**:
   - Files imported from Google Drive strictly record the importing `user_id` (via query param or `X-User-Id` header).
   - Unauthorized users querying the RAG pipeline are barred from accessing or seeing citations to documents imported by other users.
4. **Supported Format Detection**:
   - Flags unsupported file types (e.g. `.bin`, `.exe`) in the folder view while natively ingesting `.pdf`, `.docx`, `.txt`, and `.md`. Native Google Docs are automatically exported as formatted documents on download.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/connectors/gdrive/status` | Inspect connector readiness, mock mode, and default folder |
| `GET` | `/api/v1/connectors/gdrive/files` | List files in Google Drive folder with support metadata |
| `POST` | `/api/v1/connectors/gdrive/import` | Download and index a single document into RAG |
| `POST` | `/api/v1/connectors/gdrive/batch-import` | Batch import multiple files or an entire folder |

---

## Verification & Testing
- Unit & integration tests: [backend/tests/test_connectors_google_drive.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/backend/tests/test_connectors_google_drive.py)
- Standalone CLI demo: [scripts/run_gdrive_connector_demo.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/scripts/run_gdrive_connector_demo.py)
- Test count: **70 of 70 tests passing** across the entire project.
