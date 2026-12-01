# API Documentation — Version 1 (`/api/v1`)

The Production RAG backend exposes a REST and Server-Sent Events (SSE) API built with FastAPI.

Interactive Swagger UI documentation is available at `http://localhost:8000/docs` and ReDoc at `http://localhost:8000/redoc`.

---

## 1. Health & Liveness Probes

### `GET /api/v1/health`
Checks backend liveness, vector database connection, and model readiness.

**Response `200 OK`**:
```json
{
  "status": "healthy",
  "app_name": "Production RAG API",
  "environment": "development",
  "groq_configured": true,
  "groq_model": "llama-3.3-70b-versatile",
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "vector_store_type": "qdrant",
  "total_indexed_chunks": 42
}
```

---

## 2. Document Management

### `POST /api/v1/documents/upload`
Uploads a document (`.pdf`, `.docx`, `.txt`, `.md`), sanitizes text, segments it into recursive chunks, generates 384-dimensional dense vectors using BGE-small, and indexes points into Qdrant.

- **Content-Type**: `multipart/form-data`
- **Body**: `file: UploadFile` (Max size: 10 MB)

**Response `201 Created`**:
```json
{
  "document_id": "8d3e23c1-b0e9-4e78-8547-0744e45d1f89",
  "filename": "quarterly_financials.pdf",
  "total_chunks": 18,
  "total_characters": 8450,
  "duration_ms": 142.35,
  "status": "INDEXED"
}
```

**Errors**:
- `400 Bad Request`: Empty file or unsupported format.
- `413 Request Entity Too Large`: File exceeds 10 MB.
- `422 Unprocessable Entity`: No text could be parsed from the file.

### `GET /api/v1/documents/stats`
Returns vector collection statistics and count of active indexed chunks.

**Response `200 OK`**:
```json
{
  "collection_name": "production_rag_docs",
  "total_indexed_chunks": 18
}
```

---

## 3. Question Answering & Retrieval

### `POST /api/v1/chat/completions`
Standard non-streaming question-answering endpoint. Embeds query, executes Cosine ANN search against Qdrant, packs retrieved context passages, and generates a grounded response via Groq LPU.

- **Content-Type**: `application/json`
- **Request Body**:
```json
{
  "message": "What were the primary revenue drivers discussed in the report?",
  "conversation_id": "optional-uuid",
  "top_k": 4,
  "document_id": null
}
```

**Response `200 OK`**:
```json
{
  "answer": "According to the financial report, primary revenue drivers were enterprise subscriptions and cloud services [Source 1, Page 2].",
  "conversation_id": "session_abc123",
  "sources": [
    {
      "chunk_id": "b3e94...",
      "document_id": "8d3e2...",
      "text": "Enterprise subscriptions surged 28% year-over-year...",
      "score": 0.8842,
      "filename": "quarterly_financials.pdf",
      "page_number": 2,
      "chunk_index": 3
    }
  ],
  "model": "llama-3.3-70b-versatile",
  "retrieval_count": 4,
  "execution_time_ms": 284.15
}
```

### `POST /api/v1/chat/stream`
Real-time streaming question-answering endpoint via Server-Sent Events (SSE). Emits token deltas at 300–500 tokens/sec, followed by structured source citations and a completion event.

- **Content-Type**: `application/json`
- **Response `Content-Type`**: `text/event-stream`

**SSE Event Protocol**:
```http
event: token
data: {"delta": "Enterprise "}

event: token
data: {"delta": "subscriptions "}

event: sources
data: {"sources": [{"chunk_id": "...", "filename": "report.pdf", "page_number": 2, "score": 0.88}]}

event: done
data: {}
```
