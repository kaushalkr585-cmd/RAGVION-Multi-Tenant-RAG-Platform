# Ragvion Concurrency, Pooling, SSE & Consistency Results (Milestone 10)

**Verification Date:** 2026-12-17  
**Environment Note:** Executed locally against isolated FastAPI TestClient / asyncio load harnesses with SQLite QueuePool / WAL & in-memory Qdrant + Mock/Test doubles per non-destructive execution rules (never executed against live production).

---

## 1. SSE Concurrency, Database Pooling & Event-Loop Reliability (`BUG-10`)

Verified in `backend/tests/test_milestone6_concurrency_and_sse.py` (+ full suite run **`327 passed`**):

| Test Scenario | Concurrency / Load Profile | Observed Outcome | Status |
|---|---|---|---|
| **Concurrent Chat & Eval SSE Streams + Simultaneous Ingestion** | **25** concurrent `chat/stream` SSE connections + **3** concurrent `evaluation/runs/{id}/stream` SSE connections + **3** concurrent document uploads + **3** evaluation status reads | Zero `QueuePool` timeouts, zero open-session leaks across DB sessions, all HTTP responses `200`/`201`, SSE event streams delivered cleanly | **PASS** |
| **Long-Lived SSE DB Connection Release** | Inspection of `chat_stream` and `stream_evaluation_run` execution | Neither SSE handler holds `Depends(get_db)` across generator lifetime; DB prefetch & post-stream persistence use short-lived `SessionLocal()` blocks outside async yields | **PASS** |
| **Event-Loop Non-Blocking Verification** | `embed_query` single-flight execution outside `_query_embedding_lock`, worker-thread offloading via `anyio.to_thread.run_sync` for document upload/rechunk/retry/benchmark | Concurrent requests progress without global embedding lock starvation | **PASS** |
| **SSE Idle Timeout & Disconnect Cancellation** | Backend `_iter_with_idle_timeout` (`60s` chat / `300s` eval), frontend `streamEvaluationRunSSE` `45s` idle watchdog -> automatic fallback to `fetchEvaluationRun` polling | Stalled streams emit clean timeout/error or hand off to polling cleanly; client cancellation aborts cleanly without hung workers | **PASS** |

---

## 2. Multi-Container Consistency & Ingestion Worker Reliability (`M7` + `M8`)

Verified in `backend/tests/test_milestone7_state_consistency.py`, `backend/tests/test_async_upload_and_ingestion_worker.py`, `backend/tests/test_evaluation_pause_resume_reliability.py`, and `backend/tests/test_milestone8_ingestion_and_preview.py`:

| Subsystem | Fault / Race Condition Tested | Observed Behavior After Fix | Status |
|---|---|---|---|
| **Cross-Process BM25 Index** (`SPLIT-BRAIN`) | Worker container ingests document chunks to DB/Qdrant while separate backend replica serves search | Backend `BM25Index._maybe_sync_from_db()` checks lightweight persisted chunk count/max-ID fingerprint and hydrates new chunks without requiring Redis/OpenSearch | **PASS** |
| **Cross-Process Eval Pause / Cancel** | API container issues pause/cancel while separate `app.worker` container executes evaluation | `RunControlRegistry.is_cancelled` / `is_pause_requested` synchronize state from PostgreSQL/SQLite transitions cleanly across processes | **PASS** |
| **Worker Startup Lease Safety** | Sibling worker restarts (`startup=True`) while healthy worker holds active `lease_expires_at` in the future | Startup recovery skips active unexpired leases and re-queues only genuinely expired leases (`lease_expires_at < now`) | **PASS** |
| **Strict Purge Consistency & Drive Trash Sync** | Document deletion / Drive trashed file sync when Qdrant or BM25 delete fails | `purge_document_vectors_and_chunks(..., strict=True)` surfaces purge failures instead of swallowing errors and leaving orphaned chunks; Google Drive sync deletes trashed remote docs cleanly from SQL/Qdrant/BM25 | **PASS** |
| **Document Parsing, Preview Streaming & Observability Memory** | Normal PDF (no OCR), scanned PDF, 5-page partially scanned PDF (OCR only on page 3), bordered PDF tables, DOCX reading order + merged cells, ~2MB+ multi-page PDF, 1028:1 OOXML ZIP bomb, path-traversal ZIP, `/preview` binary streaming (no `pdf_base64` bloat), bounded LRU+TTL telemetry cache (`LANGFUSE_MAX_MEMORY_TRACES`, `_RUN_MUTATION_LOCKS`) | All parser edge cases pass cleanly; PDF `/preview` returns `stream_binary: True` metadata and `/content` streams raw `application/pdf`; memory trace & run-lock registries stay strictly bounded under sustained loops | **PASS** |

---

## 3. Retrieval Latency Summary (120-Question Golden Benchmark)

Measured on local Python 3.12 runtime (`cross-encoder/ms-marco-MiniLM-L-6-v2` + `BAAI/bge-small-en-v1.5` + `:memory:` Qdrant):
- `bm25`: **0.67 ms** avg/query
- `hybrid`: **3.05 ms** avg/query (cached ONNX embedding)
- `dense`: **224.98 ms** avg/query
- `hybrid_rerank`: **240.81 ms** avg/query (**MRR 0.9954**, **Recall@4 0.9969**)
