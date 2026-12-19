# Ragvion — Production Hardening Implementation Plan

Reference Baseline: [BASELINE.md](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docs/remediation/BASELINE.md)  
Audit Reference: [RAGVION_PRODUCTION_AUDIT.md](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/RAGVION_PRODUCTION_AUDIT.md)

---

## Milestone 1 — Critical Multi-Tenant Security (`P0`)
- **Findings:** `BUG-01` (ExperimentManager cross-tenant disclosure/overwrite), `BUG-02` (Guest BM25 unauthenticated `delete_by_document`), `BUG-02B` (Unsigned `guest_session_id` impersonation).
- **Affected Modules:** `backend/app/experiments/manager.py`, `backend/app/api/v1/experiments.py`, `backend/app/db/models.py` (check/composite scoping), `backend/app/retrieval/sparse_bm25.py`, `backend/app/services/document_ingestion.py`, `backend/app/api/v1/documents.py`, `backend/app/api/v1/guest.py`, `frontend/src/lib/api.ts` (if guest cookie / CSRF headers apply).
- **Implementation Plan:**
  1. Freeze built-in experiment defaults in a read-only template dictionary; never store tenant experiments in class-level `_experiments`; require `owner_id` on `list_experiments`, `get_experiment`, `register_experiment`, `delete_experiment`, and `assign_variant` (`403`/`409` on cross-tenant ID reuse); keep DB writes strictly scoped to `ExperimentRecord.owner_id == owner_id`.
  2. Change `BM25Index.delete_by_document(document_id, user_id=...)` to enforce `user_id` ownership (`owner_id` or verified `guest_session_id`) on every deletion path; protect `PUBLIC_DEMO_USER_ID` chunks unconditionally from guest deletion.
  3. Replace raw client-trusted `guest_session_id` with server-minted HMAC-SHA256 signed guest tokens stored in `HttpOnly; SameSite=Lax` cookie (`ragvion_guest_session`) + signed token header compatibility during smooth transition, rejecting forged, malformed, or expired guest IDs (`401`/`403`) while auto-issuing fresh sessions safely for anonymous visitors.
- **Risks / Compatibility:** `test_experiments.py` creates custom experiment IDs under one user and queries them immediately — owner scoping preserves same-tenant CRUD while breaking cross-tenant leaks. All existing callers of `delete_by_document` (`documents.py`, `document_ingestion.py`, `guest.py`, `connectors.py`, tests) must be updated cleanly.

## Milestone 2 — Workspace, Authentication & Application Security (`P0`/`P1`)
- **Findings:** `BUG-08` (Workspace isolation bypass via `document_id`/`document_ids`), `BUG-09` (OAuth & frontend protocol-relative `//` open redirects), Google OAuth `email_verified` & ID-token/profile validation, Production `Settings` fail-fast validation.
- **Affected Modules:** `backend/app/retrieval/vector_qdrant.py`, `backend/app/retrieval/sparse_bm25.py`, `backend/app/api/v1/chat.py`, `backend/app/api/v1/retrieval.py`, `backend/app/api/v1/documents.py`, `backend/app/api/v1/connectors.py`, `backend/app/api/v1/auth.py`, `backend/app/core/security.py`, `backend/app/core/config.py`, `frontend/src/components/UnifiedAuthView.tsx`, `frontend/src/app/auth/callback/page.tsx`.
- **Implementation Plan:**
  1. Remove `not scoped_doc_ids` exemptions in Qdrant & BM25 `workspace_id` filters; require `chunk.metadata.get("workspace_id") == workspace_id` strictly; validate every caller-supplied `document_id`/`document_ids` against `DocumentRecord(owner_id=user.id, workspace_id=conv_ws_id, is_deleted=False, status='completed')` and verify workspace ownership in `connectors.py:530` & `documents.py`.
  2. Centralize a strict `sanitize_redirect_path()` helper in backend & frontend validating relative path (`startswith("/")`, not `//`, `/\`, control chars, or URL scheme/netloc).
  3. Enforce `profile.get("email_verified") is True` and verify OIDC ID token (`id_token` validation via `google.oauth2.id_token` when present alongside `userinfo`); do not silently merge password accounts onto unverified or mismatched subjects.
  4. Add Pydantic `@model_validator(mode="after")` on `Settings` rejecting default `JWT_SECRET_KEY`, missing distinct `DRIVE_TOKEN_ENCRYPTION_KEY`, `GOOGLE_DRIVE_MOCK_MODE=True` (unless explicitly opted), or wildcard `CORS_ORIGINS` when `APP_ENV == "production"`.

## Milestone 3 — RAG Retrieval Correctness (`P1`)
- **Findings:** `BUG-03` (`hybrid_rerank` dropping RRF/dense evidence, especially under constrained fallback scoring), `BUG-04`/`BUG-05` (`CitationExtractor` dropping `【N, page M】` / `[N, page M]`), `BUG-07` (Numeric verification `50` vs `50MB` & prompt echo false positives), `MultiQueryRetriever` unsorted/uncapped results.
- **Affected Modules:** `backend/app/retrieval/hybrid.py`, `backend/app/reranking/cross_encoder.py`, `backend/app/guardrails/citations.py`, `backend/app/guardrails/output_guard.py`, `backend/app/intelligence/multi_retrieval.py`, `backend/app/core/knowledge_mode.py`.
- **Implementation Plan:**
  1. Calibrate `hybrid_rerank` (both neural sigmoid logit normalization and `_heuristic_rerank_score` BM25/cosine-aware scoring) and fuse calibrated rerank rank with RRF anchor preservation so top high-consensus RRF chunks (`chunk 4`/`5` on live guide) cannot be buried by short heading matches; emit structured rank trace metadata (`rrf_rank`, `rerank_score`, `final_rank`).
  2. Support `[1, page 2]`, `【1, page 2】`, `【N, p. M】` alongside `[Source N]` in `citations.py`, bound all extracted citations against actual retrieved chunks & pages, and keep `hybrid_knowledge` classification accurate when citations exist.
  3. Fix `_NUMERIC_CLAIM_PATTERN` unit boundaries (`50MB`/`25GB`/`1.5x`) and whitelist query premise numbers echoed cleanly by the assistant when evaluating numeric integrity.
  4. Sort `MultiQueryRetriever.execute_multi_search` output monotonically by unified calibrated score and respect `top_k` (with balanced per-subquery quotas).

## Milestone 4 — Claim-Level Grounding & Prompt Security (`P1`)
- **Findings:** `BUG-06` (Hallucinated sentences passing `is_grounded=True` and earning `[Source 1]` badges under `allow_elaboration=True`), `BUG-13` (Zero-width `\u200b` bypass, `[INST]` indirect directive bypass, unescaped XML filenames/queries, guest follow-up `historical_citations_loaded:count=0`).
- **Affected Modules:** `backend/app/guardrails/output_guard.py`, `backend/app/guardrails/citations.py`, `backend/app/guardrails/relevance.py`, `backend/app/guardrails/input_guard.py`, `backend/app/generation/prompt_templates.py`, `backend/app/intelligence/conversation_context.py`.
- **Implementation Plan:**
  1. Implement deterministic claim-splitting + cited-passage entailment check (`CrossEncoder` / calibrated multi-token + bigram/entity entailment against *each cited chunk*, never trusting `allow_elaboration` or cosine-only shortcuts to mask unsupported claims or unverified numbers); suppress clickable `CitationItem` emission for unverified sentences.
  2. Strip Unicode format/zero-width characters (`unicodedata.category == 'Cf'`) + NFKC normalize before checking `InputGuardrail`; expand `INDIRECT_INJECTION_PATTERNS` (`[INST]`, `### System:`, etc.); XML-escape `chunk.filename` and raw query content cleanly in `prompt_templates.py`; fix guest history schema (`ChatMessage`) so previous citations persist cleanly across multi-turn guest follow-ups.

## Milestone 5 — Auth Session & Rate-Limiting Security (`P1`)
- **Findings:** `BUG-11` (Missing HSTS/CSP, missing `--proxy-headers`, process-local rate limiter), `BUG-12` (`localStorage`/`sessionStorage` JWTs, unrevoked sessions on `change_password`, missing refresh-reuse family revocation, Google Drive token returned to JS, unauthenticated `guest/evaluation/benchmark` DoS).
- **Affected Modules:** `frontend/src/lib/api.ts`, `backend/app/core/security.py`, `backend/app/api/v1/auth.py`, `backend/app/api/v1/connectors.py`, `backend/app/api/v1/guest.py`, `backend/app/db/models.py`, `Dockerfile`, `docker-compose.yml`, `nginx/default.conf.template` (and documented `Caddyfile` recommendation), `frontend/src/app/RagvionHomeClient.tsx`.
- **Implementation Plan:**
  1. Store session tokens in `HttpOnly; Secure; SameSite=Lax` cookies; add double-submit / custom-header CSRF protection for cookie-authenticated mutations; clear browser storage token usage (`ACCESS_KEY`/`REFRESH_KEY`) while preserving programmatic API Bearer auth for backend unit tests if needed cleanly behind cookie-first client requests.
  2. Add `sid` (session ID) + `iat` claim checks in `get_current_user` against `UserSession.revoked` and `User.password_changed_at`; revoke all sessions on `change_password`; detect `revoked=True` refresh replay and immediately revoke the user's session family.
  3. Avoid returning Drive OAuth bearer tokens directly in JS unless scoped/picker-required via server proxy.
  4. Add Redis-backed rate limiter (with graceful in-memory fallback when Redis is absent in tests/small dev) + Uvicorn `--proxy-headers`, HSTS & strict CSP headers, and serve static cached demo snapshots for unauthenticated `/guest/evaluation/benchmark` with strict rate limiting.

## Milestone 6 — SSE, Database Pooling & Async Reliability (`P1`)
- **Findings:** `BUG-10` (Long-held `Depends(get_db)` + nested `SessionLocal()` in SSE streams), blocking ONNX/Qdrant/`time.sleep`/SQLAlchemy in `async def` handlers, serialized `_query_embedding_lock`, missing eval SSE idle timeout.
- **Affected Modules:** `backend/app/api/v1/chat.py`, `backend/app/api/v1/guest.py`, `backend/app/api/v1/evaluation.py`, `backend/app/api/v1/documents.py`, `backend/app/api/v1/retrieval.py`, `backend/app/retrieval/hybrid.py`, `backend/app/retrieval/vector_qdrant.py`, `frontend/src/lib/api.ts`.
- **Implementation Plan:**
  1. Replace `Depends(get_db)` in SSE streaming endpoints (`chat_stream`, `stream_evaluation_run`) with short-lived `with SessionLocal()` blocks prior to and after generation.
  2. Offload blocking CPU/RPC operations (`embed_documents`, `search_with_metrics`, `process_document_lifecycle`) to `anyio.to_thread.run_sync`; use async sleep or dedicated worker thread pool instead of blocking event loops; execute ONNX `embed_query` outside `_query_embedding_lock` (deduplicate per cache key with single-flight future).
  3. Add `idleTimeoutMs` + clean polling fallback to `streamEvaluationRunSSE`.
  4. Verify locally with 25-concurrent-SSE + simultaneous ingestion load script (non-prod).

## Milestone 7 — Multi-Container State Consistency (`P1`/`P2`)
- **Findings:** Backend vs `evaluation-worker` BM25 desync, in-memory `RunControlRegistry`, unsafe `recover_stale_ingestion_jobs(startup=True)` ignoring `lease_expires_at`, swallowed Qdrant delete errors.
- **Affected Modules:** `docker-compose.yml`, `backend/app/worker.py`, `backend/app/services/ingestion_worker.py`, `backend/app/evaluation/progress.py`, `backend/app/retrieval/sparse_bm25.py`, `backend/app/retrieval/vector_qdrant.py`, `backend/app/services/document_ingestion.py`.
- **Implementation Plan:**
  1. Add optional Redis service in `docker-compose.yml` for cross-process `RunControlRegistry` pub/sub (`pause`/`cancel` wakeup) and lightweight BM25 corpus-version invalidation / Qdrant sparse/DB sync check without adding heavy external search clusters.
  2. Fix `recover_stale_ingestion_jobs(startup=True)` so it honors `lease_expires_at < now` rather than hijacking live sibling workers.
  3. Reconcile Qdrant + Postgres document deletion cleanly via durable deletion state / retry instead of swallowing Qdrant exceptions.

## Milestone 8 — Document Ingestion & PDF Reliability (`P2`)
- **Findings:** Silent partial-scan PDF page drops, missing OCR fallback, scrambled tables (PDF/DOCX), missing chunk tenant metadata inheritance, ZIP decompression bounds, JSON base64 PDF bloat, Drive trashed files remaining searchable.
- **Affected Modules:** `backend/app/ingestion/parsers.py`, `backend/app/ingestion/pipeline.py`, `backend/app/chunking/*.py`, `backend/app/services/document_preview.py`, `backend/app/api/v1/documents.py`, `backend/app/api/v1/connectors.py`.
- **Implementation Plan:**
  1. Auto-propagate `user_id`/`workspace_id` inside `BaseChunker` / `IngestionPipeline` chunks.
  2. Detect low-text/image PDF pages cleanly, support optional configurable OCR fallback, and preserve Markdown table boundaries in PDF/DOCX extraction.
  3. Enforce strict uncompressed byte budgets on ZIP/OOXML (`docx`, `xlsx`) before full expansion.
  4. Stream binary PDFs via `/documents/{id}/preview/file` (`FileResponse` / `StreamingResponse` with range support) instead of base64 JSON; purge Qdrant/BM25/SQL chunks when remote Drive files are trashed/deleted.

## Milestone 9 — Evaluation, Observability, Database Migrations & Frontend Resilience (`P2`)
- **Findings:** Heuristic vs. RAGAS metric clarity, atomic claim faithfulness, eval quota contention with live chat (`groq_client.py`), unbounded trace caches (`langfuse.py`, `_impressions`), runtime `init_db()` DDL mutations, missing DB FKs, zero React Error Boundaries & UX polish items.
- **Affected Modules:** `backend/app/evaluation/metrics.py`, `backend/app/evaluation/dataset.py`, `backend/app/generation/groq_client.py`, `backend/app/observability/langfuse.py`, `backend/app/db/database.py`, `backend/app/db/models.py`, `backend/alembic/versions/`, `frontend/src/app/error.tsx`, `frontend/src/components/`.
- **Implementation Plan:**
  1. Decouple evaluation LLM concurrency/cooldown from interactive user chat (`GroqLLMClient` workload isolation); implement claim-level faithfulness decomposition & 100+ question golden benchmark suite.
  2. Bound telemetry maps with LRU/TTL eviction cleanly; remove runtime `ALTER TABLE` from `create_app()`, verify Alembic parity, and add missing foreign keys via reversible Alembic migration with rollback steps.
  3. Add React `error.tsx`, `global-error.tsx`, scoped component boundaries (`MarkdownRenderer`, `DocumentPreviewModal`, `TelemetryView`), and targeted UI/UX refinements (mode-mismatch chip, hover citation popover + PDF deep-link, chunk inspector, desktop jump-to-present, accessibility labels).

## Milestone 10 — Final End-to-End Regression & Readiness Sign-Off
- Run complete security, RAG quality, load/concurrency, multi-worker sync, and frontend regression suites.
- Produce `SECURITY_TEST_RESULTS.md`, `RAG_REGRESSION_RESULTS.md`, `PERFORMANCE_RESULTS.md`, and `FINAL_PRODUCTION_READINESS.md` with explicit PASS/FAIL gates against all 15 Final Acceptance Criteria.
