# Ragvion Remediation Baseline (Milestone 0)

**Generated:** 2026-12-17  
**Audited Live URL:** https://ragvion.in/  
**GitHub Repository:** `https://github.com/kaushalkr585-cmd/RAGVION-Multi-Tenant-RAG-Platform`  
**Audit Reference:** [RAGVION_PRODUCTION_AUDIT.md](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/RAGVION_PRODUCTION_AUDIT.md)

---

## 1. Git & Workspace State Verification

- **GitHub HEAD Verified:** `cfb41e8` (`2026-12-17T13:55:59Z`, `"Update Ragvion"`). Previous recent commits: `89a5da1` (`2026-12-16`), `3b2e0ce` (`2026-12-15`).
- **Local `.git` Repository State:**
  - `.git/HEAD` points to `ref: refs/heads/main` (unborn branch: `fatal: your current branch 'main' does not have any commits yet`).
  - `.git/config` has no configured `origin` remote (`git remote -v` returns empty).
- **Local vs. GitHub `cfb41e8` Tree Comparison (1,953 tracked blobs):**
  - `DIFF_FROM_GH_HEAD`: **0 files differ** between overlapping paths in the local workspace and GitHub `cfb41e8`.
  - **5 files present in GitHub `cfb41e8` and absent in this local directory:**
    - `Caddyfile`
    - `docker-compose.aws.yml`
    - `frontend/src/app/[[...path]]/page.tsx` (local uses `frontend/src/app/(workspace)/page.tsx`, `c/[id]/page.tsx`, `/eval/page.tsx`, `/traces/page.tsx`)
    - `backend/rag_app.db-shm`, `backend/rag_app.db-wal`
  - **Local-only / uncommitted workspace artifacts to preserve untouched:**
    - `RAGVION_PRODUCTION_AUDIT.md` (created during pre-remediation audit)
    - `.env`, `backend/.env`, `frontend/.env.local` (ignored)
    - `.venv/`, `.ruff_cache/`, `node_modules/`
    - `rag_app.db`, `rag_app.db-shm`, `rag_app.db-wal`
    - `Elite_Agentic_AI_Roadmap_2026_2027.pdf`, `Production_RAG_Phase_0_Architecture.pdf`, `start_ragvion.bat` (listed in `.gitignore`)
    - `.agents/skills/...`, `backend/app/intelligence/response_normalizer.py`, `backend/app/evaluation/response_quality*.py`, etc. (note: the response-intelligence/normalizer modules were already pushed to `cfb41e8`; audit docs and local DB/PDFs are local-only).

---

## 2. Existing Test Suite Baseline Results

### Backend (`pytest`)
- **Total test files:** 45 test modules in `backend/tests/` (`278` collected tests).
- **Run 1 — Without prior cleanup of `%TEMP%/ragvion_pytest_suite.db` + concurrent host load (`task-14494`):**
  - Result: **`7 failed, 271 passed, 2 warnings` in `315.65s`**
  - Baseline Failures Observed:
    1. `tests/test_auth.py::test_register_login_verify_refresh_reset_and_logout` (`409 Conflict` from pre-existing rows in stale `ragvion_pytest_suite.db`)
    2. `tests/test_evaluation_pause_resume_reliability.py::test_a_and_c_80_cases_pause_at_60_refresh_and_resume_to_80` (`TimeoutError` waiting 15s for `hit_60.wait()` under concurrent CPU contention)
    3. `tests/test_feedback.py::test_anonymous_feedback_persists_without_user_identity` (`scheduled == []` / leftover DB state)
    4. `tests/test_feedback.py::test_missing_resend_configuration_marks_email_failed_safely` (`UNIQUE constraint failed: response_feedback.response_id, submitter_key`)
    5. `tests/test_feedback.py::test_resend_failure_does_not_change_saved_feedback` (`UNIQUE constraint failed: response_feedback.response_id, submitter_key`)
    6. `tests/test_feedback.py::test_resend_retries_retryable_failures_then_sends` (`UNIQUE constraint failed`)
    7. `tests/test_hybrid_suggestions.py::test_authenticated_document_suggestions_lifecycle_and_caching` (`UNIQUE constraint failed: documents.id` `'doc-processing-only'`)
- **Root Cause of Run-1 Flakiness:** `backend/tests/conftest.py:16-21` uses a fixed temp path `ragvion_pytest_suite.db` and silently catches `OSError` on `unlink()`. Whenever an open handle or WAL lock prevents cleanup, old SQLite state contaminates the next test session.
- **Run 2 — Targeted 4 failed files after cleaning `%TEMP%/ragvion_pytest_suite.db*` (`task-14526`):**
  - Result: **`36 passed, 1 warning` in `43.63s`**.
- **Run 3 — Clean full backend suite after deleting `%TEMP%/ragvion_pytest_suite.db*` (`task-14530`):**
  - Result: **`278 passed, 2 warnings` in `229.35s` (`0:03:49`)**.
  - Warnings: Qdrant `:memory:` payload-index notice (`vector_qdrant.py:301`) and Starlette `HTTP_422_UNPROCESSABLE_ENTITY` deprecation warning (`fastapi/routing.py:372`).

### Frontend (`tsc`, `eslint`, `node --test`)
- **TypeScript (`node node_modules/typescript/bin/tsc --noEmit --pretty false`):** `0 errors`
- **ESLint (`node node_modules/eslint/bin/eslint.js src`):** `0 errors, 4 warnings` (pre-existing Google font warnings in `frontend/src/app/layout.tsx:26,30` and `<img>` LCP warning in `frontend/src/components/SettingsView.tsx:547`)
- **Unit Tests (`node --test frontend/scripts/*.test.mjs`, 12 test files):** **`74 passed, 0 failed`** (`4.92s`).
- **Baseline Test Note:** Notice `frontend/package.json` `"scripts"` lists 10 explicit `test:*` scripts and does **not** include `test:knowledge-mode` or `test:markdown-renderer` individually; running `scripts/*.test.mjs` covers all 12 scripts (`74` assertions).

---

## 3. Alembic Migration & Database Baseline State

- **Alembic Head (`backend/alembic/versions/`):**
  - Head revision: `20261214_trace_log_metadata` (mergepoint of `20261214_document_ingestion_jobs` and `20261212_eval_lifecycle_audit`).
  - Pre-existing migration chain (`11` version scripts from `5fca68779f82_initial_schema.py` through `20261214_trace_log_metadata.py`).
- **Local SQLite (`rag_app.db`) State:**
  - `python -m alembic current` reports **`9c47b121d988`** (behind `head`), even though columns like `knowledge_mode`, `evaluation_cases`, and `trace_logs.metadata_json` exist via `init_db()`'s raw `ALTER TABLE` runtime fallback (`backend/app/db/database.py:65-178`).
  - Dual schema management (`alembic upgrade head` in Compose vs. runtime `init_db()` DDL in `create_app()`) is an identified baseline drift risk targeted in Milestone 9.

---

## 4. Infrastructure, Docker & Worker Architecture Observations

Two distinct deployment stacks operate across this codebase:

1. **Standard Docker Compose Stack ([docker-compose.yml](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docker-compose.yml), [docker-compose.prod.yml](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docker-compose.prod.yml)):**
   - Services: `postgres:16.16`, `qdrant:v1.20.2`, `db-migrate`, `backend` (`INGESTION_EMBEDDED_WORKER=false`, `EVALUATION_EMBEDDED_WORKER=false`), `evaluation-worker` (`python -m app.worker`), `frontend`, `nginx:1.31.10`.
   - Shared persistent storage: `backend` and `evaluation-worker` share `postgres`, `qdrant`, `ragvion_storage`, and `ragvion_model_cache`.
   - **Critical split-brain:** There is **no Redis service** in Compose today; `BM25Index`, `RunControlRegistry`, `ExperimentManager._experiments`, and `InMemoryRateLimiter` are isolated per container process.
2. **AWS Live Stack (`docker-compose.aws.yml` + `Caddyfile` verified on GitHub `cfb41e8`):**
   - Services: `db-migrate`, single `backend` container (`mem_limit: 1100m`, `cpus: 1.5`), `frontend` (`mem_limit: 384m`), `caddy:2-alpine` (`80`/`443`). Uses external managed PostgreSQL and remote Qdrant Cloud, with embedded workers active inside `backend`.
   - **Key Production Discovery:** `docker-compose.aws.yml` defaults **`RERANKER_FORCE_FALLBACK=${RERANKER_FORCE_FALLBACK:-true}`** to fit inside the `1100m` RAM ceiling! That activates `CrossEncoderReranker._heuristic_rerank_score` (raw token overlap normalized by `sqrt(len + 1)`) in live production, directly explaining why live `https://ragvion.in/` emitted `[0.809, 0.5714, ...]` scores and dropped chunks `[4, 5]` under `hybrid_rerank`.
3. **Proxy Headers Gap (`Dockerfile:67`):** `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --timeout-graceful-shutdown 30` omits `--proxy-headers`, so `request.client.host` sees only the Caddy/Nginx container IP.

---

## 5. Relevant Dependencies

- **Backend (`backend/requirements.txt`):** `fastapi==0.162.0`, `SQLAlchemy==2.0.48`, `alembic==1.18.4`, `pydantic==2.12.5`, `pydantic-settings==2.14.2`, `qdrant-client==1.20.0`, `fastembed==0.9.1`, `rank-bm25==0.2.2`, `sentence-transformers==6.0.0`, `groq==0.37.1`, `langgraph==1.2.11`, `PyJWT==2.15.0`, `bcrypt==5.0.0`, `cryptography==50.0.0`, `pypdf==6.21.4`, `python-docx==1.2.0`, `openpyxl==3.1.5`. *(Notably absent: `ragas`, `redis`, and PDF OCR/table packages.)*
- **Frontend (`frontend/package.json`):** `next==15.5.29`, `react==18.3.1`, `pdfjs-dist==6.5.438`, `react-markdown==10.1.0`, `katex==0.19.1`, `tailwindcss==3.4.15`, `typescript==5.6.3`. *(No Playwright or Error Boundary package currently configured.)*

---

## 6. Key Implementation Risks & Constraints

1. **Dual-Deployment Constraint:** Fixes for M5/M7 (Redis rate-limiting / shared BM25 / remote job pub-sub) MUST degrade cleanly when Redis is omitted in low-memory single-container deployments like `docker-compose.aws.yml` (`1100m` RAM) or tests (`APP_ENV=testing`), while enabling full multi-worker/multi-container safety when `REDIS_URL` is configured.
2. **Test Suite DB Isolation:** Before relying on CI/regression runs, `backend/tests/conftest.py` should avoid colliding on locked temp SQLite WAL files across runs while preserving existing 278 test contracts.
3. **Auth Cookie Migration (Milestone 5):** `backend/tests/test_auth.py`, `test_multitenancy_security.py`, and API callers pass `Authorization: Bearer <token>`; transitioning frontend browser sessions to strict `HttpOnly` cookies + CSRF protection must preserve automated test compatibility unless explicitly updated across all test suites.
4. **Live Retrieval Footprint:** With `RERANKER_FORCE_FALLBACK=true` in constrained prod environments, `BUG-03` must improve both neural reranking blending *and* the heuristic fallback path so low-memory deployments no longer drop RRF top-ranked technical passages.

---

## 7. Recommended Execution Order

1. **Milestone 1 (`P0` Multi-Tenant Security):** `BUG-01`, `BUG-02`, `BUG-02B` (immediate blocker fixes; zero infra migration needed).
2. **Milestone 2 (`P0/P1` Workspace, Auth & Config Security):** `BUG-08`, `BUG-09`, OAuth `email_verified` & ID token checks, production `Settings` validation.
3. **Milestone 3 (`P1` RAG Retrieval Correctness):** `BUG-03`, `BUG-04`/`BUG-05`, `BUG-07`, `MultiQueryRetriever` sorting/cap.
4. **Milestone 4 (`P1` Claim-Level Grounding & Prompt Injection):** `BUG-06`, `BUG-13`.
5. **Milestone 5 (`P1` Auth Session Cookies, CSRF, Revocation & Rate Limiting):** `BUG-11`, `BUG-12`, guest benchmark rate limiting & static cache.
6. **Milestone 6 (`P1` SSE DB Pool & Async Loop Reliability):** `BUG-10`, thread-pool offloading, `_query_embedding_lock`, Uvicorn `--proxy-headers`, SSE timeouts, load testing.
7. **Milestone 7 (`P1/P2` Multi-Container Consistency):** Qdrant sparse / DB-backed sparse consistency or Redis synchronization, `RunControlRegistry` cross-process signaling, `lease_expires_at` reaper fix, Postgres-Qdrant purge reconciliation.
8. **Milestone 8 (`P2` Document Ingestion & PDF Reliability):** Conditional OCR, table extraction, DOCX block ordering, chunk tenant metadata inheritance, ZIP bomb defense, binary PDF streaming, Drive purge on remote trash.
9. **Milestone 9 (`P2` Eval Metrics, Observability, Alembic Hygiene & Frontend Resilience):** 100–200 Q golden benchmark, claim-based faithfulness & eval quota isolation, bounded trace caches, Alembic FK migrations (removing runtime DDL), React Error Boundaries + UX polish.
10. **Milestone 10 (Final E2E Regression & Sign-Off):** Full security, RAG, concurrency, frontend verification, and `FINAL_PRODUCTION_READINESS.md`.
