# RAGVION — Database Audit, Usage Analytics & AWS RDS Migration Assessment

**Audit Date:** 2026-12-19  
**Audit Scope:** Read-only audit of repository code, SQLAlchemy models, Alembic migrations, deployment configuration, Neon compute/network usage drivers, AWS RDS/Aurora feasibility, zero-data-loss migration plan, and admin analytics dashboard design.  
**Safety Compliance:** Zero production modifications, zero database writes/deletions, zero secrets printed.

> [!WARNING]
> **Live Neon Database Accessibility Limitation:** Local development (`APP_ENV=development`) is configured with local SQLite (`rag_app.db`), **not** the remote Neon PostgreSQL cluster. In addition, the live Neon project has exhausted **100/100 CU-hours** compute and **5 GB/5 GB** monthly network transfer (SQL Editor suspended, confirmed by the uploaded Neon alert email). Therefore, **live row counts, actual PostgreSQL server version (`SELECT version()`), live table sizes (`pg_total_relation_size`), active connections (`pg_stat_activity`), and live `pg_stat_statements` query stats could NOT be executed or verified during this audit.** All findings below are strictly grounded in codebase inspection, Alembic migration scripts, deployment templates, and current AWS pricing/credit documentation.

---

## 1. Existing Infrastructure Architecture (Phase 1)

| Component | Current Implementation | Exact File Reference |
|---|---|---|
| **Database Engine** | SQLAlchemy 2.0 (`create_engine`, `SessionLocal`), SQLite locally (`rag_app.db`) and Neon PostgreSQL in production (`postgresql+psycopg2://...` in Docker templates) | [database.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/database.py#L19-L62), [docker-compose.yml](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docker-compose.yml#L54) |
| **PostgreSQL Extensions** | **None required.** No migration calls `CREATE EXTENSION`. UUIDs are generated in Python (`str(uuid.uuid4())`). Vector search lives in Qdrant, not `pgvector`. | [models.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/models.py#L35-L36), `backend/alembic/versions/*.py` |
| **SQLAlchemy Pool Config** | `pool_pre_ping=True`, `pool_size=5`, `max_overflow=10` (**no `pool_recycle`, no `pool_timeout`, no `connect_args` SSL/keepalive/statement timeout**) | [database.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/database.py#L52-L58) |
| **Session Lifecycle** | Request-scoped `get_db()` generator for REST routes; detached short-lived `get_current_user_detached` + `with SessionLocal() as db:` around SSE streams | [database.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/database.py#L83-L89), [security.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/security.py#L482-L487) |
| **Schema Management** | Alembic (`12` migration scripts ending at `20261216_hygiene_and_foreign_keys`). Production `init_db()` refuses runtime DDL and requires `alembic upgrade head`. | [database.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/database.py#L65-L80), [20261216_hygiene_and_foreign_keys.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/alembic/versions/20261216_hygiene_and_foreign_keys.py) |
| **Vector Database** | Qdrant Cloud (`https`, `ap-northeast-2-0.aws.cloud.qdrant.io` Seoul region) via gRPC (`QDRANT_PREFER_GRPC=True`), 384-dim `BAAI/bge-small-en-v1.5` | [config.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/config.py#L156-L188), [vector_qdrant.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/retrieval/vector_qdrant.py) |
| **Original File Storage** | **Local container filesystem (`backend/storage/{owner_id}/{doc_id}/{safe_name}`)** — mounted volume `ragvion_storage:/app/storage` in Compose. **No AWS S3 or Neon Object Storage integration exists.** | [document_ingestion.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/document_ingestion.py#L39-L98), [docker-compose.yml](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docker-compose.yml#L83) |
| **Avatar Storage** | Optional Cloudinary (`CLOUDINARY_*` env vars) with fallback to local disk (`backend/data/avatars/`) | [config.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/config.py#L79-L84), [account.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/account.py#L34) |
| **Auth & Google OAuth** | Email/password (bcrypt) + Google OAuth2 OIDC (`id_token` signature + `email_verified is True`), JWT access tokens bound to `users.token_version` & `user_sessions.id`, refresh rotation with `family_id` reuse revocation, `HttpOnly` cookies + CSRF | [auth.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/auth.py#L102-L152), [auth.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/auth.py#L500-L688) |
| **Background Workers** | Embedded in FastAPI lifespan by default (`EVALUATION_EMBEDDED_WORKER=True`, `INGESTION_EMBEDDED_WORKER=True`), or separate `python -m app.worker` container in Compose | [main.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/main.py#L187-L204), [worker.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/worker.py), [ingestion_worker.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/ingestion_worker.py) |
| **Health Monitoring** | `GET /api/v1/health` checks **Qdrant** chunk count (cached 15s TTL). Does **not** query PostgreSQL. Compose runs it every `30s`. | [health.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/health.py#L18-L67), [docker-compose.yml](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docker-compose.yml#L92-L97) |

### Production Configuration Observation
- Notice your **Qdrant Cloud** cluster is hosted in **`ap-northeast-2` (AWS Seoul)**. Keep latency in mind if your AWS EC2/app server and future RDS instance are in `ap-south-1` (Mumbai) or `ap-northeast-2` (Seoul) vs `us-east-1` (N. Virginia).
- Local `backend/alembic/` contains 12 migration files from `5fca68779f82` (`initial_schema`, empty stub) through `20261216_hygiene_and_foreign_keys`. Note that `5fca68779f82_initial_schema.py` is an empty `pass` migration — **fresh databases must not assume Alembic builds base tables from scratch unless initialized or migrated from an existing snapshot.** (Flagged as `HIGH` below.)

---

## 2. Actual Database Schema & Table Relationships

[models.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/models.py) defines **22 relational tables** (all tenant-isolated via `owner_id` / `workspace_id` foreign keys with `ON DELETE CASCADE` or `SET NULL`):

```mermaid
erDiagram
    users ||--o{ user_sessions : "has"
    users ||--|| user_preferences : "has"
    users ||--o{ workspaces : "owns"
    users ||--|| drive_integrations : "links"
    users ||--o{ audit_logs : "logs (SET NULL)"
    users ||--o{ evaluation_datasets : "owns"
    users ||--o{ evaluation_runs : "owns"
    users ||--o{ experiments : "owns"
    users ||--o{ experiment_impressions : "records"
    users ||--o{ trace_logs : "records"
    users ||--o{ response_feedback : "submits (SET NULL)"

    workspaces ||--o{ documents : "contains"
    workspaces ||--o{ document_ingestion_jobs : "scopes"
    workspaces ||--o{ document_chunks : "scopes"
    workspaces ||--o{ conversations : "contains"

    documents ||--o{ document_ingestion_jobs : "tracks"
    documents ||--o{ document_chunks : "splits into"

    conversations ||--|| conversation_states : "has"
    conversations ||--|| conversation_pin_order : "orders"
    conversations ||--o{ messages : "contains"
    conversations ||--o{ response_feedback : "references (SET NULL)"

    evaluation_runs ||--o{ evaluation_cases : "executes"
    evaluation_runs ||--o{ evaluation_transitions : "audits"
```

| Domain | Tables | Key Relationships / Notes |
|---|---|---|
| **Identity & Access** | `users`, `user_sessions`, `user_preferences`, `drive_integrations` | `users` has no `role`/`is_admin`, `last_login_at`, or `last_active_at`. `user_sessions` holds refresh token hashes, `family_id`, `expires_at`, `revoked`, `user_agent`, `created_at`. |
| **Multi-Tenancy & Documents** | `workspaces`, `documents`, `document_ingestion_jobs`, `document_chunks` | `document_chunks` stores **full `text` + `metadata_json`** in Postgres (duplicating Qdrant payload text strictly for BM25 hydration). |
| **Chat & Feedback** | `conversations`, `conversation_states`, `conversation_pin_order`, `messages`, `response_feedback` | `messages` stores `sources_json`, `citations_json`, `guardrails_json`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `strategy_used`. |
| **Evaluation & A/B Testing** | `evaluation_datasets`, `evaluation_runs`, `evaluation_cases`, `evaluation_transitions`, `experiments`, `experiment_impressions` | Partial unique index `uq_evaluation_run_active_owner` enforces max 1 active eval run per owner. |
| **Telemetry & Security** | `trace_logs`, `audit_logs`, `rate_limit_entries` | `rate_limit_entries` stores distributed sliding-window counters in SQL (writes on auth/guest rate-limited requests). |

---

## 3. User Analytics Capabilities (Phase 2)

| Required Metric | Currently Supported? | Exact Source / Gap |
|---|---|---|
| **1. Total registered users** | **Yes** | `COUNT(*)` on `users` (filter `is_active = TRUE` for active accounts) |
| **2. Users logged in at least once** | **Partially** | Inferable via `audit_logs` (`action IN ('user.login', 'user.google_oauth_login')`) or `user_sessions.user_id` — **no `users.last_login_at` column**. Note `register()` also creates a `user_sessions` row, so `user_sessions` alone cannot distinguish signup-only from returning login without filtering `audit_logs`. |
| **3. Daily Active Users (DAU)** | **Partially** | Computable via `DISTINCT owner_id` from `messages` + `documents` + `trace_logs` + `audit_logs` for the past 24h/calendar day; misses read-only browsing users (`GET /me`, reading history). |
| **4. Monthly Active Users (MAU)** | **Partially** | Same union query over 30-day window (`messages`, `documents`, `trace_logs`, `audit_logs`). |
| **5. Last login timestamp** | **No column on `users`** | Must aggregate `MAX(created_at)` from `audit_logs` where `action IN ('user.login', 'user.google_oauth_login')`, which slows down as `audit_logs` grows. |
| **6. Registration dates** | **Yes** | `users.created_at` |
| **7. Google OAuth users** | **Yes** | `users.auth_provider = 'google_oauth'` or `users.google_sub IS NOT NULL` |
| **8. User activity history** | **Partially** | Only mutation/security events (`user.registered`, `user.login`, `user.login_failed`, `user.password_changed`, `user.refresh_reuse_detected`, `user.google_oauth_login`, document events) are written to `audit_logs`. |
| **9. Active sessions** | **Yes** | `user_sessions` where `revoked = FALSE AND expires_at > NOW()` (note: reflects valid refresh sessions, **not** "currently online" browser tabs). |

### Minimal Schema Addition Recommended (Alembic Migration)
To distinguish **registered users**, **returning logins**, **recently active users**, **valid refresh sessions**, and **currently online users** cleanly without scanning `audit_logs`:
- Add to `users`:
  - `role VARCHAR(24) NOT NULL DEFAULT 'user'` (or `is_admin BOOLEAN NOT NULL DEFAULT FALSE`) — required for Phase 7 server-side admin RBAC.
  - `last_login_at TIMESTAMPTZ NULL` — updated inside `login()` and `google_oauth_callback()`.
  - `last_active_at TIMESTAMPTZ NULL` — updated **throttled** (at most once per 5–15 minutes per user inside `get_current_user` to avoid write amplification on every GET request!).
- Optional lightweight `user_daily_activity` rollup table `(user_id, activity_date DATE, request_count INT, rag_query_count INT, PRIMARY KEY (user_id, activity_date))` if historical DAU/MAU charts must survive `audit_logs`/`trace_logs` retention pruning.

---

## 4. Document Analytics Capabilities (Phase 3)

| Required Metric | Currently Supported? | Exact Source / Notes |
|---|---|---|
| **Total uploaded documents** | **Yes** | `COUNT(*)` on `documents WHERE is_deleted = FALSE` (exclude soft-deleted; or report both active & deleted) |
| **Documents per user** | **Yes** | `GROUP BY documents.owner_id` |
| **Documents per workspace** | **Yes** | `GROUP BY documents.workspace_id` |
| **Successfully processed** | **Yes** | `documents.status = 'completed'` |
| **Failed ingestion** | **Yes** | `documents.status = 'failed'` (+ error details in `documents.error_details` / `document_ingestion_jobs.error_message`) |
| **Pending / in-flight ingestion** | **Yes** | `documents.status IN ('uploaded', 'queued', 'validating', 'extracting', 'cleaning', 'chunking', 'embedding', 'indexing', 'processing')` |
| **Total document chunks** | **Yes** | `SUM(documents.chunk_count)` (fast metadata aggregate) or `COUNT(*)` on `document_chunks` (actual stored rows) |
| **Total storage consumed (file bytes)** | **Yes (metadata)** | `SUM(documents.file_size_bytes)` — reflects **logical uploaded file sizes stored on local container disk**, **not** PostgreSQL disk usage |
| **Upload timestamps** | **Yes** | `documents.created_at` (plus `started_at`, `completed_at` for ingestion duration SLAs) |
| **Document type distribution** | **Yes** | `GROUP BY documents.file_type` (`.pdf`, `.docx`, `.csv`, `.xlsx`, `.md`, `.txt`) |

### Storage Clarification
- **PostgreSQL stores metadata + duplicated full chunk text (`document_chunks.text`) + JSON traces/messages/evaluations** — it does **not** store raw PDF/DOCX binaries.
- **Original uploaded files** live on local disk at `backend/storage/{owner_id}/{doc_id}/{safe_name}` (Docker volume `ragvion_storage`).
- **Vector embeddings** live in **Qdrant Cloud** (`ap-northeast-2-0.aws.cloud.qdrant.io`).

---

## 5. Neon Usage Investigation — Code-Level Root Causes (Phase 4)

> **Why Neon Free Tier Hit 100/100 CU-hours and 5 GB/5 GB Transfer:**
> Neon Free Tier only stays within `100 CU-hours/month` when compute **scales to zero** after ~5 minutes of inactivity. At Neon's minimum `0.25 CU`, an always-awake database burns **`0.25 CU × 24h × 30d = 180 CU-hours/month`** — exhausting the 100 CU-hour quota in **~16.7 days**, even with **zero real users**!

| Severity | Issue | Exact Code Reference | Measured / Calculated Impact | Recommended Fix |
|---|---|---|---|---|
| **CRITICAL** | **24/7 Empty-Queue Polling (Evaluation Worker)** | [config.py:132](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/config.py#L132), [worker.py:389-396](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/worker.py#L389-L396) | Default `EVALUATION_QUEUE_POLL_SECONDS=0.5` (`2.0` in `.env.production.example`). Queries `evaluation_runs` **43,200 to 172,800 times/day (1.3M–5.2M/month)** when idle -> **prevents Neon scale-to-zero permanently**. | On Neon/serverless: increase idle backoff (e.g. exponential `2s -> 60s -> 300s+` or wake via in-process `asyncio.Event` / Redis pub-sub / SQS). Only poll fast when a job is active. |
| **CRITICAL** | **24/7 Empty-Queue Polling (Ingestion Worker)** | [config.py:147](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/config.py#L147), [ingestion_worker.py:432-441](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/ingestion_worker.py#L432-L441) | `INGESTION_QUEUE_POLL_SECONDS=1.0`. Runs `DocumentIngestionJobRecord JOIN DocumentRecord` **86,400 times/day (~2.59M/month)** when idle -> **prevents Neon scale-to-zero permanently** and generates steady wire egress. | Same fix: in single-container AWS mode, `_WAKEUP_EVENT` already wakes the loop immediately on `enqueue` — idle fallback poll should be `>= 300s–600s` (or disabled when no pending jobs exist at startup and woken on upload/restart). |
| **HIGH** | **24/7 Periodic Lease Reapers** | [worker.py:410-420](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/worker.py#L410-L420), [ingestion_worker.py:463-476](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/ingestion_worker.py#L463-L476) | Both reapers fire every `30s` / `40s` (`lease_seconds / 3`) forever, hitting `evaluation_runs`, `document_ingestion_jobs`, and `documents` (**~5,000 queries/day** even with zero jobs). | Gate reapers on `has_active_jobs` memory flag (plus run once at container startup) or move to RDS where compute is flat-rate. |
| **HIGH** | **Full-Table Chunk Hydration on Startup & Per-Scope BM25 DB Sync** | [main.py:159-162](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/main.py#L159-L162), [sparse_bm25.py:64-111](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/retrieval/sparse_bm25.py#L64-L111), [sparse_bm25.py:337-394](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/retrieval/sparse_bm25.py#L337-L394) | Every restart/redeploy downloads **100% of every user's `document_chunks.text` + `metadata_json`** from Postgres over the network (even though Qdrant already holds the exact same text!). Furthermore, `_maybe_sync_from_db()` queries Postgres every **0.25s** during authenticated searches (`func.count`, `func.max`). | Increase `_maybe_sync_from_db` debounce from `0.25s` -> `30s` in single-container mode (or invalidate in-memory on write), and hydrate BM25 from Qdrant scroll or local persisted cache / RDS private VPC instead of public Neon egress. |
| **HIGH** | **Missing `pool_recycle` / `pool_timeout` / Keepalives** | [database.py:52-58](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/database.py#L52-L58) | `pool_size=5, max_overflow=10` without `pool_recycle=300` keeps idle TCP/SSL connections lingering in the pool and forces stale reconnect storms after serverless resets. On RDS with multiple workers, add `pool_recycle=1800`, `pool_timeout=10`, and explicit `sslmode=require`. | Configure `pool_recycle=300` (Neon) / `1800` (RDS), `pool_timeout=15`, `pool_size=5`, `max_overflow=5` (single-container). |
| **MEDIUM** | **SQL-Backed Rate Limiter Write Amplification** | [security.py:512-560](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/security.py#L512-L560) | `DistributedRateLimiter._check_db_bucket` executes a SELECT + INSERT/UPDATE + COMMIT in Postgres on every rate-limited request (login/register/guest chat/feedback). | Use in-memory token bucket when running single-container AWS (`mem_limit`), or Redis when multi-replica; keep SQL rate limit only as multi-replica fallback. |
| **MEDIUM** | **Eval SSE Fallback DB Polling (0.65s)** | [evaluation.py:2159-2164](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/evaluation.py#L2159-L2164) | When no queue event arrives within `0.65s`, `stream_evaluation_run` queries `EvaluationRunRecord` (including JSON columns) from Postgres every `0.65s` per open browser tab. | Increase fallback timeout from `0.65s` to `3.0–5.0s` (live progress already pushes via `run_control` queue instantaneously!) and select only scalar/progress columns rather than `metrics_json`/`summary_json` on unchanged ticks. |
| **MEDIUM** | **Unbounded `.all()` Query in Feedback Endpoint** | [observability.py:132-141](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/observability.py#L132-L141) | Loads **every** prior user message in the conversation via `.all()` just to read `earlier_messages[0].content`. | Replace `.all()` with `.first()`. |
| **MEDIUM** | **Per-Document BM25 Sync Loop in `list_documents` / `status/batch`** | [documents.py:119-121](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/documents.py#L119-L121), [document_ingestion.py:162-180](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/document_ingestion.py#L162-L180) | If the API process restarts without a doc in BM25 memory, `list_documents` loops `N` times firing `N` separate `SELECT * FROM document_chunks` queries (classic N+1). | Batch-load missing `document_id`s with a single `WHERE document_id IN (...)` query. |
| **LOW** | **Docker Healthcheck (`30s`)** | [docker-compose.yml:92-97](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/docker-compose.yml#L92-L97), [health.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/health.py) | Does **not** hit PostgreSQL (only cached Qdrant count) — so healthchecks are **not** the cause of Neon compute exhaustion. | Keep DB off the frequent liveness probe; add optional `/api/v1/health/ready` for deep checks. |

---

## 6. AWS RDS Feasibility Assessment (Phase 5)

### Architecture Comparison

| Factor | Neon Free Tier (Current) | **Amazon RDS PostgreSQL (`db.t4g.micro`, Single-AZ)** | Amazon Aurora PostgreSQL Serverless v2 |
|---|---|---|---|
| **Best Fit** | Tiny bursty hobby apps with true zero-traffic sleep | **Recommended for RAGVION now** (predictable flat-rate, always-on workers safe) | High-scale variable workloads or Multi-AZ HA |
| **Specs** | `0.25 CU` shared, `100 CU-hrs/mo`, `5 GB` egress | `2 vCPU` (ARM Graviton2, burstable), `1 GiB RAM`, `20 GB gp3` SSD | `0.5 ACU` min (~1 GiB) or `0 ACU` auto-pause (`~15s` cold wake on PG 16.4+) |
| **Idle Queue Polling Impact** | **Fatal** (blocks scale-to-zero -> quota exhausted in ~17d) | **Zero billing penalty** (flat hourly rate; watch CPU credits!) | **Fatal if `0.5 ACU` floor** (`~$43.80/mo` us-east-1 compute only) or cold-start stalls if `0 ACU` |
| **Network Egress Cost** | **Hard 5 GB/mo cap** | **$0** inside same AWS Region/VPC (private subnet!) | **$0** inside same AWS Region/VPC |
| **Automated Backups** | Limited PITR on free tier | Free up to 100% of allocated storage (20 GB), 1–35 day retention | Continuous backups included up to cluster size |
| **Est. Monthly Cost (`us-east-1`)** | `$0` (blocked after cap) / `~$19+/mo` Launch | **`~$14.00 – $14.50/mo`** (`$11.68` compute + `$2.30` 20 GB gp3) | **`~$43.80/mo`+** at 0.5 ACU min (plus storage & I/O) |
| **Est. Monthly Cost (`ap-south-1` Mumbai)** | Same | **`~$16.00 – $16.50/mo`** | **`~$50+/mo`** at 0.5 ACU min |
| **Est. Monthly Cost (`ap-northeast-2` Seoul)** | Same | **`~$16.50 – $17.00/mo`** *(same region as Qdrant Cloud!)* | **`~$50+/mo`** at 0.5 ACU min |
| **AWS $100 Credit Coverage** | N/A | **Eligible** (standard AWS Free Tier / promotional credits apply to RDS on-demand & storage) | **Eligible** (except upfront commitments/Savings Plans) |

### How Long Will $100 in Eligible AWS Credits Last?
- **`db.t4g.micro` Single-AZ + 20 GB `gp3` (Paid Plan, credits covering 100%):**
  - `us-east-1` (`~$14.25/mo`): **~7.0 months**
  - `ap-south-1` Mumbai (`~$16.25/mo`): **~6.1 months**
  - `ap-northeast-2` Seoul (`~$16.75/mo`): **~5.9 months**
  - *(Note: If your AWS account is <12 months old and Free Tier RDS 750h/mo applies, `db.t4g.micro` / `db.t3.micro` + 20 GB storage may be **$0/mo** for up to 12 months before credits are even touched!)*
- **`db.t4g.small` (2 vCPU, 2 GiB RAM — upgrade path if >10–15 concurrent users or heavy evals):** roughly 2× compute (`~$26–$31/mo` -> **~3.2–3.8 months** on $100 credits).
- **Aurora Serverless v2 (`0.5 ACU` floor):** **`~$44+/mo`** -> **~2.2 months** on $100 credits (not cost-optimal while workers stay always-on).
- **Important Caveat on `db.t4g.micro` CPU Credits & RAM:**
  - `1 GiB RAM` is sufficient for RAGVION's metadata + chat workload **once** the 24/7 `0.5s`/`1.0s` empty-queue polling loops are slowed down and `pool_size=5, max_overflow=5` is set (keeping total connections `<20`, well under `db.t4g.micro` PostgreSQL `max_connections` ~`80–112`).
  - Place RDS in the **same AWS Region and VPC** (private subnet, no public IP!) as your EC2 backend host so DB traffic incurs **$0 inter-region/public egress** and sub-2ms latency. If your EC2 instance is in `ap-south-1`, deploy RDS in `ap-south-1` (do **not** place RDS across regions from EC2).
  - **Credit Exclusions:** Standard AWS promotional credits generally do **not** cover upfront Reserved Instances, AWS Marketplace third-party products, Support plans, or Route 53 domain registrations. Monitor remaining credits in **AWS Billing -> Credits**.

---

## 7. Zero-Data-Loss Migration Plan: Neon -> AWS RDS PostgreSQL (Phase 6)

> **Pre-requisite:** Wait for Neon compute/network access to either **reset** (13 days per dashboard) **or** temporarily upgrade Neon for 1 hour (~$1–2 prorated Launch plan) solely to run `pg_dump`. **Do NOT delete or modify the Neon database.**

1. **Provision Target RDS Instance (Private VPC):**
   - Engine: PostgreSQL **16.x** (match Neon major version via `SELECT version();` once accessible).
   - Instance: `db.t4g.micro`, Single-AZ, `20 GB gp3` (autoscaling max `50 GB`), automated backups `7 days`, encryption at rest enabled (KMS), **Public access: No**.
   - Security Group: Inbound TCP `5432` **only** from the RAGVION backend EC2 security group (never `0.0.0.0/0`).
   - Parameter Group: `rds.force_ssl = 1`.
2. **Export Full Neon Backup (Non-Destructive):**
   ```bash
   # Use Neon direct (non-pooler) endpoint with sslmode=require
   pg_dump "$NEON_DIRECT_URL" \
     --format=custom --no-owner --no-privileges \
     --file=ragvion_neon_backup.dump

   # Also capture plain-text schema snapshot for verification
   pg_dump "$NEON_DIRECT_URL" \
     --schema-only --no-owner --no-privileges \
     --file=ragvion_neon_schema.sql
   ```
3. **Extension & Role Check:**
   - Confirm `ragvion_neon_schema.sql` contains no Neon-proprietary extensions (`neon_*`, `pg_session_jwt`). RAGVION's ORM uses **zero** custom extensions.
   - Create a dedicated least-privilege app role on RDS (`ragvion_app` with CRUD on `public` schema, not `rds_superuser`) plus migration role (`ragvion_migrator`).
4. **Restore Into Target RDS:**
   ```bash
   pg_restore --dbname="$RDS_MIGRATOR_URL" \
     --no-owner --no-privileges --clean --if-exists \
     ragvion_neon_backup.dump
   ```
5. **Verify Row Counts & Alembic Revision Parity:**
   - Compare row counts across all 22 tables (`users`, `user_sessions`, `workspaces`, `documents`, `document_chunks`, `conversations`, `messages`, `evaluation_runs`, `evaluation_cases`, `trace_logs`, `audit_logs`, `drive_integrations`, `response_feedback`, etc.).
   - Check `alembic current` and apply `alembic upgrade head` (bringing schema to `20261216_hygiene_and_foreign_keys` if behind).
6. **Update Backend Config & Pool Settings (After Explicit Approval):**
   - Set `DATABASE_URL` in production secret store using `postgresql+psycopg2://<user>:<pass>@<rds-endpoint>:5432/<db>?sslmode=require`.
   - Harden `backend/app/db/database.py` with `pool_recycle=1800`, `pool_timeout=15`, `pool_size=5`, `max_overflow=5` (and disable excessive `0.5s`/`1.0s` empty polling).
   - Ensure `db.env` keeps **exact existing** `JWT_SECRET_KEY` and `DRIVE_TOKEN_ENCRYPTION_KEY` so active users' password hashes, Google OAuth links, and encrypted Drive refresh tokens continue working seamlessly.
7. **Staging / Integration Verification (Before Cutover):**
   - Test email login, Google OAuth login, workspace listing, document list/preview/download, Qdrant+BM25 hybrid search, chat streaming, and evaluation launch/pause/cancel.
8. **Production Cutover & Instant Rollback Strategy:**
   - Enable brief maintenance window (~2 min) to prevent split writes during final delta `pg_dump` / `pg_restore` -> swap `DATABASE_URL` -> restart backend container -> verify `/api/v1/health` and live login.
   - **Rollback:** Keep Neon untouched and read-only for 14 days post-cutover; if critical anomalies appear, revert `DATABASE_URL` to Neon and restart the previous container image tag.

---

## 8. Admin-Only Analytics Dashboard Design (Phase 7)

### Required Backend Additions
1. **Authorization Gate (`backend/app/core/security.py`):**
   - Add `users.role` (`user` | `admin`, default `user`) + Alembic migration; add `require_admin(current_user = Depends(get_current_user))` enforcing HTTP `403 Forbidden` server-side.
   - Bootstrap admin strictly via CLI/env seed (`ADMIN_EMAILS`), never hardcoded passwords or frontend flags.
2. **Minimal Schema Additions:**
   - `users.last_login_at` (`TIMESTAMPTZ NULL`) — updated on login & Google OAuth callback.
   - `users.last_active_at` (`TIMESTAMPTZ NULL`) — throttled update (`>= 5 min` interval) inside authenticated requests.
   - `users.role` (`VARCHAR(24) NOT NULL DEFAULT 'user'`).
3. **Endpoints (`GET /api/v1/admin/analytics/*`, parameterized SQLAlchemy aggregates, 60s in-memory TTL cache):**
   - `GET /api/v1/admin/analytics/overview?days=30` — KPI summary cards: total users, DAU, MAU, returning logins, new registrations (`days`), total workspaces, total active documents, completed/failed/pending counts, total chunks (`SUM(documents.chunk_count)`), total file storage bytes (`SUM(documents.file_size_bytes)`), total conversations, total messages, RAG queries executed (`COUNT(trace_logs)`), failed trace rate, avg API/pipeline duration (`AVG(trace_logs.total_duration_ms)`).
   - `GET /api/v1/admin/analytics/timeseries?days=30` — daily registrations, daily active users, daily uploads, daily RAG queries & avg latency.
   - `GET /api/v1/admin/analytics/documents/breakdown?days=30` — counts by `file_type`, `status`, top workspaces **by anonymized workspace ID/aggregate counts only** (zero private filenames, document text, or message contents exposed!).
   - `GET /api/v1/admin/analytics/users/activity?limit=50&offset=0` — minimal admin directory (`id`, masked/admin email, `auth_provider`, `created_at`, `last_login_at`, `last_active_at`, active session count, document count).
4. **Frontend UI (`frontend/src/app/admin/page.tsx` + `AdminAnalyticsView.tsx`):**
   - Guarded by server-verified `role === 'admin'` (renders clean `403` / redirects non-admins).
   - Date-range selector (`7d`, `30d`, `90d`), summary cards across User / Document / Platform sections, time-series bar/line charts, loading skeletons, explicit empty states, and retryable error states.
   - Zero fabricated data; clear note distinguishing *registered users*, *active sessions*, *recent DAU/MAU*, and *logical file storage bytes* vs *Postgres disk size*.

---

## 9. Prioritized Findings & Risk Classification Summary

| ID | Severity | Finding | Reference | Status |
|---|---|---|---|---|
| **DB-01** | **CRITICAL** | `0.5s` eval worker & `1.0s` ingestion worker empty-queue polling keeps Neon awake 24/7 (~180 CU-hrs/mo at 0.25 CU, exceeding 100 CU-hr limit in ~16.7 days) | [worker.py:389](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/worker.py#L389), [ingestion_worker.py:432](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/ingestion_worker.py#L432) | Open (Awaiting approval) |
| **DB-02** | **HIGH** | Periodic 30–40s lease reapers prevent scale-to-zero even if main pollers back off | [worker.py:410](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/worker.py#L410), [ingestion_worker.py:463](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/ingestion_worker.py#L463) | Open (Awaiting approval) |
| **DB-03** | **HIGH** | Startup `sync_bm25_index_from_db()` pulls full `document_chunks.text` for **all users** on every restart; `_maybe_sync_from_db()` re-checks every `0.25s` per user search | [main.py:159](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/main.py#L159), [sparse_bm25.py:64](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/retrieval/sparse_bm25.py#L64) | Open (Awaiting approval) |
| **DB-04** | **HIGH** | Missing `pool_recycle`, `pool_timeout`, and SSL keepalive configuration on Postgres SQLAlchemy engine | [database.py:52](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/database.py#L52) | Open (Awaiting approval) |
| **DB-05** | **HIGH** | `5fca68779f82_initial_schema.py` is an empty stub — fresh production Postgres cannot be built solely from `alembic upgrade head` without restoring schema/snapshot or adding baseline DDL | [5fca68779f82_initial_schema.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/alembic/versions/5fca68779f82_initial_schema.py) | Open (Awaiting approval) |
| **DB-06** | **MEDIUM** | Missing `users.role`, `users.last_login_at`, and `users.last_active_at` columns for reliable admin RBAC & DAU/MAU analytics | [models.py:39](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/db/models.py#L39) | Open (Awaiting approval) |
| **DB-07** | **MEDIUM** | SQL-backed `DistributedRateLimiter` commits to Postgres on every rate-limited request even in single-container deployments | [security.py:512](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/core/security.py#L512) | Open (Awaiting approval) |
| **DB-08** | **MEDIUM** | `stream_evaluation_run` falls back to polling full `EvaluationRunRecord` every `0.65s` per SSE subscriber | [evaluation.py:2159](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/evaluation.py#L2159) | Open (Awaiting approval) |
| **DB-09** | **MEDIUM** | `record_user_feedback` loads `.all()` prior user messages just to read `[0].content`; `list_documents` calls `ensure_document_bm25_synced` in a loop (N+1 risk on cold cache) | [observability.py:140](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/observability.py#L140), [documents.py:119](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/documents.py#L119) | Open (Awaiting approval) |
| **DB-10** | **MEDIUM** | Source documents & fallback avatars stored on local container filesystem (`backend/storage/`) instead of durable object storage (AWS S3) | [document_ingestion.py:39](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/services/document_ingestion.py#L39) | Open (Consider S3 post-RDS) |
| **DB-11** | **LOW** | `GET /api/v1/health` only checks Qdrant count (cached 15s), with no separate DB readiness endpoint | [health.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20&%20Observability/backend/app/api/v1/health.py) | Open |

---

## 10. Immediate Next Steps (Pending Your Approval)

1. **Confirm your AWS EC2 Region** and whether your AWS account is `<12 months old` (Free Tier) vs Paid Plan with `$100` credits.
2. **Choose migration path:**
   - **Option A (Recommended):** Provision **RDS PostgreSQL `db.t4g.micro` (Single-AZ, 20 GB `gp3`, private VPC)** in the same region as your EC2 host (~`$14–$17/mo`, **~6–7 months** on `$100` credits, `$0` VPC egress, flat-rate so workers never blow quotas). Temporarily unfreeze Neon for 1 hour (or wait 13 days for reset) to execute `pg_dump`.
   - **Option B (Stay on Neon Free Tier after reset):** Only viable after we patch **DB-01**, **DB-02**, **DB-03**, and **DB-07** to eliminate idle polling so Neon can scale to zero.
3. **Approve code-level optimizations** (`DB-01` through `DB-09`) and/or **Phase 7 Admin Analytics Dashboard** implementation (`users.role`, `last_login_at`, `last_active_at`, `/api/v1/admin/analytics/*`, and `/admin` UI).
