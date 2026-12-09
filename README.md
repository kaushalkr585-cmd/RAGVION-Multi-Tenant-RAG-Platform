# Ragvion

Ragvion is a multi-tenant Retrieval-Augmented Generation (RAG) application built with Next.js and FastAPI. It ingests PDF, Word, Markdown, plain-text, CSV, and Excel files into hybrid dense/sparse search indexes, routes incoming questions between document-grounded retrieval and general LLM responses, and ships with a background RAGAS benchmark runner and span-level trace inspector.

## Screenshots

### Ask Workspace & Grounded Citations

Landing workspace with fanned attached document cards, prompt tuning controls (`Hybrid + Rerank · k=4`), and suggested document queries:

![Ask Workspace and Prompt Composer](docs/screenshots/ask-workspace.png)

Document-grounded response with clickable inline `[2]` / `[4]` citations, grouped source pills, and the side **Source Inspector** displaying snippet provenance (`cross_encoder`) and the **LangGraph DAG Trace**:

![Grounded Chat Response and Source Inspector](docs/screenshots/source-inspector-chat.jpg)

### Knowledge Workspace & Google Drive Connector

Workspace document list (`Default Knowledge Base`) showing chunk counts, readiness status, and workspace chunking strategy controls:

![Knowledge Workspace Documents and Chunking Strategy](docs/screenshots/knowledge-workspace.png)

Connected Google Drive source browser with `Sync Now`, folder pinning, search, and per-file `Import` actions:

![Connected Google Drive Sources](docs/screenshots/google-drive-connector.png)

### Evaluation & Observability

Summary KPIs and **RAGAS Strategy Evaluation Matrix** comparing `hybrid`, `dense`, `hybrid_rerank`, and `bm25` across faithfulness, relevance, precision, recall, composite score, and latency:

![Evaluation and Observability Strategy Matrix](docs/screenshots/ragas-evaluation-matrix.png)

**Live Session Query Signals** recording runtime grounding scores, hallucination risk, citation counts, and latency per query:

![Live Session Query Signals](docs/screenshots/live-query-signals.jpg)

**Persisted Trace Waterfall** breaking down aligned retrieval and guardrail span timings alongside **Custom Evaluation Datasets** and the built-in **Golden Evaluation Dataset**:

![Persisted Trace Waterfall and Evaluation Datasets](docs/screenshots/trace-waterfall-datasets.png)

## Table of Contents

- [Screenshots](#screenshots)
- [Overview](#overview)
- [Key Features](#key-features)
- [How Ragvion Works](#how-ragvion-works)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Running the Application](#running-the-application)
- [RAG Pipeline Internals](#rag-pipeline-internals)
- [API Overview](#api-overview)
- [Evaluation and Observability](#evaluation-and-observability)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)

## Overview

Most RAG demos stop at "chunk a PDF, embed it, and send the top four hits to a chat model." Once users start asking follow-ups, uploading spreadsheets alongside long PDFs, asking general knowledge questions inside the same workspace, or asking why retrieval returned weak context, that toy architecture breaks down.

Ragvion was built to handle those everyday failure modes inside one codebase:

- **Mixed query intents:** A deterministic router separates general conversation, document-specific questions, and cross-document/hybrid prompts so users do not get forced into awkward document refusals for general questions—while still refusing unsupported document claims when evidence is missing.
- **Hybrid lexical + semantic recall:** Dense embeddings miss exact identifiers and SKUs; BM25 misses synonyms. Ragvion runs both in parallel, fuses them via Reciprocal Rank Fusion (RRF), and reranks candidates with a cross-encoder.
- **Measurable retrieval quality:** Instead of tuning chunk sizes or retrieval strategies blind, Ragvion persists per-stage latency spans and runs asynchronous multi-strategy RAGAS evaluations via a dedicated database-backed worker.
- **Workspace & guest boundaries:** Authenticated users get workspace-scoped persistent storage (PostgreSQL or SQLite + Qdrant), while unauthenticated visitors can test uploads and chat in an ephemeral 30-minute guest sandbox.

## Key Features

- **Multi-format document ingestion & preview:** Stream uploads up to 50 MB (configurable) across `.pdf`, `.docx`, `.txt`, `.md`/`.markdown`, `.csv`, and `.xlsx` with magic-byte verification, SHA-256 hashing, NFKC/ligature normalization, and background status polling. Clicking an attached document opens a modal preview supporting multi-page `pdfjs-dist` rendering, structured DOCX blocks, Markdown + KaTeX, and multi-sheet CSV/XLSX tables.
- **Hybrid retrieval & cross-encoder reranking:** Supports `dense` (Qdrant cosine similarity over `BAAI/bge-small-en-v1.5`), `bm25` (`BM25Okapi`), `hybrid` (RRF, `k = 60`), and `hybrid_rerank` (`cross-encoder/ms-marco-MiniLM-L-6-v2` with a token-overlap fallback toggle for constrained memory).
- **Query intelligence & LangGraph routing:** Supports `direct`, `rewrite` (coreference resolution across recent turns), `decompose`, `hyde`, `step_back`, and `multi_query` modes, plus cross-conversation memory recall.
- **Grounded responses & Source Inspector:** Prompts isolate retrieved chunks, quoted text selections (`"Ask Ragvion"`, up to 12,000 characters), and user questions in XML blocks. Responses verify `[Source N]` citations, score hallucination risk from lexical/numeric overlap, label provenance (`Uploaded documents`, `General AI knowledge`, `Conversation context`), and display passage snippets and execution traces in a side panel.
- **Guardrails & tenant isolation:** Blocks direct prompt-injection patterns and configurable restricted topics, redacts indirect directive strings inside retrieved chunks (`[REDACTED_UNTRUSTED_DIRECTIVE]`), and filters Qdrant/BM25/SQL queries by `owner_id` and `workspace_id`.
- **Responsive chat UI & history management:** Features real-time SSE token streaming (`requestAnimationFrame` buffered smoothing), pinned/archived/unread thread state, `Ctrl/Cmd+K` search, inline message editing/regeneration, client-side LRU thread caching (30 threads), hover/focus prefetching, and `before_message_id` cursor pagination.
- **Google Drive connector:** Connects per-user via Google OAuth2 (Fernet-encrypted tokens stored in SQL) with Google Picker multi-select, folder browsing/pinning, incremental sync via the Drive Changes API, and a mock mode for offline local setups.
- **Evaluation worker & trace observability:** Queues multi-strategy evaluation benchmarks executed by an independent `evaluation-worker` with lease/heartbeat recovery, optional NVIDIA NIM judging (`nvidia/nemotron-3-ultra-550b-a55b`), dual-mode Langfuse + SQL trace waterfalls, PII redaction, and Resend email alerts on negative answer feedback.
- **Consistent-hash A/B experiment backend:** Provides `/api/v1/experiments/*` endpoints with MD5-bucketed variant assignment and two-proportion Z-test reporting (backend API only; not currently wired into the evaluation dashboard UI).

## How Ragvion Works

1. **Ingestion & cleaning:** Uploaded or Google Drive files are streamed to disk (or temp guest storage), verified by file header bytes, parsed per format (`pypdf`, `python-docx`, `openpyxl`, or text/CSV readers), and normalized to strip PDF Private Use Area characters, fix broken hyphenations across line breaks, and normalize Unicode/ligatures.
2. **Chunking:** Cleaned text is split into overlapping chunks (`500` characters, `50` overlap by default) using `recursive` (default), `fixed`, `semantic` (85th-percentile embedding distance spikes), or `agentic` (LLM boundary markers with recursive fallback). Markdown heading hierarchies (`H1 > H2 > ...`) are preserved on every chunk.
3. **Embedding & dual indexing:** Each chunk is embedded locally via FastEmbed (`BAAI/bge-small-en-v1.5`, 384 dimensions) and upserted to Qdrant with payload indexes on `document_id`, `user_id`, `workspace_id`, and `source_type`, while simultaneously indexed in SQL (`document_chunks`) and the in-memory `BM25Index`.
4. **Routing & query transformation:** Incoming chat requests pass through `InputGuardrail` and `QueryRouter.classify`. Casual greetings and obvious general-knowledge prompts route directly to Groq with retrieval skipped. Document-focused or ambiguous queries when workspace files exist run query transformation (such as coreference rewriting or multi-query decomposition).
5. **Retrieval & relevance gating:** `HybridRetriever` executes dense Qdrant search (with a 1,024-entry LRU query-embedding cache) and BM25 search concurrently, merges rankings via RRF, removes near-duplicates, reranks via the cross-encoder, and filters passages through `RelevanceGate`.
6. **Prompting, generation & verification:**
   - **When documents are present and pass the relevance gate:** Sanitized chunks are placed in `<retrieved_context>` tags and streamed from Groq (`openai/gpt-oss-120b` default). `CitationExtractor` and `OutputGuardrail` validate `[Source N]` indices and compute grounding/risk scores.
   - **When no documents match (or the prompt is general):** If the user did not explicitly ask about their uploaded files (`allow_general_fallback=True`), Ragvion answers using general LLM knowledge and marks provenance accordingly. If the user explicitly asked about an uploaded file with zero relevant evidence, Ragvion returns a grounded refusal instead of guessing.

## Architecture

In Docker/production, Nginx is the single exposed HTTP entry point and proxies `/api/` to FastAPI with proxy buffering disabled for SSE streams. Locally without Docker, Next.js runs on port `3000` and talks directly to FastAPI on port `8000` or `8001` via `NEXT_PUBLIC_API_URL`.

```mermaid
flowchart LR
    Browser["Browser (Next.js App Router)"] -->|"HTTP / SSE"| Nginx["Nginx Proxy (:3000 / :80)"]
    Nginx -->|"/"| Frontend["Next.js Standalone Server (:3000)"]
    Nginx -->|"/api/*"| API["FastAPI Backend (:8000)"]

    API -->|"Metadata, Chats, Traces, Eval Queue"| DB["PostgreSQL 16 (Prod) / SQLite WAL (Dev)"]
    API -->|"384-d Vectors & Payload Filters"| Qdrant["Qdrant (gRPC / REST / :memory:)"]
    API -->|"Hydrated on Startup"| BM25["In-Memory BM25Okapi Index"]

    Worker["Evaluation Worker (python -m app.worker)"] -->|"Poll Queued Runs & Heartbeats"| DB
    Worker -->|"RAG Pipeline & Retrieval"| Qdrant

    API -->|"Chat Streaming"| Groq["Groq API (openai/gpt-oss-120b)"]
    API -.->|"OAuth2 / Changes Sync"| Drive["Google Drive API"]
    API -.->|"Async Traces"| Langfuse["Langfuse SDK"]
    API -.->|"Negative Feedback Alerts"| Resend["Resend Email API"]
    Worker -.->|"Judge & Eval Generation"| NIM["NVIDIA NIM / Groq"]
```

### Engineering Trade-offs in This Design

- **Decoupled evaluation worker over API background tasks:** Running multi-strategy RAGAS benchmarks inside FastAPI request tasks risks losing long-running jobs during reloads or container restarts. `POST /api/v1/evaluation/benchmark` inserts a `queued` row enforced by a partial unique index (`uq_evaluation_run_active_owner`, max one active run per user), and `python -m app.worker` claims jobs with a 90-second heartbeat lease and automatic stale-run recovery.
- **SQLite WAL locally, PostgreSQL in containers:** Local development defaults to zero-dependency `sqlite:///./rag_app.db` tuned with WAL mode, `busy_timeout=5000`, and foreign keys enforced via SQLAlchemy connect listeners, while Docker Compose runs PostgreSQL 16 (`psycopg2`) preceded by a one-shot `db-migrate` Alembic service.
- **Explicit Groq concurrency & fallback control:** `GroqLLMClient` disables the SDK's internal retries (`max_retries=0`) and manages its own process-wide concurrency semaphore, minimum interval pacing, shared 429 cooldown timer, and `models.list()` fallback selection so evaluation bursts and streaming chat do not spin into retry storms.
- **Startup-hydrated BM25:** Persisting chunks in `document_chunks` lets FastAPI rehydrate the in-process `BM25Index` on boot without re-parsing files. The trade-off is single-process index state—horizontally scaling multiple backend API replicas would require sharing sparse search externally (noted in [Future Improvements](#future-improvements)).
- **CPU-first local embeddings & optional cross-encoder skip:** Using FastEmbed ONNX (`BAAI/bge-small-en-v1.5`) avoids shipping PyTorch purely for embeddings, and `RERANKER_FORCE_FALLBACK=true` skips loading `sentence-transformers` on low-RAM hosts while retaining dense + BM25 + RRF retrieval.

## Technology Stack

| Layer | Technologies Used |
| --- | --- |
| **Frontend** | Next.js `15.5.29` (App Router), React `18.3.1`, TypeScript `5.6.3`, Tailwind CSS `3.4.15`, `react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `rehype-highlight`, `katex`, `pdfjs-dist`, Material Symbols Outlined |
| **Backend** | Python `3.12`, FastAPI `0.162.0`, Uvicorn `0.54.0`, Pydantic `2.12.5`, `pydantic-settings`, SQLAlchemy `2.0.48`, Alembic `1.18.4`, `PyJWT`, `bcrypt`, `cryptography`, `httpx` |
| **Database** | PostgreSQL `16` (`psycopg2-binary`) in Compose; SQLite (WAL mode) for local dev |
| **Vector Store & Sparse Search** | Qdrant (`qdrant-client 1.20.0`, gRPC-first with REST fallback, or `:memory:`), `rank-bm25` (`BM25Okapi`) |
| **Embeddings & Reranking** | `fastembed 0.9.1` (`BAAI/bge-small-en-v1.5`, 384 dims), `sentence-transformers 6.0.0` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| **LLM Providers & Orchestration** | LangGraph `1.2.11`, Groq (`groq 0.37.1`, default `openai/gpt-oss-120b`), NVIDIA NIM OpenAI-compatible HTTP client (`nvidia/nemotron-3-ultra-550b-a55b` for eval) |
| **Document Parsing** | `pypdf 6.21.4`, `python-docx 1.2.0`, `openpyxl 3.1.5`, Python stdlib `csv` |
| **Integrations & Observability** | Google Drive API (`google-api-python-client`, `google-auth`), Google Picker API, Langfuse (optional SDK + built-in trace/PII pipeline), Resend REST API, Cloudinary (optional avatars) |
| **Dev, Security & Infra** | Docker & Docker Compose, Nginx `1.31`, GitHub Actions, `pytest`, `ruff`, `bandit`, `pip-audit`, ESLint |

## Project Structure

```text
.
├── .github/workflows/ci-cd.yml     # Backend checks, frontend build, GHCR image publishing
├── backend/
│   ├── alembic/                    # Schema migrations (initial, Drive OAuth, feedback, worker leases)
│   ├── app/
│   │   ├── api/v1/                 # FastAPI route handlers (auth, account, chat, documents, guest, etc.)
│   │   ├── chunking/               # fixed, recursive, semantic, and agentic chunkers + benchmark
│   │   ├── connectors/             # Google Drive OAuth2, Picker, Changes sync, mock fixtures
│   │   ├── core/                   # Settings, security (JWT/bcrypt/Fernet/rate limiter), logging, errors
│   │   ├── db/                     # SQLAlchemy engine setup + 18 ORM models
│   │   ├── embeddings/             # FastEmbed BGE provider
│   │   ├── evaluation/             # RAGAS-style evaluator, 5 metrics, golden dataset
│   │   ├── experiments/            # Consistent-hash A/B router + Z-test analytics
│   │   ├── generation/             # Groq client, NVIDIA NIM client, XML prompt templates
│   │   ├── guardrails/             # Input injection/topic guard, relevance gate, citations, output check
│   │   ├── ingestion/              # File validation, format parsers, cleaner, ingestion pipeline
│   │   ├── intelligence/           # LangGraph workflow DAG, query router, transformer, memory, multi-query
│   │   ├── observability/          # Trace & span persistence, Langfuse bridge, PII masking
│   │   ├── reranking/              # Cross-encoder wrapper + heuristic fallback
│   │   ├── retrieval/              # Qdrant client, BM25 index, RRF fusion, hybrid retriever
│   │   ├── schemas/                # Pydantic request/response contracts
│   │   ├── services/               # Streaming upload lifecycle, preview extraction, Resend email alerts
│   │   ├── main.py                 # App factory, CORS/GZip/ServerTiming middleware, lifespan warmup
│   │   └── worker.py               # Async evaluation queue consumer with heartbeat & lease reaper
│   ├── tests/                      # 30 pytest test modules (175 tests)
│   ├── requirements.txt            # Pinned runtime dependencies
│   ├── requirements-dev.txt        # Test, lint, and audit dependencies
│   └── serve.py                    # Dual-stack IPv6/IPv4 Uvicorn dev launcher (watches app/ only)
├── docs/                           # Architecture notes, milestone history, DEPLOYMENT.md, screenshots/
├── frontend/
│   ├── public/                     # pdf.worker.min.mjs and Google Drive asset
│   ├── scripts/smooth-stream.test.mjs
│   └── src/
│       ├── app/                    # App Router pages ((workspace), /c/[id], /auth/*, /eval, /traces, legal)
│       ├── components/             # Ask UI, PromptCapsule, DocumentPreviewModal, VaultView, TelemetryView, etc.
│       └── lib/                    # Typed API/SSE client, LRU conversation cache, smooth streamer, types
├── nginx/default.conf.template     # Reverse proxy with SSE buffering disabled and security headers
├── scripts/                        # Standalone CLI benchmarks & phase demos
├── Dockerfile                      # Multi-stage builds for frontend-runtime and backend-runtime
├── docker-compose.yml              # Full 7-service local stack (PostgreSQL, Qdrant, worker, Nginx, etc.)
├── docker-compose.prod.yml         # Production GHCR image & required-secret overrides
├── .env.example                    # Root environment template
└── .env.production.example         # Production environment template
```

## Getting Started

### Prerequisites

- **Docker setup:** Docker Desktop or Docker Engine with Compose v2.
- **Local non-Docker setup:** Python `3.12+` and Node.js `20+` (CI uses Node `24`).
- **Optional API keys:**
  - `GROQ_API_KEY` for live chat responses (required for live non-test completions; without it, offline deterministic responses only run under `APP_ENV=testing`).
  - `NVIDIA_API_KEY` if you want RAGAS benchmark generation/judging routed to `nvidia/nemotron-3-ultra-550b-a55b` instead of Groq.
  - Google OAuth/Drive credentials and Langfuse/Resend keys only if you enable those integrations.

### Option A: Quick Start with Docker Compose

1. Clone the repository and create your root environment file:

   ```sh
   git clone <repository-url>
   cd "Production RAG Chatbot with Eval & Observability"
   cp .env.example .env
   ```

   On Windows PowerShell:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Edit `.env` and add `GROQ_API_KEY` (plus `NVIDIA_API_KEY` or Google OAuth values if needed). Leave `GOOGLE_DRIVE_MOCK_MODE=true` and `LANGFUSE_MOCK_MODE=true` if you do not have those credentials configured yet.

3. Build and start the full stack (`postgres`, `qdrant`, `db-migrate`, `backend`, `evaluation-worker`, `frontend`, `nginx`):

   ```sh
   docker compose up --build -d
   docker compose ps
   ```

4. Open `http://localhost:3000`. Nginx serves the Next.js app and forwards `/api/` to FastAPI.

### Option B: Local Setup Without Docker

By default, without Docker, the backend uses SQLite (`sqlite:///./rag_app.db`) and Qdrant's in-memory engine (`:memory:`).

1. **Create a `.env` file at the repository root:**

   ```sh
   cp .env.example .env
   ```

   Add your `GROQ_API_KEY` to `.env`. (Note: root `.env` is read automatically by `backend/app/core/config.py`, and its defaults match current config—prefer root `.env.example` over `backend/.env.example`.)

2. **Install backend dependencies:**

   ```sh
   python -m venv .venv
   # Linux/macOS: source .venv/bin/activate
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   python -m pip install -r backend/requirements-dev.txt
   ```

3. **Initialize or migrate the database:**

   On startup, `init_db()` runs `Base.metadata.create_all()` automatically for a fresh SQLite database. If you are pointing `DATABASE_URL` at PostgreSQL or upgrading an existing DB:

   ```sh
   cd backend
   alembic upgrade head
   cd ..
   ```

4. **Install frontend dependencies and point it at the backend port:**

   ```sh
   cd frontend
   npm ci
   ```

   Create `frontend/.env.local` matching the backend port you intend to run on (`serve.py` defaults to `8001`; `api.ts` falls back to `http://localhost:8000/api/v1` when unset):

   ```env
   NEXT_PUBLIC_API_URL=http://localhost:8001/api/v1
   ```

## Environment Variables

Do not commit real secrets or `.env` / `.env.production` files.

### Core App, Database & Auth

| Variable | Default (`.env.example` / `config.py`) | Purpose |
| --- | --- | --- |
| `APP_ENV` | `development` | `development`, `testing`, or `production` (`testing` enables offline mocks & skips rate limiting) |
| `DEBUG` | `false` | Verbose `DEBUG` logging when `true` |
| `DATABASE_URL` | `sqlite:///./rag_app.db` | SQLAlchemy URL; Compose overrides to `postgresql+psycopg2://ragvion:...@postgres:5432/ragvion` |
| `POSTGRES_PASSWORD` | `ragvion_local_only` | Password for Compose PostgreSQL container |
| `JWT_SECRET_KEY` | dev placeholder | HS256 JWT signing secret (`openssl rand -hex 32` in prod) |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | Access JWT lifetime |
| `REFRESH_TOKEN_EXPIRE_DAYS` | `14` | Rotating refresh session lifetime |
| `FRONTEND_URL` | `http://localhost:3000` | Public UI origin |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed CORS origins |
| `NEXT_PUBLIC_API_URL` | `/api/v1` (Docker) / `http://localhost:8000/api/v1` (fallback) | Baked into Next.js client at build time |

### LLM Providers, Embeddings & Retrieval

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | `""` | Primary chat & query-intelligence LLM API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Primary chat model (fast tasks auto-select `openai/gpt-oss-20b` when available) |
| `GROQ_TEMPERATURE` / `GROQ_MAX_TOKENS` | `0.1` / `1024` | Generation sampling and completion cap |
| `GROQ_MAX_CONCURRENT_REQUESTS` | `1` (`.env.example`) / `4` (`config.py`) | Concurrent request cap in `GroqLLMClient` |
| `GROQ_MIN_REQUEST_INTERVAL_SECONDS` | `2.2` (`.env.example`) / `0.05` (`config.py`) | Minimum delay between Groq calls |
| `NVIDIA_API_KEY` | `""` | Optional NVIDIA NIM key for evaluation generation & judging |
| `NVIDIA_NEMOTRON_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` | Evaluator model when `NVIDIA_API_KEY` is set |
| `NVIDIA_NIM_BASE_URL` | `https://integrate.api.nvidia.com/v1` | OpenAI-compatible NIM endpoint |
| `QDRANT_URL` / `QDRANT_API_KEY` | `:memory:` / `""` | Qdrant `:memory:`, Docker `http://qdrant:6333`, or Qdrant Cloud URL |
| `QDRANT_COLLECTION_NAME` | `production_rag_docs` | Vector collection name |
| `EMBEDDING_MODEL_NAME` / `EMBEDDING_DIMENSION` | `BAAI/bge-small-en-v1.5` / `384` | FastEmbed ONNX model name and vector width |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker model |
| `RERANKER_FORCE_FALLBACK` | `false` | Set `true` on low-RAM hosts to skip PyTorch cross-encoder weights and use lexical overlap |
| `MAX_UPLOAD_SIZE_MB` / `MAX_UPLOAD_SIZE_BYTES` | `50` / `52428800` | Maximum individual upload file size |

### Evaluation Worker, Integrations & Observability

| Variable | Default | Purpose |
| --- | --- | --- |
| `EVALUATION_WORKER_COUNT` | `1` | Async worker loops inside `python -m app.worker` |
| `EVALUATION_MAX_CONCURRENCY` | `2` | Max concurrent eval cases (overridden to `NVIDIA_EVALUATION_MAX_CONCURRENCY=3` with NIM) |
| `EVALUATION_QUEUE_POLL_SECONDS` | `2` | Database queue poll interval |
| `EVALUATION_WORKER_LEASE_SECONDS` | `90` | Heartbeat expiration before stale running benchmarks are requeued |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | `""` | Google OAuth2 credentials (login + Drive connector) |
| `GOOGLE_OAUTH_REDIRECT_URI` | `http://localhost:3000/auth/callback` | Registered OAuth callback URL |
| `DRIVE_TOKEN_ENCRYPTION_KEY` | `""` | Secret used to derive Fernet key for persisted Drive tokens (falls back to `JWT_SECRET_KEY`) |
| `GOOGLE_DRIVE_MOCK_MODE` | `true` | Uses local mock Drive fixtures when `true` |
| `GOOGLE_PICKER_API_KEY` / `GOOGLE_APP_ID` | `""` | Enables Google Picker UI when set alongside `GOOGLE_CLIENT_ID` |
| `LANGFUSE_ENABLED` / `LANGFUSE_MOCK_MODE` | `true` / `true` | Disables external Langfuse HTTP export while still logging SQL trace waterfalls locally |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | `""` / `""` / `https://cloud.langfuse.com` | Langfuse Cloud or self-hosted credentials |
| `LANGFUSE_MASK_PII` | `true` | Redacts emails, API keys, phone numbers, and card patterns in trace payloads |
| `RESEND_API_KEY` / `OWNER_NOTIFICATION_EMAIL` / `EMAIL_FROM` | `""` / `owner@example.com` / `"Ragvion <onboarding@resend.dev>"` | Backend-only owner email notifications when negative feedback is submitted |
| `CLOUDINARY_CLOUD_NAME` / `CLOUDINARY_API_KEY` / `CLOUDINARY_API_SECRET` | `""` | Optional avatar storage (falls back to `backend/data/avatars/`) |

Production deployments also use `.env.production.example` variables (`RAGVION_DOMAIN`, `RAGVION_BACKEND_IMAGE`, `RAGVION_FRONTEND_IMAGE`, `HTTP_PORT=80`). See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for container rollout and backup procedures.

## Running the Application

### Local Services (without Docker)

Run the API, background evaluation worker (optional unless running benchmarks), and Next.js frontend in separate terminals from the repository root:

```sh
# Terminal 1 — FastAPI API on port 8001 (dual-stack IPv4/IPv6 launcher; reloads only on backend/app edits)
cd backend
python serve.py 8001

# Terminal 2 — Async evaluation benchmark worker (required to process queued RAGAS runs)
cd backend
python -m app.worker

# Terminal 3 — Next.js development server on http://localhost:3000
cd frontend
npm run dev
```

Wait ~5–15 seconds on first boot while FastEmbed downloads `BAAI/bge-small-en-v1.5` (~67 MB) and caches model weights locally.

### Running Tests and Checks

The test suite mocks LLM calls and embedding downloads cleanly so all checks run offline:

```sh
# Backend checks (175 pytest cases across 30 modules)
pytest -q backend/tests
ruff check --isolated --select E4,E7,E9,F --ignore F401,F841,E741 backend/app backend/tests
bandit -r backend/app -ll

# Frontend checks
cd frontend
npm run lint
npm run build
npm run test:stream
```

### Standalone CLI Benchmarks & Demos

The `scripts/` directory includes self-contained CLI scripts covering chunking, retrieval strategies, query intelligence, guardrails, Drive import, evaluation, observability, and A/B experiments:

```sh
python scripts/run_chunking_benchmark.py
python scripts/run_retrieval_benchmark.py
python scripts/run_rag_evaluation.py
python scripts/run_ab_experiment_demo.py
```

## RAG Pipeline Internals

### Ingestion, Normalization & Chunking

- **Validation (`backend/app/ingestion/parsers.py`):** Checks extension membership, non-zero size, header magic bytes (`%PDF-`, `PK\x03\x04` for DOCX/XLSX, null-byte absence in text files), and rejects executable MIME types. Scanned image-only PDFs with zero extractable text raise a descriptive ingestion error rather than indexing empty vectors (OCR is not implemented).
- **Text cleaning (`backend/app/ingestion/cleaner.py`):** Runs 9 cleanup passes including Private Use Area glyph removal (`U+E000–U+F8FF`), NFKC normalization, PDF ligature replacement (`ﬁ` → `fi`, `ﬂ` → `fl`), hyphen-across-newline rejoining (`(\w+)-\s*\n\s*(\w+)`), and newline collapsing.
- **Chunking strategies (`backend/app/chunking/`):**
  - `recursive` (default): Splits progressively across `["\n\n", "\n", ". ", "? ", "! ", " ", ""]`, preserves `page_number` boundaries from `page_texts`, carries forward trailing overlap text, and stores Markdown heading breadcrumbs (`H1 > H2 > ...`).
  - `fixed`: Sliding character window (`step = chunk_size - chunk_overlap`).
  - `semantic`: Embeds sentence blocks via FastEmbed, measures cosine distance `1 - cos(v_i, v_{i+1})` between neighbors, and splits at the 85th-percentile distance spikes within min/max character guards.
  - `agentic`: Uses Groq to place `<<<CHUNK_SPLIT>>>` boundary tags inside 3,500-character windows, validates >=75% verbatim preservation, and falls back to `recursive` on error or offline mode.

### Hybrid Retrieval, Reranking & Relevance Gating

```mermaid
flowchart LR
    Q["User Query"] --> IG["InputGuardrail"]
    IG --> QR["QueryRouter"]
    QR -->|"Greeting / General Knowledge"| GEN_ONLY["Groq Direct Stream"]
    QR -->|"Document / Hybrid Intent"| QT["QueryTransformer (direct / rewrite / decompose / hyde / step_back / multi_query)"]
    QT --> DEN["Dense Search (BGE-small + Qdrant Cosine)"]
    QT --> LEX["Sparse Search (BM25Okapi)"]
    DEN --> RRF["Reciprocal Rank Fusion (k=60) + 30-Word Dedup"]
    LEX --> RRF
    RRF -->|"hybrid_rerank"| CR["Cross-Encoder (ms-marco-MiniLM-L-6-v2)"]
    RRF -->|"hybrid / dense / bm25"| RG["RelevanceGate"]
    CR --> RG
    RG -->|"Evidence Passes"| RAG_GEN["XML Prompt -> Groq -> Citation & Grounding Check"]
    RG -->|"No Evidence + General Allowed"| GEN_ONLY
    RG -->|"Explicit Doc Query + No Evidence"| REFUSE["Grounded Refusal"]
```

- **Qdrant connection management (`backend/app/retrieval/vector_qdrant.py`):** Uses a shared pooled client with automatic gRPC probing (`QDRANT_PREFER_GRPC=true`) that falls back to HTTP REST on failure, retries transient network/SSL timeouts with jittered exponential backoff, self-heals missing payload indexes (`document_id`, `user_id`, `workspace_id`, `source_type`), and strips tokens from error logs.
- **Query embedding LRU cache:** `HybridRetriever` caches the last 1,024 normalized query vectors keyed by `(model_name, sha256(query))`.
- **Overview query handling (`RelevanceGate`):** Summary questions (`summarize this document`, `what is this about`) expand `top_k` to at least `8` and relax strict lexical query-term overlap checks so broad conceptual queries do not fail keyword gating.
- **Prompt & output safety:** Retrieved context is wrapped in `<retrieved_context>` tags with indirect prompt directives redacted; user highlights sit in `<selected_text_context>` separate from `<actual_user_question>`. `OutputGuardrail` computes content-word and numeric overlap against source chunks, penalizes phantom `[Source N]` indices by `-0.25`, and classifies responses as `low`, `medium`, or `high` hallucination risk.

## API Overview

Interactive Swagger/OpenAPI docs are served at `http://localhost:8001/docs` (or `/api/v1` behind Nginx). Below are the core route groups and key endpoints under `/api/v1`:

| Group | Base Path | Key Operations |
| --- | --- | --- |
| **Health** | `/api/v1/health` | API status, config summary, cached Qdrant vector count |
| **Auth** | `/api/v1/auth` | Email `register`, `login`, `verify-email`, `forgot-password`, `reset-password`, `change-password`, rotating `refresh`, `logout`, `google/url`, `google/callback`, `me` |
| **Account & Workspaces** | `/api/v1/account`, `/api/v1/workspaces` | Profile, preferences (`PUT /preferences`), 5 MB avatar upload/delete, `DELETE /account` cascade purge, workspace CRUD |
| **Documents** | `/api/v1/documents` | `POST /upload` (sync or `async_process=true`), `GET /{id}/status`, `GET /{id}/content`, `GET /{id}/preview`, `POST /{id}/rechunk`, `POST /{id}/retry`, `POST /benchmark`, `DELETE /{id}`, `GET /stats` |
| **Retrieval** | `/api/v1/retrieval` | `POST /search` (stage latency breakdown), `POST /compare` (4-strategy benchmark + Jaccard overlap) |
| **Chat & Conversations** | `/api/v1/chat` | `POST /stream` (SSE `status`, `token`, `sources`, `metadata`, `done`), `POST /completions` (LangGraph DAG), conversation CRUD, `PATCH /{id}/state` (pin/unread/archive), cursor-paginated `GET /.../messages`, `PATCH` turn edit |
| **Google Drive** | `/api/v1/connectors/gdrive` | `oauth/url`, `oauth/callback`, `disconnect`, `picker-config`, `test`, `PUT /folder`, `GET /files`, `POST /sync` (Changes API), `POST /import`, `POST /batch-import` |
| **Guest Sandbox** | `/api/v1/guest` | Stateless 30-min TTL `/documents/upload`, `/preview`, `/chat/stream`, `/evaluation/dataset`, `/evaluation/benchmark`, `POST /feedback` |
| **Evaluation** | `/api/v1/evaluation` | `GET /dataset`, custom dataset CRUD, `POST /benchmark` (`202 Accepted`), `GET /runs/{id}`, `POST /runs/{id}/cancel`, `POST /runs/{id}/resume`, `POST /score` |
| **Observability** | `/api/v1/observability` | `GET /stats`, `GET /traces`, `GET /traces/{trace_id}`, `POST /feedback` (records rating + enqueues Resend email alert on negative scores) |
| **Experiments** | `/api/v1/experiments` | List/create experiments, `/assignment`, `/report` (two-proportion Z-test) |

### Example Requests

**Upload a document (async background indexing):**

```sh
curl -X POST "http://localhost:8001/api/v1/documents/upload?async_process=true&strategy=recursive" \
  -H "Authorization: Bearer <access_token>" \
  -F "file=@architecture.pdf"
```

**Stream a grounded answer over SSE:**

```sh
curl -N -X POST "http://localhost:8001/api/v1/chat/stream" \
  -H "Authorization: Bearer <access_token>" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "How does hybrid retrieval merge dense and sparse ranks?",
    "workspace_id": "<workspace_id>",
    "strategy": "hybrid_rerank",
    "query_mode": "rewrite",
    "top_k": 4
  }'
```

SSE frames stream incrementally as `event: status`, `event: token` (`{"delta": "..."}`), `event: sources`, `event: metadata`, and `event: done`.

**Queue an asynchronous RAGAS evaluation benchmark (`202 Accepted`):**

```sh
curl -X POST "http://localhost:8001/api/v1/evaluation/benchmark" \
  -H "Authorization: Bearer <access_token>" \
  -H "Content-Type: application/json" \
  -d '{
    "strategies": ["dense", "bm25", "hybrid", "hybrid_rerank"],
    "top_k": 3
  }'
```

Poll progress with `GET /api/v1/evaluation/runs/{run_id}` until `status` reaches `completed`, `partially_completed`, `failed`, or `cancelled`.

## Evaluation and Observability

### RAGAS Evaluation Pipeline (`backend/app/evaluation/`)

Ragvion evaluates retrieval strategies side-by-side against either the built-in 5-sample golden dataset (`eval-rag-*`, `eval-astro-*`) or user-imported CSV/JSON custom datasets across five normalized `[0.0, 1.0]` metrics:

| Metric | How It Is Computed |
| --- | --- |
| **Faithfulness** | Prompts the judge LLM (`NvidiaNemotronClient` when `NVIDIA_API_KEY` is configured, else `GroqLLMClient`) to count claims supported by context (`supported_claims / total_claims`), with a heuristic lexical fallback when running offline |
| **Answer Relevance** | FastEmbed cosine similarity between question and generated answer, rescaled `(cos + 1) / 2` |
| **Context Precision** | Mean Average Precision across ranks `1..K` using ground-truth lexical overlap (`>= 0.12`) or semantic similarity (`>= 0.40`) |
| **Context Recall** | Fraction of ground-truth sentences supported by the retrieved context pool (`>= 0.35` lexical overlap) |
| **Semantic Similarity** | FastEmbed cosine similarity between generated answer and ground truth, rescaled `(cos + 1) / 2` |

Each strategy receives a composite `overall_rag_score`:

```text
overall_rag_score = 0.30 * faithfulness + 0.25 * answer_relevance + 0.25 * context_precision + 0.20 * context_recall
```

If a benchmark hits rate-limit 429s mid-run or a worker restarts unexpectedly, completed per-case metrics stay saved in `evaluation_runs.metrics_json`. Users can click **Resume failed cases** (`POST /api/v1/evaluation/runs/{run_id}/resume`) without re-running completed samples.

### Tracing, Waterfalls & Alerts (`backend/app/observability/`)

- **Persisted execution waterfalls:** Every RAG request records hierarchical spans (`Input Validation`, `Query Routing`, `Query Processing`, `Retrieval` with nested `Query Embedding`, `Vector Search`, `BM25 Retrieval`, `Reciprocal Rank Fusion`, `Cross-Encoder Reranking` sub-spans, `Relevance Filtering`, `Context Assembly`, `LLM Generation And Streaming`, `Grounding Validation And Citation Extraction`, and `Response Delivery`).
- **Dual-mode Langfuse export:** Traces persist locally to `trace_logs` in SQL even when `LANGFUSE_MOCK_MODE=true`. Setting live Langfuse keys dispatches traces in background daemon threads without blocking HTTP responses.
- **PII redaction:** When `LANGFUSE_MASK_PII=true`, `PIIMasker` strips emails, `gsk_`/`sk-` keys, phone numbers, and 13–16 digit card numbers before trace persistence or export.
- **Negative feedback alerts:** Thumbs-down ratings store structured reasons in `response_feedback` and enqueue background Resend email alerts (with idempotency keys and exponential retry) when `RESEND_API_KEY` and `OWNER_NOTIFICATION_EMAIL` are configured.

## Future Improvements

- **Wire the A/B Experiment Matrix into the UI:** The `/api/v1/experiments/*` endpoints and `fetchExperimentReport` client helper already compute consistent-hashed variant splits and two-proportion Z-tests, but `TelemetryView.tsx` does not render an experiment comparison panel yet.
- **Externalize sparse search for multi-replica API scaling:** `BM25Index` currently lives in each Python process's RAM and hydrates from PostgreSQL on boot. Running multiple backend replicas behind a load balancer will require moving sparse/hybrid search into Qdrant sparse vectors or a shared search service.
- **OCR support for scanned PDFs:** Scanned image-only PDFs currently fail validation cleanly; adding optional Tesseract or multimodal OCR extraction during `PDFParser` would widen document support.
- **Object storage backend for uploaded files:** Uploaded files currently reside on local disk / the `ragvion_storage` Compose volume. Supporting S3-compatible storage would decouple stateless API containers from persistent host volumes.
- **Sync older `docs/` milestone files:** Earlier milestone walkthroughs in `docs/` (`API_DOCUMENTATION.md`, `CODE_WALKTHROUGH.md`, `FRONTEND_ARCHITECTURE.md`) still reference early Milestone 1–9 defaults such as `llama-3.3-70b-versatile` or `WorkspaceView.tsx`. Treat root `.env.example`, `backend/app/core/config.py`, and `docs/DEPLOYMENT.md` as the current source of truth.

## Contributing

1. Fork the repository and create a branch from `main`.
2. Ensure backend formatting, security scans, and all 175 tests pass:

   ```sh
   python -m pip install -r backend/requirements-dev.txt
   ruff check --isolated --select E4,E7,E9,F --ignore F401,F841,E741 backend/app backend/tests
   bandit -r backend/app -ll
   pytest -q backend/tests
   ```

3. Ensure frontend linting, build, and stream tests pass:

   ```sh
   cd frontend
   npm ci
   npm run lint
   npm run build
   npm run test:stream
   ```

4. Keep `.env`, `.env.production`, and user-specific credentials out of commits, and open a pull request describing the change.
