"""Application Configuration Module using Pydantic Settings.

Loads, validates, and provides type-safe configuration values from environment variables
and .env files with sensible defaults.
"""

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application settings schema.

    All properties are type-checked at initialization. If an invalid value is supplied,
    Pydantic raises a ValidationError at startup, preventing runtime failures.
    """

    # --- Application Identity ---
    APP_NAME: str = Field(
        default="Ragvion", description="Name of the application service"
    )
    APP_TAGLINE: str = Field(
        default="Enterprise Production RAG Platform with Observability, Citations & Guardrails",
        description="Official platform tagline",
    )
    APP_ENV: Literal["development", "testing", "production"] = Field(
        default="development", description="Operational environment"
    )
    DEBUG: bool = Field(default=False, description="Debug mode flag")
    API_V1_STR: str = Field(
        default="/api/v1", description="URL prefix for version 1 API routes"
    )

    # --- Relational Database (SQLite / PostgreSQL) ---
    DATABASE_URL: str = Field(
        default="sqlite:///./rag_app.db",
        description="SQL connection string (SQLite for local, PostgreSQL for AWS RDS/Neon/Supabase).",
    )
    DB_POOL_SIZE: int = Field(default=5, ge=1, le=50)
    DB_MAX_OVERFLOW: int = Field(default=5, ge=0, le=50)
    DB_POOL_TIMEOUT_SECONDS: int = Field(default=15, ge=5, le=120)
    DB_POOL_RECYCLE_SECONDS: int = Field(
        default=1800,
        ge=60,
        le=7200,
        description="Recycle idle DB connections to avoid stale TCP/TLS sockets (use 1800 for RDS, 300 for serverless).",
    )
    DB_SSL_MODE: str = Field(
        default="",
        description="Optional psycopg2 sslmode (e.g. 'require', 'verify-full'). Auto-set to 'require' for *.rds.amazonaws.com in production.",
    )
    RATE_LIMIT_BACKEND: Literal["database", "memory"] = Field(
        default="database",
        description="Rate limit backing store: 'database' for multi-replica consistency, 'memory' for single-container deployments.",
    )
    BM25_DB_SYNC_INTERVAL_SECONDS: float = Field(
        default=5.0,
        ge=0.25,
        le=300.0,
        description="Minimum seconds between incremental BM25 DB fingerprint checks per (user, workspace).",
    )

    # --- Authentication (Google OAuth2 & JWT) ---
    GOOGLE_CLIENT_ID: str = Field(default="", description="Google OAuth2 Client ID")
    GOOGLE_CLIENT_SECRET: str = Field(
        default="", description="Google OAuth2 Client Secret"
    )
    FRONTEND_URL: str = Field(
        default="http://localhost:3000", description="Primary frontend origin URL"
    )
    GOOGLE_OAUTH_REDIRECT_URI: str = Field(
        default="http://localhost:3000/auth/callback",
        description="Google OAuth2 callback URI matching Google Cloud Console",
    )
    CORS_ORIGINS: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        description="Comma-separated allowed CORS origins",
    )
    JWT_SECRET_KEY: str = Field(
        default="temporary_development_secret_key_change_in_production",
        description="Secret key for signing JWT tokens",
    )
    JWT_ALGORITHM: str = Field(
        default="HS256", description="JWT cryptographic algorithm"
    )
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default=60, description="Short-lived access token lifetime (minutes)"
    )
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(
        default=14, description="Refresh token lifetime (days)"
    )
    GUEST_DOC_TTL_MINUTES: int = Field(
        default=30,
        ge=1,
        le=240,
        description="Ephemeral TTL for temporary guest document sessions (minutes)",
    )

    # --- Cloudinary Storage (Avatars, Thumbnails, Profile Images) ---
    CLOUDINARY_CLOUD_NAME: str = Field(
        default="", description="Cloudinary account cloud name"
    )
    CLOUDINARY_API_KEY: str = Field(default="", description="Cloudinary API key")
    CLOUDINARY_API_SECRET: str = Field(default="", description="Cloudinary API secret")

    # --- Groq LLM Inference Settings ---
    GROQ_API_KEY: str = Field(
        default="",
        description="API key for Groq Cloud. Can be left empty for mocked/offline testing.",
    )
    GROQ_MODEL: str = Field(
        default="openai/gpt-oss-120b",
        description="Default Groq LLM model identifier for generation.",
    )
    GROQ_TEMPERATURE: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature. Low values (0.1) enforce deterministic factual grounding.",
    )
    GROQ_MAX_TOKENS: int = Field(
        default=2048,
        ge=64,
        le=8192,
        description="Maximum number of completion tokens generated per query.",
    )
    GROQ_MAX_CONCURRENT_REQUESTS: int = Field(default=4, ge=1, le=32)
    GROQ_MIN_REQUEST_INTERVAL_SECONDS: float = Field(default=0.05, ge=0.0, le=60.0)
    GROQ_MAX_RETRIES: int = Field(default=4, ge=0, le=8)
    GROQ_MAX_RATE_LIMIT_RETRIES: int = Field(default=1, ge=0, le=3)
    GROQ_REQUEST_TIMEOUT_SECONDS: float = Field(default=30.0, ge=5.0, le=300.0)
    # Benchmark answer generation and evaluation judging. Normal chat stays on Groq.
    NVIDIA_API_KEY: str = Field(
        default="", description="NVIDIA NIM API key for benchmark evaluation."
    )
    NVIDIA_NEMOTRON_MODEL: str = Field(default="nvidia/nemotron-3-ultra-550b-a55b")
    NVIDIA_NIM_BASE_URL: str = Field(default="https://integrate.api.nvidia.com/v1")
    NVIDIA_EVALUATION_MAX_TOKENS: int = Field(default=1024, ge=64, le=8192)
    NVIDIA_REQUEST_TIMEOUT_SECONDS: float = Field(default=60.0, ge=5.0, le=300.0)
    NVIDIA_EVALUATION_MAX_CONCURRENCY: int = Field(default=3, ge=1, le=16)
    EVALUATION_REQUEST_TIMEOUT: float = Field(default=60.0, ge=5.0, le=300.0)
    EVALUATION_RETRY_LIMIT: int = Field(default=2, ge=0, le=8)
    EVALUATION_CASE_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    EVALUATION_RATE_LIMIT_RETRIES: int = Field(default=2, ge=0, le=8)
    EVALUATION_STALL_THRESHOLD_SECONDS: float = Field(default=120.0, ge=5.0, le=3600.0)
    EVALUATION_MAX_CONCURRENCY: int = Field(default=2, ge=1, le=16)
    EVALUATION_WORKER_COUNT: int = Field(default=1, ge=1, le=16)
    EVALUATION_EMBEDDED_WORKER: bool = Field(
        default=True,
        description="Run lightweight in-process evaluation worker during API lifespan when not in testing mode.",
    )
    EVALUATION_QUEUE_POLL_SECONDS: float = Field(default=0.5, ge=0.1, le=60.0)
    EVALUATION_IDLE_POLL_MAX_SECONDS: float = Field(
        default=30.0,
        ge=1.0,
        le=600.0,
        description="Maximum exponential backoff between empty evaluation queue polls (reduces RDS CPU credits & idle load).",
    )
    EVALUATION_WORKER_LEASE_SECONDS: int = Field(default=90, ge=30, le=3600)
    SSE_IDLE_TIMEOUT_SECONDS: float = Field(default=60.0, ge=5.0, le=600.0)
    SSE_EVAL_IDLE_TIMEOUT_SECONDS: float = Field(default=300.0, ge=10.0, le=1800.0)
    EVALUATION_CASE_TIMEOUT_SECONDS: float = Field(default=180.0, ge=10.0, le=3600.0)
    EVALUATION_PROVIDER_WAIT_TIMEOUT_SECONDS: float = Field(
        default=300.0, ge=0.0, le=1800.0
    )
    EVALUATION_HEARTBEAT_INTERVAL_SECONDS: float = Field(default=10.0, ge=2.0, le=120.0)

    # --- Durable Document Ingestion Worker Settings ---
    INGESTION_EMBEDDED_WORKER: bool = Field(
        default=True,
        description="Run background document ingestion worker during FastAPI lifespan when not externally disabled.",
    )
    INGESTION_QUEUE_POLL_SECONDS: float = Field(default=1.0, ge=0.2, le=60.0)
    INGESTION_IDLE_POLL_MAX_SECONDS: float = Field(
        default=30.0,
        ge=1.0,
        le=600.0,
        description="Maximum exponential backoff between empty ingestion queue polls (reduces RDS CPU credits & idle load).",
    )
    INGESTION_WORKER_LEASE_SECONDS: int = Field(default=120, ge=30, le=3600)
    INGESTION_HEARTBEAT_INTERVAL_SECONDS: float = Field(default=10.0, ge=2.0, le=120.0)
    INGESTION_MAX_RETRIES: int = Field(default=3, ge=0, le=10)
    INGESTION_EMBED_BATCH_SIZE: int = Field(default=32, ge=4, le=256)
    INGESTION_UPSERT_BATCH_SIZE: int = Field(default=64, ge=8, le=512)
    INGESTION_STALL_TIMEOUT_SECONDS: float = Field(default=300.0, ge=30.0, le=3600.0)

    # --- Embedding Model Settings ---
    EMBEDDING_MODEL_NAME: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Identifier for FastEmbed ONNX embedding model (~90MB RAM footprint).",
    )
    EMBEDDING_DIMENSION: int = Field(
        default=384,
        description="Vector dimensionality of the embedding model (384 for bge-small, 768 for bge-base).",
    )

    # --- Qdrant Vector Database Settings ---
    QDRANT_URL: str = Field(
        default=":memory:",
        description="Qdrant connection string: ':memory:' for tests, local path, or cloud cluster URL.",
    )
    QDRANT_API_KEY: str = Field(
        default="",
        description="API key for authenticated Qdrant Cloud clusters (optional for local/memory mode).",
    )
    QDRANT_COLLECTION_NAME: str = Field(
        default="production_rag_docs",
        description="Name of the Qdrant collection storing document chunk vectors.",
    )
    QDRANT_TIMEOUT_SECONDS: float = Field(
        default=45.0,
        ge=5.0,
        le=300.0,
        description="Network and SSL request timeout in seconds for Qdrant operations.",
    )
    QDRANT_PREFER_GRPC: bool = Field(
        default=True,
        description="Prefer persistent gRPC channel over HTTP REST for lower latency and TLS reuse.",
    )
    QDRANT_MAX_RETRIES: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum retry attempts on transient network or SSL timeout errors.",
    )

    # --- Advanced Retrieval & Reranking Settings ---
    RETRIEVAL_DEFAULT_STRATEGY: str = Field(
        default="hybrid",
        description="Default strategy: 'dense', 'bm25', 'hybrid', or 'hybrid_rerank'.",
    )
    RRF_K: int = Field(
        default=60,
        ge=1,
        le=200,
        description="Reciprocal Rank Fusion smoothing constant k (standard literature default: 60).",
    )
    RERANKER_MODEL_NAME: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model for re-ranking candidates (~80MB footprint, fast CPU inference).",
    )
    RERANKER_FORCE_FALLBACK: bool = Field(
        default=False,
        description="Use lightweight token-overlap reranking instead of loading the PyTorch cross-encoder (useful on low-memory hosts).",
    )
    RETRIEVAL_SCORE_THRESHOLD: float = Field(
        default=0.0,
        ge=0.0,
        description="Relevance score gating threshold to discard noise passages before LLM synthesis.",
    )

    # --- Query Intelligence & Conversation Memory ---
    DEFAULT_QUERY_MODE: str = Field(
        default="rewrite",
        description="Query processing strategy: 'direct', 'rewrite', 'decompose', 'hyde', 'step_back', 'multi_query'.",
    )
    MAX_CONVERSATION_TURNS: int = Field(
        default=6,
        ge=1,
        le=30,
        description="Maximum turns of historical dialogue retained for coreference and context window management.",
    )

    # --- Citations & Guardrails (Milestone 5) ---
    GUARDRAILS_ENABLED: bool = Field(
        default=True,
        description="Master switch for input/output guardrails and prompt injection checks.",
    )
    MAX_QUERY_LENGTH: int = Field(
        default=4096,
        ge=50,
        le=16384,
        description="Maximum allowed characters in a user query.",
    )
    MIN_DENSE_RELEVANCE_SCORE: float = Field(
        default=0.25,
        ge=-1.0,
        le=1.0,
        description="Minimum Cosine similarity score required to consider dense retrieval grounded.",
    )
    MIN_BM25_RELEVANCE_SCORE: float = Field(
        default=0.05,
        ge=0.0,
        description="Minimum BM25 score required to consider lexical retrieval grounded.",
    )
    MIN_RRF_RELEVANCE_SCORE: float = Field(
        default=0.015,
        ge=0.0,
        description="Minimum RRF score required to consider hybrid retrieval grounded.",
    )
    BLOCKED_TOPICS: str = Field(
        default="malware_creation,csam,self_harm,bomb_making,illegal_exploitation",
        description="Comma-separated list of restricted topic keywords/categories.",
    )
    HALLUCINATION_RISK_HIGH_THRESHOLD: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Minimum lexical/entity overlap grounding score below which hallucination risk is flagged high.",
    )

    # --- Ingestion & Chunking Defaults ---
    DEFAULT_CHUNK_SIZE: int = Field(
        default=500,
        ge=50,
        le=4000,
        description="Default target chunk size in characters for recursive chunking.",
    )
    DEFAULT_CHUNK_OVERLAP: int = Field(
        default=50,
        ge=0,
        le=1000,
        description="Default character overlap between adjacent chunks to maintain context continuity.",
    )
    MAX_UPLOAD_SIZE_MB: int = Field(
        default=50,
        ge=1,
        le=1024,
        description="Maximum allowable file upload size in megabytes.",
    )
    MAX_UPLOAD_SIZE_BYTES: int = Field(
        default=50 * 1024 * 1024,  # 50 MB
        description="Maximum allowable file upload size in bytes (protects memory).",
    )
    MAX_OOXML_UNCOMPRESSED_BYTES: int = Field(
        default=150 * 1024 * 1024,  # 150 MB
        ge=1024 * 1024,
        description="Maximum total uncompressed payload allowed inside OOXML (.docx/.xlsx) archives to prevent ZIP bombs.",
    )
    MAX_OOXML_ENTRY_COUNT: int = Field(
        default=10000,
        ge=10,
        description="Maximum ZIP archive entries permitted inside .docx/.xlsx files.",
    )
    MAX_OOXML_COMPRESSION_RATIO: float = Field(
        default=100.0,
        ge=5.0,
        description="Maximum allowable uncompressed/compressed ratio for archives expanding beyond 10 MB.",
    )
    PDF_OCR_ENABLED: bool = Field(
        default=True,
        description="Enable optional OCR fallback on scanned or low-text PDF pages when OCR backend is available.",
    )
    PDF_OCR_MIN_PAGE_CHARS: int = Field(
        default=30,
        ge=5,
        le=500,
        description="Minimum extracted non-whitespace characters per PDF page before invoking optional OCR.",
    )
    PDF_OCR_MAX_PAGES: int = Field(
        default=25,
        ge=1,
        le=200,
        description="Maximum pages per document to run OCR fallback on.",
    )

    @model_validator(mode="before")
    @classmethod
    def sync_upload_limits(cls, data: Any) -> Any:
        if isinstance(data, dict):
            mb = data.get("MAX_UPLOAD_SIZE_MB")
            raw_bytes = data.get("MAX_UPLOAD_SIZE_BYTES")
            if mb is not None:
                try:
                    mb_int = int(mb)
                    # If MAX_UPLOAD_SIZE_MB is explicitly specified, calculate MAX_UPLOAD_SIZE_BYTES
                    if (
                        raw_bytes is None
                        or raw_bytes == 10485760
                        or raw_bytes == "10485760"
                    ):
                        data["MAX_UPLOAD_SIZE_BYTES"] = mb_int * 1024 * 1024
                except (ValueError, TypeError):
                    pass
            elif raw_bytes is not None:
                try:
                    b_int = int(raw_bytes)
                    data["MAX_UPLOAD_SIZE_MB"] = max(1, b_int // (1024 * 1024))
                except (ValueError, TypeError):
                    pass
        return data

    # --- Cloud Connectors (Milestone 5B: Google Drive) ---
    GOOGLE_DRIVE_SERVICE_ACCOUNT_INFO: str = Field(
        default="",
        description="Optional JSON string or path to Google Cloud service account credentials file.",
    )
    GOOGLE_DRIVE_FOLDER_ID: str = Field(
        default="",
        description="Optional default Google Drive folder ID to filter sync or browsing.",
    )
    GOOGLE_DRIVE_REDIRECT_URI: str = Field(
        default="",
        description="Google Drive OAuth redirect URI (defaults to GOOGLE_OAUTH_REDIRECT_URI).",
    )
    GOOGLE_PICKER_API_KEY: str = Field(
        default="",
        description="Google API key restricted for Google Picker browser integration.",
    )
    GOOGLE_API_KEY: str = Field(
        default="",
        description="Fallback Google Cloud API key if GOOGLE_PICKER_API_KEY is unset.",
    )
    GOOGLE_APP_ID: str = Field(
        default="",
        description="Google Cloud Project Number for Picker (defaults to prefix of GOOGLE_CLIENT_ID).",
    )
    DRIVE_TOKEN_ENCRYPTION_KEY: str = Field(
        default="",
        description="Dedicated encryption secret for per-user OAuth tokens (falls back to derived JWT_SECRET_KEY).",
    )
    GOOGLE_DRIVE_MOCK_MODE: bool = Field(
        default=True,
        description="Whether to use mock Google Drive responses when real credentials are not supplied.",
    )

    # --- GitHub App / Repository Connector Settings ---
    GITHUB_APP_ID: str = Field(
        default="",
        description="GitHub App numeric ID (public identifier).",
    )
    GITHUB_APP_SLUG: str = Field(
        default="ragvion",
        description="GitHub App URL slug (e.g. 'ragvion' for https://github.com/apps/ragvion).",
    )
    GITHUB_CLIENT_ID: str = Field(
        default="",
        description="GitHub App OAuth Client ID.",
    )
    GITHUB_CLIENT_SECRET: str = Field(
        default="",
        description="GitHub App OAuth Client Secret (set strictly via env, never committed).",
    )
    GITHUB_PRIVATE_KEY_PATH: str = Field(
        default="",
        description="Optional path to GitHub App private key (.pem) file for installation tokens.",
    )
    GITHUB_PRIVATE_KEY_PEM: str = Field(
        default="",
        description="Optional inline GitHub App private key PEM string (supports escaped \\n).",
    )
    GITHUB_OAUTH_REDIRECT_URI: str = Field(
        default="",
        description="Optional explicit OAuth callback URI override for GitHub App.",
    )
    GITHUB_MOCK_MODE: bool = Field(
        default=True,
        description="Use deterministic in-memory mock repositories when real GitHub credentials are unset.",
    )
    GITHUB_MAX_FILE_BYTES: int = Field(
        default=2 * 1024 * 1024,
        ge=1024,
        le=20 * 1024 * 1024,
        description="Maximum bytes fetched per repository file.",
    )
    GITHUB_MAX_FILES_PER_SYNC: int = Field(
        default=50,
        ge=1,
        le=250,
        description="Maximum files indexed in a single repository sync batch.",
    )

    # --- Notion Public OAuth Connector Settings ---
    NOTION_CLIENT_ID: str = Field(
        default="",
        description="Notion Public Integration OAuth Client ID.",
    )
    NOTION_CLIENT_SECRET: str = Field(
        default="",
        description="Notion Public Integration OAuth Client Secret (set strictly via env, never committed).",
    )
    NOTION_OAUTH_REDIRECT_URI: str = Field(
        default="",
        description="Explicit OAuth callback URI registered in Notion (defaults to backend /api/v1/connectors/notion/oauth/callback).",
    )
    NOTION_API_VERSION: str = Field(
        default="2022-06-28",
        description="Notion REST API version header (Notion-Version).",
    )
    NOTION_MOCK_MODE: bool = Field(
        default=True,
        description="Use deterministic mock Notion pages/databases when live OAuth credentials are unset.",
    )
    NOTION_MAX_PAGES_PER_SYNC: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum Notion pages/databases imported in a single sync/import batch.",
    )
    NOTION_MAX_DATABASE_ROWS: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Maximum rows queried per Notion database.",
    )
    NOTION_MAX_BLOCK_DEPTH: int = Field(
        default=4,
        ge=1,
        le=8,
        description="Maximum nesting depth when recursively converting Notion blocks to Markdown.",
    )
    NOTION_REQUEST_INTERVAL_SECONDS: float = Field(
        default=0.35,
        ge=0.0,
        le=5.0,
        description="Minimum spacing between Notion API requests to respect ~3 req/s rate limit.",
    )

    # --- Web Knowledge Crawler Settings (SSRF-hardened URL / Sitemap / Docs Crawl) ---
    WEB_CRAWL_DEFAULT_MAX_PAGES: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Default maximum pages crawled per job.",
    )
    WEB_CRAWL_MAX_PAGES_LIMIT: int = Field(
        default=500,
        ge=1,
        le=500,
        description="Strict server-side ceiling on pages per crawl job.",
    )
    WEB_CRAWL_DEFAULT_MAX_DEPTH: int = Field(
        default=3,
        ge=0,
        le=5,
        description="Default maximum link crawl depth from root URL.",
    )
    WEB_CRAWL_MAX_DEPTH_LIMIT: int = Field(
        default=5,
        ge=0,
        le=5,
        description="Strict server-side ceiling on link crawl depth.",
    )
    WEB_CRAWL_MAX_CONCURRENCY: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Default concurrent fetches per crawl job (clamped server-side <= 10).",
    )
    WEB_CRAWL_MAX_REDIRECTS: int = Field(
        default=5,
        ge=0,
        le=10,
        description="Maximum validated HTTP redirects followed per URL.",
    )
    WEB_CRAWL_REQUEST_TIMEOUT_SEC: float = Field(
        default=15.0,
        ge=2.0,
        le=30.0,
        description="Per-request read timeout in seconds.",
    )
    WEB_CRAWL_MAX_RESPONSE_BYTES: int = Field(
        default=5 * 1024 * 1024,
        ge=64 * 1024,
        le=20 * 1024 * 1024,
        description="Strict maximum downloaded bytes per fetched webpage or sitemap.",
    )
    WEB_CRAWL_DELAY_SEC: float = Field(
        default=0.25,
        ge=0.0,
        le=5.0,
        description="Polite delay between requests to the same origin (seconds).",
    )
    WEB_CRAWL_MAX_DURATION_SEC: int = Field(
        default=600,
        ge=30,
        le=3600,
        description="Hard wall-clock ceiling for a single crawl job in seconds.",
    )
    WEB_CRAWL_MIN_CONTENT_CHARS: int = Field(
        default=80,
        ge=20,
        le=2000,
        description="Minimum meaningful extracted characters required to index a webpage.",
    )

    # --- Observability with Langfuse (Milestone 7) ---
    LANGFUSE_PUBLIC_KEY: str = Field(
        default="",
        description="Langfuse project public API key for telemetry publishing.",
    )
    LANGFUSE_SECRET_KEY: str = Field(
        default="",
        description="Langfuse project secret API key.",
    )
    LANGFUSE_HOST: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse cloud or self-hosted server instance endpoint.",
    )
    LANGFUSE_ENABLED: bool = Field(
        default=True,
        description="Master switch for Langfuse distributed tracing and span capture.",
    )
    LANGFUSE_MOCK_MODE: bool = Field(
        default=True,
        description="Fallback to in-memory trace recorder when live keys are not configured.",
    )
    LANGFUSE_MASK_PII: bool = Field(
        default=True,
        description="Mask emails, phone numbers, and potential secrets in traces before export.",
    )
    LANGFUSE_MAX_MEMORY_TRACES: int = Field(
        default=500,
        ge=10,
        le=10000,
        description="Maximum active traces cached in memory (oldest LRU entries evicted after persisting to DB).",
    )
    LANGFUSE_TRACE_TTL_SECONDS: int = Field(
        default=1800,
        ge=60,
        le=86400,
        description="TTL in seconds before completed in-memory trace cache entries are evicted.",
    )

    # --- Owner notifications ---
    RESEND_API_KEY: str = Field(default="", description="Backend-only Resend API key.")
    OWNER_NOTIFICATION_EMAIL: str = Field(
        default="", description="Destination for negative response feedback alerts."
    )
    EMAIL_FROM: str = Field(default="", description="Verified Resend sender address.")

    # --- A/B Testing & Pipeline Optimization (Milestone 8) ---
    EXPERIMENTS_ENABLED: bool = Field(
        default=True,
        description="Master switch for A/B testing and dynamic pipeline routing.",
    )
    DEFAULT_EXPERIMENT_NAME: str = Field(
        default="rag_retrieval_v1",
        description="Active default experiment identifier for unassigned traffic.",
    )
    EXPERIMENT_FALLBACK_STRATEGY: str = Field(
        default="hybrid",
        description="Fallback retrieval strategy if an experimental variant encounters an error.",
    )

    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env"),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    @model_validator(mode="after")
    def validate_production_security(self) -> "Settings":
        """Fail fast on insecure or incomplete security settings in production."""
        if self.APP_ENV != "production":
            return self

        insecure_jwt_values = {
            "",
            "temporary_development_secret_key_change_in_production",
            "local-compose-only-change-before-deployment",
            "replace_with_64_hex_char_secret",
            "changeme",
            "secret",
        }
        jwt_secret = (self.JWT_SECRET_KEY or "").strip()
        if jwt_secret in insecure_jwt_values or len(jwt_secret) < 32:
            raise ValueError(
                "Invalid production configuration: JWT_SECRET_KEY must be a unique secret of at least 32 characters."
            )

        if self.DEBUG:
            raise ValueError("Invalid production configuration: DEBUG must be false in production.")

        if not (self.FRONTEND_URL or "").strip():
            raise ValueError("Invalid production configuration: FRONTEND_URL must be set in production.")

        cors_origins = [o.strip() for o in (self.CORS_ORIGINS or "").split(",") if o.strip()]
        if not cors_origins or "*" in cors_origins:
            raise ValueError(
                "Invalid production configuration: CORS_ORIGINS must specify explicit origins (never '*') in production."
            )

        if self.GOOGLE_CLIENT_ID.strip() and not self.GOOGLE_CLIENT_SECRET.strip():
            raise ValueError(
                "Invalid production configuration: GOOGLE_CLIENT_SECRET must be set when GOOGLE_CLIENT_ID is configured."
            )

        if self.GOOGLE_CLIENT_ID.strip() and not self.GOOGLE_DRIVE_MOCK_MODE:
            drive_key = (self.DRIVE_TOKEN_ENCRYPTION_KEY or "").strip()
            if not drive_key or len(drive_key) < 32 or drive_key == jwt_secret:
                raise ValueError(
                    "Invalid production configuration: DRIVE_TOKEN_ENCRYPTION_KEY must be a dedicated >= 32 character secret distinct from JWT_SECRET_KEY."
                )

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached, singleton instance of application Settings.

    Using @lru_cache ensures .env is read and validated exactly once during the
    application lifecycle, eliminating redundant disk I/O.
    """
    return Settings()
