"""FastAPI Application Entrypoint.

Configures middleware, lifecycle management, global exception handlers, and mounts
versioned API routers.
"""

import asyncio
from contextlib import asynccontextmanager
import time
from typing import AsyncIterator
import uuid
import anyio
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_metrics_evaluator,
    get_reranker,
    get_vector_store,
    warmup_rag_singletons,
)
from app.api.v1.guest import _ensure_public_demo_knowledge
from app.api.v1.health import seed_health_chunk_count
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.errors import AppException
from app.core.logging import get_logger, setup_logging
from app.db.database import SessionLocal, init_db
from app.retrieval.sparse_bm25 import sync_bm25_index_from_db

_perf_logger = get_logger("app.perf")


class SecurityHeadersMiddleware:
    """Emit HSTS, strict API CSP, clickjacking, and MIME-sniffing protections."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        settings = get_settings()
        req_headers = {k.lower(): v for k, v in scope.get("headers", [])}
        forwarded_proto = (req_headers.get(b"x-forwarded-proto") or b"").decode("latin1").lower()
        is_https = scope.get("scheme") == "https" or forwarded_proto == "https" or settings.APP_ENV == "production"
        is_docs_route = (scope.get("path") or "") in {"/docs", "/redoc", "/openapi.json"}

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
                headers.setdefault(
                    "Permissions-Policy",
                    "camera=(), microphone=(), geolocation=()",
                )
                if is_docs_route:
                    headers.setdefault(
                        "Content-Security-Policy",
                        "default-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; frame-ancestors 'none'; base-uri 'self'",
                    )
                else:
                    headers.setdefault(
                        "Content-Security-Policy",
                        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
                    )
                if is_https:
                    headers.setdefault(
                        "Strict-Transport-Security",
                        "max-age=31536000; includeSubDomains",
                    )
            await send(message)

        await self.app(scope, receive, send_wrapper)


class ServerTimingMiddleware:
    """Zero-buffering ASGI middleware emitting Server-Timing and X-Request-ID headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        path = scope.get("path", "")
        method = scope.get("method", "GET")
        req_id = uuid.uuid4().hex[:12]
        status_code = 200
        is_stream = False

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, is_stream
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = MutableHeaders(scope=message)
                content_type = headers.get("content-type", "")
                if "text/event-stream" in content_type:
                    is_stream = True
                dur_ms = (time.perf_counter() - started) * 1000.0
                headers.setdefault("X-Request-ID", req_id)
                headers.append("Server-Timing", f"app;dur={dur_ms:.2f}")
            elif (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
                and not is_stream
            ):
                total_ms = (time.perf_counter() - started) * 1000.0
                if total_ms >= 250.0:
                    _perf_logger.info(
                        f"[perf request_id={req_id}] {method} {path} status={status_code} duration_ms={total_ms:.1f}"
                    )
            await send(message)

        await self.app(scope, receive, send_wrapper)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Handle application startup and graceful shutdown."""
    settings = get_settings()
    logger = setup_logging(log_level="DEBUG" if settings.DEBUG else "INFO")
    logger.info(f"Starting {settings.APP_NAME} in '{settings.APP_ENV}' mode...")

    try:
        init_db()
        logger.info("Database schema verified and initialized.")
    except Exception as e:
        logger.error(f"Database initialization error: {str(e)}")

    # Pre-warm embedding model, vector database, and hydrate BM25 index from DB
    try:
        embedder = get_embedding_provider()
        vector_store = get_vector_store()
        bm25_index = get_bm25_index()
        logger.info(
            f"Embedding model '{settings.EMBEDDING_MODEL_NAME}' ready (dim={embedder.dimension})."
        )
        initial_points = vector_store.count()
        seed_health_chunk_count(initial_points)
        logger.info(
            f"Qdrant collection '{vector_store.collection_name}' ready (points={initial_points})."
        )

        with SessionLocal() as db:
            hydrated_count = sync_bm25_index_from_db(db, bm25_index)
            if hydrated_count:
                logger.info(f"Hydrated BM25 index with {hydrated_count} persisted chunks.")

        try:
            ingestion = get_ingestion_pipeline()
            _ensure_public_demo_knowledge(ingestion, embedder, vector_store, bm25_index)
            logger.info("Public demo knowledge verified and ready.")
        except Exception as demo_err:
            logger.warning(f"Demo knowledge seeding warning: {demo_err}")

        warmup_rag_singletons()
        logger.info("Compiled LangGraph workflow and telemetry singletons ready.")
    except Exception as e:
        logger.error(f"Warmup warning: {str(e)}")

    # Warm up CrossEncoder reranker asynchronously so startup stays fast while avoiding 1st-query stall
    if settings.APP_ENV != "testing" and not settings.RERANKER_FORCE_FALLBACK:
        async def _prewarm_reranker() -> None:
            try:
                reranker = get_reranker()
                await anyio.to_thread.run_sync(reranker.warmup)
            except Exception as exc:
                logger.warning(f"Background reranker warmup warning: {exc}")

        asyncio.create_task(_prewarm_reranker())

    if settings.EVALUATION_EMBEDDED_WORKER and settings.APP_ENV != "testing":
        try:
            from app.worker import start_embedded_workers

            start_embedded_workers()
            logger.info("Embedded evaluation worker started.")
        except Exception as worker_err:
            logger.warning(f"Embedded evaluation worker unavailable: {worker_err}")

    if settings.INGESTION_EMBEDDED_WORKER and settings.APP_ENV != "testing":
        try:
            from app.services.ingestion_worker import start_embedded_ingestion_worker

            start_embedded_ingestion_worker()
            logger.info("Embedded document ingestion worker started.")
        except Exception as ingest_worker_err:
            logger.warning(f"Embedded document ingestion worker unavailable: {ingest_worker_err}")

    yield

    if settings.INGESTION_EMBEDDED_WORKER and settings.APP_ENV != "testing":
        try:
            from app.services.ingestion_worker import stop_embedded_ingestion_worker

            await stop_embedded_ingestion_worker()
        except Exception:
            pass

    if settings.EVALUATION_EMBEDDED_WORKER and settings.APP_ENV != "testing":
        try:
            from app.worker import stop_embedded_workers

            await stop_embedded_workers()
        except Exception:
            pass

    if get_metrics_evaluator.cache_info().currsize:
        judge = get_metrics_evaluator().llm
        close = getattr(judge, "aclose", None)
        if close:
            await close()
        else:
            client = getattr(judge, "client", None)
            close = getattr(client, "close", None)
            if close:
                result = close()
                if asyncio.iscoroutine(result):
                    await result
    logger.info("Application shutting down gracefully.")


def create_app() -> FastAPI:
    """Factory creating and configuring the primary FastAPI application instance."""
    settings = get_settings()
    try:
        init_db()
    except Exception:
        pass

    app = FastAPI(
        title=settings.APP_NAME,
        version="2.0.0",
        description="Production-grade RAG Chatbot with Evaluation and Observability",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Configure Cross-Origin Resource Sharing (CORS) for Next.js frontend
    allowed_origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
    if not allowed_origins:
        allowed_origins = [settings.FRONTEND_URL]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "Idempotency-Key",
            "X-User-Id",
            "X-Requested-With",
            "X-Guest-CSRF",
            "X-CSRF-Token",
        ],
    )
    app.add_middleware(GZipMiddleware, minimum_size=512)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(ServerTimingMiddleware)

    # Register custom domain exception handler
    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": exc.__class__.__name__,
                "message": exc.message,
                "details": exc.details,
            },
        )

    # Mount version 1 API endpoints
    app.include_router(api_router, prefix=settings.API_V1_STR)

    @app.get("/", tags=["Root"])
    async def root():
        return {
            "service": settings.APP_NAME,
            "version": "1.0.0",
            "docs": "/docs",
            "status": "operational",
        }

    return app


app = create_app()
