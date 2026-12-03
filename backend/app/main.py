"""FastAPI Application Entrypoint.

Configures middleware, lifecycle management, global exception handlers, and mounts
versioned API routers.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator
import anyio
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import get_bm25_index, get_embedding_provider, get_ingestion_pipeline, get_metrics_evaluator, get_reranker, get_vector_store
from app.api.v1.guest import _ensure_public_demo_knowledge
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.errors import AppException
from app.core.logging import setup_logging
from app.db.database import SessionLocal, init_db
from app.db.models import DocumentChunkRecord, DocumentRecord
from app.schemas.document import TextChunk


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
        logger.info(
            f"Qdrant collection '{vector_store.collection_name}' ready (points={vector_store.count()})."
        )

        with SessionLocal() as db:
            rows = (
                db.query(DocumentChunkRecord)
                .join(DocumentRecord, DocumentChunkRecord.document_id == DocumentRecord.id)
                .filter(DocumentRecord.is_deleted.is_(False), DocumentRecord.status == "completed")
                .all()
            )
            if rows:
                chunks = [
                    TextChunk(
                        chunk_id=r.id,
                        document_id=r.document_id,
                        text=r.text,
                        chunk_index=r.chunk_index,
                        page_number=r.page_number,
                        char_count=r.char_count,
                        metadata={
                            **(r.metadata_json or {}),
                            "user_id": r.owner_id,
                            "workspace_id": r.workspace_id,
                        },
                    )
                    for r in rows
                ]
                bm25_index.index_chunks(chunks)
                logger.info(f"Hydrated BM25 index with {len(chunks)} persisted chunks.")

        try:
            ingestion = get_ingestion_pipeline()
            _ensure_public_demo_knowledge(ingestion, embedder, vector_store, bm25_index)
            logger.info("Public demo knowledge verified and ready.")
        except Exception as demo_err:
            logger.warning(f"Demo knowledge seeding warning: {demo_err}")
    except Exception as e:
        logger.error(f"Warmup warning: {str(e)}")

    # Warm up CrossEncoder reranker asynchronously so startup stays fast while avoiding 1st-query stall
    if settings.APP_ENV != "testing" and not settings.RERANKER_FORCE_FALLBACK:
        async def _prewarm_reranker() -> None:
            try:
                reranker = get_reranker()
                await anyio.to_thread.run_sync(reranker._ensure_loaded)
            except Exception as exc:
                logger.warning(f"Background reranker warmup warning: {exc}")

        asyncio.create_task(_prewarm_reranker())

    yield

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
        allow_headers=["Authorization", "Content-Type", "X-User-Id", "X-Requested-With"],
    )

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
