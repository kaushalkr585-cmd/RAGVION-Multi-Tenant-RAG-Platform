"""Health & Readiness Probe Endpoint.

Provides liveness and readiness monitoring for container orchestrators and deployment platforms.
"""

from threading import Lock
import time
from typing import Any, Dict, Optional
import anyio
from fastapi import APIRouter, Depends, Response, status
from app.api.deps import get_llm_client, get_vector_store
from app.core.config import Settings, get_settings
from app.generation.groq_client import GroqLLMClient

router = APIRouter(tags=["Health"])

_COUNT_CACHE_LOCK = Lock()
_CACHED_CHUNK_COUNT: Optional[int] = None
_CACHED_CHUNK_COUNT_TS: float = 0.0
_HEALTH_COUNT_TTL_SECONDS = 15.0


def seed_health_chunk_count(count: int) -> None:
    """Seed cached chunk count from startup warmup so first /health call is sub-millisecond."""
    global _CACHED_CHUNK_COUNT, _CACHED_CHUNK_COUNT_TS
    with _COUNT_CACHE_LOCK:
        _CACHED_CHUNK_COUNT = count
        _CACHED_CHUNK_COUNT_TS = time.monotonic()


@router.get("/health", response_model=Dict[str, Any])
async def health_check(
    response: Response,
    settings: Settings = Depends(get_settings),
    llm_client: GroqLLMClient = Depends(get_llm_client),
) -> Dict[str, Any]:
    """Return health status, active configuration, and indexed vector counts."""
    global _CACHED_CHUNK_COUNT, _CACHED_CHUNK_COUNT_TS

    now = time.monotonic()
    chunk_count: Optional[int] = None
    if settings.APP_ENV != "testing":
        with _COUNT_CACHE_LOCK:
            if (
                _CACHED_CHUNK_COUNT is not None
                and (now - _CACHED_CHUNK_COUNT_TS) < _HEALTH_COUNT_TTL_SECONDS
            ):
                chunk_count = _CACHED_CHUNK_COUNT

    vector_error: Optional[str] = None
    if chunk_count is None:
        try:
            vector_store = await anyio.to_thread.run_sync(get_vector_store)
            chunk_count = await anyio.to_thread.run_sync(vector_store.count)
            if settings.APP_ENV != "testing":
                with _COUNT_CACHE_LOCK:
                    _CACHED_CHUNK_COUNT = chunk_count
                    _CACHED_CHUNK_COUNT_TS = time.monotonic()
        except Exception as exc:
            vector_error = str(exc)

    if vector_error:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "degraded",
            "app_name": settings.APP_NAME,
            "environment": settings.APP_ENV,
            "groq_configured": llm_client.is_live,
            "groq_model": settings.GROQ_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL_NAME,
            "vector_store_type": "qdrant",
            "vector_store_error": vector_error,
            "total_indexed_chunks": None,
        }

    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "groq_configured": llm_client.is_live,
        "groq_model": settings.GROQ_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "vector_store_type": "qdrant",
        "total_indexed_chunks": chunk_count,
    }
