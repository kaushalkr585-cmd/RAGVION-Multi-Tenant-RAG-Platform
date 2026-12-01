"""Health & Readiness Probe Endpoint.

Provides liveness and readiness monitoring for container orchestrators and deployment platforms.
"""

from typing import Any, Dict
from fastapi import APIRouter, Depends
from app.api.deps import get_llm_client, get_vector_store
from app.core.config import Settings, get_settings
from app.generation.groq_client import GroqLLMClient
from app.retrieval.vector_qdrant import QdrantVectorStore

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=Dict[str, Any])
async def health_check(
    settings: Settings = Depends(get_settings),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    llm_client: GroqLLMClient = Depends(get_llm_client),
) -> Dict[str, Any]:
    """Return health status, active configuration, and indexed vector counts."""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "groq_configured": llm_client.is_live,
        "groq_model": settings.GROQ_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL_NAME,
        "vector_store_type": "qdrant",
        "total_indexed_chunks": vector_store.count(),
    }
