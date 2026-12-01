"""Standalone Retrieval and Strategy Comparison Endpoints (Authenticated & Tenant-Isolated)."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import get_hybrid_retriever
from app.core.errors import AppException
from app.core.security import get_current_user
from app.db.models import User
from app.retrieval.hybrid import HybridRetriever
from app.schemas.retrieval import (
    RetrievalComparisonResponse,
    RetrievalRequest,
    RetrievalResponse,
)

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


@router.post(
    "/search",
    response_model=RetrievalResponse,
    summary="Execute multi-strategy search with granular metrics",
)
async def search_passages(
    request: RetrievalRequest,
    current_user: User = Depends(get_current_user),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalResponse:
    """Retrieve ranked context passages using dense, BM25, hybrid, or reranked search."""
    try:
        return retriever.search_with_metrics(
            query=request.query,
            top_k=request.top_k,
            strategy=request.strategy,
            document_id=request.document_id,
            user_id=current_user.id,
            workspace_id=request.workspace_id,
            score_threshold=request.score_threshold,
        )
    except AppException as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=e.message) from e
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval failed: {str(e)}",
        ) from e


@router.post(
    "/compare",
    response_model=RetrievalComparisonResponse,
    summary="Benchmark and compare all 4 retrieval strategies side-by-side",
)
async def compare_retrieval_strategies(
    query: str = Query(..., min_length=1, max_length=4096, description="Search query to test"),
    top_k: int = Query(default=4, ge=1, le=20, description="Top-K passages per strategy"),
    document_id: Optional[str] = Query(default=None, description="Optional document filter"),
    workspace_id: Optional[str] = Query(default=None, description="Optional workspace filter"),
    current_user: User = Depends(get_current_user),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalComparisonResponse:
    """Run Dense, BM25, Hybrid, and Hybrid+Rerank on the same query and compute Jaccard overlaps."""
    try:
        return retriever.compare_strategies(
            query=query,
            top_k=top_k,
            document_id=document_id,
            user_id=current_user.id,
            workspace_id=workspace_id,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval comparison failed: {str(e)}",
        ) from e
