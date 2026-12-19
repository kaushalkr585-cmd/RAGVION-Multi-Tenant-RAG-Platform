"""Standalone Retrieval and Strategy Comparison Endpoints (Authenticated & Tenant-Isolated)."""

from typing import Optional
import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_hybrid_retriever
from app.core.errors import AppException
from app.core.security import get_current_user
from app.db.database import get_db
from app.db.models import DocumentRecord, User
from app.retrieval.hybrid import HybridRetriever
from app.schemas.retrieval import (
    RetrievalComparisonResponse,
    RetrievalRequest,
    RetrievalResponse,
)
from app.services.document_ingestion import resolve_user_workspace

router = APIRouter(prefix="/retrieval", tags=["Retrieval"])


def _validate_retrieval_scope(
    db: Session,
    owner_id: str,
    workspace_id: Optional[str],
    document_id: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    resolved_ws = (
        resolve_user_workspace(db, owner_id, workspace_id, strict=True)
        if workspace_id
        else None
    )
    if document_id:
        q = db.query(DocumentRecord).filter(
            DocumentRecord.id == document_id,
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.is_deleted.is_(False),
        )
        if resolved_ws:
            q = q.filter(DocumentRecord.workspace_id == resolved_ws)
        doc_row = q.first()
        if not doc_row:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Requested document was not found in the active workspace.",
            )
    return resolved_ws, document_id


@router.post(
    "/search",
    response_model=RetrievalResponse,
    summary="Execute multi-strategy search with granular metrics",
)
async def search_passages(
    request: RetrievalRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalResponse:
    """Retrieve ranked context passages using dense, BM25, hybrid, or reranked search."""
    resolved_ws, verified_doc_id = _validate_retrieval_scope(
        db, current_user.id, request.workspace_id, request.document_id
    )
    try:
        return await anyio.to_thread.run_sync(
            lambda: retriever.search_with_metrics(
                query=request.query,
                top_k=request.top_k,
                strategy=request.strategy,
                document_id=verified_doc_id,
                user_id=current_user.id,
                workspace_id=resolved_ws,
                score_threshold=request.score_threshold,
            )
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
    db: Session = Depends(get_db),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalComparisonResponse:
    """Run Dense, BM25, Hybrid, and Hybrid+Rerank on the same query and compute Jaccard overlaps."""
    resolved_ws, verified_doc_id = _validate_retrieval_scope(
        db, current_user.id, workspace_id, document_id
    )
    try:
        return await anyio.to_thread.run_sync(
            lambda: retriever.compare_strategies(
                query=query,
                top_k=top_k,
                document_id=verified_doc_id,
                user_id=current_user.id,
                workspace_id=resolved_ws,
            )
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retrieval comparison failed: {str(e)}",
        ) from e
