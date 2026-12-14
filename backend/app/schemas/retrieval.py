"""Retrieval Data Contracts and Comparison Schemas.

Defines schemas for multi-strategy retrieval, candidate reranking, score metrics,
and comparative retrieval benchmarking.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.chat import RetrievedChunk

RetrievalStrategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class RetrievalRequest(BaseModel):
    """Payload for standalone retrieval queries."""
    
    query: str = Field(..., min_length=1, max_length=4096, description="Search query string")
    strategy: RetrievalStrategy = Field(
        default="hybrid",
        description="Retrieval strategy: 'dense', 'bm25', 'hybrid', or 'hybrid_rerank'",
    )
    top_k: int = Field(default=4, ge=1, le=50, description="Number of results to return")
    document_id: Optional[str] = Field(
        default=None,
        description="Optional filter to restrict retrieval to a specific document",
    )
    user_id: Optional[str] = Field(
        default=None,
        description="Optional user/tenant filter for document access isolation",
    )
    workspace_id: Optional[str] = Field(
        default=None,
        description="Optional workspace filter for knowledge base isolation",
    )
    score_threshold: Optional[float] = Field(
        default=None,
        description="Optional minimum relevance score cutoff",
    )


class RetrievalMetrics(BaseModel):
    """Timing and candidate breakdown for a retrieval operation."""
    
    strategy: str = Field(..., description="Strategy executed")
    total_candidates_considered: int = Field(..., ge=0)
    returned_count: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)
    embed_latency_ms: Optional[float] = Field(default=None)
    dense_latency_ms: Optional[float] = Field(default=None)
    bm25_latency_ms: Optional[float] = Field(default=None)
    rerank_latency_ms: Optional[float] = Field(default=None)
    dense_search_executed: bool = Field(default=False)
    bm25_executed: bool = Field(default=False)
    reranking_executed: bool = Field(default=False)


class RetrievalResponse(BaseModel):
    """Response payload for standalone retrieval queries."""
    
    query: str = Field(..., description="Query string executed")
    strategy: str = Field(..., description="Retrieval strategy applied")
    results: List[RetrievedChunk] = Field(default_factory=list, description="Ranked context chunks")
    metrics: RetrievalMetrics = Field(..., description="Performance and candidate metrics")


class StrategyComparisonItem(BaseModel):
    """Result summary for a single retrieval strategy in a benchmark run."""
    
    strategy: str = Field(..., description="Retrieval strategy name")
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    top_chunk_id: Optional[str] = Field(default=None)
    top_chunk_score: Optional[float] = Field(default=None)
    latency_ms: float = Field(..., ge=0.0)


class RetrievalComparisonResponse(BaseModel):
    """Comprehensive comparison of all 4 retrieval strategies on the same query."""
    
    query: str = Field(..., description="Search query executed across strategies")
    strategies: Dict[str, StrategyComparisonItem] = Field(..., description="Per-strategy outputs")
    overlap_analysis: Dict[str, Any] = Field(
        default_factory=dict,
        description="Jaccard chunk overlap and rank agreement between strategies",
    )
    summary: str = Field(..., description="Architectural insight on strategy differences")
