"""A/B Testing and Optimization Schemas (Milestone 8).

Defines Pydantic data contracts for:
1. Experiment pipeline variants (retrieval strategy, top_k, query mode, chunk size, temperature).
2. Experiment definitions with traffic weighting and consistent user hashing.
3. Live experiment routing assignments.
4. Experiment analytics and performance comparison reports (win rate, satisfaction, latency, cost).
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.chat import QueryModeType, RetrievalStrategyType


class PipelineVariant(BaseModel):
    """Specific configuration bundle representing an experimental arm/variant."""

    name: str = Field(..., description="Variant name, e.g. 'control_hybrid' or 'variant_b_rerank'")
    description: str = Field(..., description="Hypothesis or architectural distinction")
    retrieval_strategy: RetrievalStrategyType = Field(
        default="hybrid",
        description="Retrieval strategy: 'dense', 'bm25', 'hybrid', or 'hybrid_rerank'",
    )
    top_k: int = Field(default=4, ge=1, le=20, description="Number of context passages retrieved")
    query_mode: QueryModeType = Field(
        default="rewrite",
        description="Query intelligence mode: 'direct', 'rewrite', 'decompose', 'hyde', 'step_back', 'multi_query'",
    )
    score_threshold: Optional[float] = Field(
        default=None,
        description="Relevance cutoff threshold to filter out low-confidence passages",
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="LLM sampling temperature",
    )
    traffic_weight: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Relative traffic proportion (e.g. 0.5 for 50%)",
    )
    is_control: bool = Field(default=False, description="Whether this variant is the baseline control")


class Experiment(BaseModel):
    """Full A/B experimentation specification."""

    experiment_id: str = Field(..., description="Unique experiment slug, e.g. 'rag_retrieval_v1'")
    name: str = Field(..., description="Human-readable title")
    description: str = Field(..., description="Target objective or test hypothesis")
    status: Literal["active", "paused", "completed"] = Field(default="active")
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    variants: List[PipelineVariant] = Field(
        ...,
        min_length=2,
        description="At least 2 variants (Control + Challenger)",
    )
    tags: List[str] = Field(default_factory=list)


class ExperimentAssignment(BaseModel):
    """Assigned variant for a specific user interaction."""

    experiment_id: str
    variant_name: str
    user_id: str
    session_id: Optional[str] = None
    config: PipelineVariant
    assigned_via: Literal["consistent_hash", "explicit_override", "fallback"] = "consistent_hash"


class VariantPerformanceSummary(BaseModel):
    """Statistical summary for an experiment variant."""

    variant_name: str
    is_control: bool
    total_impressions: int
    total_feedback_count: int
    positive_feedback_count: int
    satisfaction_rate: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Positive ratings / total rated; null when unrated"
    )
    mean_latency_ms: float
    total_tokens_consumed: int
    total_cost_usd: float
    unsupported_rate: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Percentage of impressions flagged unsupported; null when there is no traffic"
    )


class ExperimentReport(BaseModel):
    """Comparative analytics report assessing experiment variants."""

    experiment_id: str
    name: str
    status: str
    total_traffic: int
    variant_summaries: List[VariantPerformanceSummary]
    winning_variant: Optional[str] = Field(
        default=None,
        description="Variant with a statistically significant feedback improvement, when sample size permits",
    )
    statistical_significance_note: Optional[str] = None
    summary_markdown_table: str
