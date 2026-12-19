"""Evaluation Data Contracts and Benchmark Schemas.

Defines schemas for:
1. Golden evaluation samples (question, ground truth, contexts, answer).
2. The RAG Triad of metric scores: Faithfulness, Answer Relevance, Context Precision, Context Recall.
3. Automated benchmark reports across chunking and retrieval strategies.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

from app.core.knowledge_mode import normalize_optional_knowledge_mode
from app.schemas.guardrails import KnowledgeModeType


EvaluationOutcomeType = Literal[
    "correct_document_grounded",
    "correct_insufficient_evidence",
    "appropriate_general_fallback",
    "appropriate_hybrid_answer",
    "unsupported_or_hallucinated",
    "incorrect_source_attribution",
]


class GoldenSample(BaseModel):
    """Single curated ground-truth test case for evaluation."""

    id: str = Field(..., description="Unique test case identifier (e.g. 'eval-001')")
    question: str = Field(..., description="User question / prompt")
    ground_truth: str = Field(..., description="Human-verified reference answer")
    domain: str = Field(default="general", description="Knowledge domain (e.g. 'astronomy', 'rag_architecture')")
    expected_doc_name: Optional[str] = Field(default=None, description="Expected originating document filename")
    difficulty: Literal["easy", "medium", "hard"] = Field(default="medium")
    expect_abstention: bool = Field(
        default=False,
        description="True when the sample probes missing/unsupported evidence where the assistant must abstain.",
    )
    category: str = Field(
        default="factoid",
        description="Response quality slice (direct, numerical, missing_info, multi_doc, conflicting, general_knowledge, hallucination_trap, citation).",
    )


class MetricScore(BaseModel):
    """Detailed score result for a single RAG metric."""

    metric_name: Literal[
        "faithfulness",
        "answer_relevance",
        "context_precision",
        "context_recall",
        "semantic_similarity",
        "citation_accuracy",
        "abstention_accuracy",
        "numerical_accuracy",
    ]
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized metric score between 0.0 and 1.0")
    reasoning: Optional[str] = Field(default=None, description="LLM judge reasoning / step-by-step audit trail")
    passed: bool = Field(default=True, description="Whether the score meets the acceptance threshold")
    evaluation_method: str = Field(
        default="ragvion_custom_v2",
        description="Explicit evaluation engine provenance (e.g. ragvion_custom_claim_v2, ragvion_llm_judge, ragvion_embedding_similarity; distinct from upstream ragas).",
    )


class SampleEvaluationResult(BaseModel):
    """Comprehensive evaluation record for a single golden sample."""

    sample_id: str
    question: str
    ground_truth: str
    generated_answer: str
    retrieved_contexts: List[str] = Field(default_factory=list)
    retrieval_strategy: str
    latency_ms: float = Field(default=0.0)

    # Core RAG Triad Metrics
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    context_precision: float = Field(..., ge=0.0, le=1.0)
    context_recall: float = Field(..., ge=0.0, le=1.0)
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    citation_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    abstention_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    numerical_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    response_mode: Optional[str] = Field(default=None)
    knowledge_mode: Optional[str] = Field(default=None)
    evaluation_outcome: Optional[EvaluationOutcomeType] = Field(default=None)

    # Detailed metric breakdowns
    metric_details: List[MetricScore] = Field(default_factory=list)


class StrategyBenchmarkSummary(BaseModel):
    """Aggregate benchmark performance for a specific pipeline configuration."""

    strategy_name: str
    total_samples: int
    completed_cases: int = 0
    failed_cases: int = 0
    cancelled_cases: int = 0
    status: str = "completed"
    is_partial: bool = False
    mean_faithfulness: float
    mean_answer_relevance: float
    mean_context_precision: float
    mean_context_recall: float
    mean_semantic_similarity: float
    mean_citation_accuracy: Optional[float] = None
    mean_abstention_accuracy: Optional[float] = None
    mean_numerical_accuracy: Optional[float] = None
    overall_rag_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Harmonic/weighted composite score combining retrieval and generation quality",
    )
    mean_latency_ms: float
    pass_rate: float = Field(..., ge=0.0, le=1.0, description="Percentage of samples meeting all thresholds")


class BenchmarkRunRequest(BaseModel):
    """Request payload to trigger an automated evaluation run."""

    strategies: List[str] = Field(
        default=["dense", "bm25", "hybrid", "hybrid_rerank"],
        description="Retrieval strategies to benchmark",
    )
    top_k: int = Field(default=3, ge=1, le=10)
    sample_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of golden sample IDs to evaluate",
    )
    faithfulness_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    relevance_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    precision_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    recall_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    max_retries: Optional[int] = Field(
        default=None,
        ge=0,
        le=5,
        description="Optional bounded transient retry limit per evaluation case",
    )
    knowledge_mode: Optional[KnowledgeModeType] = Field(
        default=None,
        description="Optional evaluation knowledge mode override ('strict_document', 'hybrid_knowledge', or 'general_ai')",
    )

    @field_validator("knowledge_mode", mode="before")
    @classmethod
    def _normalize_knowledge_mode(cls, value: Optional[str]) -> Optional[KnowledgeModeType]:
        return normalize_optional_knowledge_mode(value)


class ResumeEvaluationRequest(BaseModel):
    """Optional configuration when resuming a paused, failed, or cancelled evaluation run."""

    rerun_completed: bool = Field(
        default=False,
        description="Whether to explicitly re-execute already completed cases (default False preserves checkpoints).",
    )
    rerun_failed: bool = Field(
        default=True,
        description="Whether to retry previously failed cases on resume.",
    )


class BenchmarkRunResponse(BaseModel):
    """Full evaluation benchmark report comparing multiple strategies."""

    benchmark_id: str
    timestamp: str
    total_test_samples: int
    strategy_summaries: List[StrategyBenchmarkSummary]
    detailed_results: List[SampleEvaluationResult] = Field(default_factory=list)
    recommended_strategy: str = Field(..., description="Top performing strategy based on composite score")
    summary_markdown_table: str = Field(..., description="Renderable Markdown summary table")
    status: Literal[
        "created",
        "queued",
        "running",
        "pausing",
        "paused",
        "resuming",
        "cancelling",
        "cancellation_requested",
        "completed",
        "partially_completed",
        "failed",
        "cancelled",
    ] = "completed"
    lifecycle_state: Optional[str] = None
    is_partial: bool = False
    started_at: Optional[str] = None
    paused_at: Optional[str] = None
    resumed_at: Optional[str] = None
    active_execution_seconds: float = 0.0
    paused_duration_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    cancel_requested_at: Optional[str] = None
    cancelled_at: Optional[str] = None
    completed_at: Optional[str] = None
    last_updated: Optional[str] = None
    lifecycle_epoch: int = 1
    last_transition_source: Optional[str] = None
    last_transition_reason: Optional[str] = None
    failed_cases: List[Dict[str, str]] = Field(default_factory=list)
    progress: Dict[str, Any] = Field(default_factory=dict)
    error_details: Optional[str] = None
