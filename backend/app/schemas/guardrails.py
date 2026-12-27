"""Guardrails and Citation Data Contracts.

Defines structured schemas for clickable inline citations, input validation reports,
relevance gating outcomes, and output hallucination risk assessments.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ResponseModeType = Literal[
    "DOCUMENT_GROUNDED",
    "PARTIALLY_GROUNDED",
    "GENERAL_KNOWLEDGE",
    "HYBRID",
    "INSUFFICIENT_EVIDENCE",
]
KnowledgeModeType = Literal["strict_document", "hybrid_knowledge", "general_ai"]
SelectedKnowledgeModeType = Literal["document_grounded", "hybrid_ai", "general_ai"]
ResponseType = Literal[
    "general_conversation",
    "document_grounded",
    "partially_grounded",
    "hybrid_grounded",
    "general_ai",
    "insufficient_evidence",
]
GroundingStatusType = Literal["not_required", "grounded", "partial", "hybrid", "insufficient"]


class CitationItem(BaseModel):
    """Structured clickable citation bound to a retrieved source passage."""

    citation_index: int = Field(..., ge=1, description="1-based index referenced in answer text as [Source N]")
    chunk_id: str = Field(..., description="Unique chunk UUID for deep-linking")
    document_id: str = Field(..., description="Originating document UUID")
    filename: str = Field(..., description="Source document filename")
    page_number: Optional[int] = Field(default=None, description="1-indexed page number if available")
    quote_snippet: str = Field(..., description="Preview excerpt from the source chunk for UI popovers")
    score: float = Field(..., description="Retrieval relevance score")
    retrieval_method: Optional[str] = Field(default="hybrid", description="Retrieval stage that surfaced this chunk")
    source_url: Optional[str] = Field(default=None, description="Original webpage URL for web-crawled sources")
    page_title: Optional[str] = Field(default=None, description="Original webpage title for web-crawled sources")
    source_type: Optional[str] = Field(default=None, description="Document origin type (local, google_drive, github, web)")


class InputValidationResult(BaseModel):
    """Outcome of Input Guardrail checks (validation, injection, topic restrictions)."""

    is_safe: bool = Field(..., description="True if query passes all input security checks")
    sanitized_query: str = Field(..., description="Cleaned query text safe for downstream execution")
    blocked_reason: Optional[str] = Field(default=None, description="Human-readable rejection explanation")
    violations: List[str] = Field(default_factory=list, description="Triggered guardrail rule identifiers")
    injection_detected: bool = Field(default=False, description="True if prompt injection pattern was caught")
    restricted_topic_detected: bool = Field(default=False, description="True if blocked topic was matched")


class OutputValidationResult(BaseModel):
    """Outcome of Output Guardrail checks (citations, grounding, hallucination risk)."""

    is_grounded: bool = Field(..., description="True if claims are sufficiently supported by retrieved context")
    hallucination_risk: Literal["low", "medium", "high"] = Field(
        ..., description="Estimated risk of unsupported or fabricated claims"
    )
    grounding_score: float = Field(
        ..., ge=0.0, le=1.0, description="Ratio of key terms/claims anchored in retrieved context"
    )
    valid_citation_indices: List[int] = Field(
        default_factory=list, description="Citation indices successfully verified against retrieved sources"
    )
    invalid_citation_indices: List[int] = Field(
        default_factory=list, description="Phantom citation indices cited by LLM that do not exist"
    )
    page_mismatch_indices: List[int] = Field(
        default_factory=list, description="Citation indices whose stated page number disagreed with retrieved metadata"
    )
    claim_attribution_warnings: List[str] = Field(
        default_factory=list, description="Warnings when cited sentences lack support in the target chunk"
    )
    claim_verdicts: List[Dict[str, Any]] = Field(
        default_factory=list, description="Per-claim entailment verification verdicts and matched sources"
    )
    unsupported_claims: List[str] = Field(
        default_factory=list, description="Atomic claims in document-grounded text lacking chunk entailment"
    )
    suppressed_citation_indices: List[int] = Field(
        default_factory=list, description="Citation indices suppressed because no entailed claim supported them"
    )
    support_classification: Literal[
        "fully_supported", "partially_supported", "unsupported", "not_applicable"
    ] = Field(
        default="fully_supported",
        description="Claim-level grounding classification across the document-attributed response",
    )
    unverified_numbers: List[str] = Field(
        default_factory=list, description="Numbers present in document claims that were absent from retrieved passages"
    )
    warnings: List[str] = Field(default_factory=list, description="Non-fatal output quality or safety warnings")
    leakage_detected: bool = Field(default=False, description="True if internal system instructions leaked")


class EvidenceAssessmentSummary(BaseModel):
    """Multi-criteria evidence sufficiency summary evaluated prior to generation."""

    evidence_level: Literal["sufficient", "partial", "insufficient"] = Field(
        default="sufficient"
    )
    evidence_available: bool = Field(default=True)
    retrieval_relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    semantic_relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    context_completeness: float = Field(default=0.0, ge=0.0, le=1.0)
    supported_chunk_count: int = Field(default=0, ge=0)
    checked_document_count: int = Field(default=0, ge=0)
    reason: Optional[str] = Field(default=None)


class RetrievedDocumentReference(BaseModel):
    """Traceable reference to an inspected uploaded document and matched pages/chunks."""

    document_id: Optional[str] = Field(default=None)
    filename: str
    page_numbers: List[int] = Field(default_factory=list)
    chunk_count: int = Field(default=0, ge=0)
    max_score: Optional[float] = Field(default=None)


class ResponseProvenance(BaseModel):
    """Structured provenance metadata identifying how an assistant response was grounded."""

    answer_source: ResponseModeType = Field(default="DOCUMENT_GROUNDED")
    knowledge_mode: KnowledgeModeType = Field(default="hybrid_knowledge")
    selected_knowledge_mode: Optional[SelectedKnowledgeModeType] = Field(default=None)
    response_type: Optional[ResponseType] = Field(default=None)
    grounding_status: Optional[GroundingStatusType] = Field(default=None)
    retrieval_performed: Optional[bool] = Field(default=None)
    retrieved_document_references: List[RetrievedDocumentReference] = Field(
        default_factory=list
    )
    evidence_available: bool = Field(default=False)
    general_knowledge_used: bool = Field(default=False)
    fallback_reason: Optional[str] = Field(default=None)
    evidence_assessment: Optional[EvidenceAssessmentSummary] = Field(default=None)


class GuardrailReport(BaseModel):
    """Unified security, grounding, and traceability audit report attached to ChatResponse."""

    input_safe: bool = Field(default=True)
    unsupported_question: bool = Field(default=False)
    is_grounded: bool = Field(default=True)
    response_mode: ResponseModeType = Field(default="DOCUMENT_GROUNDED")
    hallucination_risk: Literal["low", "medium", "high"] = Field(default="low")
    grounding_score: float = Field(default=1.0, ge=0.0, le=1.0)
    violations: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    tenant_user_id: str = Field(default="default", description="Isolated user/tenant scope enforced during retrieval")
    provenance: Optional[ResponseProvenance] = Field(default=None)
