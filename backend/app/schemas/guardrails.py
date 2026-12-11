"""Guardrails and Citation Data Contracts.

Defines structured schemas for clickable inline citations, input validation reports,
relevance gating outcomes, and output hallucination risk assessments.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


ResponseModeType = Literal[
    "DOCUMENT_GROUNDED", "GENERAL_KNOWLEDGE", "INSUFFICIENT_EVIDENCE"
]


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
    unverified_numbers: List[str] = Field(
        default_factory=list, description="Numbers present in document claims that were absent from retrieved passages"
    )
    warnings: List[str] = Field(default_factory=list, description="Non-fatal output quality or safety warnings")
    leakage_detected: bool = Field(default=False, description="True if internal system instructions leaked")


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
