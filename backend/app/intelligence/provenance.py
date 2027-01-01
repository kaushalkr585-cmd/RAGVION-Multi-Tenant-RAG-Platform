"""Response provenance derived from the generation path and emitted answer."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

from app.core.mode_policy import to_selected_knowledge_mode
from app.guardrails.relevance import EvidenceAssessment, summarize_checked_documents
from app.schemas.chat import RetrievedChunk, SourceType
from app.schemas.guardrails import (
    GroundingStatusType,
    KnowledgeModeType,
    ResponseModeType,
    ResponseProvenance,
    ResponseType,
    RetrievedDocumentReference,
    SelectedKnowledgeModeType,
)


_GENERAL_KNOWLEDGE_MARKER = re.compile(
    r"(?im)^\s*(?:\*\*)?general ai knowledge(?::\*\*|:)"
)


def has_general_knowledge_marker(answer: str) -> bool:
    """Return True when answer includes an explicit General AI knowledge marker."""
    return bool(_GENERAL_KNOWLEDGE_MARKER.search(answer or ""))


def resolve_source_types(
    *,
    conversation_mode: str,
    answer: str,
    verified_document_citations: Iterable[object],
    conversation_context_used: bool,
    execution_trace: Iterable[str] = (),
) -> List[SourceType]:
    """Describe answer contributors using the route, verified citations, and explicit labels.

    A retrieved chunk alone is not evidence it contributed. Document provenance
    requires a verified citation; general knowledge in a RAG answer requires the
    model's explicit supplement label. History is counted only when routing chose
    to supply relevant prior turns to generation.
    """
    trace = list(execution_trace)
    citations = list(verified_document_citations)
    result: List[SourceType] = []

    if (
        conversation_mode == "general_chat"
        or "generation:general_chat" in trace
        or "generation:general_fallback" in trace
    ):
        result.append("general_knowledge")
    elif citations:
        result.append("document")
        if _GENERAL_KNOWLEDGE_MARKER.search(answer):
            result.append("general_knowledge")
    elif _GENERAL_KNOWLEDGE_MARKER.search(answer):
        # A labeled supplement can contribute even when no verified document
        # citation survived validation.
        result.append("general_knowledge")

    if conversation_context_used and result:
        result.append("conversation_context")
    return result


def resolve_response_classification(
    *,
    knowledge_mode: KnowledgeModeType = "hybrid_knowledge",
    conversation_mode: str,
    unsupported_question: bool,
    source_types: Iterable[SourceType],
    verified_document_citations: Iterable[object] = (),
    answer: str = "",
    evidence_available: Optional[bool] = None,
    execution_trace: Iterable[str] = (),
    route_reason: Optional[str] = None,
    retrieval_performed: Optional[bool] = None,
    is_casual_conversation: bool = False,
    strict_json_grounded: bool = False,
    partially_grounded: bool = False,
    partial_claim_support: bool = False,
) -> Tuple[ResponseType, GroundingStatusType, ResponseModeType]:
    """Derive response_type, grounding_status, and ResponseModeType from execution evidence.

    Guarantees an answer without verified document citations (or verified JSON grounding against
    retrieved chunks) is NEVER misclassified as document_grounded. When the verifier confirms
    majority claim-level partial support against retrieved chunks (`partial_claim_support=True`),
    returns partially_grounded instead of collapsing to INSUFFICIENT_EVIDENCE.
    """
    trace = list(execution_trace)
    src = set(source_types)
    has_cits = bool(list(verified_document_citations))

    if (
        is_casual_conversation
        or route_reason == "greeting_casual_or_identity"
        or "generation:casual_conversation" in trace
    ):
        return ("general_conversation", "not_required", "GENERAL_KNOWLEDGE")

    if unsupported_question or "generation:unsupported_refusal" in trace or "generation:conversational_gap" in trace:
        if "general_knowledge" in src and not unsupported_question:
            return ("general_ai", "not_required", "GENERAL_KNOWLEDGE")
        return ("insufficient_evidence", "insufficient", "INSUFFICIENT_EVIDENCE")

    if (
        conversation_mode == "general_chat"
        or "generation:general_chat" in trace
        or "generation:general_fallback" in trace
    ):
        return ("general_ai", "not_required", "GENERAL_KNOWLEDGE")

    has_general = (
        "general_knowledge" in src
        or has_general_knowledge_marker(answer)
        or "generation:hybrid_synthesis" in trace
    )
    has_doc_evidence = has_cits or "document" in src or strict_json_grounded

    if has_doc_evidence and has_general:
        return ("hybrid_grounded", "hybrid", "HYBRID")
    if has_doc_evidence and partially_grounded:
        return ("partially_grounded", "partial", "PARTIALLY_GROUNDED")
    if has_doc_evidence:
        return ("document_grounded", "grounded", "DOCUMENT_GROUNDED")
    if partial_claim_support and not unsupported_question:
        return ("partially_grounded", "partial", "PARTIALLY_GROUNDED")
    if has_general:
        return ("general_ai", "not_required", "GENERAL_KNOWLEDGE")
    if evidence_available is False or (conversation_mode == "rag" and not has_doc_evidence):
        return ("insufficient_evidence", "insufficient", "INSUFFICIENT_EVIDENCE")
    return ("general_ai", "not_required", "GENERAL_KNOWLEDGE")


def resolve_response_mode(
    *,
    conversation_mode: str,
    unsupported_question: bool,
    source_types: Iterable[SourceType],
    verified_document_citations: Iterable[object] = (),
    answer: str = "",
    evidence_available: Optional[bool] = None,
    execution_trace: Iterable[str] = (),
    strict_json_grounded: bool = False,
    is_casual_conversation: bool = False,
    partially_grounded: bool = False,
) -> ResponseModeType:
    """Resolve authoritative ResponseModeType for metadata, UI, and evaluation."""
    _, _, legacy_mode = resolve_response_classification(
        conversation_mode=conversation_mode,
        unsupported_question=unsupported_question,
        source_types=source_types,
        verified_document_citations=verified_document_citations,
        answer=answer,
        evidence_available=evidence_available,
        execution_trace=execution_trace,
        is_casual_conversation=is_casual_conversation,
        strict_json_grounded=strict_json_grounded,
        partially_grounded=partially_grounded,
    )
    return legacy_mode


def resolve_response_provenance(
    *,
    answer_source: ResponseModeType,
    knowledge_mode: KnowledgeModeType = "hybrid_knowledge",
    checked_chunks: Iterable[RetrievedChunk] = (),
    document_references: Optional[List[RetrievedDocumentReference]] = None,
    evidence_available: Optional[bool] = None,
    general_knowledge_used: Optional[bool] = None,
    fallback_reason: Optional[str] = None,
    evidence_assessment: Optional[EvidenceAssessment] = None,
    selected_knowledge_mode: Optional[SelectedKnowledgeModeType] = None,
    response_type: Optional[ResponseType] = None,
    grounding_status: Optional[GroundingStatusType] = None,
    retrieval_performed: Optional[bool] = None,
) -> ResponseProvenance:
    """Build complete structured provenance metadata matching ResponseProvenance contract."""
    refs = (
        list(document_references)
        if document_references is not None
        else summarize_checked_documents(list(checked_chunks))
    )
    if evidence_assessment is not None and not refs and evidence_assessment.checked_document_references:
        refs = list(evidence_assessment.checked_document_references)

    if evidence_available is None:
        if answer_source in ("DOCUMENT_GROUNDED", "PARTIALLY_GROUNDED", "HYBRID"):
            eff_evidence = True
        elif evidence_assessment is not None:
            eff_evidence = evidence_assessment.is_supported
        else:
            eff_evidence = False
    else:
        eff_evidence = bool(evidence_available)

    if general_knowledge_used is None:
        eff_general = answer_source in ("GENERAL_KNOWLEDGE", "HYBRID")
    else:
        eff_general = bool(general_knowledge_used)

    eff_selected_mode: SelectedKnowledgeModeType = (
        selected_knowledge_mode or to_selected_knowledge_mode(knowledge_mode)
    )
    eff_response_type: ResponseType
    if response_type is not None:
        eff_response_type = response_type
    elif answer_source == "INSUFFICIENT_EVIDENCE":
        eff_response_type = "insufficient_evidence"
    elif answer_source == "PARTIALLY_GROUNDED":
        eff_response_type = "partially_grounded"
    elif answer_source == "HYBRID":
        eff_response_type = "hybrid_grounded"
    elif answer_source == "GENERAL_KNOWLEDGE":
        eff_response_type = (
            "general_conversation"
            if fallback_reason in ("greeting_casual_or_identity", "casual_conversation")
            else "general_ai"
        )
    else:
        eff_response_type = "document_grounded"

    eff_grounding_status: GroundingStatusType
    if grounding_status is not None:
        eff_grounding_status = grounding_status
    elif eff_response_type == "document_grounded":
        eff_grounding_status = "grounded"
    elif eff_response_type == "partially_grounded":
        eff_grounding_status = "partial"
    elif eff_response_type == "hybrid_grounded":
        eff_grounding_status = "hybrid"
    elif eff_response_type == "insufficient_evidence":
        eff_grounding_status = "insufficient"
    else:
        eff_grounding_status = "not_required"

    eff_retrieval = bool(retrieval_performed) if retrieval_performed is not None else False

    return ResponseProvenance(
        answer_source=answer_source,
        knowledge_mode=knowledge_mode,
        selected_knowledge_mode=eff_selected_mode,
        response_type=eff_response_type,
        grounding_status=eff_grounding_status,
        retrieval_performed=eff_retrieval,
        retrieved_document_references=refs,
        evidence_available=eff_evidence,
        general_knowledge_used=eff_general,
        fallback_reason=fallback_reason,
        evidence_assessment=(
            evidence_assessment.to_summary()
            if evidence_assessment is not None
            else None
        ),
    )
