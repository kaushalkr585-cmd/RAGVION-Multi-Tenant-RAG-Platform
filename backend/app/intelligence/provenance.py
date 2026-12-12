"""Response provenance derived from the generation path and emitted answer."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional

from app.guardrails.relevance import EvidenceAssessment, summarize_checked_documents
from app.schemas.chat import RetrievedChunk, SourceType
from app.schemas.guardrails import (
    KnowledgeModeType,
    ResponseModeType,
    ResponseProvenance,
    RetrievedDocumentReference,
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


def resolve_response_mode(
    *,
    conversation_mode: str,
    unsupported_question: bool,
    source_types: Iterable[SourceType],
    verified_document_citations: Iterable[object] = (),
    answer: str = "",
    evidence_available: Optional[bool] = None,
    execution_trace: Iterable[str] = (),
) -> ResponseModeType:
    """Resolve authoritative 4-tier ResponseModeType for metadata, UI, and evaluation."""
    trace = list(execution_trace)
    src = set(source_types)
    has_cits = bool(list(verified_document_citations))

    if unsupported_question or "generation:unsupported_refusal" in trace or "generation:conversational_gap" in trace:
        if "general_knowledge" in src and not unsupported_question:
            return "GENERAL_KNOWLEDGE"
        return "INSUFFICIENT_EVIDENCE"

    if (
        conversation_mode == "general_chat"
        or "generation:general_chat" in trace
        or "generation:general_fallback" in trace
    ):
        return "GENERAL_KNOWLEDGE"

    has_general = "general_knowledge" in src or has_general_knowledge_marker(answer)
    if (has_cits or "document" in src) and has_general:
        return "HYBRID"
    if has_cits or "document" in src:
        return "DOCUMENT_GROUNDED"
    if has_general:
        return "GENERAL_KNOWLEDGE"
    if evidence_available is False:
        return "INSUFFICIENT_EVIDENCE"
    return "DOCUMENT_GROUNDED"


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
        if answer_source == "DOCUMENT_GROUNDED":
            eff_evidence = True
        elif answer_source == "HYBRID":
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

    return ResponseProvenance(
        answer_source=answer_source,
        knowledge_mode=knowledge_mode,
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
