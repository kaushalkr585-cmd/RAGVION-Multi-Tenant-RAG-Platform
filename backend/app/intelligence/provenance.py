"""Response provenance derived from the generation path and emitted answer."""

from __future__ import annotations

import re
from typing import Iterable, List

from app.schemas.chat import SourceType


_GENERAL_KNOWLEDGE_MARKER = re.compile(
    r"(?im)^\s*(?:\*\*)?general ai knowledge(?::\*\*|:)"
)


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

    if conversation_mode == "general_chat" or "generation:general_chat" in trace:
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
