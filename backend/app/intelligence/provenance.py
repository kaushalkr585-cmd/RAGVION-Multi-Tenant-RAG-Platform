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
    retrieved_sources: Iterable[object],
    conversation_context_used: bool,
    execution_trace: Iterable[str] = (),
) -> List[SourceType]:
    """Describe only sources that the response-generation path actually used.

    A RAG answer is marked hybrid only when relevant document context was passed
    and the answer explicitly labels its supplementary general-knowledge section.
    """
    sources = list(retrieved_sources)
    trace = list(execution_trace)
    result: List[SourceType] = []

    if conversation_mode == "general_chat" or "generation:general_chat" in trace:
        result.append("general_knowledge")
    elif sources:
        result.append("document")
        if _GENERAL_KNOWLEDGE_MARKER.search(answer):
            result.append("general_knowledge")
    elif "unsupported_refusal" in trace or any(
        item.startswith("conversational_gap:") for item in trace
    ):
        # The gap path generates from the general assistant prompt, without
        # retrieved passages. This does not claim any document support.
        result.append("general_knowledge")

    if conversation_context_used and result:
        result.append("conversation_context")
    return result
