"""Canonical knowledge-mode normalization, history sanitization, and observability helpers.

Single source of truth shared across FastAPI schemas, QueryRouter, LangGraph orchestration,
SSE streaming chat endpoints, guest endpoints, and output guardrails.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Iterable, List, Literal, Optional

from app.core.logging import get_logger
from app.schemas.guardrails import KnowledgeModeType

if TYPE_CHECKING:
    from app.schemas.chat import ChatMessage

logger = get_logger(__name__)

KnowledgeModeTraceLabel = Literal["STRICT_DOCUMENT", "HYBRID", "GENERAL_AI"]

_MODE_ALIASES: dict[str, KnowledgeModeType] = {
    "strict_document": "strict_document",
    "strict": "strict_document",
    "strict_doc": "strict_document",
    "strict_docs": "strict_document",
    "document_only": "strict_document",
    "hybrid_knowledge": "hybrid_knowledge",
    "hybrid": "hybrid_knowledge",
    "general_ai": "general_ai",
    "general": "general_ai",
    "general_knowledge": "general_ai",
}

_TRACE_LABELS: dict[KnowledgeModeType, KnowledgeModeTraceLabel] = {
    "strict_document": "STRICT_DOCUMENT",
    "hybrid_knowledge": "HYBRID",
    "general_ai": "GENERAL_AI",
}

_GENERAL_MARKER_RE = re.compile(
    r"(?im)^\s*(?:\*\*)?general ai knowledge(?::\*\*|:)"
)

_INSUFFICIENT_PREFIX_RE = re.compile(
    r"^\s*(?:\*\*)?insufficient[_\s]+evidence(?:\*\*)?(?:[:\-\s]+|$)",
    flags=re.IGNORECASE,
)

_INSUFFICIENT_PHRASES = (
    "based on the provided documents, i do not have enough relevant information",
    "do not have enough relevant information to answer",
    "do not have enough information to answer",
    "provided documents do not contain",
    "uploaded documents do not contain",
    "uploaded documents did not contain",
    "uploaded files do not contain",
    "uploaded files do not cover",
    "retrieved passages do not contain",
    "insufficient_evidence",
)


def normalize_knowledge_mode(
    value: Optional[str],
    default: KnowledgeModeType = "hybrid_knowledge",
) -> KnowledgeModeType:
    """Normalize public/legacy knowledge mode values to canonical enum literals."""
    if not isinstance(value, str):
        return default
    cleaned = re.sub(r"[\s-]+", "_", value.strip().lower())
    return _MODE_ALIASES.get(cleaned, default)


def normalize_optional_knowledge_mode(
    value: Optional[str],
) -> Optional[KnowledgeModeType]:
    """Normalize an optional request knowledge_mode field while preserving None."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    cleaned = re.sub(r"[\s-]+", "_", value.strip().lower()) if isinstance(value, str) else ""
    if cleaned in _MODE_ALIASES:
        return _MODE_ALIASES[cleaned]
    return value  # type: ignore[return-value]


def knowledge_mode_trace_label(mode: Optional[str]) -> KnowledgeModeTraceLabel:
    """Return human/trace identifier STRICT_DOCUMENT | HYBRID | GENERAL_AI."""
    canonical = normalize_knowledge_mode(mode)
    return _TRACE_LABELS[canonical]


def is_insufficient_evidence_answer(answer: str) -> bool:
    """Return True if an assistant message is an overall insufficient-evidence refusal."""
    import json as _json

    text = (answer or "").strip()
    if not text:
        return False
    # Structured JSON responses represent missing metadata fields via null rather than refusal prose
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        try:
            _json.loads(text)
            return False
        except Exception:
            pass

    low = text.lower()
    if _INSUFFICIENT_PREFIX_RE.match(text):
        return True
    if any(phrase in low for phrase in _INSUFFICIENT_PHRASES):
        return True

    has_citations = bool(re.search(r"\[Source\s+\d+", text, flags=re.IGNORECASE))
    first_para = text.split("\n\n", 1)[0][:220].lower()
    check_text = first_para if (has_citations or len(text) > 280) else low

    if not _GENERAL_MARKER_RE.search(text) and any(
        phrase in check_text
        for phrase in (
            "couldn't find",
            "could not find",
            "do not specify",
            "does not specify",
            "not mentioned in the uploaded",
            "not discussed in the uploaded",
            "no discussion of",
            "not enough evidence",
        )
    ):
        return True
    return False


def is_pure_insufficient_evidence_answer(answer: str) -> bool:
    """Return True when answer refused on document grounds without providing General AI content."""
    if _GENERAL_MARKER_RE.search(answer or ""):
        return False
    return is_insufficient_evidence_answer(answer)


def filter_history_for_general_ai(
    history: Optional[Iterable[Any]],
) -> List["ChatMessage"]:
    """Strip document-refusal boilerplate from history so General AI Mode answers freely."""
    from app.schemas.chat import ChatMessage

    cleaned: List[ChatMessage] = []
    for turn in history or []:
        role = getattr(turn, "role", None)
        content = getattr(turn, "content", None)
        if not role or not content or not str(content).strip():
            continue
        if role == "assistant" and is_pure_insufficient_evidence_answer(str(content)):
            continue
        cleaned.append(ChatMessage(role=role, content=str(content)))
    return cleaned


def resolve_rag_system_prompt(
    *,
    base_grounding_prompt: str,
    hybrid_grounding_prompt: str,
    hybrid_mode: bool = False,
    allow_hybrid_fallback: bool = False,
) -> str:
    """Select the exact system prompt honoring Strict vs Hybrid knowledge rules."""
    if hybrid_mode:
        return hybrid_grounding_prompt
    if not allow_hybrid_fallback:
        return base_grounding_prompt

    strict_rule_prefix = "3. INSUFFICIENT_EVIDENCE (Detail Absent from Context):"
    hybrid_replacement = (
        "3. HYBRID FALLBACK WHEN CONTEXT IS OFF-TOPIC OR MISSING:\n"
        "   - You are running in Hybrid Knowledge Mode. If the passages in `<retrieved_context>` do not actually establish the answer:\n"
        "   - Briefly state in one clear sentence that the uploaded documents do not contain evidence for the requested detail (NEVER emit the literal prefix `INSUFFICIENT_EVIDENCE:` and do NOT cite uploaded filenames or `[Source N]`).\n"
        "   - Then immediately add a line starting with `General AI knowledge:` providing a helpful, accurate answer from general knowledge.\n"
        "   - For organization-specific policies, SLAs, contractual obligations, pricing, or internal numbers absent from `<retrieved_context>`, explicitly state the actual value cannot be verified from the uploaded documents, and only share brief general context if appropriate."
    )
    if strict_rule_prefix in base_grounding_prompt:
        head = base_grounding_prompt.split(strict_rule_prefix, 1)[0]
        tail_idx = base_grounding_prompt.find("\nSECURITY RULES:")
        tail = base_grounding_prompt[tail_idx:] if tail_idx != -1 else ""
        return f"{head}{hybrid_replacement}\n{tail}".strip()
    return f"{base_grounding_prompt}\n\n{hybrid_replacement}"


def append_knowledge_mode_trace(
    trace: List[str],
    *,
    knowledge_mode: KnowledgeModeType,
    execution_path: str,
    validation_executed: bool,
    response_classification: str,
) -> None:
    """Append concise, standardized knowledge-mode telemetry markers onto execution_trace."""
    label = knowledge_mode_trace_label(knowledge_mode)
    km_tag = f"knowledge_mode:{label}"
    path_tag = f"execution_path:{execution_path}"
    val_tag = f"document_validation:{'executed' if validation_executed else 'skipped'}"
    cls_tag = f"response_classification:{response_classification}"
    for tag in (km_tag, path_tag, val_tag, cls_tag):
        if tag not in trace:
            trace.append(tag)


def log_knowledge_mode_decision(
    *,
    request_id: str,
    endpoint: str,
    knowledge_mode: KnowledgeModeType,
    execution_path: str,
    retrieval_executed: bool,
    retrieved_chunks_count: int,
    evidence_sufficiency: Optional[str],
    hybrid_fallback_triggered: bool,
    validation_executed: bool,
    response_classification: str,
) -> None:
    """Emit structured, non-sensitive telemetry for every knowledge-mode execution."""
    logger.info(
        f"[knowledge-mode request_id={request_id}] "
        f"endpoint={endpoint} "
        f"knowledge_mode={knowledge_mode_trace_label(knowledge_mode)} "
        f"execution_path={execution_path} "
        f"retrieval_executed={retrieval_executed} "
        f"retrieved_chunks={retrieved_chunks_count} "
        f"evidence_sufficiency={evidence_sufficiency or 'not_applicable'} "
        f"hybrid_fallback_triggered={hybrid_fallback_triggered} "
        f"validation_executed={validation_executed} "
        f"response_classification={response_classification}"
    )
