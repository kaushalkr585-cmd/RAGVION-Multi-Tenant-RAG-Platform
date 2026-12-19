"""Authoritative Backend Knowledge-Mode Policy, Context Isolation & Trace Compliance Verifier.

Single source of truth enforcing strict isolation between:
- strict_docs (`strict_document`): Retrieval/Rerank/Evidence Gate ON, General AI OFF, Fallback OFF, Citations REQUIRED.
- hybrid (`hybrid_knowledge`): Retrieval/Rerank/Evidence Gate ON, General AI ON, Fallback ON, Citations for doc claims.
- general_ai (`general_ai`): Retrieval/Rerank/Evidence Gate OFF, Document Context OFF, General AI ON, Citations OFF.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

from app.core.logging import get_logger
from app.schemas.guardrails import (
    GroundingStatusType,
    KnowledgeModeType,
    ResponseType,
    SelectedKnowledgeModeType,
)

logger = get_logger(__name__)

ModePolicyId = Literal["strict_docs", "hybrid", "general_ai"]
KnowledgeModeTraceLabel = Literal["STRICT_DOCUMENT", "HYBRID", "GENERAL_AI"]
ComplianceSeverity = Literal["passed", "warning", "critical"]

ACCEPTED_MODE_ALIASES: Dict[str, KnowledgeModeType] = {
    "strict_docs": "strict_document",
    "strict_document": "strict_document",
    "document_grounded": "strict_document",
    "strict": "strict_document",
    "strict_doc": "strict_document",
    "document_only": "strict_document",
    "hybrid": "hybrid_knowledge",
    "hybrid_ai": "hybrid_knowledge",
    "hybrid_knowledge": "hybrid_knowledge",
    "general_ai": "general_ai",
    "general": "general_ai",
    "general_knowledge": "general_ai",
}


def to_selected_knowledge_mode(mode: Optional[str]) -> SelectedKnowledgeModeType:
    """Convert canonical internal knowledge mode into the API selected_knowledge_mode value."""
    canonical = resolve_mode_policy(mode, omitted_default="hybrid_knowledge").mode
    if canonical == "strict_document":
        return "document_grounded"
    if canonical == "general_ai":
        return "general_ai"
    return "hybrid_ai"

CANONICAL_TO_POLICY_ID: Dict[KnowledgeModeType, ModePolicyId] = {
    "strict_document": "strict_docs",
    "hybrid_knowledge": "hybrid",
    "general_ai": "general_ai",
}

TRACE_LABELS: Dict[KnowledgeModeType, KnowledgeModeTraceLabel] = {
    "strict_document": "STRICT_DOCUMENT",
    "hybrid_knowledge": "HYBRID",
    "general_ai": "GENERAL_AI",
}

_SOURCE_TAG_RE = re.compile(
    r"\s*(?:\[\s*(?:Source\s+)?\d+(?:\s*,\s*(?:p(?:age)?\.?\s*\d+|\d+))?\s*\]"
    r"|【\s*(?:Source\s+)?\d+(?:\s*,\s*(?:p(?:age)?\.?\s*\d+|\d+))?\s*】)",
    re.IGNORECASE,
)
_GENERAL_SECTION_SPLIT_RE = re.compile(r"(?im)^\s*(?:\*\*)?general ai knowledge(?::\*\*|:)")
_INSUFFICIENT_PREFIX_RE = re.compile(
    r"^\s*(?:\*\*)?insufficient[_\s]+evidence(?:\*\*)?(?:[:\-\s]+|$)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ModePolicy:
    """Immutable permission and verification matrix for a knowledge mode."""

    mode: KnowledgeModeType
    policy_id: ModePolicyId
    trace_label: KnowledgeModeTraceLabel
    retrieval_enabled: bool
    dense_search_enabled: bool
    bm25_enabled: bool
    reranking_enabled: bool
    context_injection_allowed: bool
    general_ai_enabled: bool
    general_ai_fallback_allowed: bool
    external_supplementation_allowed: bool
    evidence_gate_required: bool
    citations_required: bool


MODE_POLICIES: Dict[KnowledgeModeType, ModePolicy] = {
    "strict_document": ModePolicy(
        mode="strict_document",
        policy_id="strict_docs",
        trace_label="STRICT_DOCUMENT",
        retrieval_enabled=True,
        dense_search_enabled=True,
        bm25_enabled=True,
        reranking_enabled=True,
        context_injection_allowed=True,
        general_ai_enabled=False,
        general_ai_fallback_allowed=False,
        external_supplementation_allowed=False,
        evidence_gate_required=True,
        citations_required=True,
    ),
    "hybrid_knowledge": ModePolicy(
        mode="hybrid_knowledge",
        policy_id="hybrid",
        trace_label="HYBRID",
        retrieval_enabled=True,
        dense_search_enabled=True,
        bm25_enabled=True,
        reranking_enabled=True,
        context_injection_allowed=True,
        general_ai_enabled=True,
        general_ai_fallback_allowed=True,
        external_supplementation_allowed=True,
        evidence_gate_required=True,
        citations_required=True,
    ),
    "general_ai": ModePolicy(
        mode="general_ai",
        policy_id="general_ai",
        trace_label="GENERAL_AI",
        retrieval_enabled=False,
        dense_search_enabled=False,
        bm25_enabled=False,
        reranking_enabled=False,
        context_injection_allowed=False,
        general_ai_enabled=True,
        general_ai_fallback_allowed=False,
        external_supplementation_allowed=True,
        evidence_gate_required=False,
        citations_required=False,
    ),
}

REQUIRED_TRACE_METADATA_KEYS: Tuple[str, ...] = (
    "selected_mode",
    "retrieval_executed",
    "dense_search_executed",
    "bm25_executed",
    "reranking_executed",
    "general_ai_enabled",
    "document_context_injected",
    "evidence_gate_executed",
    "evidence_sufficiency",
    "generation_route",
    "fallback_executed",
    "fallback_type",
    "citations_enabled",
    "response_format",
    "total_latency",
)


def _clean_mode_token(value: str) -> str:
    return re.sub(r"[\s-]+", "_", value.strip().lower())


def parse_knowledge_mode_strict(value: Optional[str]) -> Optional[KnowledgeModeType]:
    """Validate an incoming knowledge_mode string; raise ValueError for unknown non-empty modes."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            f"Invalid knowledge_mode '{value}'. Expected one of: strict_docs, hybrid, general_ai."
        )
    if not value.strip():
        return None
    cleaned = _clean_mode_token(value)
    canonical = ACCEPTED_MODE_ALIASES.get(cleaned)
    if canonical is None:
        raise ValueError(
            f"Unsupported knowledge_mode '{value}'. Accepted identifiers: strict_docs, hybrid, general_ai "
            "(or strict_document, hybrid_knowledge)."
        )
    return canonical


def resolve_mode_policy(
    value: Optional[str],
    *,
    omitted_default: KnowledgeModeType = "hybrid_knowledge",
) -> ModePolicy:
    """Resolve an authoritative ModePolicy.

    - Omitted / None values use `omitted_default` (`hybrid_knowledge` unless configured otherwise).
    - Invalid non-empty strings NEVER escalate to a permissive mode; they safely fall back to
      the least permissive policy (`strict_document`).
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return MODE_POLICIES[omitted_default]
    if not isinstance(value, str):
        logger.warning(f"[mode-policy] Non-string knowledge_mode={value!r}; enforcing safe default strict_docs.")
        return MODE_POLICIES["strict_document"]
    cleaned = _clean_mode_token(value)
    canonical = ACCEPTED_MODE_ALIASES.get(cleaned)
    if canonical is None:
        logger.warning(
            f"[mode-policy] Unknown knowledge_mode='{value}'; refusing permissive fallback and enforcing strict_docs."
        )
        return MODE_POLICIES["strict_document"]
    return MODE_POLICIES[canonical]


def sanitize_history_for_mode(
    history: Optional[Iterable[Any]],
    policy: ModePolicy,
) -> List["ChatMessage"]:
    """Enforce strict history isolation so prior mode context cannot contaminate the active mode."""
    from app.core.knowledge_mode import is_pure_insufficient_evidence_answer
    from app.schemas.chat import ChatMessage

    if not history:
        return []

    def _build_turn(turn_obj: Any, role_val: Any, content_str: str) -> ChatMessage:
        def _field(name: str, default: Any = None) -> Any:
            if isinstance(turn_obj, dict):
                return turn_obj.get(name, default)
            return getattr(turn_obj, name, default)

        return ChatMessage(
            role=role_val,
            content=content_str,
            message_id=_field("message_id"),
            citations=list(_field("citations") or []),
            sources=list(_field("sources") or []),
            knowledge_mode=_field("knowledge_mode"),
            response_mode=_field("response_mode"),
            created_at=_field("created_at"),
        )

    cleaned: List[ChatMessage] = []
    if policy.mode == "general_ai":
        for turn in history:
            role = getattr(turn, "role", None) or (turn.get("role") if isinstance(turn, dict) else None)
            content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else None)
            if not role or not content or not str(content).strip():
                continue
            text = str(content)
            if role == "assistant":
                if is_pure_insufficient_evidence_answer(text):
                    continue
                if _INSUFFICIENT_PREFIX_RE.match(text) and _GENERAL_SECTION_SPLIT_RE.search(text):
                    text = _GENERAL_SECTION_SPLIT_RE.split(text, maxsplit=1)[1].strip()
                elif _INSUFFICIENT_PREFIX_RE.match(text):
                    continue
            # Prevent source-marker mimicry when continuing prior RAG threads in General AI mode
            text = _SOURCE_TAG_RE.sub("", text).strip()
            if text:
                cleaned.append(_build_turn(turn, role, text))
        return cleaned

    if policy.mode == "strict_document":
        for turn in history:
            role = getattr(turn, "role", None) or (turn.get("role") if isinstance(turn, dict) else None)
            content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else None)
            if not role or not content or not str(content).strip():
                continue
            text = str(content)
            if role == "assistant":
                # Remove General AI knowledge sections from prior Hybrid/General turns
                if _GENERAL_SECTION_SPLIT_RE.search(text):
                    doc_only_head = _GENERAL_SECTION_SPLIT_RE.split(text, maxsplit=1)[0].strip()
                    has_doc_cite = bool(_SOURCE_TAG_RE.search(doc_only_head)) or bool(
                        getattr(turn, "citations", None)
                        or (turn.get("citations") if isinstance(turn, dict) else None)
                        or getattr(turn, "sources", None)
                        or (turn.get("sources") if isinstance(turn, dict) else None)
                    )
                    if not doc_only_head or not has_doc_cite:
                        continue
                    text = doc_only_head
                elif (
                    not _SOURCE_TAG_RE.search(text)
                    and not bool(
                        getattr(turn, "citations", None)
                        or (turn.get("citations") if isinstance(turn, dict) else None)
                        or getattr(turn, "sources", None)
                        or (turn.get("sources") if isinstance(turn, dict) else None)
                    )
                    and not is_pure_insufficient_evidence_answer(text)
                ):
                    # Un-cited assistant response from General AI mode cannot be used as strict doc evidence
                    continue
            cleaned.append(_build_turn(turn, role, text))
        return cleaned

    # Hybrid mode retains full conversation continuity across turns
    for turn in history:
        role = getattr(turn, "role", None) or (turn.get("role") if isinstance(turn, dict) else None)
        content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else None)
        if role and content and str(content).strip():
            cleaned.append(_build_turn(turn, role, str(content)))
    return cleaned


def strip_general_knowledge_from_strict_answer(
    answer: str,
    refusal_fallback: str,
) -> Tuple[str, bool]:
    """Strip any leaked `General AI knowledge:` block from Strict Docs output."""
    text = (answer or "").strip()
    if not text or not _GENERAL_SECTION_SPLIT_RE.search(text):
        return text, False
    head = _GENERAL_SECTION_SPLIT_RE.split(text, maxsplit=1)[0].strip()
    has_citation = bool(_SOURCE_TAG_RE.search(head))
    if head and has_citation:
        return head, True
    return f"INSUFFICIENT_EVIDENCE: {refusal_fallback}", True


def build_mode_telemetry(
    *,
    policy: ModePolicy,
    retrieval_executed: bool,
    dense_search_executed: bool,
    bm25_executed: bool,
    reranking_executed: bool,
    document_context_injected: bool,
    evidence_gate_executed: bool,
    evidence_sufficiency: str,
    generation_route: str,
    fallback_executed: bool,
    fallback_type: Literal["general_ai", "none"],
    citations_enabled: bool,
    response_format: str,
    total_latency_ms: float,
    has_workspace_documents: Optional[bool] = None,
    strategy: Optional[str] = None,
    citations_count: int = 0,
    response_mode: Optional[str] = None,
    response_type: Optional[ResponseType] = None,
    grounding_status: Optional[GroundingStatusType] = None,
    document_warnings_present: bool = False,
    general_ai_leak_detected: bool = False,
    blocked_by_input_guard: bool = False,
) -> Dict[str, Any]:
    """Construct complete mode-routing execution metadata matching Section 7A."""
    # General AI enabled reports actual permission OR actual general-AI execution (to catch policy leaks)
    actual_general_enabled = bool(
        policy.general_ai_enabled or fallback_executed or general_ai_leak_detected
    )
    payload: Dict[str, Any] = {
        "selected_mode": policy.policy_id,
        "selected_knowledge_mode": to_selected_knowledge_mode(policy.mode),
        "canonical_mode": policy.mode,
        "policy_id": policy.policy_id,
        "trace_label": policy.trace_label,
        "retrieval_executed": bool(retrieval_executed),
        "retrieval_performed": bool(retrieval_executed),
        "dense_search_executed": bool(dense_search_executed),
        "bm25_executed": bool(bm25_executed),
        "reranking_executed": bool(reranking_executed),
        "general_ai_enabled": actual_general_enabled,
        "document_context_injected": bool(document_context_injected),
        "evidence_gate_executed": bool(evidence_gate_executed),
        "evidence_sufficiency": evidence_sufficiency,
        "generation_route": generation_route,
        "fallback_executed": bool(fallback_executed),
        "fallback_type": fallback_type if fallback_executed else "none",
        "citations_enabled": bool(citations_enabled),
        "response_format": response_format or "text",
        "total_latency": round(max(0.0, float(total_latency_ms)), 2),
        "total_latency_ms": round(max(0.0, float(total_latency_ms)), 2),
        # Diagnostic context (non-sensitive; zero chunk text / keys / prompts)
        "has_workspace_documents": has_workspace_documents,
        "strategy": strategy,
        "citations_count": int(citations_count),
        "response_mode": response_mode,
        "response_type": response_type,
        "grounding_status": grounding_status,
        "document_warnings_present": bool(document_warnings_present),
        "general_ai_leak_detected": bool(general_ai_leak_detected),
        "blocked_by_input_guard": bool(blocked_by_input_guard),
    }
    return payload


def _expected_policy_matrix_row(policy: ModePolicy) -> Dict[str, Any]:
    return {
        "selected_mode": policy.policy_id,
        "retrieval_executed": policy.retrieval_enabled,
        "dense_search_executed": policy.dense_search_enabled,
        "bm25_executed": policy.bm25_enabled,
        "reranking_executed": policy.reranking_enabled,
        "general_ai_enabled": policy.general_ai_enabled,
        "evidence_gate_executed": policy.evidence_gate_required,
        "fallback_allowed": policy.general_ai_fallback_allowed,
        "document_context_injected": policy.context_injection_allowed,
        "citations_required": policy.citations_required,
    }


def evaluate_mode_policy_compliance(telemetry: Dict[str, Any]) -> Dict[str, Any]:
    """Compare actual execution telemetry against selected mode policy and flag violations."""
    violations: List[Dict[str, str]] = []
    if not isinstance(telemetry, dict) or not telemetry:
        return {
            "status": "warning",
            "selected_mode": "unknown",
            "policy_id": "unknown",
            "critical_count": 0,
            "warning_count": 1,
            "violations": [
                {
                    "severity": "warning",
                    "code": "incomplete_trace_metadata",
                    "message": "Trace is missing mode-routing execution metadata.",
                }
            ],
            "expected_policy": {},
            "verification_rows": [],
        }

    missing_keys = [k for k in REQUIRED_TRACE_METADATA_KEYS if k not in telemetry]
    if missing_keys:
        violations.append(
            {
                "severity": "warning",
                "code": "incomplete_trace_metadata",
                "message": f"Incomplete trace metadata fields: {', '.join(missing_keys)}.",
            }
        )

    raw_mode = telemetry.get("canonical_mode") or telemetry.get("selected_mode")
    policy = resolve_mode_policy(str(raw_mode) if raw_mode is not None else None)
    blocked = bool(telemetry.get("blocked_by_input_guard", False))

    retrieval_exec = bool(telemetry.get("retrieval_executed", False))
    dense_exec = bool(telemetry.get("dense_search_executed", False))
    bm25_exec = bool(telemetry.get("bm25_executed", False))
    rerank_exec = bool(telemetry.get("reranking_executed", False))
    gen_ai_enabled = bool(telemetry.get("general_ai_enabled", policy.general_ai_enabled))
    doc_ctx_injected = bool(telemetry.get("document_context_injected", False))
    gate_exec = bool(telemetry.get("evidence_gate_executed", False))
    ev_suff = str(telemetry.get("evidence_sufficiency", "not_applicable") or "not_applicable")
    gen_route = str(telemetry.get("generation_route", "") or "")
    fallback_exec = bool(telemetry.get("fallback_executed", False))
    fallback_type = str(telemetry.get("fallback_type", "none") or "none")
    citations_enabled = bool(telemetry.get("citations_enabled", False))
    citations_count = int(telemetry.get("citations_count", 0) or 0)
    resp_mode = str(telemetry.get("response_mode", "") or "")
    resp_fmt = str(telemetry.get("response_format", "text") or "text")
    doc_warnings = bool(telemetry.get("document_warnings_present", False))
    general_leak = bool(telemetry.get("general_ai_leak_detected", False))
    has_docs = telemetry.get("has_workspace_documents")
    strategy = str(telemetry.get("strategy") or "")

    def _add(severity: Literal["critical", "warning"], code: str, message: str) -> None:
        violations.append({"severity": severity, "code": code, "message": message})

    is_historical_provenance_route = gen_route in (
        "historical_citation_lookup",
        "historical_citation_missing",
        "ambiguous_reference_clarification",
    )
    is_casual_conversation_route = gen_route == "casual_conversation"
    allow_skip_strict = is_historical_provenance_route or is_casual_conversation_route

    if not blocked:
        if policy.mode == "strict_document":
            if gen_ai_enabled:
                _add(
                    "critical",
                    "strict_general_ai_enabled",
                    "Strict Docs violation: General AI knowledge was enabled.",
                )
            if fallback_exec or fallback_type == "general_ai":
                _add(
                    "critical",
                    "strict_fallback_executed",
                    "Strict Docs violation: General AI fallback executed.",
                )
            if general_leak or "general" in gen_route.lower() or "fallback" in gen_route.lower():
                _add(
                    "critical",
                    "strict_general_ai_leakage",
                    "Strict Docs violation: General AI knowledge leaked into strict document pipeline.",
                )
            if ev_suff == "insufficient" and resp_mode not in ("", "INSUFFICIENT_EVIDENCE"):
                _add(
                    "critical",
                    "strict_post_insufficient_generation",
                    "Strict Docs violation: Insufficient evidence was followed by non-refusal generation.",
                )
            if not retrieval_exec and not allow_skip_strict:
                _add(
                    "critical",
                    "strict_retrieval_skipped",
                    "Strict Docs violation: Document retrieval did not execute.",
                )
            if not gate_exec and not allow_skip_strict:
                _add(
                    "warning",
                    "strict_evidence_gate_skipped",
                    "Evidence gate did not execute during Strict Docs execution.",
                )
            if (
                resp_mode == "DOCUMENT_GROUNDED"
                and resp_fmt != "json"
                and not allow_skip_strict
                and (not citations_enabled or citations_count == 0)
            ):
                _add(
                    "warning",
                    "strict_missing_citations",
                    "Strict Docs answer marked DOCUMENT_GROUNDED without verified inline document citations.",
                )

        elif policy.mode == "general_ai":
            if retrieval_exec:
                _add(
                    "critical",
                    "general_ai_retrieval_executed",
                    "General AI violation: Document retrieval executed in General AI mode.",
                )
            if dense_exec or bm25_exec or rerank_exec:
                _add(
                    "critical",
                    "general_ai_search_stage_executed",
                    "General AI violation: Dense, BM25, or reranking stage executed.",
                )
            if doc_ctx_injected:
                _add(
                    "critical",
                    "general_ai_document_context_injected",
                    "General AI violation: PDF/document chunks were injected into prompt context.",
                )
            if gate_exec:
                _add(
                    "critical",
                    "general_ai_evidence_gate_executed",
                    "General AI violation: Document evidence gate executed.",
                )
            if doc_warnings or resp_mode == "INSUFFICIENT_EVIDENCE":
                _add(
                    "critical",
                    "general_ai_insufficient_evidence_warning",
                    "General AI violation: Document insufficient-evidence warning emitted.",
                )
            if (citations_enabled or citations_count > 0) and not is_historical_provenance_route:
                _add(
                    "warning",
                    "general_ai_citations_present",
                    "General AI response carried document citation markers.",
                )

        elif policy.mode == "hybrid_knowledge":
            if not gen_ai_enabled:
                _add(
                    "critical",
                    "hybrid_general_ai_disabled",
                    "Hybrid violation: General AI knowledge was disabled in Hybrid mode.",
                )
            if has_docs is True and not retrieval_exec and not allow_skip_strict:
                _add(
                    "critical",
                    "hybrid_retrieval_silently_skipped",
                    "Hybrid violation: Active workspace had documents but retrieval was silently skipped.",
                )
            if (
                retrieval_exec
                and ev_suff == "insufficient"
                and resp_mode == "INSUFFICIENT_EVIDENCE"
                and not fallback_exec
            ):
                _add(
                    "critical",
                    "hybrid_fallback_disabled",
                    "Hybrid violation: Evidence was insufficient yet General AI fallback did not run.",
                )
            if (
                doc_ctx_injected
                and resp_mode in ("DOCUMENT_GROUNDED", "HYBRID")
                and resp_fmt != "json"
                and citations_count == 0
            ):
                _add(
                    "warning",
                    "hybrid_missing_citations",
                    "Hybrid response injected document context but included zero verified citations.",
                )

    severities = {v["severity"] for v in violations}
    if "critical" in severities:
        status: ComplianceSeverity = "critical"
    elif "warning" in severities:
        status = "warning"
    else:
        status = "passed"

    expected = _expected_policy_matrix_row(policy)

    # Expected vs Actual matrix rows for Eval & Traces Verification Table (Section 7B)
    def _yn(flag: bool) -> str:
        return "Yes" if flag else "No"

    def _row_status(ok: bool, crit: bool = True) -> ComplianceSeverity:
        if ok:
            return "passed"
        return "critical" if crit else "warning"

    dense_ok = (dense_exec is False) if policy.mode == "general_ai" else (
        True if (not retrieval_exec and policy.mode == "hybrid_knowledge" and has_docs is False)
        else (dense_exec if strategy in ("dense", "hybrid", "hybrid_rerank", "") else True)
    )
    bm25_ok = (bm25_exec is False) if policy.mode == "general_ai" else (
        True if (not retrieval_exec and policy.mode == "hybrid_knowledge" and has_docs is False)
        else (bm25_exec if strategy in ("bm25", "hybrid", "hybrid_rerank", "") else True)
    )
    rerank_ok = (rerank_exec is False) if policy.mode == "general_ai" else (
        True if (not retrieval_exec and policy.mode == "hybrid_knowledge" and has_docs is False)
        else (rerank_exec if strategy == "hybrid_rerank" else True)
    )

    verification_rows: List[Dict[str, Any]] = [
        {
            "aspect": "Retrieval executed",
            "field": "Retrieval executed",
            "key": "retrieval_executed",
            "expected": "Yes" if policy.retrieval_enabled else "No",
            "actual": _yn(retrieval_exec),
            "status": _row_status(
                retrieval_exec == policy.retrieval_enabled
                or (policy.mode == "hybrid_knowledge" and has_docs is False and not retrieval_exec)
            ),
        },
        {
            "aspect": "Dense search",
            "field": "Dense search",
            "key": "dense_search_executed",
            "expected": "Yes" if policy.dense_search_enabled else "No",
            "actual": _yn(dense_exec),
            "status": _row_status(dense_ok, crit=policy.mode == "general_ai"),
        },
        {
            "aspect": "BM25",
            "field": "BM25",
            "key": "bm25_executed",
            "expected": "Yes" if policy.bm25_enabled else "No",
            "actual": _yn(bm25_exec),
            "status": _row_status(bm25_ok, crit=policy.mode == "general_ai"),
        },
        {
            "aspect": "Reranking",
            "field": "Reranking",
            "key": "reranking_executed",
            "expected": "Yes" if policy.reranking_enabled else "No",
            "actual": _yn(rerank_exec),
            "status": _row_status(rerank_ok, crit=policy.mode == "general_ai"),
        },
        {
            "aspect": "General AI enabled",
            "field": "General AI enabled",
            "key": "general_ai_enabled",
            "expected": "Yes" if policy.general_ai_enabled else "No",
            "actual": _yn(gen_ai_enabled),
            "status": _row_status(gen_ai_enabled == policy.general_ai_enabled),
        },
        {
            "aspect": "Evidence gate",
            "field": "Evidence gate",
            "key": "evidence_gate_executed",
            "expected": "Yes" if policy.evidence_gate_required else "No",
            "actual": _yn(gate_exec),
            "status": _row_status(
                gate_exec == policy.evidence_gate_required
                or (policy.mode == "hybrid_knowledge" and has_docs is False and not gate_exec),
                crit=policy.mode == "general_ai",
            ),
        },
        {
            "aspect": "General AI fallback",
            "field": "General AI fallback",
            "key": "fallback_executed",
            "expected": "No" if policy.mode == "strict_document" else ("Yes (when insufficient)" if policy.mode == "hybrid_knowledge" else "Not needed"),
            "actual": f"Yes ({fallback_type})" if fallback_exec else "No",
            "status": _row_status(
                (not fallback_exec) if policy.mode == "strict_document" else True,
                crit=policy.mode == "strict_document",
            ),
        },
        {
            "aspect": "Document context injected",
            "field": "Document context injected",
            "key": "document_context_injected",
            "expected": "Yes" if policy.mode == "strict_document" else ("When relevant" if policy.mode == "hybrid_knowledge" else "No"),
            "actual": _yn(doc_ctx_injected),
            "status": _row_status(
                (not doc_ctx_injected) if policy.mode == "general_ai" else True,
                crit=policy.mode == "general_ai",
            ),
        },
        {
            "aspect": "Citations",
            "field": "Citations",
            "key": "citations_enabled",
            "expected": "Yes" if policy.mode == "strict_document" else ("When applicable" if policy.mode == "hybrid_knowledge" else "No"),
            "actual": f"{_yn(citations_enabled)} ({citations_count})" if citations_enabled else "No",
            "status": _row_status(
                (not citations_enabled and citations_count == 0)
                if policy.mode == "general_ai"
                else (citations_enabled if resp_mode == "DOCUMENT_GROUNDED" and resp_fmt != "json" else True),
                crit=False,
            ),
        },
    ]

    critical_count = sum(1 for v in violations if v["severity"] == "critical")
    warning_count = sum(1 for v in violations if v["severity"] == "warning")

    return {
        "status": status,
        "selected_mode": policy.mode,
        "policy_id": policy.policy_id,
        "critical_count": critical_count,
        "warning_count": warning_count,
        "violations": violations,
        "expected_policy": expected,
        "verification_rows": verification_rows,
    }


__all__ = [
    "ACCEPTED_MODE_ALIASES",
    "CANONICAL_TO_POLICY_ID",
    "ComplianceSeverity",
    "KnowledgeModeTraceLabel",
    "MODE_POLICIES",
    "ModePolicy",
    "ModePolicyId",
    "REQUIRED_TRACE_METADATA_KEYS",
    "TRACE_LABELS",
    "build_mode_telemetry",
    "evaluate_mode_policy_compliance",
    "parse_knowledge_mode_strict",
    "resolve_mode_policy",
    "sanitize_history_for_mode",
    "strip_general_knowledge_from_strict_answer",
]
