"""Response Normalization and Contract Validation Layer.

Separates LLM generation artifacts from user-facing presentation by:
1. Validating responses into the explicit `AssistantResponse` Pydantic contract.
2. Preventing accidental internal JSON envelopes or topic-keyed JSON blobs from
   reaching users when Markdown/conversational output was intended.
3. Validating/preserving explicit strict JSON outputs cleanly when actually requested.
4. Providing deterministic graceful recovery on malformed or empty outputs.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.core.logging import get_logger
from app.intelligence.response_intelligence import (
    ResponseIntentSpec,
    analyze_response_intent,
    extract_and_validate_json,
)
from app.schemas.chat import (
    AssistantResponse,
    CitationItem,
    RetrievedChunk,
)

logger = get_logger(__name__)

_ENVELOPE_TEXT_KEYS = (
    "content",
    "answer",
    "response",
    "reply",
    "markdown",
    "explanation",
    "summary",
    "message",
    "text",
)
_ENVELOPE_META_KEYS = {
    "format",
    "response_format",
    "intent",
    "sources",
    "citations",
    "metadata",
    "guardrails",
    "provenance",
    "trace_id",
    "conversation_mode",
    "response_type",
    "grounding_status",
    "status",
}


_EMAIL_DRAFT_SIGNAL_RE = re.compile(
    r"(?:^|\n)\s*(?:\*\*)?(?:subject|to|cc|bcc)(?:\*\*)?\s*:",
    flags=re.IGNORECASE,
)
_EMAIL_SALUTATION_RE = re.compile(
    r"(?:^|\n)\s*(?:dear|hello|hi|good\s+(?:morning|afternoon|evening))\s+[^\n,]{1,60},",
    flags=re.IGNORECASE,
)
_EMAIL_SIGNOFF_RE = re.compile(
    r"(?:^|\n)\s*(?:best(?:\s+regards)?|warm\s+regards|kind\s+regards|regards|sincerely|thanks|thank\s+you|yours\s+(?:truly|sincerely|faithfully)|cheers),?\s*(?:\n|$)",
    flags=re.IGNORECASE,
)
_PROGRAMMING_FENCE_LANGS = frozenset({
    "python", "py", "javascript", "js", "typescript", "ts", "tsx", "jsx", "java",
    "c", "cpp", "cc", "csharp", "cs", "go", "golang", "rust", "rs", "ruby", "rb",
    "php", "swift", "kotlin", "kt", "scala", "sql", "bash", "sh", "shell", "zsh",
    "powershell", "ps1", "yaml", "yml", "toml", "ini", "xml", "html", "css", "scss",
    "dockerfile", "makefile", "graphql", "json", "jsonc", "r", "matlab", "perl", "lua",
})
_STRONG_CODE_SYNTAX_RE = re.compile(
    r"(?:^\s*(?:import|from|def|class|async\s+def|function|const|let|var|export|return|public\s+class|private\s+|SELECT\s+|INSERT\s+INTO|UPDATE\s+|DELETE\s+FROM|CREATE\s+TABLE|#!/bin/|curl\s+-)\b|\{\s*\n[\s\S]*\n\s*\})",
    flags=re.MULTILINE,
)


def looks_like_email_or_letter_text(text: str) -> bool:
    """Detect readable email drafts or formal letters so they never render as code blocks."""
    s = (text or "").strip()
    if not s or len(s) < 40:
        return False
    if _STRONG_CODE_SYNTAX_RE.search(s):
        return False
    has_subject = bool(_EMAIL_DRAFT_SIGNAL_RE.search(s))
    has_salutation = bool(_EMAIL_SALUTATION_RE.search(s))
    has_signoff = bool(_EMAIL_SIGNOFF_RE.search(s))
    return (has_subject and (has_salutation or has_signoff)) or (has_salutation and has_signoff)


def unwrap_accidental_prose_code_fences(text: str) -> tuple[str, bool]:
    """Unwrap fenced code blocks that actually contain email drafts or formal letters."""
    if not text or "```" not in text:
        return text, False
    changed = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed
        lang = (match.group(1) or "").strip().lower()
        body = match.group(2) or ""
        # Never unwrap real programming language code blocks.
        if lang in _PROGRAMMING_FENCE_LANGS and not lang in {"markdown"}:
            return match.group(0)
        if lang in {"", "text", "txt", "plaintext", "plain", "email", "mail", "letter", "markdown", "md"}:
            if looks_like_email_or_letter_text(body):
                changed = True
                cleaned_lines = [ln.lstrip(" ") if ln.startswith("    ") and not ln.lstrip().startswith(("-", "*")) else ln for ln in body.strip().splitlines()]
                unwrapped = "\n".join(cleaned_lines).strip()
                unwrapped = re.sub(
                    r"^(?:\*\*)?(Subject|To|Cc|Bcc)(?:\*\*)?\s*:\s*(?:\*\*)?\s*(.+?)\s*(?:\*\*)?$",
                    lambda m: f"{m.group(1).capitalize()}: {m.group(2).strip().strip('*').strip()}",
                    unwrapped,
                    flags=re.MULTILINE | re.IGNORECASE,
                )
                return f"\n\n{unwrapped}\n\n"
        return match.group(0)

    out = re.sub(r"```([a-zA-Z0-9_+-]*)\s*\n([\s\S]*?)```", _replace, text)
    if changed:
        out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out, changed


def classify_content_type(
    text: str,
    *,
    query: str = "",
    response_format: str = "markdown",
) -> str:
    """Classify response content type for structured UI rendering and editor eligibility."""
    if response_format == "json":
        return "json"
    s = (text or "").strip()
    q_low = (query or "").lower()
    if not s:
        return "conversational"
    if looks_like_email_or_letter_text(s) or (
        re.search(r"\b(email|outreach\s+mail|cover\s+letter)\b", q_low) and ("subject:" in s.lower() or "dear " in s.lower())
    ):
        return "email_draft" if ("subject:" in s.lower() or "email" in q_low) else "formal_letter"
    if re.search(r"```[a-zA-Z0-9_+-]+\n", s) and re.search(r"\b(code|script|function|class|python|typescript|sql|bash|implement)\b", q_low):
        return "code"
    if re.search(r"^\|.+\|\s*\n\|[\s:\-|]+\|", s, flags=re.MULTILINE):
        return "table"
    if re.search(r"\$\$[\s\S]+\$\$", s):
        return "math"
    if re.search(r"^\s*1\.\s+", s, flags=re.MULTILINE) and re.search(r"^\s*2\.\s+", s, flags=re.MULTILINE):
        return "instructions"
    if re.search(r"(^|\n)##?\s+", s) and len(s) >= 600:
        return "report"
    if re.search(r"\b(summar(?:y|ize)|overview)\b", q_low) and len(s) >= 180:
        return "summary"
    if re.search(r"^\s*[-*]\s+", s, flags=re.MULTILINE) and len(s.splitlines()) >= 3:
        return "list"
    return "conversational"


def _humanize_key_heading(key: str) -> str:
    cleaned = str(key or "").replace("_", " ").replace("-", " ").strip()
    if not cleaned:
        return "Details"
    acronyms = {"api": "API", "json": "JSON", "rag": "RAG", "llm": "LLM", "sla": "SLA", "sql": "SQL"}
    words = [acronyms.get(w.lower(), w.capitalize()) for w in cleaned.split()]
    return " ".join(words)


def _looks_like_python_snippet(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or "```" in stripped:
        return False
    code_cues = (
        "from pydantic import",
        "import ",
        "class ",
        "def ",
        "print(",
        "model_dump(",
        "BaseModel",
    )
    return "\n" in stripped and sum(1 for c in code_cues if c in stripped) >= 2


def _format_value_as_markdown(value: Any, *, depth: int = 0) -> str:
    """Recursively render a Python dict/list/scalar decoded via json.loads into clean Markdown."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        if _looks_like_python_snippet(text):
            return f"```python\n{text}\n```"
        return text

    if isinstance(value, list):
        items: List[str] = []
        for entry in value:
            if isinstance(entry, dict):
                parts = []
                for k, v in entry.items():
                    rendered = _format_value_as_markdown(v, depth=depth + 1)
                    if rendered:
                        parts.append(f"**{_humanize_key_heading(str(k))}:** {rendered}")
                if parts:
                    items.append("- " + " — ".join(parts))
            else:
                rendered = _format_value_as_markdown(entry, depth=depth + 1)
                if rendered:
                    items.append(f"- {rendered}")
        return "\n".join(items)

    if isinstance(value, dict):
        sections: List[str] = []
        heading_level = "#" * min(4, 3 + depth)
        for k, v in value.items():
            if str(k).lower() in _ENVELOPE_META_KEYS and depth == 0:
                continue
            rendered = _format_value_as_markdown(v, depth=depth + 1)
            if not rendered:
                continue
            heading = _humanize_key_heading(str(k))
            if depth == 0:
                sections.append(f"{heading_level} {heading}\n\n{rendered}")
            else:
                sections.append(f"- **{heading}:** {rendered}")
        return "\n\n".join(sections) if depth == 0 else "\n".join(sections)

    return str(value)


def _extract_markdown_from_parsed_json(parsed: Any) -> Optional[str]:
    """Convert an unwanted JSON envelope or topic-keyed object into clean user-facing Markdown."""
    if isinstance(parsed, dict):
        # 1. Explicit internal response envelope e.g. {"content": "...", "format": "markdown", "intent": "..."}
        for key in _ENVELOPE_TEXT_KEYS:
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                non_meta_keys = [
                    k for k in parsed.keys()
                    if k != key and str(k).lower() not in _ENVELOPE_META_KEYS and parsed.get(k) not in (None, "", [], {})
                ]
                if not non_meta_keys:
                    return val.strip()

        # 2. Topic-keyed structured response dictionary (e.g. {"pydantic_overview": "...", "basic_example": "..."})
        rendered = _format_value_as_markdown(parsed, depth=0)
        return rendered.strip() or None

    if isinstance(parsed, list):
        rendered = _format_value_as_markdown(parsed, depth=0)
        return rendered.strip() or None

    return None


def _recover_key_value_pairs_safely(raw_text: str) -> Optional[str]:
    """Safely recover readable prose from truncated/malformed JSON-like dicts via character scanning."""
    text = (raw_text or "").strip()
    if not (text.startswith("{") or text.startswith("```json")):
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()

    # Use JSONDecoder.raw_decode on cleaned/closed candidate first before character recovery
    decoder = json.JSONDecoder()
    for suffix in ("", '"}', "}", '"]', "]"):
        try:
            obj, _ = decoder.raw_decode(text + suffix)
            recovered = _extract_markdown_from_parsed_json(obj)
            if recovered:
                return recovered
        except json.JSONDecodeError:
            continue

    # Final state-machine string extraction for malformed unescaped JSON dictionaries (avoids losing text)
    if not text.startswith("{") or '":' not in text:
        return None
    strings: List[str] = []
    in_str = False
    esc = False
    buf: List[str] = []
    for ch in text:
        if esc:
            if ch == "n":
                buf.append("\n")
            elif ch == "t":
                buf.append("\t")
            else:
                buf.append(ch)
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            if in_str:
                val = "".join(buf).strip()
                if val:
                    strings.append(val)
                buf = []
                in_str = False
            else:
                in_str = True
            continue
        if in_str:
            buf.append(ch)
    if in_str and buf:
        tail = "".join(buf).strip()
        if tail:
            strings.append(tail)

    if len(strings) < 2:
        return None
    sections: List[str] = []
    idx = 0
    while idx + 1 < len(strings):
        key_raw, val_raw = strings[idx], strings[idx + 1]
        if key_raw.lower() in _ENVELOPE_META_KEYS:
            idx += 2
            continue
        sections.append(f"### {_humanize_key_heading(key_raw)}\n\n{val_raw}")
        idx += 2
    if idx < len(strings):
        sections.append(strings[idx])
    return "\n\n".join(sections).strip() or None


def normalize_response(
    raw_text: Optional[str],
    intent_spec: Optional[ResponseIntentSpec] = None,
    *,
    query: str = "",
    sources: Sequence[RetrievedChunk] = (),
    citations: Sequence[CitationItem] = (),
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> AssistantResponse:
    """Normalize raw LLM text into a validated AssistantResponse contract.

    Guarantees:
    - Explicit JSON requests yield validated canonical JSON (or safe controlled fallback on failure).
    - Non-JSON requests NEVER accidentally expose raw JSON envelopes or topic dictionaries.
    - Empty/whitespace outputs produce a controlled, non-crashing fallback response.
    """
    spec = intent_spec or analyze_response_intent(query)
    source_list = list(sources)
    citation_list = list(citations)
    meta: Dict[str, Any] = dict(extra_metadata or {})
    meta.setdefault("normalized", False)
    meta.setdefault("fallback_used", False)

    text = (raw_text or "").strip()
    if not text:
        logger.warning(
            f"[response-normalizer] Empty LLM output encountered (intent={spec.intent_category}); applying controlled fallback."
        )
        meta.update({"normalized": True, "fallback_used": True, "normalization_reason": "empty_output"})
        return AssistantResponse(
            content=(
                "I was unable to produce a complete response for this request. "
                "Please try rephrasing or regenerating your question."
            ),
            format="markdown",
            intent=spec.intent_category,
            sources=source_list,
            citations=citation_list,
            metadata=meta,
        )

    if spec.strict_json_only:
        checked = extract_and_validate_json(text, spec)
        if checked.is_valid:
            return AssistantResponse(
                content=checked.normalized_text,
                format="json",
                intent="explicit_json",
                sources=source_list,
                citations=citation_list,
                metadata=meta,
            )

        logger.warning(
            f"[response-normalizer] Strict JSON output remained invalid after validation: {checked.error}"
        )
        recovered_md = _recover_key_value_pairs_safely(text)
        if recovered_md:
            meta.update(
                {
                    "normalized": True,
                    "fallback_used": True,
                    "normalization_reason": "invalid_json_recovered_text",
                    "validation_error": checked.error,
                }
            )
            return AssistantResponse(
                content=recovered_md,
                format="markdown",
                intent="explicit_json",
                sources=source_list,
                citations=citation_list,
                metadata=meta,
            )

        # If text is already readable prose rather than broken JSON syntax, preserve it without raw error traces
        if not text.lstrip().startswith(("{", "[")):
            meta.update(
                {
                    "normalized": True,
                    "fallback_used": True,
                    "normalization_reason": "non_json_text_preserved",
                    "validation_error": checked.error,
                }
            )
            return AssistantResponse(
                content=text,
                format="markdown",
                intent="explicit_json",
                sources=source_list,
                citations=citation_list,
                metadata=meta,
            )

        meta.update(
            {
                "normalized": True,
                "fallback_used": True,
                "normalization_reason": "malformed_json_controlled_fallback",
                "validation_error": checked.error,
            }
        )
        return AssistantResponse(
            content=(
                "I could not format that response as valid JSON reliably. "
                "Please try regenerating or asking for specific fields."
            ),
            format="markdown",
            intent="explicit_json",
            sources=source_list,
            citations=citation_list,
            metadata=meta,
        )

    # Non-JSON intent (markdown): ensure we never accidentally expose raw JSON envelopes or dicts
    trimmed = text.strip()
    looks_whole_json = (
        (trimmed.startswith("{") and trimmed.endswith("}"))
        or (trimmed.startswith("[") and trimmed.endswith("]"))
        or bool(re.fullmatch(r"```json\s*[\s\S]*?\s*```", trimmed, flags=re.IGNORECASE))
    )
    if looks_whole_json:
        checked = extract_and_validate_json(trimmed)
        if checked.is_valid and isinstance(checked.parsed, (dict, list)):
            # Do not rewrite plain JSON code example if array of scalars ONLY unless dict/envelope
            unwrapped = _extract_markdown_from_parsed_json(checked.parsed)
            if unwrapped:
                logger.warning(
                    f"[response-normalizer] Converted unrequested JSON output into readable Markdown (intent={spec.intent_category})."
                )
                meta.update(
                    {
                        "normalized": True,
                        "normalization_reason": "unwrapped_unexpected_json",
                    }
                )
                return AssistantResponse(
                    content=unwrapped,
                    format="markdown",
                    intent=spec.intent_category,
                    sources=source_list,
                    citations=citation_list,
                    metadata=meta,
                )
    elif trimmed.startswith("{") and '":' in trimmed:
        recovered = _recover_key_value_pairs_safely(trimmed)
        if recovered:
            logger.warning(
                f"[response-normalizer] Recovered malformed unrequested JSON dict into Markdown (intent={spec.intent_category})."
            )
            meta.update(
                {
                    "normalized": True,
                    "fallback_used": True,
                    "normalization_reason": "recovered_malformed_unrequested_json",
                }
            )
            return AssistantResponse(
                content=recovered,
                format="markdown",
                intent=spec.intent_category,
                sources=source_list,
                citations=citation_list,
                metadata=meta,
            )

    trimmed, unwrapped_prose = unwrap_accidental_prose_code_fences(trimmed)
    if unwrapped_prose:
        meta["normalized"] = True
        meta["normalization_reason"] = "unwrapped_prose_code_fence"
    content_type = classify_content_type(
        trimmed,
        query=query or spec.raw_query,
        response_format="markdown",
    )
    meta["content_type"] = content_type
    # Strip internal `[Source N]` citations & repair malformed header Markdown on external
    # emails/letters (preserving internal `citations` / `sources` provenance separately!).
    if content_type in ("email_draft", "formal_letter"):
        from app.intelligence.writing_intelligence import (
            _EXPLICIT_CITATION_REQUEST_RE,
            clean_external_writing_artifact,
        )

        allow_inline_cites = bool(_EXPLICIT_CITATION_REQUEST_RE.search(query or spec.raw_query or ""))
        source_text = "\n".join(getattr(s, "text", "") or "" for s in source_list)
        cleaned_ext = clean_external_writing_artifact(
            trimmed,
            strip_citations=not allow_inline_cites,
            source_text=source_text,
        )
        if cleaned_ext and cleaned_ext != trimmed:
            trimmed = cleaned_ext
            meta["normalized"] = True
            meta["normalization_reason"] = "external_writing_cleaned"

    return AssistantResponse(
        content=trimmed,
        format="markdown",
        intent=spec.intent_category,
        sources=source_list,
        citations=citation_list,
        metadata=meta,
    )


class UnexpectedJsonStreamGuard:
    """Zero-delay prefix guard for Markdown SSE streams that buffers only if output starts with `{`.

    Normal Markdown/code/table streams flush immediately on the first non-whitespace token.
    If an LLM unexpectedly emits a leading `{` JSON object when Markdown was intended,
    tokens are held cleanly and unwrapped into readable Markdown before delivery.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.decided = not enabled
        self.buffering = False
        self._buf: List[str] = []

    def feed(self, token: str) -> Optional[str]:
        if not self.enabled:
            return token
        if self.decided:
            if self.buffering:
                self._buf.append(token)
                return None
            return token
        self._buf.append(token)
        joined = "".join(self._buf)
        stripped = joined.lstrip()
        if not stripped:
            return None
        self.decided = True
        if stripped.startswith("{"):
            self.buffering = True
            return None
        self.buffering = False
        self._buf.clear()
        return joined

    def drain_buffered(self) -> str:
        if not self._buf:
            return ""
        text = "".join(self._buf)
        self._buf.clear()
        return text


__all__ = [
    "UnexpectedJsonStreamGuard",
    "normalize_response",
]
