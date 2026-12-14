"""Conversational Response Intelligence, Format Detection & Dynamic JSON Validation/Repair."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple


FormatKind = Literal["prose", "json", "table", "code", "bullets", "steps", "summary"]
JsonRootType = Literal["object", "array", "any"]

_JSON_REQUEST_RE = re.compile(
    r"\b("
    r"in\s+json(?:\s+format)?|as\s+(?:a\s+)?json(?:\s+(?:object|array|list))?|"
    r"return\s+(?:it\s+|this\s+|that\s+|the\s+\w+\s+)?(?:as\s+|in\s+)?json|"
    r"output\s+(?:only\s+|strict\s+)?json|json\s+(?:format|output|object|array|schema|payload|response)|"
    r"convert\s+(?:it\s+|this\s+|that\s+)?(?:to|into)\s+json|format\s+as\s+json|"
    r"valid\s+json|only\s+json|raw\s+json"
    r")\b",
    flags=re.IGNORECASE,
)

_JSON_ARRAY_RE = re.compile(
    r"\b(json\s+array|array\s+of\s+(?:objects|items|topics|json)|list\s+of\s+.*?\bin\s+json|"
    r"as\s+(?:a\s+)?json\s+(?:array|list)|return\s+(?:a\s+)?list\b.*?\bjson)\b",
    flags=re.IGNORECASE,
)

_JSON_OBJECT_RE = re.compile(
    r"\b(json\s+object|as\s+(?:a\s+)?json\s+object)\b",
    flags=re.IGNORECASE,
)

_DETAILED_RE = re.compile(
    r"\b("
    r"in\s+detail|detailed(?:\s+explanation|\s+overview|\s+breakdown|\s+answer)?|"
    r"explain\s+(?:it|this|that|everything|more|thoroughly|clearly|deeply|in\s+depth|further)|"
    r"give\s+(?:me\s+)?a\s+detailed|deep\s+dive|comprehensive(?:ly)?|in\s+depth|"
    r"elaborate|expand\s+on|thoroughly|step[- ]by[- ]step|walk\s+me\s+through|"
    r"break\s+(?:it|this|that)\s+down|why\s+do\s+we\s+need|how\s+does\s+(?:it|this|that)\s+work"
    r")\b",
    flags=re.IGNORECASE,
)

_CONCISE_RE = re.compile(
    r"\b(briefly|in\s+short|concise(?:ly)?|tl;?dr|one\s+sentence|two\s+sentences|short\s+answer|quick\s+summary)\b",
    flags=re.IGNORECASE,
)

_SIMPLE_RE = re.compile(
    r"\b(simple\s+words|in\s+simple\s+terms|easy\s+to\s+understand|eli5|plain\s+english|for\s+(?:a\s+)?beginner|non[- ]technical)\b",
    flags=re.IGNORECASE,
)

_EXAMPLES_RE = re.compile(
    r"\b(examples?|practical\s+demonstration|use\s+cases?|for\s+instance|sample|illustrate|show\s+(?:me\s+)?how|code\s+example|code\s+snippet)\b",
    flags=re.IGNORECASE,
)

_CODE_RE = re.compile(
    r"\b(python|javascript|typescript|java|go|rust|sql|bash|curl|fastapi|pydantic|react|code\s+snippet|function|script|implementation\s+in)\b",
    flags=re.IGNORECASE,
)

_TABLE_RE = re.compile(
    r"\b(as\s+a\s+table|in\s+a\s+table|tabular(?:\s+format)?|markdown\s+table|comparison\s+table|side[- ]by[- ]side\s+table)\b",
    flags=re.IGNORECASE,
)

_COMPARISON_RE = re.compile(
    r"\b(compare|comparison|differences?\s+between|distinguish|\bvs\.?\b|\bversus\b|trade[- ]?offs?|pros\s+and\s+cons)\b",
    flags=re.IGNORECASE,
)

_BULLETS_RE = re.compile(
    r"\b(bullet\s*points?|bulleted\s+list|key\s+takeaways|main\s+points)\b",
    flags=re.IGNORECASE,
)

_STEPS_RE = re.compile(
    r"\b(step[- ]by[- ]step|numbered\s+steps?|workflow\s+steps?|action\s+plan)\b",
    flags=re.IGNORECASE,
)

_SUMMARY_RE = re.compile(
    r"\b(summarize|summarise|summary|executive\s+summary|overview\s+of)\b",
    flags=re.IGNORECASE,
)

_METADATA_STRUCTURE_RE = re.compile(
    r"\b("
    r"title|author|authors|writer|written\s+by|published\s+(?:by|on|in)|publication\s+(?:date|year)|publisher|"
    r"date|year|version|edition|isbn|doi|abstract|table\s+of\s+contents|main\s+topics?|key\s+topics?|"
    r"topics?\s+covered|key\s+sections?|all\s+(?:main\s+)?topics|metadata|document\s+summary"
    r")\b",
    flags=re.IGNORECASE,
)

_FOLLOWUP_INSTRUCTION_RE = re.compile(
    r"^(?:"
    r"give\s+(?:me\s+)?(?:a\s+)?(?:detailed\s+explanation|more\s+detail|an?\s+example|practical\s+example|summary|json)|"
    r"explain\s+(?:it|this|that|more|further|in\s+detail|in\s+simple\s+words|with\s+examples?)|"
    r"why\s+do\s+we\s+need\s+(?:it|this|that)|why\s+is\s+(?:it|this|that)|what\s+about|"
    r"how\s+does\s+(?:it|that|this)\s+work|can\s+you\s+(?:elaborate|expand|explain|summarize|give|show|convert|return|format)|"
    r"(?:show|give|provide)\s+(?:an?\s+)?(?:example|code|python|json|table)|"
    r"(?:return|output|convert|format)\s+(?:it|this|that|the\s+above)?\s*(?:as|in|to|into)\s+(?:json|table|bullets?)|"
    r"summarize\s+(?:it|this|that|the\s+above)|break\s+(?:it|this|that)\s+down|"
    r"what\s+are\s+(?:its|the|their)\s+(?:advantages|disadvantages|limitations|benefits|pros|cons|steps|examples)"
    r")\b",
    flags=re.IGNORECASE,
)

# Clauses stripped purely to construct a cleaner retrieval/relevance query.
_RETRIEVAL_FORMAT_BOILERPLATE_RE = re.compile(
    r"\b(?:"
    r"in\s+json\s+format|as\s+(?:a\s+)?json(?:\s+(?:object|array|list))?|in\s+json|"
    r"return\s+(?:the\s+output\s+|output\s+)?(?:strictly\s+)?(?:as|in)\s+json|"
    r"output\s+(?:only\s+|strict\s+)?json|only\s+(?:return\s+)?json|valid\s+json|"
    r"in\s+a\s+markdown\s+table|as\s+(?:a\s+)?table|in\s+tabular\s+format|"
    r"in\s+bullet\s*points|as\s+bullet\s*points|"
    r"in\s+simple\s+words|in\s+simple\s+terms|in\s+plain\s+english|"
    r"give\s+me\s+(?:a\s+)?detailed\s+explanation(?:\s+of)?|"
    r"explain\s+in\s+detail|in\s+detail|thoroughly|in\s+depth|step\s+by\s+step|"
    r"with\s+(?:practical\s+)?examples?|with\s+short\s+explanations?|"
    r"give\s+(?:an?\s+)?(?:practical\s+)?example(?:\s+in\s+\w+)?|"
    r"please\s+|can\s+you\s+|could\s+you\s+"
    r")\b",
    flags=re.IGNORECASE,
)


@dataclass
class ResponseIntentSpec:
    """Structured analysis of how the user wants the answer formatted and structured."""

    raw_query: str
    retrieval_query: str
    format_kind: FormatKind = "prose"
    strict_json_only: bool = False
    json_root: Optional[JsonRootType] = None
    wants_detailed: bool = False
    wants_concise: bool = False
    wants_simple: bool = False
    wants_examples: bool = False
    wants_code: bool = False
    wants_comparison: bool = False
    is_metadata_or_structure_query: bool = False
    is_follow_up_instruction: bool = False
    requested_json_fields: List[str] = field(default_factory=list)

    @property
    def recommended_max_tokens(self) -> int:
        if self.strict_json_only:
            return 2560
        if self.wants_detailed or (self.wants_examples and self.wants_comparison):
            return 3072
        if self.format_kind in ("table", "steps", "summary") or self.wants_examples or self.wants_code:
            return 2560
        if self.wants_concise:
            return 1024
        return 2048

    def recommended_temperature(self, knowledge_mode: str = "hybrid_knowledge") -> float:
        if self.strict_json_only:
            return 0.0
        if self.is_metadata_or_structure_query and knowledge_mode == "strict_document":
            return 0.0
        if knowledge_mode == "general_ai":
            return 0.4
        if self.wants_detailed or self.wants_examples:
            return 0.25
        return 0.15


@dataclass
class JSONValidationResult:
    """Result of validating and normalizing JSON output."""

    is_valid: bool
    normalized_text: str
    parsed: Any = None
    error: Optional[str] = None


def _normalize_field_name(raw_field: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s_]+", " ", raw_field).strip()
    if not cleaned:
        return ""
    tokens = [t.lower() for t in cleaned.split() if t.lower() not in {"the", "a", "an", "and", "or", "all"}]
    return "_".join(tokens[:5])


def _extract_requested_json_fields(query: str) -> List[str]:
    """Dynamically detect field names requested by the user without hardcoding schemas."""
    fields: List[str] = []
    # Match patterns like "Extract document title, author, publication year, and main topics"
    m = re.search(
        r"\b(?:extract|return|include|get|output|provide|list|give\s+me)\s+(?:the\s+|all\s+)?(.+?)"
        r"(?:\s+(?:from|in\s+json|as\s+json|in\s+a\s+json|for\s+each|of\s+the\s+(?:document|paper|file))|$)",
        query,
        flags=re.IGNORECASE,
    )
    if not m:
        return fields
    clause = m.group(1)
    # Strip trailing clauses like "with short explanations"
    clause = re.split(r"\bwith\s+short\b|\bfrom\s+(?:the|this)\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
    parts = re.split(r"\s*,\s*|\s+\band\b\s+", clause)
    for part in parts:
        part = re.sub(r"^(?:document|the|its|each|main|key|any)\s+", "", part.strip(), flags=re.IGNORECASE).strip()
        if not part or len(part.split()) > 5:
            continue
        if re.search(r"\b(json|format|output|object|array)\b", part, flags=re.IGNORECASE):
            continue
        snake = _normalize_field_name(part)
        if snake and snake not in fields:
            fields.append(snake)
    return fields[:10]


def _extract_retrieval_subject_query(query: str) -> str:
    """Strip formatting boilerplate so retrieval/BM25 focuses on actual domain terms."""
    raw = (query or "").strip()
    if not raw or not _RETRIEVAL_FORMAT_BOILERPLATE_RE.search(raw):
        return raw
    cleaned = _RETRIEVAL_FORMAT_BOILERPLATE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-?!")
    # Avoid returning an empty string when the whole message was formatting instructions
    if len(cleaned) < 3:
        return raw
    return cleaned


def analyze_response_intent(query: str, history: Optional[Sequence[Dict[str, str]]] = None) -> ResponseIntentSpec:
    """Analyze requested output format, explanation depth, follow-up signals, and retrieval subject."""
    raw = (query or "").strip()
    strict_json = bool(_JSON_REQUEST_RE.search(raw))
    json_root: Optional[JsonRootType] = None
    if strict_json:
        if _JSON_ARRAY_RE.search(raw) or (
            re.search(r"\bextract\s+(?:all\s+)?(?:main\s+|key\s+)?(?:topics|sections|points|items|findings)\b", raw, flags=re.IGNORECASE)
            and not _JSON_OBJECT_RE.search(raw)
        ):
            json_root = "array"
        elif _JSON_OBJECT_RE.search(raw) or re.search(r"\b(title|author|year|metadata)\b", raw, flags=re.IGNORECASE):
            json_root = "object"
        else:
            json_root = "any"

    wants_detailed = bool(_DETAILED_RE.search(raw))
    wants_concise = bool(_CONCISE_RE.search(raw)) and not wants_detailed
    wants_simple = bool(_SIMPLE_RE.search(raw))
    wants_examples = bool(_EXAMPLES_RE.search(raw))
    wants_code = bool(_CODE_RE.search(raw))
    wants_comparison = bool(_COMPARISON_RE.search(raw))
    wants_table = bool(_TABLE_RE.search(raw))
    wants_bullets = bool(_BULLETS_RE.search(raw))
    wants_steps = bool(_STEPS_RE.search(raw))
    wants_summary = bool(_SUMMARY_RE.search(raw))

    if strict_json:
        format_kind: FormatKind = "json"
    elif wants_table:
        format_kind = "table"
    elif wants_steps:
        format_kind = "steps"
    elif wants_code:
        format_kind = "code"
    elif wants_bullets:
        format_kind = "bullets"
    elif wants_summary and not wants_detailed:
        format_kind = "summary"
    else:
        format_kind = "prose"

    requested_fields = _extract_requested_json_fields(raw) if strict_json else []
    is_metadata = bool(_METADATA_STRUCTURE_RE.search(raw))
    has_history = bool(history)
    is_follow_up = bool(_FOLLOWUP_INSTRUCTION_RE.search(raw)) or (
        has_history and len(raw.split()) <= 7 and (wants_detailed or wants_examples or wants_simple or strict_json or wants_summary or wants_table)
    )
    retrieval_q = _extract_retrieval_subject_query(raw)

    return ResponseIntentSpec(
        raw_query=raw,
        retrieval_query=retrieval_q,
        format_kind=format_kind,
        strict_json_only=strict_json,
        json_root=json_root,
        wants_detailed=wants_detailed,
        wants_concise=wants_concise,
        wants_simple=wants_simple,
        wants_examples=wants_examples,
        wants_code=wants_code,
        wants_comparison=wants_comparison,
        is_metadata_or_structure_query=is_metadata,
        is_follow_up_instruction=is_follow_up,
        requested_json_fields=requested_fields,
    )


def build_format_directive(spec: ResponseIntentSpec, knowledge_mode: str = "hybrid_knowledge") -> str:
    """Build crisp generation guidance matching requested format & mode without breaking grounding."""
    directives: List[str] = []

    if spec.strict_json_only:
        root_hint = {
            "array": "a JSON array ([...])",
            "object": "a JSON object ({...})",
            "any": "valid JSON ({...} or [...])",
        }.get(spec.json_root or "any", "valid JSON")
        directives.append(
            f"OUTPUT FORMAT REQUIREMENT (STRICT JSON): Return ONLY raw, syntactically valid {root_hint}. "
            "Do NOT wrap in markdown code fences (```json), do NOT include conversational intro or outro text, "
            "and do NOT inject [Source N] citation markers inside JSON keys or values."
        )
        if spec.requested_json_fields:
            directives.append(
                f"Use keys capturing the user's requested fields (e.g. {', '.join(spec.requested_json_fields)})."
            )
        if knowledge_mode != "general_ai":
            directives.append(
                "Populate document fields strictly from the retrieved passages. "
                "If a requested metadata field or value (such as author, publication_year, or publisher) is missing from the passages, "
                "set that field's JSON value to null rather than fabricating it or switching to a refusal sentence."
            )
        return "\n".join(directives)

    if spec.wants_detailed:
        directives.append(
            "EXPLANATION DEPTH: Provide a thorough, well-structured explanation using clear section headings or paragraphs. "
            "Explain concepts clearly, break down key mechanisms and why they matter, and cover relevant nuances directly."
        )
    if spec.wants_simple:
        directives.append(
            "CLARITY: Use clear, accessible language and intuitive plain-English explanations without oversimplifying facts."
        )
    if spec.wants_examples or spec.wants_code:
        if knowledge_mode == "strict_document":
            directives.append(
                "EXAMPLES / CODE (STRICT DOCS): Only provide examples or code that appear in or directly "
                "illustrate facts explicitly established inside <retrieved_context>. Do NOT fall back to General AI "
                "knowledge or write ungrounded programs/implementations not covered by the retrieved passages; "
                "return INSUFFICIENT_EVIDENCE if the documents lack support."
            )
        else:
            directives.append(
                "EXAMPLES / CODE: Include clear, practical, realistic examples or runnable fenced code snippets demonstrating the topic."
            )
    if spec.format_kind == "table" or spec.wants_comparison:
        directives.append(
            "COMPARISON / TABLE FORMAT: Organize the comparison clearly (use a well-formatted Markdown table when helpful) "
            "highlighting key similarities, differences, and trade-offs, followed by a concise synthesis."
        )
    elif spec.format_kind == "bullets":
        directives.append("FORMAT: Organize the answer as clean, scannable Markdown bullet points.")
    elif spec.format_kind == "steps":
        directives.append("FORMAT: Present a logical, numbered step-by-step sequence.")
    elif spec.wants_concise:
        directives.append("CONCISENESS: Keep the answer brief, direct, and focused on the core facts.")

    return "\n".join(directives)


def _strip_json_wrappers(text: str) -> str:
    """Remove markdown code fences, prose wrappers, and stray citations outside JSON."""
    raw = (text or "").strip()
    if not raw:
        return ""
    # Strip markdown ```json ... ``` blocks first
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()

    # Replace smart double quotes around tokens only if invalid JSON otherwise; keep safe helper below
    # Locate the first balanced JSON object or array
    start_idx = -1
    for i, ch in enumerate(raw):
        if ch in "{[":
            start_idx = i
            break
    if start_idx == -1:
        return raw

    candidate = raw[start_idx:]
    stack: List[str] = []
    in_string = False
    escape = False
    end_idx = -1
    pairs = {"{": "}", "[": "]"}
    for i, ch in enumerate(candidate):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append(pairs[ch])
        elif ch in "}]":
            if not stack:
                break
            expected = stack.pop()
            if ch != expected:
                break
            if not stack:
                end_idx = i
                break

    if end_idx != -1:
        candidate = candidate[: end_idx + 1]
    return candidate.strip()


def _deterministic_json_cleanup(candidate: str) -> str:
    """Apply safe deterministic repairs (trailing commas, trailing source refs, bare single-quoted/None tokens)."""
    fixed = candidate.strip()
    # Remove accidental trailing citation tags outside JSON strings
    fixed = re.sub(r"\s*\[Source\s+\d+(?:\s*,\s*(?:Source\s+)?\d+)*\]\s*$", "", fixed, flags=re.IGNORECASE)
    # Remove trailing commas before closing } or ]
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
    # Normalize unquoted Python None/True/False only when appearing as values (: None / [None,)
    fixed = re.sub(r"(:\s*|[\[,]\s*)None(\s*[,}\]])", r"\1null\2", fixed)
    fixed = re.sub(r"(:\s*|[\[,]\s*)True(\s*[,}\]])", r"\1true\2", fixed)
    fixed = re.sub(r"(:\s*|[\[,]\s*)False(\s*[,}\]])", r"\1false\2", fixed)
    return fixed


def extract_and_validate_json(
    raw_text: str,
    spec: Optional[ResponseIntentSpec] = None,
) -> JSONValidationResult:
    """Parse, structurally check, and canonically format JSON output."""
    stripped = _strip_json_wrappers(raw_text)
    if not stripped:
        return JSONValidationResult(is_valid=False, normalized_text=raw_text, error="Empty output")

    parsed: Any = None
    last_err: Optional[str] = None
    for attempt_text in (stripped, _deterministic_json_cleanup(stripped)):
        try:
            parsed = json.loads(attempt_text)
            last_err = None
            break
        except json.JSONDecodeError as exc:
            last_err = str(exc)

    if last_err is not None:
        return JSONValidationResult(is_valid=False, normalized_text=raw_text, error=last_err)

    if not isinstance(parsed, (dict, list)):
        return JSONValidationResult(
            is_valid=False,
            normalized_text=raw_text,
            error=f"Expected JSON object or array, got {type(parsed).__name__}",
        )

    if spec and spec.json_root == "array" and isinstance(parsed, dict):
        # Unwrap single list wrapper like {"topics": [...]} cleanly when array was requested,
        # OR reject if multiple unrelated keys so caller can format appropriately.
        list_vals = [v for v in parsed.values() if isinstance(v, list)]
        if len(parsed) == 1 and len(list_vals) == 1:
            parsed = list_vals[0]
        else:
            return JSONValidationResult(
                is_valid=False,
                normalized_text=json.dumps(parsed, indent=2, ensure_ascii=False),
                parsed=parsed,
                error="Expected top-level JSON array ([...]), received JSON object.",
            )

    if spec and spec.json_root == "object" and isinstance(parsed, list):
        if len(parsed) == 1 and isinstance(parsed[0], dict):
            parsed = parsed[0]
        else:
            return JSONValidationResult(
                is_valid=False,
                normalized_text=json.dumps(parsed, indent=2, ensure_ascii=False),
                parsed=parsed,
                error="Expected top-level JSON object ({...}), received JSON array.",
            )

    canonical = json.dumps(parsed, indent=2, ensure_ascii=False)
    return JSONValidationResult(is_valid=True, normalized_text=canonical, parsed=parsed, error=None)


async def _call_llm_json_repair(llm_client: Any, repair_prompt: str, system_prompt: str) -> str:
    """Call LLM client compatibly across real GroqLLMClient and lightweight test doubles."""
    gen_fn = getattr(llm_client, "generate_general", None)
    if not callable(gen_fn):
        return ""
    sig = inspect.signature(gen_fn).parameters
    kwargs: Dict[str, Any] = {}
    if "history" in sig:
        kwargs["history"] = []
    if "system_prompt_override" in sig:
        kwargs["system_prompt_override"] = system_prompt
    if "temperature" in sig:
        kwargs["temperature"] = 0.0
    if "max_tokens" in sig:
        kwargs["max_tokens"] = 2560
    return await gen_fn(repair_prompt, **kwargs)


async def validate_or_repair_json(
    raw_text: str,
    query: str,
    spec: ResponseIntentSpec,
    llm_client: Any = None,
    context_chunks: Optional[Sequence[Any]] = None,
    max_repairs: int = 2,
) -> JSONValidationResult:
    """Validate JSON strictly and attempt deterministic + LLM-assisted repair before emission."""
    result = extract_and_validate_json(raw_text, spec)
    if result.is_valid:
        return result

    if llm_client is None or not getattr(llm_client, "is_live", False):
        return result

    context_preview = ""
    if context_chunks:
        snippets = []
        for idx, ch in enumerate(list(context_chunks)[:4], start=1):
            txt = getattr(ch, "text", None) or (ch.get("text") if isinstance(ch, dict) else "")
            if txt:
                snippets.append(f"[{idx}] {txt[:600]}")
        if snippets:
            context_preview = "\n\nDocument context:\n" + "\n".join(snippets)

    root_label = "a JSON array ([...])" if spec.json_root == "array" else (
        "a JSON object ({...})" if spec.json_root == "object" else "valid JSON ({...} or [...])"
    )
    sys_prompt = (
        f"You are a strict JSON serializer. Return ONLY {root_label}. "
        "Do NOT include markdown fences, comments, prose, or [Source N] markers. "
        "Never fabricate facts; use null for unavailable values."
    )

    candidate = raw_text
    last_error = result.error or "Invalid JSON"
    for _ in range(max_repairs):
        repair_prompt = (
            f"User request: {query}\n"
            f"Validation error: {last_error}\n\n"
            f"Malformed output to fix and convert into {root_label}:\n{candidate[:4000]}"
            f"{context_preview}"
        )
        repaired = await _call_llm_json_repair(llm_client, repair_prompt, sys_prompt)
        checked = extract_and_validate_json(repaired, spec)
        if checked.is_valid:
            return checked
        candidate = repaired or candidate
        last_error = checked.error or last_error

    return JSONValidationResult(is_valid=False, normalized_text=raw_text, error=last_error)


__all__ = [
    "FormatKind",
    "JSONValidationResult",
    "JsonRootType",
    "ResponseIntentSpec",
    "analyze_response_intent",
    "build_format_directive",
    "extract_and_validate_json",
    "validate_or_repair_json",
]
