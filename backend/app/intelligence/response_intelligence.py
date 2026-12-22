"""Conversational Response Intelligence, Intent Classification & Dynamic JSON Validation/Repair."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import re
from typing import Any, Dict, List, Literal, Optional, Sequence


FormatKind = Literal["prose", "json", "table", "code", "bullets", "steps", "summary"]
JsonRootType = Literal["object", "array", "any"]
IntentCategory = Literal[
    "explanation",
    "teaching",
    "summarization",
    "comparison",
    "code_generation",
    "question_answering",
    "explicit_json",
    "casual_conversation",
]

# Explicit output-format requests asking Ragvion to emit serialized JSON instead of Markdown.
_JSON_OUTPUT_COMMAND_RE = re.compile(
    r"(?:"
    r"^\s*(?:please\s+)?(?:return|output|give\s+me|send|respond(?:\s+with)?)\s+(?:only\s+|strict(?:ly)?\s+|valid\s+|raw\s+)?json\s*[.!?]*$|"
    r"\b(?:return|output|format|respond(?:\s+with)?|reply(?:\s+with)?|give(?:\s+me)?(?:\s+the)?|provide(?:\s+the)?)\s+"
    r"(?:the\s+|this\s+|that\s+|it\s+)?(?:answer|response|output|result|reply|data|payload|extract(?:ion)?|summary|it|this|that)?\s*"
    r"(?:strictly\s+)?(?:as|in)\s+(?:a\s+)?(?:raw\s+|valid\s+|strict\s+)?json(?:\s+(?:format|object|array|list|schema|payload|response))?\b|"
    r"\b(?:in|into|as(?:\s+a)?)\s+(?:raw\s+|valid\s+|strict\s+)?json\s+(?:format|object|array|list|schema|payload|response)\b|"
    r"\boutput\s+(?:only|strictly|strict|valid|raw)\s+json\b|"
    r"\breturn\s+(?:only|strictly|strict|valid|raw)\s+json\b|"
    r"\bonly\s+(?:return\s+|output\s+)?json\b|"
    r"\braw\s+json\s*(?:only|output)?\b|"
    r"\b(?:convert|transform)\s+(?:your|the|my)?\s*(?:previous\s+)?(?:answer|response|reply|output|above)\s+(?:to|into)\s+(?:a\s+)?json(?:\s+(?:object|array|format))?\b|"
    r"^\s*(?:please\s+|can\s+you\s+)?convert\s+(?:it|this|that)\s+(?:to|into)\s+(?:a\s+)?json(?:\s+object)?\s*[.!?]*$"
    r")",
    flags=re.IGNORECASE,
)

# Trailing "in json" / "as json" output clause (e.g. "Extract title, author, and topics in JSON.")
_TRAILING_IN_JSON_RE = re.compile(
    r"(?:^|\b(?:extract|list|summarize|parse|give|provide|return|output|show|get|include)\b[\s\S]{0,180})"
    r"\b(?:in|as)\s+(?:a\s+)?json(?:\s+(?:format|object|array|list))?(?:\s+with\s+short\s+explanations?)?\s*[.!?]*$",
    flags=re.IGNORECASE,
)

# Phrases where "json" is part of a programming/API topic rather than the HTTP response format
_JSON_TOPIC_MENTION_RE = re.compile(
    r"(?:"
    r"\bjson\s*/\s*dict\b|\bdict\s*/\s*json\b|"
    r"\b(?:model|object|pydantic|dataclass|python|dict|dictionary|record|schema|entity|class|struct|dataframe|response)\s+(?:to|into|from)\s+json\b|"
    r"\b(?:convert|serialize|serialization|export|dump|parse|deserialize|load)\w*\b[^\n]{0,40}\b(?:to|into|from)\s+json\s*/\s*(?:dict|yaml|xml|csv)\b|"
    r"\b(?:explain|teach|how\s+does|how\s+do|how\s+to|what\s+is|show\s+how\s+to)\b[^\n]{0,100}\b(?:convert|serialize|export|parse|handle|validate)\w*[^\n]{0,40}\bjson\b|"
    r"\b(?:explain\s+(?:me\s+)?all\s+of\s+these|explain\s+these|teach\s+me\s+all)\b"
    r")",
    flags=re.IGNORECASE,
)

_STRONG_JSON_OVERRIDE_RE = re.compile(
    r"\b(?:output\s+(?:only|strictly|raw)\s+json|return\s+(?:only|strictly|raw)\s+json|"
    r"your\s+(?:entire\s+)?(?:answer|response|output|reply)\s+(?:must\s+be|should\s+be|as|in)\s+json|"
    r"format\s+(?:your|the)\s+(?:answer|response|reply|output)\s+(?:as|in)\s+json|"
    r"convert\s+(?:your|the)\s+(?:answer|response|reply|output)\s+(?:to|into)\s+json)\b",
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
    r"explain(?:\s+(?:it|this|that|everything|more|thoroughly|clearly|deeply|in\s+depth|further|me|all(?:\s+of\s+these)?))?|"
    r"give\s+(?:me\s+)?a\s+detailed|deep\s+dive|comprehensive(?:ly)?|in\s+depth|"
    r"elaborate|expand\s+on|thoroughly|step[- ]by[- ]step|walk\s+me\s+through|"
    r"break\s+(?:(?:it|this|that)\s+)?down|why\s+do\s+we\s+need|how\s+does\s+(?:it|this|that)\s+work"
    r")\b",
    flags=re.IGNORECASE,
)

_TEACHING_RE = re.compile(
    r"\b("
    r"teach\s+me|learn\s+\w+(?:\s+\w+)?\s+from\s+scratch|from\s+scratch|"
    r"for\s+(?:a\s+)?complete\s+beginner|for\s+beginners|beginner(?:'s)?\s+(?:guide|tutorial|intro)|"
    r"step[- ]by[- ]step\s+(?:tutorial|lesson|guide)|tutorial|mentor\s+me|guide\s+me\s+through"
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
    r"\b(examples?|basic\s+example|practical\s+demonstration|use\s+cases?|for\s+instance|sample|illustrate|show\s+(?:me\s+)?how|code\s+example|code\s+snippet)\b",
    flags=re.IGNORECASE,
)

_CODE_TECH_RE = re.compile(
    r"\b(python|javascript|typescript|java|go|rust|sql|bash|curl|fastapi|pydantic|react|code\s+snippet|function|script|basemodel|dataclass|implementation\s+in)\b",
    flags=re.IGNORECASE,
)

_CODE_CREATION_RE = re.compile(
    r"(?:"
    r"\b(create|write|build|generate|implement|code|make|construct|define)\s+"
    r"(?:an?\s+)?(?:working\s+|runnable\s+|complete\s+|simple\s+)?(?:\w+\s+){0,3}"
    r"(?:python|javascript|typescript|sql|bash|fastapi|pydantic|react|code|function|method|class|model|schema|script|endpoint|api|program)\b|"
    r"\b(?:give|show|provide)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:working\s+|code\s+)?example\s+in\s+(?:python|javascript|typescript|sql|bash|go|rust|java)\b"
    r")",
    flags=re.IGNORECASE,
)

_PYDANTIC_TOPIC_RE = re.compile(r"\bpydantic\b", flags=re.IGNORECASE)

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
    r"\b(summarize|summarise|summary|executive\s+summary|overview\s+of|give\s+(?:me\s+)?an?\s+overview)\b",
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
    """Structured analysis of how the user wants the answer classified, formatted, and presented."""

    raw_query: str
    retrieval_query: str
    intent_category: IntentCategory = "question_answering"
    response_format: Literal["markdown", "json"] = "markdown"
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
    topic_count: int = 1
    mentions_pydantic: bool = False
    ambiguous_json_signal: bool = False

    @property
    def recommended_max_tokens(self) -> int:
        if self.strict_json_only:
            return 2560
        if self.topic_count >= 3 or self.intent_category in ("explanation", "teaching"):
            return 3584
        if self.wants_detailed or (self.wants_examples and self.wants_comparison):
            return 3072
        if self.format_kind in ("table", "steps", "summary", "code") or self.wants_examples or self.wants_code:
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
        if self.wants_detailed or self.wants_examples or self.intent_category in ("explanation", "teaching", "code_generation"):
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
    m = re.search(
        r"\b(?:extract|return|include|get|output|provide|list|give\s+me)\s+(?:the\s+|all\s+)?(.+?)"
        r"(?:\s+(?:from|in\s+json|as\s+json|in\s+a\s+json|for\s+each|of\s+the\s+(?:document|paper|file))|$)",
        query,
        flags=re.IGNORECASE,
    )
    if not m:
        return fields
    clause = m.group(1)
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
    if len(cleaned) < 3:
        return raw
    return cleaned


_AMBIGUOUS_JSON_QUESTION_RE = re.compile(
    r"^\s*(?:how\s+(?:do|to|can|should)|can\s+(?:i|we|a|an|fastapi|flask|django|python)|should\s+(?:i|we))\b"
    r"[^\n]{0,80}\b(?:return|output|send|serve|emit|give|produce)\s+(?:a\s+)?json\b",
    flags=re.IGNORECASE,
)


def _detect_explicit_json_intent(raw: str) -> tuple[bool, bool]:
    """Distinguish explicit JSON output formatting requests from mentions of JSON as a topic.

    Returns (is_explicit_json, is_ambiguous_json_signal).
    """
    if not raw or not re.search(r"\bjson\b", raw, flags=re.IGNORECASE):
        return (False, False)

    has_output_cmd = bool(_JSON_OUTPUT_COMMAND_RE.search(raw) or _TRAILING_IN_JSON_RE.search(raw))
    has_topic_signal = bool(_JSON_TOPIC_MENTION_RE.search(raw))
    has_strong_override = bool(_STRONG_JSON_OVERRIDE_RE.search(raw))

    if has_strong_override:
        return (True, False)
    if has_topic_signal:
        return (False, False)
    if has_output_cmd:
        # e.g. "how do I return json from fastapi?" is a coding question, not an output format request
        if re.match(r"^\s*(?:how\s+(?:do|to|can)\s+|why\s+|what\s+(?:is|does|are)\s+)", raw, flags=re.IGNORECASE):
            return (False, True)
        return (True, False)
    if _AMBIGUOUS_JSON_QUESTION_RE.search(raw):
        return (False, True)
    return (False, False)


def _count_requested_topics(raw: str) -> int:
    non_empty_lines = [ln.strip() for ln in (raw or "").splitlines() if ln.strip()]
    if len(non_empty_lines) >= 3:
        return len(non_empty_lines)
    if "," in raw and len(raw.split(",")) >= 3 and re.search(r"\b(explain|cover|compare|break\s+down|all\s+of\s+these)\b", raw, re.I):
        return len([p for p in raw.split(",") if p.strip()])
    return 1


def analyze_response_intent(query: str, history: Optional[Sequence[Dict[str, str]]] = None) -> ResponseIntentSpec:
    """Analyze user pedagogical intent, requested output format, depth, follow-up cues, and retrieval subject."""
    from app.intelligence.router import is_pure_casual_conversation

    raw = (query or "").strip()
    is_casual = is_pure_casual_conversation(raw)

    strict_json, ambiguous_json = _detect_explicit_json_intent(raw)
    if is_casual:
        strict_json = False
        ambiguous_json = False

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

    topic_count = _count_requested_topics(raw)
    wants_detailed = bool(_DETAILED_RE.search(raw)) or topic_count >= 3
    wants_teaching = bool(_TEACHING_RE.search(raw))
    wants_concise = bool(_CONCISE_RE.search(raw)) and not wants_detailed and not wants_teaching
    wants_simple = bool(_SIMPLE_RE.search(raw)) or wants_teaching
    wants_examples = bool(_EXAMPLES_RE.search(raw)) or wants_teaching or topic_count >= 3
    wants_code = bool(_CODE_TECH_RE.search(raw) or _CODE_CREATION_RE.search(raw))
    wants_comparison = bool(_COMPARISON_RE.search(raw))
    wants_table = bool(_TABLE_RE.search(raw))
    wants_bullets = bool(_BULLETS_RE.search(raw))
    wants_steps = bool(_STEPS_RE.search(raw))
    wants_summary = bool(_SUMMARY_RE.search(raw))
    has_code_creation = bool(_CODE_CREATION_RE.search(raw)) and not re.search(
        r"\b(explain|teach|what\s+is|why|compare)\b", raw, flags=re.IGNORECASE
    )

    if is_casual:
        intent_category: IntentCategory = "casual_conversation"
        format_kind: FormatKind = "prose"
    elif strict_json:
        intent_category = "explicit_json"
        format_kind = "json"
    elif wants_teaching:
        intent_category = "teaching"
        format_kind = "code" if wants_code else "prose"
    elif wants_comparison or wants_table:
        intent_category = "comparison"
        format_kind = "table"
    elif wants_summary and not wants_detailed and topic_count < 3:
        intent_category = "summarization"
        format_kind = "summary"
    elif has_code_creation:
        intent_category = "code_generation"
        format_kind = "code"
    elif wants_detailed or re.search(r"\bexplain\b", raw, flags=re.IGNORECASE) or topic_count >= 3:
        intent_category = "explanation"
        format_kind = "steps" if wants_steps else ("code" if wants_code else "prose")
    elif wants_steps:
        intent_category = "explanation"
        format_kind = "steps"
    elif wants_bullets:
        intent_category = "question_answering"
        format_kind = "bullets"
    else:
        intent_category = "question_answering"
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
        intent_category=intent_category,
        response_format="json" if strict_json else "markdown",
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
        topic_count=topic_count,
        mentions_pydantic=bool(_PYDANTIC_TOPIC_RE.search(raw)),
        ambiguous_json_signal=ambiguous_json,
    )


async def resolve_response_intent_with_llm(
    query: str,
    history: Optional[Sequence[Dict[str, str]]] = None,
    llm_client: Any = None,
) -> ResponseIntentSpec:
    """Resolve response intent, invoking fast LLM disambiguation ONLY when format cues are genuinely ambiguous."""
    spec = analyze_response_intent(query, history)
    if (
        not spec.ambiguous_json_signal
        or llm_client is None
        or not getattr(llm_client, "is_live", False)
    ):
        return spec

    gen_prompt_fn = getattr(llm_client, "generate_prompt", None)
    if not callable(gen_prompt_fn):
        return spec

    prompt = (
        "Classify whether the user wants a conversational Markdown explanation/tutorial/code answer "
        "OR wants the assistant's reply itself serialized as raw JSON.\n"
        f"User query: {query}\n\n"
        'Return ONLY JSON: {"response_format": "markdown" | "json", "intent": '
        '"explanation" | "teaching" | "summarization" | "comparison" | "code_generation" | "question_answering" | "explicit_json"}'
    )
    try:
        fast_model = getattr(llm_client, "fast_model", None) or getattr(llm_client, "model", None)
        sig = inspect.signature(gen_prompt_fn).parameters
        kw: Dict[str, Any] = {"temperature": 0.0}
        if "max_tokens" in sig:
            kw["max_tokens"] = 120
        if "timeout" in sig:
            kw["timeout"] = 4.0
        if "model_override" in sig and fast_model:
            kw["model_override"] = fast_model
        raw = await gen_prompt_fn(prompt, **kw)
        checked = extract_and_validate_json(str(raw or ""))
        if checked.is_valid and isinstance(checked.parsed, dict):
            fmt = str(checked.parsed.get("response_format", "")).strip().lower()
            intent = str(checked.parsed.get("intent", "")).strip().lower()
            if fmt == "json":
                spec.strict_json_only = True
                spec.response_format = "json"
                spec.format_kind = "json"
                spec.intent_category = "explicit_json"
                spec.json_root = spec.json_root or "any"
            elif fmt == "markdown":
                spec.strict_json_only = False
                spec.response_format = "markdown"
                valid_intents = {
                    "explanation",
                    "teaching",
                    "summarization",
                    "comparison",
                    "code_generation",
                    "question_answering",
                }
                if intent in valid_intents:
                    spec.intent_category = intent  # type: ignore[assignment]
    except Exception:
        pass
    return spec


def build_format_directive(spec: ResponseIntentSpec, knowledge_mode: str = "hybrid_knowledge") -> str:
    """Build natural intent-aware generation guidance matching requested pedagogy & format."""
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

    # User-facing content must be readable Markdown prose (never raw JSON dictionaries)
    directives.append(
        "PRESENTATION CONTRACT: Write a natural, well-formatted Markdown response directly for the reader. "
        "Do NOT return a raw JSON dictionary/object summarizing your explanation."
    )

    if spec.intent_category == "explanation":
        topic_hint = (
            f" Cover EVERY requested topic ({spec.topic_count} items listed) in its own clear Markdown section without skipping or compressing points."
            if spec.topic_count >= 3
            else ""
        )
        directives.append(
            "EXPLANATION STYLE: Lead with a clear direct introduction, explain how each concept works in depth, "
            "provide runnable fenced code or practical examples where helpful, explain important lines, and note real-world caveats."
            + topic_hint
        )
    elif spec.intent_category == "teaching":
        directives.append(
            "TEACHING STYLE: Teach progressively from beginner fundamentals upward—introduce one concept at a time, "
            "use simple plain English, show small runnable examples with line-by-line explanations of key parts, and avoid unexplained jargon."
        )
    elif spec.intent_category == "summarization":
        directives.append(
            "SUMMARIZATION STYLE: Provide a concise overview first, highlight the essential findings and terminology clearly, and avoid filler."
        )
    elif spec.intent_category == "comparison" or spec.format_kind == "table":
        directives.append(
            "COMPARISON / TABLE FORMAT: Present a clean Markdown comparison table covering key differences, "
            "followed by clear commentary on advantages, limitations, and practical use cases."
        )
    elif spec.intent_category == "code_generation":
        directives.append(
            "CODE GENERATION STYLE: Provide clean, runnable code inside language-tagged fenced Markdown code blocks "
            "(e.g. ```python), including necessary imports, proper indentation, expected output when useful, and brief explanations of key lines."
        )
    elif spec.wants_concise:
        directives.append("CONCISENESS: Answer directly and concisely first, keeping focus strictly on core facts.")
    else:
        directives.append(
            "QUESTION ANSWERING STYLE: Put the direct answer first, synthesize evidence cleanly into natural prose, "
            "numbered sections (for project/entity lists), or bullets (for simple lists). "
            "Do NOT default to a Markdown table unless the user asks for a comparison or structured dataset. "
            "Include concrete details and exact caveats where relevant."
        )

    if spec.wants_simple and spec.intent_category != "teaching":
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
                "CODE PRESENTATION: Use properly indented fenced Markdown code blocks specifying the programming language "
                "(e.g. ```python), include required imports, and avoid compressing code into one-line prose descriptions."
            )

    if spec.mentions_pydantic and knowledge_mode != "strict_document":
        directives.append(
            "PYDANTIC V2 API STANDARD: Use modern Pydantic v2 APIs (`BaseModel`, `Field`, `@field_validator`, "
            "`model_dump()`, `model_dump_json()`) rather than deprecated Pydantic v1 methods (`.dict()`, `.json()`, `@validator`)."
        )

    if spec.format_kind == "bullets":
        directives.append("FORMAT: Organize key points as clean, scannable Markdown bullet points.")
    elif spec.format_kind == "steps":
        directives.append("FORMAT: Present a logical, numbered step-by-step sequence.")

    return "\n".join(directives)


def _strip_json_wrappers(text: str) -> str:
    """Remove markdown code fences, prose wrappers, and stray citations outside JSON."""
    raw = (text or "").strip()
    if not raw:
        return ""
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()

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
    """Apply safe structural repairs (trailing commas, trailing source refs, bare Python literals)."""
    fixed = candidate.strip()
    fixed = re.sub(r"\s*\[Source\s+\d+(?:\s*,\s*(?:Source\s+)?\d+)*\]\s*$", "", fixed, flags=re.IGNORECASE)
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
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
    "IntentCategory",
    "JSONValidationResult",
    "JsonRootType",
    "ResponseIntentSpec",
    "analyze_response_intent",
    "build_format_directive",
    "extract_and_validate_json",
    "resolve_response_intent_with_llm",
    "validate_or_repair_json",
]
