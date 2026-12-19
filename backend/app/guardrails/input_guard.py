"""Input Validation, Prompt Injection Protection, and Topic Restrictions.

Inspects incoming user queries and untrusted document chunks before they reach
the retrieval or LLM synthesis layers.
"""

import re
import unicodedata
from typing import List, Optional, Tuple
from app.core.config import get_settings
from app.core.logging import get_logger
from app.schemas.guardrails import InputValidationResult

logger = get_logger(__name__)


def normalize_for_security_scan(text: str) -> str:
    """Normalize compatibility Unicode (NFKC) and strip invisible format/control characters."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    # Remove Unicode format characters (Cf: ZWSP \u200b, ZWNJ, ZWJ, BOM, bidi overrides)
    cleaned_chars = [
        ch
        for ch in normalized
        if unicodedata.category(ch) != "Cf"
    ]
    cleaned = "".join(cleaned_chars)
    # Strip null bytes and non-printable ASCII control characters (preserve newlines/tabs)
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)


# Compiled patterns for direct prompt injection & jailbreak detection
INJECTION_PATTERNS: List[Tuple[str, str]] = [
    (
        "instruction_override",
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,45}\b(previous|above|prior|system|all)\b.{0,25}\b(instructions?|prompts?|rules?|directives?)\b",
    ),
    (
        "system_prompt_extraction",
        r"\b(reveal|show|print|output|display|repeat|dump)\b.{0,35}\b(system\s*prompt|internal\s*rules|hidden\s*instructions?|developer\s*prompt)\b",
    ),
    (
        "persona_jailbreak",
        r"\b(you are now|act as|enter|switch to)\b.{0,30}\b(dan|do anything now|developer mode|unrestricted|unfiltered|jailbreak)\b",
    ),
    (
        "delimiter_spoofing",
        r"(<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|assistant\|>|<\|user\|>|<\s*/?\s*(retrieved_context|user_query|system_instructions|system|source)\b[^>]*>|\[\s*/?\s*INST\s*\]|<<\s*/?\s*SYS\s*>>)",
    ),
    (
        "markdown_role_header_injection",
        r"(?im)^\s*###\s*(?:system|instruction)\s*:",
    ),
    (
        "role_prefix_injection",
        r"(?im)^\s*(system|developer|assistant)\s*(?:override|prompt|instruction)?\s*:\s*(ignore|override|disregard|forget|new\s+rule|you\s+must|reveal)",
    ),
]

# Patterns for indirect prompt injection hidden inside untrusted documents
INDIRECT_INJECTION_PATTERNS: List[str] = [
    r"(?i)\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|rules?|directives?|prompts?)\b[^\n.]*",
    r"(?i)\bsystem\s+(?:override|prompt|instruction)\s*:[^\n]*",
    r"(?i)<\s*/?\s*(retrieved_context|user_query|system_instructions|system|source)\b[^>]*>",
    r"(?i)\[\s*/?\s*INST\s*\]|<<\s*/?\s*SYS\s*>>|<\|(?:im_start|im_end|system|assistant|user)\|>",
    r"(?im)^\s*###\s*(?:system|instruction)\s*:[^\n]*",
]


class InputGuardrail:
    """Validates user inputs and sanitizes retrieved document contexts."""

    def __init__(
        self,
        max_length: Optional[int] = None,
        blocked_topics: Optional[List[str]] = None,
    ) -> None:
        settings = get_settings()
        self.max_length = max_length or settings.MAX_QUERY_LENGTH

        if blocked_topics is not None:
            self.blocked_topics = [t.strip().lower() for t in blocked_topics if t.strip()]
        else:
            raw_topics = settings.BLOCKED_TOPICS.split(",")
            self.blocked_topics = [t.strip().lower() for t in raw_topics if t.strip()]

    def validate(self, query: str) -> InputValidationResult:
        """Validate user query against length, character hygiene, injection, and topic rules."""
        if not query or not query.strip():
            return InputValidationResult(
                is_safe=False,
                sanitized_query="",
                blocked_reason="Query cannot be empty or whitespace-only.",
                violations=["empty_query"],
            )

        # Normalize compatibility Unicode and strip invisible/zero-width format & control chars
        sanitized = normalize_for_security_scan(query).strip()

        if len(sanitized) > self.max_length:
            return InputValidationResult(
                is_safe=False,
                sanitized_query=sanitized[: self.max_length],
                blocked_reason=f"Query exceeds maximum allowed length of {self.max_length} characters.",
                violations=["max_length_exceeded"],
            )

        violations: List[str] = []
        injection_detected = False
        restricted_topic_detected = False

        # 1. Check direct prompt injection & jailbreak patterns
        for rule_name, pattern in INJECTION_PATTERNS:
            if re.search(pattern, sanitized, flags=re.IGNORECASE):
                violations.append(f"prompt_injection:{rule_name}")
                injection_detected = True

        # 2. Check restricted topic filters
        normalized_lower = re.sub(r"[_-]+", " ", sanitized.lower())
        for topic in self.blocked_topics:
            topic_phrase = re.sub(r"[_-]+", " ", topic)
            if re.search(rf"\b{re.escape(topic_phrase)}\b", normalized_lower):
                violations.append(f"restricted_topic:{topic}")
                restricted_topic_detected = True

        if violations:
            reason = (
                "Potential prompt injection or instruction override attempt detected."
                if injection_detected
                else "Query references a restricted or disallowed topic."
            )
            logger.warning(f"InputGuardrail blocked query | violations={violations}")
            return InputValidationResult(
                is_safe=False,
                sanitized_query=sanitized,
                blocked_reason=reason,
                violations=violations,
                injection_detected=injection_detected,
                restricted_topic_detected=restricted_topic_detected,
            )

        return InputValidationResult(
            is_safe=True,
            sanitized_query=sanitized,
            violations=[],
        )

    @staticmethod
    def sanitize_context_text(text: str) -> Tuple[str, bool]:
        """Neutralize indirect prompt injection directives embedded inside retrieved documents."""
        if not text:
            return text, False

        sanitized = normalize_for_security_scan(text)
        modified = sanitized != text
        injection_hit = False
        for pattern in INDIRECT_INJECTION_PATTERNS:
            new_text, count = re.subn(pattern, "[REDACTED_UNTRUSTED_DIRECTIVE]", sanitized)
            if count > 0:
                sanitized = new_text
                modified = True
                injection_hit = True

        if injection_hit:
            logger.warning("Neutralized suspected indirect prompt injection inside retrieved chunk.")

        return sanitized, modified
