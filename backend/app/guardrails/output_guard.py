"""Output Validation, Citation Verification, and Hallucination Risk Detection.

Analyzes synthesized LLM responses against retrieved context chunks to verify
citation integrity, detect system-prompt leakage, and quantify hallucination risk.
"""

import re
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Sequence, Tuple
from app.core.config import get_settings
from app.core.logging import get_logger
from app.guardrails.citations import (
    CitationExtractor,
    SOURCE_BLOCK_PATTERN,
    _extract_refs_from_block,
)
from app.guardrails.relevance import UNSUPPORTED_REFUSAL_MESSAGE
from app.core.knowledge_mode import is_pure_insufficient_evidence_answer
from app.schemas.chat import RetrievedChunk
from app.schemas.guardrails import CitationItem, OutputValidationResult

logger = get_logger(__name__)

# Common English stopwords and offline mock boilerplate excluded from grounding overlap checks
OUTPUT_STOPWORDS = {
    "about", "above", "after", "again", "against", "based", "because", "before",
    "being", "below", "between", "could", "document", "documents", "during",
    "enough", "following", "found", "from", "further", "indicates", "information",
    "offline", "primary", "provided", "question", "response", "should", "source",
    "sources", "their", "there", "these", "those", "through", "under", "using",
    "where", "which", "while", "would", "answer", "mock", "mode", "uploaded",
    "general", "knowledge",
}

LEAKAGE_MARKERS = [
    "STRICT OPERATIONAL RULES",
    "<retrieved_context>",
    "</retrieved_context>",
    "<user_query>",
    "DO NOT extrapolate, assume, or draw from outside training knowledge",
]

_NUMERIC_CLAIM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_.])"
    r"(\d+(?:,\d{3})*(?:\.\d+)?(?:-\d+(?:-\d+)*|\.\d+)*)"
    r"(?:\s*(%|kb|mb|gb|tb|kib|mib|gib|ms|sec|secs|seconds|min|mins|minutes|hr|hrs|hours|usd|eur|gbp|s|k|m|b|x))?"
    r"(?![A-Za-z0-9_])",
    flags=re.IGNORECASE,
)
_POST_CITATION_BOUNDARY_RE = re.compile(
    r"((?<!\d)(?<!\be\.g)(?<!\bi\.e)(?<!\bv)[.!?](?:\s*(?:\[[^\]]{1,40}\]|【[^】]{1,40}】))*)\s+(?=[A-Z0-9\"'(])"
)


def _split_sentences_preserving_citations(eval_text: str) -> List[str]:
    """Split text into sentences while keeping closing citation brackets attached to their preceding sentence."""
    sentences: List[str] = []
    for paragraph in re.split(r"\n+", (eval_text or "").strip()):
        para = paragraph.strip()
        if not para:
            continue
        start = 0
        for match in _POST_CITATION_BOUNDARY_RE.finditer(para):
            chunk = para[start : match.end(1)].strip()
            if chunk:
                sentences.append(chunk)
            start = match.end()
        tail = para[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences
_META_LEADIN_RE = re.compile(
    r"^(?:in\s+simple(?:r)?\s+(?:terms|words)|to\s+put\s+it\s+simply|simply\s+put|in\s+other\s+words|put\s+simply)[,:\s]+",
    flags=re.IGNORECASE,
)
_CLAUSE_SPLIT_PATTERN = re.compile(
    r"\s*;\s+|(?<=[】\]])\s*,?\s*\b(?:and|while|whereas|furthermore|moreover|additionally)\b\s+|,\s+\b(?:while|whereas|furthermore|moreover|additionally)\b\s+|\s+\band\b\s+(?=(?:Standard|Ragvion|[A-Z][a-z]+\s+(?:uses|is|are|has|have|allow|allows|deploy|deploys|retain|retains|support|supports)))",
    flags=re.IGNORECASE,
)

_BASIC_FUNCTION_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "done", "each", "for", "from", "had",
    "has", "have", "he", "her", "here", "hers", "him", "his", "how", "if", "in",
    "into", "is", "it", "its", "just", "like", "may", "might", "more", "most",
    "must", "no", "nor", "not", "of", "on", "only", "onto", "or", "other",
    "our", "out", "over", "own", "per", "same", "shall", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "whose", "why", "will", "with", "within", "without", "would",
    "yes", "you", "your",
}

_GENERIC_TOPIC_TERMS = OUTPUT_STOPWORDS | _BASIC_FUNCTION_WORDS | {
    "system", "systems", "platform", "platforms", "feature", "features",
    "service", "services", "data", "file", "files", "user", "users",
    "workspace", "workspaces", "ragvion", "chunk", "chunks", "context",
    "text", "allows", "allow", "allowed", "provides", "provide", "provided",
    "includes", "include", "included", "supports", "support", "supported",
    "uses", "use", "using", "used", "makes", "make", "made", "runs", "run",
    "running", "ensures", "ensure", "designed", "engineered", "helps", "help",
    "also", "well", "across", "during", "within", "means", "mean",
}

_CLAIM_NEGATION_WORDS = {
    "never", "cannot", "can't", "cant", "prohibit", "prohibits", "prohibited",
    "forbid", "forbids", "forbidden", "disallow", "disallows", "disallowed",
    "banned", "unable", "without", "neither", "none", "not", "doesn't",
    "doesnt", "don't", "dont", "isn't", "isnt", "aren't", "arent",
    "won't", "wont", "didn't", "didnt",
}

_META_FRAMING_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(?:here\s+(?:is|are)|below\s+(?:is|are)|summary\s*:|"
    r"conclusion\s*:|overview\s*:|note\s*:|based\s+on\s+the\s+(?:provided\s+)?documents?[,:])\s*$",
    flags=re.IGNORECASE,
)
_POINTER_META_RE = re.compile(
    r"^\s*(?:these|this|the\s+above)\s+(?:requirements?|steps?|details?|points?|rules?|checks?|guidelines?|controls?|procedures?)\s+"
    r"(?:are|is)\s+(?:outlined|described|listed|summarized|covered|found|stated|specified|detailed)\s+in\s+"
    r"(?:the|your)\s+[^.!?\n]{1,65}\.?\s*$",
    flags=re.IGNORECASE,
)


def _token_stem_forms(token: str) -> set[str]:
    """Generate conservative lowercase morphological variants for matching."""
    t = re.sub(r"[^a-z0-9._-]", "", (token or "").lower())
    if not t:
        return set()
    parts = [p for p in re.split(r"[-_]+", t) if len(p) >= 2] if ("-" in t or "_" in t) else [t]
    forms: set[str] = {t}
    for part in parts:
        forms.add(part)
        if len(part) >= 5 and part.endswith("ies"):
            forms.add(part[:-3] + "y")
        if len(part) >= 5 and part.endswith("ing"):
            forms.add(part[:-3])
            forms.add(part[:-3] + "e")
        if len(part) >= 5 and part.endswith("ed"):
            forms.add(part[:-2])
            forms.add(part[:-1])
        if len(part) >= 4 and part.endswith("es"):
            forms.add(part[:-2])
            forms.add(part[:-1])
        elif len(part) >= 4 and part.endswith("s") and not part.endswith("ss"):
            forms.add(part[:-1])
    return {f for f in forms if len(f) >= 2}


def _extract_factual_tokens(text: str) -> List[str]:
    """Extract normalized alphanumeric factual tokens (splitting number+unit suffixes like 50MB)."""
    raw_words = re.findall(r"[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*", text or "")
    out: List[str] = []
    for w in raw_words:
        low = w.lower()
        # Split attached numeric+unit tokens like "50mb" or "512kb" so number/unit align consistently
        unit_match = re.match(r"^(\d+(?:\.\d+)?)(kb|mb|gb|tb|kib|mib|gib|ms|sec|secs|min|mins|hr|hrs)$", low)
        if unit_match:
            out.append(unit_match.group(1))
            continue
        if low in OUTPUT_STOPWORDS or low in _BASIC_FUNCTION_WORDS or low in _UNIT_CANONICAL_MAP:
            continue
        # Keep short tokens when numeric or uppercase acronyms or technical abbreviations (len >= 3)
        if len(low) >= 3 or any(ch.isdigit() for ch in low) or (len(w) >= 2 and w.isupper()):
            out.append(low)
    return out


def _expand_token_forms(tokens: Sequence[str]) -> set[str]:
    expanded: set[str] = set()
    for tok in tokens:
        expanded.update(_token_stem_forms(tok))
    return expanded


def _contains_negation_term(text: str) -> bool:
    """Detect negation words including standalone 'no' while ignoring abbreviations like 'No. 1'."""
    if not text:
        return False
    tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9']+", text)
        if tok.lower() in _CLAIM_NEGATION_WORDS
    }
    if tokens:
        return True
    cleaned = re.sub(r"\bno\.\s*\d+\b", " ", text, flags=re.IGNORECASE)
    return bool(re.search(r"\bno\b", cleaned, flags=re.IGNORECASE))


def _has_negation_contradiction(
    claim_text: str,
    target_text: str,
    query_text: Optional[str] = None,
) -> bool:
    """Detect when a claim introduces negation reversing chunk polarity without refuting a false premise."""
    if not _contains_negation_term(claim_text):
        return False
    # If target passage itself uses negation, polarity is not contradicted
    if _contains_negation_term(target_text):
        return False
    # Allow explicit refutations of numbers originating from a user's false-premise query
    if query_text:
        _, q_nums, _ = _extract_numeric_tokens(query_text)
        for qn in q_nums:
            if _is_refuted_or_scenario_query_number(claim_text, qn, ""):
                return False
    return True


def _decompose_atomic_claims(eval_text: str) -> List[str]:
    """Split document-attributed text into atomic factual claims for claim-level verification."""
    claims: List[str] = []
    for raw_sent in _split_sentences_preserving_citations(eval_text):
        sent = re.sub(r"^\s*(?:[-*•]+|\d{1,2}[.)]|#{1,4})\s*", "", raw_sent).strip()
        if not sent:
            continue
        # Only decompose compound sentences into sub-clauses if split clauses carry independent predicates/citations
        sub_parts = [p.strip() for p in _CLAUSE_SPLIT_PATTERN.split(sent) if p.strip()]
        if len(sub_parts) > 1:
            valid_subs: List[str] = []
            trailing_match = re.search(
                r"(\s*(?:\[[^\]]+\]|【[^】]+】)\s*[.!?]*)\s*$",
                sent,
            )
            trailing_cit = trailing_match.group(1).strip() if trailing_match else ""
            for idx_p, part in enumerate(sub_parts):
                p_clean = part.strip(" ,;:")
                # Require substantial clause length (>= 3 tokens or contains its own citation)
                has_own_cit = bool(SOURCE_BLOCK_PATTERN.search(p_clean))
                word_count = len(re.findall(r"[A-Za-z0-9]+", _strip_citations(p_clean, max_chunks=999)))
                if word_count >= 3 or has_own_cit:
                    if not has_own_cit and trailing_cit and idx_p < len(sub_parts) - 1:
                        p_clean = f"{p_clean} {trailing_cit}"
                    valid_subs.append(p_clean)
            if len(valid_subs) >= 2:
                claims.extend(valid_subs)
                continue
        claims.append(sent)
    return claims


def strip_suppressed_citations_from_text(
    answer: str,
    suppressed_indices: Sequence[int],
    max_chunks: int = 999,
) -> str:
    """Remove suppressed/unsupported citation markers from text while keeping other citations intact."""
    suppressed = set(suppressed_indices or ())
    if not answer or not suppressed:
        return answer

    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        refs = _extract_refs_from_block(inner, max_chunks=max_chunks)
        if not refs:
            return match.group(0)
        remaining = [r for r in refs if r[0] not in suppressed]
        if len(remaining) == len(refs):
            return match.group(0)
        if not remaining:
            return ""
        formatted = ", ".join(
            f"Source {idx}" if pg is None else f"Source {idx}, Page {pg}"
            for idx, pg in remaining
        )
        return f"[{formatted}]"

    cleaned = SOURCE_BLOCK_PATTERN.sub(_replace, answer)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()

_UNIT_CANONICAL_MAP = {
    "s": "s",
    "sec": "s",
    "secs": "s",
    "seconds": "s",
    "min": "min",
    "mins": "min",
    "minutes": "min",
    "hr": "hr",
    "hrs": "hr",
    "hours": "hr",
    "kb": "kb",
    "kib": "kb",
    "mb": "mb",
    "mib": "mb",
    "gb": "gb",
    "gib": "gb",
    "tb": "tb",
    "%": "%",
    "ms": "ms",
    "usd": "usd",
    "eur": "eur",
    "gbp": "gbp",
    "k": "k",
    "m": "m",
    "b": "b",
    "x": "x",
}


def _extract_numeric_tokens(text: str) -> tuple[List[tuple[str, str, str]], set[str], set[str]]:
    """Extract normalized numeric tokens and optional unit pairs (handling 50MB, 50 MB, 99.5%, v2.1.0, dates)."""
    if not text:
        return [], set(), set()
    # Strip markdown ordered-list prefixes ("1. ", "2) ") at line start so formatting numbers aren't flagged
    scrubbed = re.sub(r"(?m)^\s*\d{1,2}[.)]\s+", " ", text)
    tokens: List[tuple[str, str, str]] = []
    nums: set[str] = set()
    unit_pairs: set[str] = set()
    for match in _NUMERIC_CLAIM_PATTERN.finditer(scrubbed):
        raw_num = match.group(1)
        raw_unit = (match.group(2) or "").lower()
        # Normalize comma-grouped integers like "1,000" -> "1000" while keeping decimals/versions/dates
        if "," in raw_num and "." not in raw_num and "-" not in raw_num:
            norm_num = raw_num.replace(",", "")
        else:
            norm_num = raw_num
        norm_unit = _UNIT_CANONICAL_MAP.get(raw_unit, raw_unit)
        display = f"{norm_num}{raw_unit}" if raw_unit else norm_num
        tokens.append((norm_num, norm_unit, display))
        nums.add(norm_num)
        if norm_unit:
            unit_pairs.add(f"{norm_num}:{norm_unit}")
    return tokens, nums, unit_pairs


def _is_refuted_or_scenario_query_number(answer_text: str, num: str, unit: str) -> bool:
    """Return True if a query-originated number is framed as the user's input scenario or explicitly refuted."""
    escaped = re.escape(num)
    # Check if the answer explicitly negates/contrasts that number (e.g. "not 10MB", "exceeds 10MB", "rather than 10MB")
    neg_pattern = re.compile(
        rf"\b(?:not|no|never|isn't|aren't|doesn't|rather\s+than|instead\s+of|unlike|despite)\b[^.\n]{{0,40}}\b{escaped}\b",
        flags=re.IGNORECASE,
    )
    if neg_pattern.search(answer_text):
        return True
    # Check if the answer refers to uploading/testing/your file of size N (user input scenario, not system limit)
    scenario_pattern = re.compile(
        rf"\b(?:upload|uploading|submit|send|file|spreadsheet|document|your|a|an)\b[^.\n]{{0,32}}\b{escaped}\s*{re.escape(unit)}\b",
        flags=re.IGNORECASE,
    )
    if scenario_pattern.search(answer_text) and not re.search(
        rf"\b(?:limit(?:ed)?\s+(?:is|to|at)|max(?:imum)?\s+(?:is|of)|up\s+to|only\s+accepts?)\b[^.\n]{{0,24}}\b{escaped}\s*{re.escape(unit)}\b",
        answer_text,
        flags=re.IGNORECASE,
    ):
        return True
    return False


def _strip_citations(text: str, max_chunks: int) -> str:
    def _replace(match: re.Match[str]) -> str:
        inner = match.group(1)
        if _extract_refs_from_block(inner, max_chunks=max_chunks):
            return ""
        return match.group(0)

    return SOURCE_BLOCK_PATTERN.sub(_replace, text)


def _split_document_and_general_sections(answer: str) -> tuple[str, str]:
    """Separate document-derived text from General AI knowledge, illustrative examples, and code blocks."""
    doc_lines: List[str] = []
    gen_lines: List[str] = []
    in_general = False
    in_illustrative = False
    in_code_fence = False
    for line in (answer or "").splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            gen_lines.append(line)
            continue
        if in_code_fence:
            gen_lines.append(line)
            continue
        low = stripped.lower()
        if low.startswith("general ai knowledge:"):
            in_general = True
            in_illustrative = False
            gen_lines.append(line)
            continue
        if re.match(r"^(?:#{1,4}\s*)?(?:\*\*)?illustrative\s+example\b", low):
            in_illustrative = True
            gen_lines.append(line)
            continue
        if (in_general or in_illustrative) and re.match(
            r"^(?:#{1,3}\s+)?(?:document\s+findings|source[s]?\s*:|conclusion)", low
        ):
            in_general = False
            in_illustrative = False
        if in_general or in_illustrative:
            gen_lines.append(line)
        else:
            doc_lines.append(line)
    return "\n".join(doc_lines), "\n".join(gen_lines)


def sanitize_non_document_citations(answer: str) -> str:
    """Strip stray [Source N] / prose [N] markers without altering valid JSON payloads or fenced/inline code."""
    import json as _json

    if not answer:
        return ""
    stripped = answer.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            _json.loads(stripped)
            return stripped
        except Exception:
            pass

    preserved: List[str] = []

    def _stash(match: re.Match[str]) -> str:
        idx = len(preserved)
        preserved.append(match.group(0))
        return f"__RAGVION_CODE_STASH_{idx}__"

    masked = re.sub(r"```[\s\S]*?```|`[^`\n]+`", _stash, answer)
    cleaned = _strip_citations(masked, max_chunks=999)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    for idx, original in enumerate(preserved):
        cleaned = cleaned.replace(f"__RAGVION_CODE_STASH_{idx}__", original)
    return cleaned.strip()


async def strip_citations_from_stream(
    token_iter: AsyncIterator[str],
) -> AsyncIterator[str]:
    """Filter stray document citation markers out of streamed general-knowledge tokens while preserving code/JSON."""
    pending = ""
    in_code_fence = False
    recent_emitted = ""

    def _next_marker(s: str) -> tuple[int, str]:
        candidates = []
        f_idx = s.find("```")
        if f_idx != -1:
            candidates.append((f_idx, "```"))
        b_idx = s.find("[")
        if b_idx != -1:
            candidates.append((b_idx, "["))
        u_idx = s.find("【")
        if u_idx != -1:
            candidates.append((u_idx, "【"))
        if not candidates:
            return -1, ""
        return min(candidates, key=lambda x: x[0])

    def _record_emit(parts: List[str], chunk_str: str) -> None:
        nonlocal recent_emitted
        if chunk_str:
            parts.append(chunk_str)
            recent_emitted = (recent_emitted + chunk_str)[-24:]

    async for tok in token_iter:
        buf = pending + tok
        pending = ""
        emit_parts: List[str] = []
        pos = 0
        while pos < len(buf):
            if in_code_fence:
                end_fence = buf.find("```", pos)
                if end_fence == -1:
                    # Keep up to 2 trailing backticks in case closing ``` splits across tokens
                    hold = 2 if buf.endswith("``") else (1 if buf.endswith("`") else 0)
                    emit_end = len(buf) - hold
                    if emit_end > pos:
                        _record_emit(emit_parts, buf[pos:emit_end])
                    if hold:
                        pending = buf[emit_end:]
                    pos = len(buf)
                    break
                _record_emit(emit_parts, buf[pos : end_fence + 3])
                in_code_fence = False
                pos = end_fence + 3
                continue

            m_rel, m_kind = _next_marker(buf[pos:])
            if m_rel == -1:
                hold = 2 if buf.endswith("``") else (1 if buf.endswith("`") else 0)
                emit_end = len(buf) - hold
                if emit_end > pos:
                    _record_emit(emit_parts, buf[pos:emit_end])
                if hold:
                    pending = buf[emit_end:]
                pos = len(buf)
                break

            m_idx = pos + m_rel
            if m_kind == "```":
                _record_emit(emit_parts, buf[pos : m_idx + 3])
                in_code_fence = True
                pos = m_idx + 3
                continue

            if m_idx > pos:
                _record_emit(emit_parts, buf[pos:m_idx])
            tail = buf[m_idx:]
            close_char = "]" if m_kind == "[" else "】"
            close_rel = tail.find(close_char, 1)
            if close_rel == -1:
                if len(tail) > 72 or "\n" in tail:
                    _record_emit(emit_parts, tail)
                    pos = len(buf)
                else:
                    pending = tail
                    pos = len(buf)
                break
            block = tail[: close_rel + 1]
            inner = block[1:-1]
            preceding = recent_emitted.rstrip()
            # Never strip numeric arrays after assignment, JSON colon, list comma, or return
            looks_like_data_literal = preceding.endswith(("=", ":", ",", "(", "return")) and not re.search(
                r"\bsource\b", inner, flags=re.IGNORECASE
            )
            if looks_like_data_literal or not _extract_refs_from_block(inner, max_chunks=999):
                _record_emit(emit_parts, block)
            pos = m_idx + close_rel + 1

        out = "".join(emit_parts)
        if out:
            yield out

    if pending:
        yield pending if in_code_fence else _strip_citations(pending, max_chunks=999)


class OutputGuardrail:
    """Validates LLM output grounding, claim-level entailment, citations, and safety."""

    def __init__(
        self,
        high_risk_threshold: Optional[float] = None,
        nli_scorer: Optional[Any] = None,
    ) -> None:
        settings = get_settings()
        self.high_risk_threshold = (
            high_risk_threshold
            if high_risk_threshold is not None
            else settings.HALLUCINATION_RISK_HIGH_THRESHOLD
        )
        self.nli_scorer = nli_scorer

    @staticmethod
    def _extract_json_value_text(answer: str) -> Optional[str]:
        """Extract primitive string/number leaf values from a JSON payload so JSON keys don't distort overlap."""
        import json as _json

        raw = (answer or "").strip()
        if not ((raw.startswith("{") and raw.endswith("}")) or (raw.startswith("[") and raw.endswith("]"))):
            return None
        try:
            parsed = _json.loads(raw)
        except Exception:
            return None
        leaves: List[str] = []

        def _walk(node: Any) -> None:
            if node is None:
                return
            if isinstance(node, (str, int, float)) and not isinstance(node, bool):
                s = str(node).strip()
                if s:
                    leaves.append(s)
            elif isinstance(node, list):
                for item in node:
                    _walk(item)
            elif isinstance(node, dict):
                for val in node.values():
                    _walk(val)

        _walk(parsed)
        return " ".join(leaves)

    def _verify_claim_against_texts(
        self,
        *,
        claim_clean: str,
        target_texts: Sequence[str],
        query: Optional[str],
        verified_query_nums: set[str],
    ) -> Tuple[bool, float, str]:
        """Verify factual entailment of an atomic claim against one or more candidate chunk texts."""
        combined_text = " ".join(t for t in target_texts if t)
        if not combined_text.strip():
            return False, 0.0, "empty_target_context"

        _, target_numbers, target_unit_pairs = _extract_numeric_tokens(combined_text.lower())
        _, query_numbers, query_unit_pairs = _extract_numeric_tokens(query or "")
        claim_num_tokens, _, _ = _extract_numeric_tokens(claim_clean)

        # 1. Per-claim numeric verification against the target chunk(s)
        for num_norm, unit_norm, _ in claim_num_tokens:
            if len(num_norm) < 2 and not unit_norm and "." not in num_norm and "-" not in num_norm:
                continue
            if unit_norm and num_norm in target_numbers:
                matching_units = [p for p in target_unit_pairs if p.startswith(f"{num_norm}:")]
                if matching_units and f"{num_norm}:{unit_norm}" not in target_unit_pairs:
                    return False, 0.0, "unit_mismatch_in_cited_source"
            if num_norm in target_numbers:
                continue
            if num_norm in verified_query_nums:
                continue
            in_q = num_norm in query_numbers and (
                not unit_norm
                or not any(p.startswith(f"{num_norm}:") for p in query_unit_pairs)
                or f"{num_norm}:{unit_norm}" in query_unit_pairs
            )
            if in_q and _is_refuted_or_scenario_query_number(claim_clean, num_norm, unit_norm):
                continue
            return False, 0.0, "unsupported_number_in_claim"

        # 2. Contradiction / negation flip detection
        if _has_negation_contradiction(claim_clean, combined_text, query_text=query):
            return False, 0.0, "negation_contradiction"

        # 3. Stem-aware factual token & specific predicate/entity alignment
        claim_for_tokens = _META_LEADIN_RE.sub("", claim_clean).strip()
        claim_tokens = [
            tok
            for tok in _extract_factual_tokens(claim_for_tokens)
            if tok not in verified_query_nums
        ]
        if not claim_tokens:
            return True, 1.0, "no_factual_tokens"

        target_forms = _expand_token_forms(_extract_factual_tokens(combined_text)) | target_numbers
        matched_all: List[str] = []
        for tok in claim_tokens:
            forms = _token_stem_forms(tok)
            if tok in target_numbers or (forms & target_forms):
                matched_all.append(tok)

        overall_ratio = len(matched_all) / len(claim_tokens)
        specific_terms = [tok for tok in claim_tokens if tok not in _GENERIC_TOPIC_TERMS]
        matched_specific = [
            tok
            for tok in specific_terms
            if tok in target_numbers or (_token_stem_forms(tok) & target_forms)
        ]
        unmatched_specific = [tok for tok in specific_terms if tok not in matched_specific]

        if specific_terms:
            specific_ratio = len(matched_specific) / len(specific_terms)
            entailed = (
                (specific_ratio >= 0.50 and overall_ratio >= 0.45)
                or (len(matched_specific) >= 2 and overall_ratio >= 0.55)
                or (len(matched_specific) >= 1 and len(unmatched_specific) <= 1 and overall_ratio >= 0.50)
            )
            entail_score = round((0.65 * specific_ratio) + (0.35 * overall_ratio), 4)
        else:
            entailed = overall_ratio >= 0.60
            entail_score = round(overall_ratio, 4)

        # 4. Optional NLI / Cross-Encoder check when an active non-fallback scorer is supplied
        if entailed and self.nli_scorer is not None:
            try:
                is_fallback = bool(getattr(self.nli_scorer, "_fallback_mode", False))
                if not is_fallback and hasattr(self.nli_scorer, "score_candidates"):
                    temp_chunk = RetrievedChunk(
                        chunk_id="nli-target",
                        document_id="nli-doc",
                        text=combined_text[:1500],
                        score=0.5,
                        filename="target",
                        chunk_index=0,
                    )
                    scored = self.nli_scorer.score_candidates(claim_clean, [temp_chunk])
                    if scored:
                        first_score = scored[0]
                        if isinstance(first_score, tuple) and len(first_score) >= 2:
                            cal_score = float(first_score[1] or 0.0)
                        else:
                            cal_score = float(getattr(first_score, "rerank_score", 1.0) or 0.0)
                        if cal_score < 0.08:
                            return False, cal_score, "nli_contradiction_or_non_entailment"
            except Exception as exc:
                logger.debug(f"Optional NLI scorer skipped due to error: {exc}")

        reason = "entailed" if entailed else "insufficient_claim_entailment"
        return entailed, entail_score, reason

    def validate(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
        allow_elaboration: bool = False,
        strict_json_only: bool = False,
        query: Optional[str] = None,
    ) -> tuple[OutputValidationResult, List[CitationItem]]:
        """Validate LLM response against context chunks using atomic claim entailment verification."""
        (
            citations,
            valid_indices,
            invalid_indices,
            page_mismatches,
        ) = CitationExtractor.extract_citations_detailed(
            answer=answer,
            chunks=chunks,
        )

        warnings: List[str] = []
        claim_warnings: List[str] = []
        claim_verdicts: List[Dict[str, Any]] = []
        unsupported_claims: List[str] = []
        suppressed_indices: List[int] = []
        unverified_numbers: List[str] = []

        leakage_detected = any(marker in answer for marker in LEAKAGE_MARKERS)
        if leakage_detected:
            warnings.append("Suspected internal prompt or delimiter leakage detected in output.")

        if invalid_indices:
            warnings.append(
                f"LLM generated phantom citations not present in retrieved sources: {invalid_indices}"
            )

        if page_mismatches:
            warnings.append(
                f"Citation page mismatch detected for sources {page_mismatches}; authoritative retrieved metadata preserved."
            )

        # Handle explicit safe refusals and honest insufficient-evidence acknowledgements gracefully
        low_ans = answer.lower()
        is_honest_gap = is_pure_insufficient_evidence_answer(answer) and (
            not valid_indices
            or UNSUPPORTED_REFUSAL_MESSAGE.lower() in low_ans
            or "do not have enough" in low_ans
            or "insufficient_evidence" in low_ans
        )
        if is_honest_gap:
            return (
                OutputValidationResult(
                    is_grounded=False,
                    hallucination_risk="low",
                    grounding_score=1.0,
                    valid_citation_indices=valid_indices,
                    invalid_citation_indices=invalid_indices,
                    page_mismatch_indices=page_mismatches,
                    support_classification="not_applicable",
                    warnings=warnings,
                    leakage_detected=leakage_detected,
                ),
                citations,
            )

        if not chunks:
            return (
                OutputValidationResult(
                    is_grounded=False,
                    hallucination_risk="high",
                    grounding_score=0.0,
                    valid_citation_indices=[],
                    invalid_citation_indices=invalid_indices,
                    page_mismatch_indices=page_mismatches,
                    suppressed_citation_indices=[],
                    support_classification="unsupported",
                    warnings=warnings + ["Answer generated without supporting context passages."],
                    leakage_detected=leakage_detected,
                ),
                citations,
            )

        doc_portion, gen_portion = _split_document_and_general_sections(answer)
        if gen_portion:
            _, gen_valid, _, _ = CitationExtractor.extract_citations_detailed(gen_portion, chunks)
            if gen_valid:
                claim_warnings.append(
                    f"Document citations {gen_valid} appeared inside a General AI knowledge section."
                )

        # Compute lexical + numeric grounding score strictly on document-attributed portion
        json_leaf_text = (
            self._extract_json_value_text(answer)
            if strict_json_only or (answer or "").strip().startswith(("{", "["))
            else None
        )
        if json_leaf_text is not None:
            eval_text = json_leaf_text
        else:
            eval_text = doc_portion.strip() or answer
            eval_text = re.sub(
                r"^\[Offline Mock LLM Mode\]:\s*In response to '[^']*',\s*the primary document '[^']*' indicates:\s*",
                "",
                eval_text,
            )
        context_text = " ".join((c.text or "").lower() for c in chunks)
        _, context_numbers, context_unit_pairs = _extract_numeric_tokens(context_text)
        _, query_numbers, query_unit_pairs = _extract_numeric_tokens(query or "")
        context_tokens = _expand_token_forms(_extract_factual_tokens(context_text)) | set(
            re.findall(r"\b\w+\b", context_text)
        ) | context_numbers

        cleaned_answer = _strip_citations(eval_text, max_chunks=len(chunks))
        doc_num_tokens, _, _ = _extract_numeric_tokens(cleaned_answer)
        context_number_used_in_answer = any(n in context_numbers for n, _, _ in doc_num_tokens)
        verified_query_nums: set[str] = set()
        for num_norm, unit_norm, _ in doc_num_tokens:
            if num_norm not in context_numbers and num_norm in query_numbers:
                in_q = (
                    not unit_norm
                    or not any(p.startswith(f"{num_norm}:") for p in query_unit_pairs)
                    or f"{num_norm}:{unit_norm}" in query_unit_pairs
                )
                if in_q and _is_refuted_or_scenario_query_number(cleaned_answer, num_norm, unit_norm):
                    verified_query_nums.add(num_norm)

        answer_tokens = [
            tok
            for tok in re.findall(r"\b\w+\b", cleaned_answer.lower())
            if (len(tok) >= 4 or tok.isdigit())
            and tok not in OUTPUT_STOPWORDS
            and tok not in verified_query_nums
        ]

        if not answer_tokens:
            grounding_score = 1.0
        else:
            supported_count = sum(
                1
                for tok in answer_tokens
                if tok in context_tokens or bool(_token_stem_forms(tok) & context_tokens)
            )
            grounding_score = round(supported_count / len(answer_tokens), 4)

        # Atomic claim decomposition & per-claim entailment verification
        entailed_source_indices: set[int] = set()
        supported_claims_count = 0
        evaluated_claims_count = 0

        if json_leaf_text is None:
            atomic_claims = _decompose_atomic_claims(eval_text)
            for claim in atomic_claims:
                _, sent_valid, sent_invalid, _ = CitationExtractor.extract_citations_detailed(claim, chunks)
                claim_clean = _strip_citations(claim, max_chunks=len(chunks)).strip()
                if not claim_clean or _META_FRAMING_RE.match(claim_clean):
                    continue
                if (
                    not sent_valid
                    and not sent_invalid
                    and _POINTER_META_RE.match(claim_clean)
                    and not _extract_numeric_tokens(claim_clean)[0]
                    and not _contains_negation_term(claim_clean)
                ):
                    continue
                claim_factual = _extract_factual_tokens(claim_clean)
                if not sent_valid and not sent_invalid and len(claim_factual) < 2 and not _extract_numeric_tokens(claim_clean)[0]:
                    continue

                evaluated_claims_count += 1
                if sent_valid:
                    # Verify each cited chunk individually and track which sources actually entail the claim
                    claim_supported_indices: List[int] = []
                    claim_failed_indices: List[int] = []
                    best_score = 0.0
                    failure_reasons: List[str] = []
                    for src_idx in sent_valid:
                        if 1 <= src_idx <= len(chunks):
                            ok, sc, rsn = self._verify_claim_against_texts(
                                claim_clean=claim_clean,
                                target_texts=[chunks[src_idx - 1].text or ""],
                                query=query,
                                verified_query_nums=verified_query_nums,
                            )
                            best_score = max(best_score, sc)
                            if ok:
                                claim_supported_indices.append(src_idx)
                            else:
                                claim_failed_indices.append(src_idx)
                                failure_reasons.append(f"Source {src_idx}:{rsn}")

                    # If multiple citations were grouped on one claim (e.g. [Source 1, 2]), allow union check
                    # only when individual checks didn't fail numeric/negation checks and combined text entails claim
                    if (
                        not claim_supported_indices
                        and len(sent_valid) >= 2
                        and not any("number" in r or "negation" in r or "unit_mismatch" in r for r in failure_reasons)
                    ):
                        union_ok, union_sc, union_rsn = self._verify_claim_against_texts(
                            claim_clean=claim_clean,
                            target_texts=[chunks[i - 1].text or "" for i in sent_valid if 1 <= i <= len(chunks)],
                            query=query,
                            verified_query_nums=verified_query_nums,
                        )
                        if union_ok:
                            claim_supported_indices = list(sent_valid)
                            claim_failed_indices = []
                            best_score = max(best_score, union_sc)

                    # Cross-chunk synthesis rescue: when the LLM cited a genuinely relevant chunk
                    # (score >= 0.30, zero numeric/unit/negation/NLI failures) while combining facts
                    # from additional retrieved chunks in context, verify against all retrieved chunks
                    # so accurate multi-chunk answers aren't falsely downgraded to insufficient evidence.
                    if (
                        not claim_supported_indices
                        and len(chunks) > len(sent_valid)
                        and best_score >= 0.30
                        and not any(
                            "number" in r
                            or "negation" in r
                            or "unit_mismatch" in r
                            or "nli_contradiction" in r
                            for r in failure_reasons
                        )
                    ):
                        ctx_ok, ctx_sc, _ = self._verify_claim_against_texts(
                            claim_clean=claim_clean,
                            target_texts=[ch.text or "" for ch in chunks],
                            query=query,
                            verified_query_nums=verified_query_nums,
                        )
                        if ctx_ok:
                            claim_supported_indices = list(sent_valid)
                            claim_failed_indices = []
                            best_score = max(best_score, ctx_sc)

                    if claim_supported_indices:
                        supported_claims_count += 1
                        entailed_source_indices.update(claim_supported_indices)
                    if claim_failed_indices or not claim_supported_indices:
                        if not claim_supported_indices:
                            unsupported_claims.append(claim_clean)
                        claim_warnings.append(
                            f"Unsupported claim for citation(s) {claim_failed_indices or sent_valid} "
                            f"(entailment={best_score:.2f}, reason={','.join(failure_reasons) or 'ungrounded'})."
                        )
                    claim_verdicts.append(
                        {
                            "claim": claim_clean,
                            "cited_indices": sent_valid,
                            "supported_indices": claim_supported_indices,
                            "supported": bool(claim_supported_indices and not claim_failed_indices),
                            "entailment_score": best_score,
                        }
                    )
                else:
                    # Uncited factual claim inside document-grounded portion: check against all retrieved chunks
                    best_ok = False
                    best_score = 0.0
                    best_idx: Optional[int] = None
                    for idx_c, ch in enumerate(chunks, start=1):
                        ok, sc, _ = self._verify_claim_against_texts(
                            claim_clean=claim_clean,
                            target_texts=[ch.text or ""],
                            query=query,
                            verified_query_nums=verified_query_nums,
                        )
                        if ok and sc >= best_score:
                            best_ok = True
                            best_score = sc
                            best_idx = idx_c
                        elif not best_ok and sc > best_score:
                            best_score = sc
                    # Multi-chunk union check for uncited synthesis sentences combining 2+ retrieved chunks.
                    # Keeps strict numeric/unit/negation checks and requires stronger entailment (>= 0.55)
                    # so unsupported claims cannot slip through on generic word overlap.
                    if (
                        not best_ok
                        and not sent_invalid
                        and len(chunks) >= 2
                        and len(claim_factual) >= 3
                    ):
                        union_ok, union_sc, union_rsn = self._verify_claim_against_texts(
                            claim_clean=claim_clean,
                            target_texts=[ch.text or "" for ch in chunks],
                            query=query,
                            verified_query_nums=verified_query_nums,
                        )
                        if union_ok and union_sc >= 0.55 and union_rsn == "entailed":
                            best_ok = True
                            best_score = max(best_score, union_sc)
                    if best_ok and not sent_invalid:
                        supported_claims_count += 1
                    else:
                        unsupported_claims.append(claim_clean)
                        claim_warnings.append(
                            f"Uncited or phantom-cited claim lacks passage entailment (score={best_score:.2f}): '{claim_clean[:100]}'"
                        )
                    claim_verdicts.append(
                        {
                            "claim": claim_clean,
                            "cited_indices": [],
                            "supported_indices": [best_idx] if best_idx else [],
                            "supported": bool(best_ok and not sent_invalid),
                            "entailment_score": best_score,
                        }
                    )

        # Suppress citations that had zero entailed supporting claims
        if valid_indices and json_leaf_text is None:
            suppressed_indices = [idx for idx in valid_indices if idx not in entailed_source_indices]
            if suppressed_indices:
                valid_indices = [idx for idx in valid_indices if idx in entailed_source_indices]
                citations = [c for c in citations if c.citation_index in entailed_source_indices]
                warnings.append(
                    f"Suppressed unsupported citation(s) lacking claim entailment: {suppressed_indices}"
                )

        # Numerical integrity check against retrieved evidence (unit-aware + query-originated distinction)
        for num_norm, unit_norm, display in doc_num_tokens:
            if len(num_norm) < 2 and not unit_norm and "." not in num_norm and "-" not in num_norm:
                continue

            # Check unit mismatch against context (e.g. context has 50MB, answer claims 50GB)
            if unit_norm and num_norm in context_numbers:
                matching_ctx_units = [p for p in context_unit_pairs if p.startswith(f"{num_norm}:")]
                if matching_ctx_units and f"{num_norm}:{unit_norm}" not in context_unit_pairs:
                    if display not in unverified_numbers:
                        unverified_numbers.append(display)
                    continue

            if num_norm in context_numbers:
                continue

            in_query = num_norm in query_numbers and (
                not unit_norm or not any(p.startswith(f"{num_norm}:") for p in query_unit_pairs) or f"{num_norm}:{unit_norm}" in query_unit_pairs
            )
            if (
                in_query
                and (context_number_used_in_answer or grounding_score >= 0.35)
                and _is_refuted_or_scenario_query_number(cleaned_answer, num_norm, unit_norm)
            ):
                continue

            if display not in unverified_numbers:
                unverified_numbers.append(display)

        if unverified_numbers:
            warnings.append(
                f"Numbers in document response absent from retrieved context: {unverified_numbers[:6]}"
            )
        if claim_warnings:
            warnings.extend(claim_warnings)

        # Penalize phantom citations, suppressed/unverified claims, or unverified figures
        if invalid_indices:
            grounding_score = max(0.0, round(grounding_score - 0.25, 4))
        if suppressed_indices:
            grounding_score = max(0.0, round(grounding_score - 0.25, 4))
        if claim_warnings:
            grounding_score = max(0.0, round(grounding_score - 0.15, 4))
        if unverified_numbers:
            grounding_score = max(0.0, round(grounding_score - 0.2, 4))
        if evaluated_claims_count > 0:
            claim_ratio = supported_claims_count / evaluated_claims_count
            if unsupported_claims:
                grounding_score = min(grounding_score, round(max(0.0, claim_ratio * 0.7), 4))

        # Elaborate paraphrased/detailed explanations carrying valid citations AND clean claim/numeric entailment
        # should not be penalized solely due to rich explanatory vocabulary.
        has_any_grounding_defect = bool(
            invalid_indices
            or leakage_detected
            or unverified_numbers
            or claim_warnings
            or unsupported_claims
            or suppressed_indices
        )
        if (
            allow_elaboration
            and not has_any_grounding_defect
            and (valid_indices or json_leaf_text is not None)
            and grounding_score >= 0.15
        ):
            grounding_score = max(grounding_score, 0.55)

        # Determine claim-level support classification
        support_classification: Literal[
            "fully_supported", "partially_supported", "unsupported", "not_applicable"
        ]
        if not has_any_grounding_defect and (supported_claims_count > 0 or json_leaf_text is not None):
            support_classification = "fully_supported"
        elif supported_claims_count > 0 and (unsupported_claims or claim_warnings or unverified_numbers or suppressed_indices):
            support_classification = "partially_supported"
        elif unsupported_claims or suppressed_indices or unverified_numbers:
            support_classification = "unsupported"
        elif not valid_indices and evaluated_claims_count == 0:
            support_classification = "not_applicable"
        else:
            support_classification = "unsupported" if has_any_grounding_defect else "fully_supported"

        # Determine risk tier & authoritative is_grounded flag
        risk: Literal["low", "medium", "high"]
        if (
            not has_any_grounding_defect
            and grounding_score >= 0.55
        ):
            risk = "low"
        elif (
            support_classification == "partially_supported"
            and grounding_score >= self.high_risk_threshold
            and not leakage_detected
            and supported_claims_count > len(unsupported_claims)
        ):
            risk = "medium"
        elif (
            grounding_score >= self.high_risk_threshold
            and not leakage_detected
            and not unsupported_claims
            and not unverified_numbers
            and not suppressed_indices
            and not claim_warnings
        ):
            risk = "medium"
        else:
            risk = "high"
            warnings.append(
                f"High hallucination risk: grounding score ({grounding_score:.2f}) below safety floor or claims ungrounded."
            )

        is_grounded = (risk == "low") and (not has_any_grounding_defect)

        return (
            OutputValidationResult(
                is_grounded=is_grounded,
                hallucination_risk=risk,
                grounding_score=grounding_score,
                valid_citation_indices=valid_indices,
                invalid_citation_indices=invalid_indices,
                page_mismatch_indices=page_mismatches,
                claim_attribution_warnings=claim_warnings,
                claim_verdicts=claim_verdicts,
                unsupported_claims=unsupported_claims,
                suppressed_citation_indices=suppressed_indices,
                support_classification=support_classification,
                unverified_numbers=unverified_numbers,
                warnings=warnings,
                leakage_detected=leakage_detected,
            ),
            citations,
        )
