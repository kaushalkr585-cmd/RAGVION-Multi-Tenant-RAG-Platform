"""Output Validation, Citation Verification, and Hallucination Risk Detection.

Analyzes synthesized LLM responses against retrieved context chunks to verify
citation integrity, detect system-prompt leakage, and quantify hallucination risk.
"""

import re
from typing import Any, AsyncIterator, List, Literal, Optional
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

_NUMERIC_CLAIM_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")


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
    """Validates LLM output grounding, citations, and safety post-generation."""

    def __init__(self, high_risk_threshold: Optional[float] = None) -> None:
        settings = get_settings()
        self.high_risk_threshold = (
            high_risk_threshold
            if high_risk_threshold is not None
            else settings.HALLUCINATION_RISK_HIGH_THRESHOLD
        )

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

    def validate(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
        allow_elaboration: bool = False,
        strict_json_only: bool = False,
    ) -> tuple[OutputValidationResult, List[CitationItem]]:
        """Validate LLM response against context chunks and return structured citations."""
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
        json_leaf_text = self._extract_json_value_text(answer) if strict_json_only or (answer or "").strip().startswith(("{", "[")) else None
        if json_leaf_text is not None:
            eval_text = json_leaf_text
        else:
            eval_text = doc_portion.strip() or answer
        context_text = " ".join(c.text.lower() for c in chunks)
        context_tokens = set(re.findall(r"\b\w+\b", context_text))
        chunk_token_sets = [set(re.findall(r"\b\w+\b", (c.text or "").lower())) for c in chunks]

        cleaned_answer = _strip_citations(eval_text, max_chunks=len(chunks))
        answer_tokens = [
            tok
            for tok in re.findall(r"\b\w+\b", cleaned_answer.lower())
            if (len(tok) >= 4 or tok.isdigit()) and tok not in OUTPUT_STOPWORDS
        ]

        if not answer_tokens:
            grounding_score = 1.0
        else:
            supported_count = sum(1 for tok in answer_tokens if tok in context_tokens)
            grounding_score = round(supported_count / len(answer_tokens), 4)

        # Claim-to-chunk attribution check for sentences carrying [Source N]
        if json_leaf_text is None:
            for sentence in _SENTENCE_SPLIT_PATTERN.split(eval_text):
                sent = sentence.strip()
                if not sent:
                    continue
                _, sent_valid, _, _ = CitationExtractor.extract_citations_detailed(sent, chunks)
                if not sent_valid:
                    continue
                sent_clean = _strip_citations(sent, max_chunks=len(chunks))
                sent_tokens = [
                    tok
                    for tok in re.findall(r"\b\w+\b", sent_clean.lower())
                    if (len(tok) >= 4 or tok.isdigit()) and tok not in OUTPUT_STOPWORDS
                ]
                if len(sent_tokens) >= 3:
                    union_cited = set().union(*(chunk_token_sets[idx - 1] for idx in sent_valid if 1 <= idx <= len(chunk_token_sets)))
                    overlap = sum(1 for t in sent_tokens if t in union_cited) / len(sent_tokens)
                    if overlap < 0.25:
                        claim_warnings.append(
                            f"Weak claim-to-chunk support for citation(s) {sent_valid} (overlap={overlap:.2f})."
                        )

        # Numerical integrity check against retrieved evidence (ignore source numbers already stripped)
        context_numbers = set(_NUMERIC_CLAIM_PATTERN.findall(context_text))
        doc_numbers = _NUMERIC_CLAIM_PATTERN.findall(cleaned_answer)
        for num in doc_numbers:
            if num not in context_numbers and len(num) >= 2 and num not in unverified_numbers:
                unverified_numbers.append(num)
        if unverified_numbers:
            warnings.append(
                f"Numbers in document response absent from retrieved context: {unverified_numbers[:6]}"
            )
        if claim_warnings:
            warnings.extend(claim_warnings)

        # Penalize phantom citations, mismatched attributions, or unverified figures
        if invalid_indices:
            grounding_score = max(0.0, round(grounding_score - 0.25, 4))
        if claim_warnings:
            grounding_score = max(0.0, round(grounding_score - 0.1, 4))

        # Elaborate paraphrased/detailed explanations carrying valid citations and clean numeric integrity
        # should not be penalized solely due to rich explanatory vocabulary.
        if (
            allow_elaboration
            and not invalid_indices
            and not leakage_detected
            and not unverified_numbers
            and (valid_indices or json_leaf_text is not None)
            and grounding_score >= 0.15
        ):
            grounding_score = max(grounding_score, 0.55)

        # Determine risk tier
        risk: Literal["low", "medium", "high"]
        if (
            grounding_score >= 0.55
            and not invalid_indices
            and not leakage_detected
            and not claim_warnings
        ):
            risk = "low"
        elif grounding_score >= self.high_risk_threshold and not leakage_detected:
            risk = "medium"
        else:
            risk = "high"
            warnings.append(
                f"High hallucination risk: grounding score ({grounding_score:.2f}) below safety floor."
            )

        is_grounded = risk != "high"

        return (
            OutputValidationResult(
                is_grounded=is_grounded,
                hallucination_risk=risk,
                grounding_score=grounding_score,
                valid_citation_indices=valid_indices,
                invalid_citation_indices=invalid_indices,
                page_mismatch_indices=page_mismatches,
                claim_attribution_warnings=claim_warnings,
                unverified_numbers=unverified_numbers,
                warnings=warnings,
                leakage_detected=leakage_detected,
            ),
            citations,
        )
