"""Output Validation, Citation Verification, and Hallucination Risk Detection.

Analyzes synthesized LLM responses against retrieved context chunks to verify
citation integrity, detect system-prompt leakage, and quantify hallucination risk.
"""

import re
from typing import AsyncIterator, List, Literal, Optional
from app.core.config import get_settings
from app.core.logging import get_logger
from app.guardrails.citations import (
    CitationExtractor,
    SOURCE_BLOCK_PATTERN,
    _extract_refs_from_block,
)
from app.guardrails.relevance import UNSUPPORTED_REFUSAL_MESSAGE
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
    """Separate document-derived text from explicitly labeled General AI knowledge sections."""
    doc_lines: List[str] = []
    gen_lines: List[str] = []
    in_general = False
    for line in (answer or "").splitlines():
        low = line.strip().lower()
        if low.startswith("general ai knowledge:"):
            in_general = True
            gen_lines.append(line)
            continue
        if in_general and re.match(r"^(?:#{1,3}\s+)?(?:document\s+findings|source[s]?\s*:|conclusion)", low):
            in_general = False
        if in_general:
            gen_lines.append(line)
        else:
            doc_lines.append(line)
    return "\n".join(doc_lines), "\n".join(gen_lines)


def sanitize_non_document_citations(answer: str) -> str:
    """Strip any stray [Source N] / [N] markers from purely general or gap answers without stripping markdown brackets."""
    if not answer:
        return ""
    cleaned = _strip_citations(answer, max_chunks=999)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


async def strip_citations_from_stream(
    token_iter: AsyncIterator[str],
) -> AsyncIterator[str]:
    """Filter stray document citation markers out of streamed general-knowledge tokens with minimal buffering."""
    pending = ""

    def _next_open_idx(s: str) -> int:
        i1 = s.find("[")
        i2 = s.find("【")
        if i1 == -1:
            return i2
        if i2 == -1:
            return i1
        return min(i1, i2)

    async for tok in token_iter:
        buf = pending + tok
        pending = ""
        emit_parts: List[str] = []
        pos = 0
        while pos < len(buf):
            open_rel = _next_open_idx(buf[pos:])
            if open_rel == -1:
                emit_parts.append(buf[pos:])
                pos = len(buf)
                break
            open_idx = pos + open_rel
            if open_idx > pos:
                emit_parts.append(buf[pos:open_idx])
            tail = buf[open_idx:]
            close_char = "]" if tail[0] == "[" else "】"
            close_rel = tail.find(close_char, 1)
            if close_rel == -1:
                if len(tail) > 72 or "\n" in tail:
                    emit_parts.append(tail)
                    pos = len(buf)
                else:
                    pending = tail
                    pos = len(buf)
                break
            block = tail[: close_rel + 1]
            inner = block[1:-1]
            if not _extract_refs_from_block(inner, max_chunks=999):
                emit_parts.append(block)
            pos = open_idx + close_rel + 1

        out = "".join(emit_parts)
        if out:
            yield out

    if pending:
        yield _strip_citations(pending, max_chunks=999)


class OutputGuardrail:
    """Validates LLM output grounding, citations, and safety post-generation."""

    def __init__(self, high_risk_threshold: Optional[float] = None) -> None:
        settings = get_settings()
        self.high_risk_threshold = (
            high_risk_threshold
            if high_risk_threshold is not None
            else settings.HALLUCINATION_RISK_HIGH_THRESHOLD
        )

    def validate(
        self,
        answer: str,
        chunks: List[RetrievedChunk],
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
        is_honest_gap = (
            UNSUPPORTED_REFUSAL_MESSAGE.lower() in low_ans
            or "do not have enough" in low_ans
            or (
                not valid_indices
                and any(
                    phrase in low_ans
                    for phrase in (
                        "couldn't find",
                        "could not find",
                        "don't contain",
                        "do not contain",
                        "doesn't contain",
                        "does not contain",
                        "do not specify",
                        "does not specify",
                        "not mentioned in the uploaded",
                        "not discussed in the uploaded",
                        "no discussion of",
                        "do not appear to cover",
                        "doesn't appear to cover",
                        "not enough evidence",
                        "insufficient evidence",
                    )
                )
            )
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
