"""Output Validation, Citation Verification, and Hallucination Risk Detection.

Analyzes synthesized LLM responses against retrieved context chunks to verify
citation integrity, detect system-prompt leakage, and quantify hallucination risk.
"""

import re
from typing import List, Literal, Optional
from app.core.config import get_settings
from app.core.logging import get_logger
from app.guardrails.citations import CitationExtractor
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
    "where", "which", "while", "would", "answer", "mock", "mode",
}

LEAKAGE_MARKERS = [
    "STRICT OPERATIONAL RULES",
    "<retrieved_context>",
    "</retrieved_context>",
    "<user_query>",
    "DO NOT extrapolate, assume, or draw from outside training knowledge",
]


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
        citations, valid_indices, invalid_indices = CitationExtractor.extract_citations(
            answer=answer,
            chunks=chunks,
        )

        warnings: List[str] = []
        leakage_detected = any(marker in answer for marker in LEAKAGE_MARKERS)
        if leakage_detected:
            warnings.append("Suspected internal prompt or delimiter leakage detected in output.")

        if invalid_indices:
            warnings.append(
                f"LLM generated phantom citations not present in retrieved sources: {invalid_indices}"
            )

        # Handle explicit safe refusals and honest Scenario C gap acknowledgements gracefully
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
                        "not mentioned in the uploaded",
                        "not discussed in the uploaded",
                        "no discussion of",
                        "do not appear to cover",
                        "doesn't appear to cover",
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
                    warnings=warnings + ["Answer generated without supporting context passages."],
                    leakage_detected=leakage_detected,
                ),
                citations,
            )

        # Compute lexical + numeric grounding score against retrieved context
        context_text = " ".join(c.text.lower() for c in chunks)
        context_tokens = set(re.findall(r"\b\w+\b", context_text))

        # Extract informative tokens (>= 4 chars or numeric) from answer, ignoring citations & boilerplate
        cleaned_answer = re.sub(r"\[Source\s*\d+[^\]]*\]", "", answer, flags=re.IGNORECASE)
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

        # Penalize phantom citations in risk assessment
        if invalid_indices:
            grounding_score = max(0.0, round(grounding_score - 0.25, 4))

        # Determine risk tier
        risk: Literal["low", "medium", "high"]
        if grounding_score >= 0.55 and not invalid_indices and not leakage_detected:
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
                warnings=warnings,
                leakage_detected=leakage_detected,
            ),
            citations,
        )
