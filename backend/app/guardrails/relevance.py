"""Retrieval Relevance Threshold Gating & Unsupported-Question Detection.

Evaluates whether retrieved passages clear strategy-specific confidence floors
before allowing LLM synthesis, preventing hallucinated answers on off-topic queries
while properly supporting document-overview, summarization, and key-topic queries.
"""

import re
from typing import List, Optional, Tuple
from app.core.config import get_settings
from app.core.logging import get_logger
from app.schemas.chat import RetrievedChunk

logger = get_logger(__name__)

UNSUPPORTED_REFUSAL_MESSAGE = (
    "Based on the provided documents, I do not have enough relevant information "
    "to answer this question."
)

STOPWORDS = {
    "what", "where", "when", "which", "who", "whom", "whose", "why", "how",
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "are", "was", "were", "have", "has", "had", "does", "did", "can", "could",
    "will", "would", "should", "about", "into", "explain", "describe", "tell",
    "give", "list", "between", "compare", "compared", "comparing", "comparison",
    "difference", "differences", "versus", "its", "their", "your",
    "detail", "details", "please", "value", "values",
}

OVERVIEW_INTENT_PATTERN = re.compile(
    r"\b("
    r"summar(?:y|ize|ise|izing)|"
    r"overview|"
    r"demonstrat(?:e|ion|ing)|"
    r"main\s+(?:subject|topic|topics|concept|concepts|idea|ideas|theme|themes|point|points|limitations?|challenges?|findings?|recommendations?)|"
    r"(?:most\s+)?important\s+(?:topic|topics|concept|concepts|fact|facts|point|points|takeaway|takeaways)|"
    r"key\s+(?:topic|topics|concept|concepts|fact|facts|point|points|takeaway|takeaways|limitations?|findings?|recommendations?)|"
    r"(?:future\s+(?:work|recommendations?|directions?)|limitations?|drawbacks?|weaknesses?|conclusions?)\s+(?:described|mentioned|discussed|in|of)\s+(?:this|the|these)|"
    r"page\s+numbers?|"
    r"what\s+(?:is|are)\s+(?:this|the|it)\s+(?:document|pdf|file|paper|article|report)?\s*(?:mainly\s+)?about|"
    r"what\s+(?:does|is)\s+(?:this|the)\s+(?:document|pdf|file|paper|article|report)\s+(?:cover|discuss|contain|say\s+about\s+its\s+main\s+(?:subject|topic|topics))"
    r")\b",
    flags=re.IGNORECASE,
)


def is_document_overview_query(query: str) -> bool:
    """Return True when the user is asking for document summary, main topics, concepts, or facts."""
    return bool(OVERVIEW_INTENT_PATTERN.search(query or ""))


class RelevanceGate:
    """Filters low-confidence passages and flags unsupported queries."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def _threshold_for_method(
        self, method: Optional[str], override: Optional[float]
    ) -> float:
        """Select calibrated relevance cutoff for the retrieval method."""
        if override is not None:
            return override
        if method == "dense":
            return self.settings.MIN_DENSE_RELEVANCE_SCORE
        if method == "bm25":
            return self.settings.MIN_BM25_RELEVANCE_SCORE
        if method == "rrf":
            return self.settings.MIN_RRF_RELEVANCE_SCORE
        return -5.0

    def _passes_confidence(
        self,
        chunk: RetrievedChunk,
        overview_query: bool,
        score_threshold: Optional[float],
        compound_query: bool = False,
    ) -> bool:
        if score_threshold is not None:
            return chunk.score >= score_threshold

        method = chunk.retrieval_method
        if method == "cross_encoder":
            # MS-MARCO raw logits span [-11.5, +10] and score meta-queries ("Summarize this document")
            # or half-component comparison chunks negatively despite strong semantic affinity;
            # evaluate preserved dense cosine similarity!
            if chunk.dense_score is not None:
                if overview_query:
                    return chunk.dense_score >= self.settings.MIN_DENSE_RELEVANCE_SCORE
                ce_floor = -9.5 if compound_query else -6.5
                return chunk.dense_score >= self.settings.MIN_DENSE_RELEVANCE_SCORE and chunk.score >= ce_floor
            return chunk.score >= (-11.5 if overview_query else (-7.5 if compound_query else -4.5))

        if method == "rrf" and chunk.dense_score is not None and not overview_query:
            dense_floor = (
                self.settings.MIN_DENSE_RELEVANCE_SCORE * 0.65
                if compound_query
                else self.settings.MIN_DENSE_RELEVANCE_SCORE
            )
            return (
                chunk.score >= self._threshold_for_method(method, None)
                and chunk.dense_score >= dense_floor
            )

        return chunk.score >= self._threshold_for_method(method, None)

    def assess_component_coverage(
        self,
        components: List[str],
        chunks: List[RetrievedChunk],
    ) -> Tuple[List[str], List[str]]:
        """Identify which comparison components have lexical/numeric backing in retrieved chunks."""
        if not components or not chunks:
            return [], list(components or [])
        combined_text = " ".join((c.text or "").lower() for c in chunks)
        covered: List[str] = []
        missing: List[str] = []
        for comp in components:
            comp_terms = [
                t for t in re.findall(r"\b\w+\b", comp.lower())
                if len(t) >= 3 and t not in STOPWORDS
            ]
            nums = re.findall(r"\b\d+(?:[.,-]\d+)?\b", comp)
            hits = sum(1 for t in comp_terms if t in combined_text)
            num_ok = all(n in combined_text for n in nums) if nums else True
            ratio = (hits / len(comp_terms)) if comp_terms else 0.0
            if (hits >= 1 and ratio >= 0.30 and num_ok) or (not comp_terms and bool(chunks)):
                covered.append(comp)
            else:
                missing.append(comp)
        return covered, missing

    def filter_and_assess(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        score_threshold: Optional[float] = None,
        sub_queries: Optional[List[str]] = None,
    ) -> Tuple[List[RetrievedChunk], bool, Optional[str]]:
        """Gate chunks by relevance score and check if query is supported by corpus."""
        if not chunks:
            return [], False, "No indexed chunks matched the query within your access scope."

        overview_query = is_document_overview_query(query)
        active_sub_queries = [sq.strip() for sq in (sub_queries or []) if sq and sq.strip()]
        compound_query = len(active_sub_queries) >= 2
        active_override = score_threshold if (score_threshold is not None and score_threshold > 0.0) else None
        surviving = [
            chunk
            for chunk in chunks
            if self._passes_confidence(
                chunk,
                overview_query=overview_query,
                score_threshold=active_override,
                compound_query=compound_query,
            )
        ]

        if not surviving:
            top_score = chunks[0].score
            top_dense = chunks[0].dense_score
            method = chunks[0].retrieval_method
            logger.info(
                f"RelevanceGate rejected all {len(chunks)} chunks "
                f"(top_score={top_score}, dense_score={top_dense}, method={method}, overview={overview_query})"
            )
            return [], False, f"Top passage score ({top_score:.4f}) fell below minimum confidence threshold."

        if overview_query:
            return surviving, True, None

        if active_override is None:
            combined_text = " ".join(c.text.lower() for c in surviving)
            top = surviving[0]
            effective_dense = (
                top.dense_score
                if top.dense_score is not None
                else (top.score if top.retrieval_method == "dense" else 0.0)
            )

            # For comparison / compound queries, check per-component backing so valid partial
            # or multi-document evidence passes even when no single chunk mentions all components.
            if compound_query:
                covered, missing = self.assess_component_coverage(active_sub_queries, surviving)
                if covered:
                    if missing:
                        logger.info(
                            f"Partial comparison coverage allowed: covered={len(covered)}, missing={len(missing)} for '{query[:60]}'"
                        )
                    return surviving, True, None

            query_terms = [
                t for t in re.findall(r"\b\w+\b", query.lower())
                if len(t) >= 3 and t not in STOPWORDS
            ]

            if query_terms:
                term_hits = sum(1 for term in query_terms if term in combined_text)
                hit_ratio = term_hits / len(query_terms)
                weak_dense = effective_dense < 0.48
                very_weak_coverage = len(query_terms) >= 3 and hit_ratio < 0.25 and effective_dense < 0.38
                if (term_hits == 0 and weak_dense) or very_weak_coverage:
                    logger.info(
                        f"Unsupported-question check triggered: hits={term_hits}/{len(query_terms)}, dense={effective_dense:.4f} for '{query[:60]}'"
                    )
                    return (
                        [],
                        False,
                        "Retrieved passages do not contain evidence addressing the queried topic.",
                    )

        return surviving, True, None
