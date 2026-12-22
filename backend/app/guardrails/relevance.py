"""Retrieval Relevance Threshold Gating & Unsupported-Question Detection.

Evaluates whether retrieved passages clear strategy-specific confidence floors
before allowing LLM synthesis, preventing hallucinated answers on off-topic queries
while properly supporting document-overview, summarization, and key-topic queries.
"""

from dataclasses import dataclass, field
import re
from typing import Dict, List, Literal, Optional, Tuple
from app.core.config import get_settings
from app.core.logging import get_logger
from app.schemas.chat import RetrievedChunk
from app.schemas.guardrails import (
    EvidenceAssessmentSummary,
    RetrievedDocumentReference,
)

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
    "detail", "details", "detailed", "explanation", "please", "value", "values",
    # Instructional / formatting / rewrite-generated conceptual wrappers (avoid removing domain nouns like "output")
    "simple", "words", "terms", "plain", "english", "example", "examples",
    "practical", "sample", "demonstration", "illustrate", "json", "format",
    "formatted", "return", "convert", "generate", "provide", "show",
    "write", "table", "markdown", "tabular", "bullets", "bullet", "points",
    "steps", "step", "python", "snippet", "script",
    "main", "key", "topics", "topic", "sections", "section", "all",
    "short", "brief", "concise", "extract", "using", "based", "according",
    "need", "meaning", "understand", "elaborate", "expand",
    "definition", "definitions", "concept", "concepts", "purpose",
    "benefit", "benefits", "advantage", "advantages", "disadvantage", "disadvantages",
    "importance", "overview", "reason", "reasons",
    # Query wrapper/lookup noise (prevents penalizing table rows that omit meta words)
    "find", "fetch", "lookup", "retrieve", "search", "pull", "get",
    "uploaded", "upload", "attached", "pdf", "pdfs", "docx", "xlsx", "csv",
    "file", "files", "document", "documents", "doc", "docs", "address", "addresses",
    "contact", "contacts", "recruiter", "recruiters", "email", "emails", "mail", "mails",
    "every", "each", "entry", "entries", "record", "records", "row", "rows",
    "company", "companies", "page", "pages", "first", "second", "third", "fourth",
    "fifth", "last", "complete", "full", "entire", "whole", "duplicate", "duplicates",
    "repeated", "names", "name", "items", "item",
}

_CONTACT_QUERY_RE = re.compile(
    r"\b(email|e-mail|mail|contact|hr|recruiter|recruiting|talent|hiring|reach\s+out|careers?)\b",
    flags=re.IGNORECASE,
)
_EMAIL_IN_TEXT_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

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
    r"document\s+(?:title|metadata|topics?|sections?|overview|structure)|"
    r"(?:extract|list|return|identify|get)\s+(?:all\s+|the\s+)?(?:document\s+)?(?:title|metadata|main\s+topics?|key\s+topics?|topics?|headings?|sections?|key\s+(?:points|findings|concepts))|"
    r"(?:list|show|extract|give|return|enumerate)\s+(?:me\s+)?(?:all|every|each)\s+(?:the\s+)?(?:companies|company|emails?|hr\s+emails?|contacts?|entries|records|rows|duplicates?)|"
    r"what\s+(?:is|are)\s+(?:this|the|it)\s+(?:document|pdf|file|paper|article|report)?\s*(?:mainly\s+)?about|"
    r"what\s+(?:does|is)\s+(?:this|the)\s+(?:document|pdf|file|paper|article|report)\s+(?:cover|discuss|contain|say\s+about\s+its\s+main\s+(?:subject|topic|topics))"
    r")\b",
    flags=re.IGNORECASE,
)


def is_document_overview_query(query: str) -> bool:
    """Return True when the user is asking for document summary, main topics, concepts, or facts."""
    return bool(OVERVIEW_INTENT_PATTERN.search(query or ""))


@dataclass
class EvidenceAssessment:
    """Rich multi-factor evidence sufficiency assessment."""

    surviving_chunks: List[RetrievedChunk]
    evidence_level: Literal["sufficient", "partial", "insufficient"]
    is_supported: bool
    retrieval_relevance: float
    semantic_relevance: float
    evidence_coverage: float
    context_completeness: float
    checked_document_references: List[RetrievedDocumentReference] = field(
        default_factory=list
    )
    reason: Optional[str] = None
    covered_components: List[str] = field(default_factory=list)
    missing_components: List[str] = field(default_factory=list)

    def to_summary(self) -> EvidenceAssessmentSummary:
        return EvidenceAssessmentSummary(
            evidence_level=self.evidence_level,
            evidence_available=self.is_supported,
            retrieval_relevance=round(self.retrieval_relevance, 3),
            semantic_relevance=round(self.semantic_relevance, 3),
            evidence_coverage=round(self.evidence_coverage, 3),
            context_completeness=round(self.context_completeness, 3),
            supported_chunk_count=len(self.surviving_chunks),
            checked_document_count=len(self.checked_document_references),
            reason=self.reason,
        )


def summarize_checked_documents(
    chunks: List[RetrievedChunk],
) -> List[RetrievedDocumentReference]:
    """Build deterministic unique document references from retrieved candidates."""
    by_doc: Dict[Tuple[str, str], Dict[str, object]] = {}
    for chunk in chunks or []:
        filename = getattr(chunk, "filename", None) or "unknown"
        doc_id = getattr(chunk, "document_id", None)
        key = (doc_id or "", filename)
        entry = by_doc.setdefault(
            key,
            {
                "document_id": doc_id,
                "filename": filename,
                "pages": set(),
                "chunk_count": 0,
                "max_score": None,
            },
        )
        entry["chunk_count"] = int(entry["chunk_count"]) + 1  # type: ignore[arg-type]
        if getattr(chunk, "page_number", None) is not None:
            entry["pages"].add(int(chunk.page_number))  # type: ignore[attr-defined]
        score = getattr(chunk, "dense_score", None)
        if not isinstance(score, (int, float)):
            raw_s = getattr(chunk, "score", None)
            score = raw_s if isinstance(raw_s, (int, float)) else None
        if score is not None:
            prev = entry["max_score"]
            entry["max_score"] = max(float(prev), float(score)) if prev is not None else float(score)

    refs: List[RetrievedDocumentReference] = []
    for entry in by_doc.values():
        raw_max = entry["max_score"]
        refs.append(
            RetrievedDocumentReference(
                document_id=entry["document_id"],  # type: ignore[arg-type]
                filename=str(entry["filename"]),
                page_numbers=sorted(entry["pages"]),  # type: ignore[arg-type]
                chunk_count=int(entry["chunk_count"]),  # type: ignore[arg-type]
                max_score=round(float(raw_max), 4) if raw_max is not None else None,
            )
        )
    return refs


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
            if chunk.rerank_score is not None:
                if chunk.dense_score is not None:
                    if overview_query:
                        return (
                            chunk.dense_score >= self.settings.MIN_DENSE_RELEVANCE_SCORE
                            or chunk.score >= 0.35
                        )
                    dense_floor = (
                        self.settings.MIN_DENSE_RELEVANCE_SCORE * 0.65
                        if compound_query
                        else self.settings.MIN_DENSE_RELEVANCE_SCORE
                    )
                    dual_signal = chunk.score >= 0.35 and chunk.dense_score >= 0.18
                    return chunk.score >= 0.18 and (
                        chunk.dense_score >= dense_floor or dual_signal
                    )
                return chunk.score >= 0.25

            # Legacy raw MS-MARCO logit handling
            if chunk.dense_score is not None:
                if overview_query:
                    return (
                        chunk.dense_score >= self.settings.MIN_DENSE_RELEVANCE_SCORE
                        or chunk.score >= 0.25
                    )
                ce_floor = -9.5 if compound_query else -6.5
                return chunk.dense_score >= self.settings.MIN_DENSE_RELEVANCE_SCORE and chunk.score >= ce_floor
            return chunk.score >= (-11.5 if overview_query else (-7.5 if compound_query else -4.5))

        if method == "rrf" and chunk.dense_score is not None and not overview_query:
            dense_floor = (
                self.settings.MIN_DENSE_RELEVANCE_SCORE * 0.65
                if compound_query
                else self.settings.MIN_DENSE_RELEVANCE_SCORE
            )
            # When BOTH dense and BM25 place the chunk near top-1 (2-way RRF >= 0.029),
            # let downstream lexical/numeric evidence checks verify topic specificity.
            dual_signal_agree = chunk.score >= 0.029 and chunk.dense_score >= 0.18
            return (
                chunk.score >= self._threshold_for_method(method, None)
                and (chunk.dense_score >= dense_floor or dual_signal_agree)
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

    @staticmethod
    def _normalize_retrieval_relevance(chunks: List[RetrievedChunk]) -> Tuple[float, float]:
        """Return (retrieval_relevance [0..1], semantic_relevance [0..1]) without relying on one score."""
        if not chunks:
            return 0.0, 0.0
        top = chunks[0]
        raw_dense = getattr(top, "dense_score", None)
        dense_val = float(raw_dense) if isinstance(raw_dense, (int, float)) else None
        raw_score = getattr(top, "score", 0.0)
        top_score = float(raw_score) if isinstance(raw_score, (int, float)) else 0.0
        method = getattr(top, "retrieval_method", None) or "dense"
        if dense_val is None and method == "dense":
            dense_val = top_score
        semantic_rel = max(0.0, min(1.0, dense_val)) if dense_val is not None else 0.0

        if method == "dense":
            ret_rel = max(0.0, min(1.0, top_score))
        elif method == "bm25":
            ret_rel = max(0.0, min(1.0, top_score / (top_score + 2.0))) if top_score > 0 else 0.0
        elif method == "rrf":
            ret_rel = max(semantic_rel, min(1.0, top_score * 30.0))
        else:
            if getattr(top, "rerank_score", None) is not None:
                cal_score = max(0.0, min(1.0, top_score))
                ret_rel = max(semantic_rel, cal_score)
                if dense_val is None:
                    semantic_rel = cal_score
            else:
                import math
                sigmoid = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, top_score / 2.5))))
                ret_rel = max(semantic_rel, sigmoid)
                if dense_val is None:
                    semantic_rel = sigmoid
        return round(ret_rel, 4), round(semantic_rel, 4)

    def assess_evidence(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        score_threshold: Optional[float] = None,
        sub_queries: Optional[List[str]] = None,
    ) -> EvidenceAssessment:
        """Evaluate retrieval relevance, semantic relevance, coverage, and completeness."""
        chunk_list = list(chunks or [])
        checked_refs = summarize_checked_documents(chunk_list)
        if not chunk_list:
            return EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=0.0,
                semantic_relevance=0.0,
                evidence_coverage=0.0,
                context_completeness=0.0,
                checked_document_references=checked_refs,
                reason="No indexed chunks matched the query within your access scope.",
            )

        overview_query = is_document_overview_query(query)
        active_sub_queries = [sq.strip() for sq in (sub_queries or []) if sq and sq.strip()]
        compound_query = len(active_sub_queries) >= 2
        active_override = score_threshold if (score_threshold is not None and score_threshold > 0.0) else None
        surviving = [
            chunk
            for chunk in chunk_list
            if self._passes_confidence(
                chunk,
                overview_query=overview_query,
                score_threshold=active_override,
                compound_query=compound_query,
            )
        ]

        ret_rel, sem_rel = self._normalize_retrieval_relevance(surviving or chunk_list)

        if not surviving:
            raw_top = getattr(chunk_list[0], "score", 0.0)
            top_score = float(raw_top) if isinstance(raw_top, (int, float)) else 0.0
            top_dense = getattr(chunk_list[0], "dense_score", None)
            method = getattr(chunk_list[0], "retrieval_method", None)
            logger.info(
                f"RelevanceGate rejected all {len(chunk_list)} chunks "
                f"(top_score={top_score}, dense_score={top_dense}, method={method}, overview={overview_query})"
            )
            return EvidenceAssessment(
                surviving_chunks=[],
                evidence_level="insufficient",
                is_supported=False,
                retrieval_relevance=ret_rel,
                semantic_relevance=sem_rel,
                evidence_coverage=0.0,
                context_completeness=0.0,
                checked_document_references=checked_refs,
                reason=f"Top passage score ({top_score:.4f}) fell below minimum confidence threshold.",
            )

        combined_text = " ".join((c.text or "").lower() for c in surviving)
        total_chars = sum(len((c.text or "").strip()) for c in surviving)
        density_factor = min(1.0, total_chars / 260.0)
        query_terms = [
            t for t in re.findall(r"\b\w+\b", (query or "").lower())
            if (len(t) >= 3 or t in {"hr", "ey", "hp", "ge"}) and t not in STOPWORDS
        ]
        # Contact/email queries targeting a specific entity (e.g. "IBM HR email"):
        # accept chunks containing the entity AND an actual email address even when
        # meta words like "address"/"pdf"/"uploaded" are absent from the table row.
        is_draft_request = bool(
            re.search(
                r"\b(?:write|draft|compose|generate|create|prepare|send|tailor)\b[^\n]{0,55}\b(?:email|mail|letter|message|note|outreach|cover\s+letter|application\s+draft)\b",
                query or "",
                flags=re.IGNORECASE,
            )
        )
        is_contact_query = bool(_CONTACT_QUERY_RE.search(query or "")) and not overview_query and not is_draft_request
        contact_entity_email_match = False
        contact_entity_terms: List[str] = []
        _NON_ENTITY_QUERY_WORDS = {
            "hr", "hiring", "talent", "careers", "resume", "cv", "profile",
            "summarize", "summary", "project", "projects", "internship", "internships",
            "experience", "education", "skills", "cold", "outreach", "draft",
            "professional", "highlighting", "using", "write", "send", "create",
        }
        _DRAFT_WRAPPER_STOPWORDS = {
            "application", "apply", "applying", "entry", "level", "position", "role",
            "job", "opening", "opportunity", "resume", "cv", "profile", "portfolio",
            "candidate", "graduate", "cover", "letter", "outreach", "cold", "tailored",
            "highlighting", "mentioning", "emphasizing", "relevant", "draft", "mail",
            "email", "message", "note", "professional", "concise", "natural", "short",
            "shorter", "longer", "make", "previous", "above", "last", "adjust",
            "refine", "rewrite", "hiring", "team", "manager", "recruiter", "hr",
            "junior", "senior", "associate", "intern", "developer", "engineer",
            "analyst", "scientist", "researcher", "explain", "explaining",
        }
        if is_draft_request:
            draft_terms = [t for t in query_terms if t not in _DRAFT_WRAPPER_STOPWORDS]
            if draft_terms:
                query_terms = draft_terms
        if is_contact_query:
            contact_entity_terms = [
                t for t in query_terms if t not in _NON_ENTITY_QUERY_WORDS
            ]
            if _EMAIL_IN_TEXT_RE.search(combined_text) and (
                not contact_entity_terms or any(t in combined_text for t in contact_entity_terms)
            ):
                contact_entity_email_match = True
            elif contact_entity_terms and not any(t in combined_text for t in contact_entity_terms):
                return EvidenceAssessment(
                    surviving_chunks=[],
                    evidence_level="insufficient",
                    is_supported=False,
                    retrieval_relevance=ret_rel,
                    semantic_relevance=sem_rel,
                    evidence_coverage=0.0,
                    context_completeness=round(0.2 * density_factor, 4),
                    checked_document_references=checked_refs,
                    reason=(
                        f"Retrieved passages do not mention the requested contact entity "
                        f"({', '.join(contact_entity_terms[:3])})."
                    ),
                )
        term_hits = sum(1 for term in query_terms if term in combined_text) if query_terms else 0
        hit_ratio = (term_hits / len(query_terms)) if query_terms else 1.0
        query_nums = re.findall(r"\b\d+(?:[.,]\d+)?\b", query or "")
        num_hits = sum(1 for n in query_nums if n in combined_text)
        num_ratio = (num_hits / len(query_nums)) if query_nums else 1.0
        evidence_coverage = min(
            1.0,
            max(hit_ratio, (0.7 * hit_ratio + 0.3 * sem_rel)) * (0.75 + 0.25 * num_ratio),
        )
        if contact_entity_email_match:
            evidence_coverage = max(evidence_coverage, 0.85)

        if overview_query:
            completeness = round(min(1.0, 0.55 + 0.45 * density_factor), 4)
            return EvidenceAssessment(
                surviving_chunks=surviving,
                evidence_level="sufficient",
                is_supported=True,
                retrieval_relevance=ret_rel,
                semantic_relevance=max(sem_rel, 0.5),
                evidence_coverage=max(round(evidence_coverage, 4), 0.7),
                context_completeness=completeness,
                checked_document_references=checked_refs,
                reason=None,
            )

        covered_comps: List[str] = []
        missing_comps: List[str] = []
        if compound_query:
            covered_comps, missing_comps = self.assess_component_coverage(active_sub_queries, surviving)
            comp_ratio = len(covered_comps) / max(1, len(active_sub_queries))
            completeness = round(0.6 * comp_ratio + 0.4 * density_factor, 4)
            if covered_comps:
                level: Literal["sufficient", "partial", "insufficient"] = (
                    "partial" if missing_comps else "sufficient"
                )
                if missing_comps:
                    logger.info(
                        f"Partial comparison coverage allowed: covered={len(covered_comps)}, missing={len(missing_comps)} for '{query[:60]}'"
                    )
                return EvidenceAssessment(
                    surviving_chunks=surviving,
                    evidence_level=level,
                    is_supported=True,
                    retrieval_relevance=ret_rel,
                    semantic_relevance=sem_rel,
                    evidence_coverage=round(max(evidence_coverage, comp_ratio), 4),
                    context_completeness=completeness,
                    checked_document_references=checked_refs,
                    covered_components=covered_comps,
                    missing_components=missing_comps,
                    reason="Retrieved passages cover part of the comparison; missing component(s) could not be verified."
                    if missing_comps
                    else None,
                )

        if active_override is None and query_terms and not contact_entity_email_match:
            top = surviving[0]
            effective_dense = (
                top.dense_score
                if top.dense_score is not None
                else (top.score if top.retrieval_method == "dense" else 0.0)
            )
            weak_dense = effective_dense < 0.48
            very_weak_coverage = len(query_terms) >= 3 and hit_ratio < 0.25 and effective_dense < 0.38
            # Also detect entity/topic mismatches where score barely cleared floor
            # yet essential distinguishing subjects and numbers are absent.
            specific_missing = (
                len(query_terms) >= 3
                and hit_ratio < 0.34
                and effective_dense < 0.42
                and (not query_nums or num_ratio == 0.0)
            )
            if not (is_draft_request and (any(getattr(c, "section", None) for c in surviving) or term_hits >= 1)):
                if (term_hits == 0 and weak_dense) or very_weak_coverage or specific_missing:
                    logger.info(
                        f"Unsupported-question check triggered: hits={term_hits}/{len(query_terms)}, dense={effective_dense:.4f} for '{query[:60]}'"
                    )
                    return EvidenceAssessment(
                        surviving_chunks=[],
                        evidence_level="insufficient",
                        is_supported=False,
                        retrieval_relevance=ret_rel,
                        semantic_relevance=sem_rel,
                        evidence_coverage=round(hit_ratio, 4),
                        context_completeness=round(0.3 * density_factor, 4),
                        checked_document_references=checked_refs,
                        reason="Retrieved passages do not contain evidence addressing the queried topic.",
                    )

        completeness = round(min(1.0, 0.45 * hit_ratio + 0.35 * density_factor + 0.2 * max(ret_rel, sem_rel)), 4)
        is_partial = (
            not is_draft_request
            and len(query_terms) >= 3
            and hit_ratio < 0.42
            and completeness < 0.55
        )
        return EvidenceAssessment(
            surviving_chunks=surviving,
            evidence_level="partial" if is_partial else "sufficient",
            is_supported=True,
            retrieval_relevance=ret_rel,
            semantic_relevance=sem_rel,
            evidence_coverage=round(evidence_coverage, 4),
            context_completeness=completeness,
            checked_document_references=checked_refs,
            reason=(
                "Retrieved passages provide partial context, leaving room for clearly labeled general explanation."
                if is_partial
                else None
            ),
        )

    def filter_and_assess(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        score_threshold: Optional[float] = None,
        sub_queries: Optional[List[str]] = None,
    ) -> Tuple[List[RetrievedChunk], bool, Optional[str]]:
        """Gate chunks by relevance score and check if query is supported by corpus."""
        assessment = self.assess_evidence(
            query=query,
            chunks=chunks,
            score_threshold=score_threshold,
            sub_queries=sub_queries,
        )
        return assessment.surviving_chunks, assessment.is_supported, assessment.reason
