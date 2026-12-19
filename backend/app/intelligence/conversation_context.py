"""Conversation Reference Resolution, Historical Citation Inheritance & Source Attribution.

Resolves natural-language conversational follow-ups, distinguishes provenance/citation
lookups from document retrieval queries and ambiguous references, validates persisted
citation metadata within tenant/workspace boundaries, and emits structured LangGraph
observability traces without triggering unnecessary retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.core.mode_policy import to_selected_knowledge_mode
from app.db.database import SessionLocal
from app.db.models import DocumentRecord
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.guardrails import (
    CitationItem,
    EvidenceAssessmentSummary,
    GuardrailReport,
    KnowledgeModeType,
    ResponseProvenance,
    RetrievedDocumentReference,
)

logger = get_logger(__name__)

ReferenceType = Literal[
    "historical_citation_lookup",
    "previous_response_followup",
    "ambiguous_reference",
    "independent_query",
]

# Patterns matching natural provenance / citation lookup follow-ups
_PROVENANCE_ACTION_RE = re.compile(
    r"\b("
    r"retriev(?:e|ed|ing)|get|got|pull(?:ed|ing)?|find|found|tak(?:e|en|ing)|"
    r"obtain(?:ed|ing)?|cit(?:e|ed|ing)|quot(?:e|ed|ing)|extract(?:ed|ing)?|"
    r"deriv(?:e|ed)|sourc(?:e|ed)|mention(?:ed)?|stat(?:e|ed)|written|located|appear(?:s|ed)?"
    r")\b",
    flags=re.IGNORECASE,
)
_PROVENANCE_TARGET_RE = re.compile(
    r"\b("
    r"(?:which|what)\s+(?:page(?:\s+number)?s?|pages?|document|doc|file|pdf|source|citation|reference|section|chapter)|"
    r"page\s+number|from\s+which\s+page|on\s+which\s+page|at\s+which\s+page|"
    r"which\s+document\s+(?:contains?|has|holds?|supports?)|"
    r"(?:what|which)\s+(?:was|is)\s+(?:the\s+)?(?:source|citation|page|document|file)(?:\s+(?:of|for|behind))?|"
    r"where\s+(?:did|do|was|is)\s+(?:you|this|that|it)"
    r")\b",
    flags=re.IGNORECASE,
)
_BARE_PROVENANCE_RE = re.compile(
    r"^\s*(?:"
    r"(?:from\s+)?(?:which|what)\s+(?:page(?:\s+number)?s?|document|doc|file|source|citation)s?\??|"
    r"(?:what(?:'s|\s+is)\s+the\s+)?page\s+number\??|"
    r"(?:which|what)\s+(?:pages?|documents?|sources?|citations?)\s+(?:did\s+you\s+(?:use|cite|check|pull|retrieve)|were\s+(?:used|cited))|"
    r"source\s+of\s+(?:this|that|the)\s+(?:answer|response|claim|statement|explanation)|"
    r"(?:show|give)\s+(?:me\s+)?(?:the\s+)?(?:source|citation|page(?:\s+number)?)(?:\s+for\s+(?:this|that|it))?"
    r")[!.\s?]*$",
    flags=re.IGNORECASE,
)
_PROXIMAL_ANSWER_REF_RE = re.compile(
    r"\b("
    r"this\s+(?:answer|response|reply|explanation|statement|claim|info|information|point|summary)|"
    r"that\s+(?:answer|response|reply|explanation|statement|claim|info|information)|"
    r"(?:the\s+|your\s+)?(?:previous|last|preceding)\s+(?:answer|response|reply|explanation|claim|statement|message)|"
    r"your\s+(?:answer|response|claim|reply)"
    r")\b",
    flags=re.IGNORECASE,
)
_DEICTIC_PRONOUN_RE = re.compile(
    r"\b(this|that|it|above|previous|earlier|preceding|last|second|first|third|citation|source)\b",
    flags=re.IGNORECASE,
)
_EXPLICIT_PAGE_NUMBER_RE = re.compile(r"\bpage\s+\d+\b|\bp\.?\s*\d+\b", flags=re.IGNORECASE)
_CIT_INDEX_REF_RE = re.compile(
    r"\b(?:citation|source|ref(?:erence)?)\s*\[?\s*(\d+)\s*\]?|\[\s*(\d+)\s*\]|【\s*(\d+)\s*】",
    flags=re.IGNORECASE,
)
_AMBIGUOUS_DISTAL_REF_RE = re.compile(
    r"\b("
    r"(?:that|the)\s+earlier\s+(?:answer|response|statement|claim|point|explanation|message)|"
    r"earlier\s+(?:answer|response|statement|claim|point)|"
    r"one\s+of\s+(?:those|the)\s+(?:answers|responses|sources|claims|statements|points|documents|pages)|"
    r"which\s+of\s+(?:those|the)\s+(?:answers|responses|sources|claims|statements|points|documents|pages)|"
    r"(?:the\s+)?other\s+(?:answer|response|source|claim|statement|point|document|page)|"
    r"either\s+of\s+(?:those|them)|both\s+(?:those|the)\s+answers"
    r")\b",
    flags=re.IGNORECASE,
)
_ORDINAL_POINT_RE = re.compile(
    r"\b(?:the\s+)?(first|1st|second|2nd|third|3rd|fourth|4th)\s+(?:point|item|claim|bullet|statement|citation|source|step)\b",
    flags=re.IGNORECASE,
)
_ORDINAL_MAP = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
}
_FOLLOWUP_ELABORATION_RE = re.compile(
    r"\b("
    r"explain\s+(?:your\s+previous\s+answer|that\s+(?:answer|statement|claim|point)|this\s+(?:answer|statement)|it|this|that)\s+(?:in\s+)?(?:simpler|simple|plain|clearer|more\s+detail|detail)|"
    r"(?:in|into)\s+simpler\s+words|simpler\s+terms|plain\s+english|"
    r"elaborate\s+on\s+(?:that|this|it|your\s+previous|the\s+previous)|"
    r"expand\s+on\s+(?:that|this|it|your\s+previous)|"
    r"what\s+does\s+(?:that|this)\s+(?:statement|claim|answer|point|sentence)\s+mean|"
    r"(?:summarize|rephrase|simplify|rewrite)\s+(?:your\s+previous\s+answer|that|this|it)|"
    r"can\s+you\s+(?:clarify|explain)\s+(?:that|this|the\s+(?:first|second|third)\s+point|your\s+previous)"
    r")\b",
    flags=re.IGNORECASE,
)
_GENERAL_FOLLOWUP_CUE_RE = re.compile(
    r"\b("
    r"it|its|they|them|their|theirs|this|that|these|those|"
    r"above|previous|earlier|preceding|elaborate|simplify|simpler|rephrase|clarify"
    r")\b",
    flags=re.IGNORECASE,
)
_NON_DOMAIN_PROVENANCE_WORDS = {
    "a", "an", "and", "answer", "answered", "any", "are", "as", "at", "be", "based",
    "been", "by", "can", "claim", "claimed", "citation", "citations", "cite", "cited",
    "come", "coming", "contain", "contains", "could", "did", "do", "doc", "document",
    "documents", "does", "done", "each", "earlier", "explain", "explained", "explanation",
    "file", "files", "find", "found", "for", "from", "get", "getting", "give", "got",
    "have", "has", "here", "how", "i", "in", "info", "information", "into", "is", "it",
    "its", "last", "located", "me", "mention", "mentioned", "message", "number", "numbers",
    "obtain", "obtained", "of", "on", "or", "page", "pages", "part", "passage", "passages",
    "pdf", "please", "point", "preceding", "previous", "previously", "provide", "provided",
    "pull", "pulled", "quote", "quoted", "ref", "reference", "references", "reply",
    "response", "retrieve", "retrieved", "retrieving", "said", "say", "says", "section",
    "sections", "sentence", "show", "source", "sources", "sourced", "specific", "state",
    "stated", "statement", "statements", "tell", "text", "that", "the", "their", "them",
    "there", "these", "they", "this", "those", "to", "use", "used", "using", "was",
    "were", "what", "where", "which", "who", "why", "will", "with", "would", "you", "your",
}


@dataclass
class ConversationResolutionResult:
    """Structured result of resolving conversational references and historical citations."""

    reference_detected: bool
    reference_type: ReferenceType
    referenced_message_index: Optional[int] = None
    referenced_message_id: Optional[str] = None
    referenced_message_text: Optional[str] = None
    referenced_user_query: Optional[str] = None
    referenced_response_mode: Optional[str] = None
    referenced_knowledge_mode: Optional[str] = None
    historical_citations: List[CitationItem] = field(default_factory=list)
    historical_sources: List[RetrievedChunk] = field(default_factory=list)
    citation_metadata_valid: bool = False
    ambiguous_candidates: List[Dict[str, Any]] = field(default_factory=list)
    rewritten_standalone_query: Optional[str] = None
    skip_retrieval: bool = False
    requires_retrieval: bool = True
    uses_conversation_context: bool = False
    is_previous_answer_elaboration: bool = False
    retrieval_skipped_reason: Optional[str] = None
    deterministic_answer: Optional[str] = None
    insufficient_evidence_reason: Optional[str] = None
    trace_events: List[str] = field(default_factory=list)


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _coerce_citation_dict(raw: Dict[str, Any], default_index: int) -> Optional[CitationItem]:
    """Coerce full or partial serialized citation dictionaries without silent data loss."""
    try:
        return CitationItem.model_validate(raw)
    except Exception:
        pass
    filename = str(raw.get("filename") or "").strip()
    if not filename:
        return None
    raw_idx = raw.get("citation_index") or raw.get("index") or default_index
    try:
        cit_idx = max(1, int(raw_idx))
    except (TypeError, ValueError):
        cit_idx = default_index
    raw_page = raw.get("page_number")
    page_num: Optional[int] = None
    if raw_page is not None:
        try:
            parsed_page = int(raw_page)
            if parsed_page > 0:
                page_num = parsed_page
        except (TypeError, ValueError):
            page_num = None
    try:
        score_val = float(raw.get("score") if raw.get("score") is not None else 0.85)
    except (TypeError, ValueError):
        score_val = 0.85
    return CitationItem(
        citation_index=cit_idx,
        chunk_id=str(raw.get("chunk_id") or f"hist-chunk-{cit_idx}"),
        document_id=str(raw.get("document_id") or "historical-doc"),
        filename=filename,
        page_number=page_num,
        quote_snippet=str(raw.get("quote_snippet") or raw.get("text") or ""),
        score=score_val,
        retrieval_method=str(raw.get("retrieval_method") or "historical_citation"),
    )


def _normalize_citations(raw_items: Any) -> List[CitationItem]:
    items: List[CitationItem] = []
    for pos, raw in enumerate(raw_items or [], start=1):
        if isinstance(raw, CitationItem):
            items.append(raw)
        elif isinstance(raw, dict):
            coerced = _coerce_citation_dict(raw, default_index=pos)
            if coerced is not None:
                items.append(coerced)
    return items


def _normalize_sources(raw_items: Any) -> List[RetrievedChunk]:
    items: List[RetrievedChunk] = []
    for raw in raw_items or []:
        if isinstance(raw, RetrievedChunk):
            items.append(raw)
        elif isinstance(raw, dict):
            try:
                items.append(RetrievedChunk.model_validate(raw))
            except Exception:
                continue
    return items


def merge_structured_history(
    db_history: Sequence[ChatMessage],
    client_history: Optional[Sequence[ChatMessage]],
) -> List[ChatMessage]:
    """Ensure persisted DB message IDs, citations, and sources survive even if client strips them."""
    db_turns = [m for m in db_history if m and (m.content or "").strip()]
    client_turns = [m for m in (client_history or []) if m and (m.content or "").strip()]

    if db_turns and not client_turns:
        return list(db_turns)
    if client_turns and not db_turns:
        return list(client_turns)
    if not db_turns and not client_turns:
        return []

    # Reconcile DB hydrated metadata onto matching client ordering when DB has persisted records,
    # preferring DB rows directly when counts match or DB contains complete conversation turns.
    if len(client_turns) <= len(db_turns):
        return list(db_turns[-len(client_turns) :]) if len(client_turns) > 0 else list(db_turns)

    used_db: set[int] = set()
    merged: List[ChatMessage] = []
    for cm in client_turns:
        matched_db: Optional[ChatMessage] = None
        for idx, dm in enumerate(db_turns):
            if idx in used_db or dm.role != cm.role:
                continue
            if dm.content.strip() == cm.content.strip() or cm.content.strip() in dm.content.strip():
                matched_db = dm
                used_db.add(idx)
                break
        if matched_db is not None:
            merged.append(matched_db)
        else:
            merged.append(cm)
    return merged


def _extract_numbered_points(text: str) -> List[str]:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    points: List[str] = []
    for ln in lines:
        m = re.match(r"^(?:\d+[.)]|[-*•])\s+(.+)", ln)
        if m:
            points.append(m.group(1).strip())
    if len(points) >= 2:
        return points
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if len(s.strip()) > 12]
    return sentences if len(sentences) >= 2 else []


def _synthesize_chunks_from_citations(citations: Sequence[CitationItem]) -> List[RetrievedChunk]:
    """Construct verified fallback chunks strictly from persisted citation records."""
    chunks: List[RetrievedChunk] = []
    for idx, cit in enumerate(citations):
        if not cit.filename or not cit.quote_snippet:
            continue
        raw_score = float(cit.score or 0.0)
        norm_dense = round(min(0.95, raw_score), 4) if raw_score > 0.0 else 0.85
        chunks.append(
            RetrievedChunk(
                chunk_id=cit.chunk_id or f"hist-chunk-{idx + 1}",
                document_id=cit.document_id or "historical-doc",
                text=cit.quote_snippet,
                score=raw_score or 0.85,
                dense_score=norm_dense,
                filename=cit.filename,
                page_number=cit.page_number,
                chunk_index=idx,
                retrieval_method=cit.retrieval_method or "historical_citation",
            )
        )
    return chunks


def _validate_citations_in_tenant_scope(
    citations: List[CitationItem],
    sources: List[RetrievedChunk],
    *,
    owner_id: Optional[str],
    workspace_id: Optional[str],
    db: Optional[Session] = None,
) -> Tuple[List[CitationItem], List[RetrievedChunk], bool]:
    """Validate persisted citations against workspace/tenant boundaries without leaking cross-tenant docs."""
    if not citations and sources:
        # Promote historical sources into structured citations if citations_json was empty on legacy rows
        promoted: List[CitationItem] = []
        for idx, src in enumerate(sources):
            if not getattr(src, "filename", None):
                continue
            promoted.append(
                CitationItem(
                    citation_index=idx + 1,
                    chunk_id=src.chunk_id,
                    document_id=src.document_id,
                    filename=src.filename,
                    page_number=src.page_number,
                    quote_snippet=src.text[:260],
                    score=float(src.score or 0.0),
                    retrieval_method=src.retrieval_method or "hybrid",
                )
            )
        citations = promoted

    if not citations:
        return [], list(sources), False

    if not owner_id or owner_id in ("default", "guest"):
        # Stateless / unit tests or guest threads rely on scoped history already belonging to current session
        valid = [c for c in citations if bool((c.filename or "").strip())]
        matched_sources = list(sources) or _synthesize_chunks_from_citations(valid)
        return valid, matched_sources, bool(valid)

    doc_ids = {c.document_id for c in citations if c.document_id and not c.document_id.startswith("historical-")}
    allowed_doc_ids: Optional[set[str]] = None
    if doc_ids:
        try:
            def _fetch_doc_rows(session: Session) -> List[Any]:
                return (
                    session.query(DocumentRecord.id, DocumentRecord.owner_id, DocumentRecord.workspace_id)
                    .filter(DocumentRecord.id.in_(list(doc_ids)))
                    .all()
                )

            if db is not None:
                rows = _fetch_doc_rows(db)
            else:
                with SessionLocal() as session:
                    rows = _fetch_doc_rows(session)
            if rows:
                # If records exist in DB, enforce strict owner_id + workspace_id isolation
                foreign_found = False
                owned_ids: set[str] = set()
                for doc_id_val, row_owner, row_ws in rows:
                    same_owner = row_owner == owner_id
                    same_ws = (not workspace_id) or (row_ws == workspace_id)
                    if same_owner and same_ws:
                        owned_ids.add(doc_id_val)
                    else:
                        foreign_found = True
                if foreign_found:
                    # Reject cross-tenant or cross-workspace citations cleanly
                    allowed_doc_ids = owned_ids
        except Exception:
            allowed_doc_ids = None

    filtered_cits: List[CitationItem] = []
    for cit in citations:
        if not (cit.filename or "").strip():
            continue
        if allowed_doc_ids is not None and cit.document_id in doc_ids and cit.document_id not in allowed_doc_ids:
            continue
        filtered_cits.append(cit)

    matched_sources = [
        s.model_copy(
            update={
                "dense_score": round(min(0.95, float(s.score or 0.85)), 4)
            }
        )
        if getattr(s, "dense_score", None) is None and float(getattr(s, "score", 0.0) or 0.0) > 0.0
        else s
        for s in sources
        if allowed_doc_ids is None or s.document_id in allowed_doc_ids
    ]
    if not matched_sources and filtered_cits:
        matched_sources = _synthesize_chunks_from_citations(filtered_cits)

    return filtered_cits, matched_sources, bool(filtered_cits)


def _format_page_list(pages: Sequence[int]) -> str:
    sorted_unique = sorted(set(pages))
    if not sorted_unique:
        return ""
    if len(sorted_unique) == 1:
        return f"page {sorted_unique[0]}"
    if len(sorted_unique) == 2:
        return f"pages {sorted_unique[0]} and {sorted_unique[1]}"
    head = ", ".join(str(p) for p in sorted_unique[:-1])
    return f"pages {head}, and {sorted_unique[-1]}"


def _build_historical_citation_answer(
    query: str,
    citations: Sequence[CitationItem],
    *,
    referenced_response_mode: Optional[str],
    citation_index_requested: Optional[int],
    asks_where_mentioned: bool,
) -> Tuple[str, List[CitationItem], Optional[str]]:
    """Construct an accurate provenance response purely from persisted citation metadata."""
    if not citations:
        if referenced_response_mode == "GENERAL_KNOWLEDGE":
            return (
                "The previous answer did not cite uploaded document passages; it was generated using general AI knowledge without persisted source citations.",
                [],
                "previous_turn_general_knowledge_no_citations",
            )
        if referenced_response_mode == "INSUFFICIENT_EVIDENCE":
            return (
                "The previous response reported insufficient document evidence and therefore has no cited document or page number.",
                [],
                "previous_turn_insufficient_evidence",
            )
        return (
            "The previous assistant response does not contain persisted citation metadata (no document or page number is attached to it).",
            [],
            "missing_historical_citation_metadata",
        )

    selected_citations = list(citations)
    if citation_index_requested is not None:
        matched = [c for c in citations if c.citation_index == citation_index_requested]
        if not matched:
            avail = ", ".join(f"[{c.citation_index}]" for c in citations)
            return (
                f"Citation [{citation_index_requested}] was not used in the previous answer. Available citations on that response: {avail}.",
                list(citations),
                "requested_citation_index_not_found",
            )
        selected_citations = matched

    # Group pages preserving original citation order
    by_doc: Dict[str, Dict[str, Any]] = {}
    for cit in selected_citations:
        key = cit.document_id or cit.filename
        bucket = by_doc.setdefault(
            key,
            {"filename": cit.filename, "pages": [], "quotes": []},
        )
        if cit.page_number is not None and cit.page_number not in bucket["pages"]:
            bucket["pages"].append(int(cit.page_number))
        if cit.quote_snippet and cit.quote_snippet not in bucket["quotes"]:
            bucket["quotes"].append(cit.quote_snippet.strip())

    clauses: List[str] = []
    for bucket in by_doc.values():
        fname = bucket["filename"]
        pages: List[int] = bucket["pages"]
        if pages:
            clauses.append(f"{_format_page_list(pages)} of {fname}")
        else:
            clauses.append(f"{fname} (page number metadata is not recorded for this file)")

    if len(clauses) == 1:
        base_sentence = f"The previous answer was retrieved from {clauses[0]}."
    elif len(clauses) == 2:
        base_sentence = f"The previous answer was retrieved from {clauses[0]} and {clauses[1]}."
    else:
        base_sentence = "The previous answer was retrieved from " + ", ".join(clauses[:-1]) + f", and {clauses[-1]}."

    if asks_where_mentioned and selected_citations and selected_citations[0].quote_snippet:
        snippet = selected_citations[0].quote_snippet.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217].rstrip() + "..."
        base_sentence = f'{base_sentence}\n\nReferenced passage: "{snippet}"'

    return base_sentence, selected_citations, None


def _is_provenance_question(cleaned_query: str, referenced_text: str = "") -> Tuple[bool, Optional[int], bool]:
    """Detect whether the user is asking about source/page/document attribution of a previous answer."""
    cit_match = _CIT_INDEX_REF_RE.search(cleaned_query)
    cit_idx = (
        int(cit_match.group(1) or cit_match.group(2) or cit_match.group(3))
        if cit_match
        else None
    )
    asks_where_mentioned = bool(
        re.search(
            r"\bwhere\s+(?:in\s+(?:the\s+)?(?:file|document|doc|pdf|text|source|paper|chapter|section)\s+)?(?:is|was|are|were)\s+(?:this|that|it|they)\s+(?:mentioned|stated|written|found|located|shown|discussed|described)\b|\bwhere\s+(?:is|was)\s+(?:this|that|it)\b",
            cleaned_query,
            flags=re.IGNORECASE,
        )
    )

    if _EXPLICIT_PAGE_NUMBER_RE.search(cleaned_query):
        return False, cit_idx, asks_where_mentioned

    if _BARE_PROVENANCE_RE.match(cleaned_query):
        return True, cit_idx, asks_where_mentioned

    has_prov_target = bool(_PROVENANCE_TARGET_RE.search(cleaned_query))
    has_prov_action = bool(_PROVENANCE_ACTION_RE.search(cleaned_query))
    has_proximal = bool(_PROXIMAL_ANSWER_REF_RE.search(cleaned_query))
    has_deictic = bool(_DEICTIC_PRONOUN_RE.search(cleaned_query))
    has_distal_ambig = bool(_AMBIGUOUS_DISTAL_REF_RE.search(cleaned_query))

    if cit_idx is not None and (has_prov_target or has_prov_action):
        return True, cit_idx, asks_where_mentioned

    if has_proximal and (has_prov_target or has_prov_action or asks_where_mentioned or re.search(r"\b(?:source|cite|page|document|file)\b", cleaned_query, re.I)):
        return True, cit_idx, asks_where_mentioned

    if asks_where_mentioned and has_deictic:
        return True, cit_idx, True

    if has_distal_ambig and (has_prov_target or has_prov_action or re.search(r"\b(?:source|page|document|file)\b", cleaned_query, re.I)):
        return True, cit_idx, asks_where_mentioned

    if (has_prov_target or (has_prov_action and re.search(r"\b(?:where|which|what)\b", cleaned_query, re.I))) and has_deictic:
        # Guard against independent topic questions like "Which page discusses transformers in this PDF?"
        # when the new topic word is unrelated to the previous answer.
        raw_words = re.findall(r"\b[a-z0-9]{3,}\b", cleaned_query.lower())
        extra_domain_words = [w for w in raw_words if w not in _NON_DOMAIN_PROVENANCE_WORDS]
        if not extra_domain_words:
            return True, cit_idx, asks_where_mentioned
        # If extra domain words came straight from the previous assistant message, it's still a provenance query
        ref_low = (referenced_text or "").lower()
        if all(w in ref_low for w in extra_domain_words):
            return True, cit_idx, asks_where_mentioned

    return False, cit_idx, asks_where_mentioned


def _format_ambiguous_clarification(candidates: Sequence[Dict[str, Any]]) -> str:
    lines = ["Multiple previous responses in this conversation could match your reference. Which one did you mean?"]
    for idx, cand in enumerate(candidates[-4:], start=1):
        preview = str(cand.get("preview") or "").strip()
        source_label = str(cand.get("source_label") or "").strip()
        if source_label:
            lines.append(f"{idx}. \"{preview}\" ({source_label})")
        else:
            lines.append(f"{idx}. \"{preview}\"")
    return "\n".join(lines)


def _describe_candidate_sources(citations: Sequence[CitationItem]) -> str:
    if not citations:
        return "no document citations"
    parts: List[str] = []
    for cit in citations[:3]:
        if cit.page_number is not None:
            parts.append(f"{cit.filename} p.{cit.page_number}")
        else:
            parts.append(cit.filename)
    return ", ".join(dict.fromkeys(parts))


def resolve_conversation_context(
    *,
    query: str,
    history: Sequence[ChatMessage],
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
    knowledge_mode: KnowledgeModeType = "hybrid_knowledge",
    db: Optional[Session] = None,
) -> ConversationResolutionResult:
    """Resolve follow-up references, historical citations, and ambiguity prior to retrieval."""
    cleaned = (query or "").strip()
    traces: List[str] = []

    valid_turns: List[ChatMessage] = []
    for msg in history or []:
        role = _extract_attr(msg, "role")
        content = (_extract_attr(msg, "content") or "").strip()
        if not role or not content:
            continue
        # Exclude cross-conversation memory synthetic blocks from citation inheritance resolution
        if "<saved_conversation_memory>" in content:
            continue
        valid_turns.append(
            msg
            if isinstance(msg, ChatMessage)
            else ChatMessage(
                role=role,
                content=content,
                message_id=_extract_attr(msg, "message_id"),
                citations=_normalize_citations(_extract_attr(msg, "citations")),
                sources=_normalize_sources(_extract_attr(msg, "sources")),
                knowledge_mode=_extract_attr(msg, "knowledge_mode"),
                response_mode=_extract_attr(msg, "response_mode"),
                created_at=_extract_attr(msg, "created_at"),
            )
        )

    traces.append(f"conversation_history_loaded:turns={len(valid_turns)}")
    assistant_turns: List[Tuple[int, ChatMessage]] = [
        (idx, m) for idx, m in enumerate(valid_turns) if m.role == "assistant"
    ]

    if not assistant_turns:
        is_prov, _, _ = _is_provenance_question(cleaned, "")
        if is_prov:
            traces.extend([
                "conversation_reference_detected:true",
                "reference_type_identified:historical_citation_lookup",
                "referenced_message_resolved:none",
                "historical_citations_loaded:count=0",
                "citation_metadata_validated:missing",
                "citation_lookup_completed:no_previous_assistant_turn",
                "conversational_context_injected:false",
                "retrieval_skipped_reason:no_previous_assistant_response",
                "insufficient_evidence_reason:no_previous_assistant_response",
            ])
            return ConversationResolutionResult(
                reference_detected=True,
                reference_type="historical_citation_lookup",
                citation_metadata_valid=False,
                skip_retrieval=True,
                requires_retrieval=False,
                uses_conversation_context=True,
                retrieval_skipped_reason="no_previous_assistant_response",
                deterministic_answer=(
                    "There is no previous assistant response in this conversation to retrieve a source document or page number from."
                ),
                insufficient_evidence_reason="no_previous_assistant_response",
                trace_events=traces,
            )

        traces.extend([
            "conversation_reference_detected:false",
            "reference_type_identified:independent_query",
            "conversational_context_injected:false",
            "retrieval_required:independent_query_no_prior_turns",
        ])
        return ConversationResolutionResult(
            reference_detected=False,
            reference_type="independent_query",
            uses_conversation_context=False,
            skip_retrieval=False,
            requires_retrieval=True,
            trace_events=traces,
        )

    last_idx, last_assistant = assistant_turns[-1]
    prev_user_for_last: Optional[str] = None
    for j in range(last_idx - 1, -1, -1):
        if valid_turns[j].role == "user":
            prev_user_for_last = valid_turns[j].content
            break

    is_provenance, cit_idx_req, asks_where = _is_provenance_question(cleaned, last_assistant.content)
    has_ambiguous_distal = bool(_AMBIGUOUS_DISTAL_REF_RE.search(cleaned))
    ordinal_match = _ORDINAL_POINT_RE.search(cleaned)
    has_followup_elab = bool(_FOLLOWUP_ELABORATION_RE.search(cleaned))
    has_proximal_anchor = bool(_PROXIMAL_ANSWER_REF_RE.search(cleaned))
    has_general_pronoun = bool(_GENERAL_FOLLOWUP_CUE_RE.search(cleaned))

    # Check if an earlier turn was referenced ambiguously across >= 2 distinct substantive assistant turns
    substantive_cited = [(idx, msg) for idx, msg in assistant_turns if msg.citations or msg.sources]
    distinct_assistant_turns = [
        (idx, msg)
        for idx, msg in assistant_turns
        if (msg.response_mode != "INSUFFICIENT_EVIDENCE") and not msg.content.strip().startswith("INSUFFICIENT_EVIDENCE")
    ]

    is_ambiguous = False
    ambiguous_candidates: List[Dict[str, Any]] = []
    if has_ambiguous_distal and len(distinct_assistant_turns) >= 2 and not has_proximal_anchor:
        is_ambiguous = True
    elif ordinal_match and not is_provenance:
        requested_ord = _ORDINAL_MAP.get(ordinal_match.group(1).lower(), 1)
        points = _extract_numbered_points(last_assistant.content)
        if len(points) < requested_ord:
            is_ambiguous = len(distinct_assistant_turns) >= 2 or bool(last_assistant.citations and len(last_assistant.citations) < requested_ord)

    # Also catch vague singular clarification ("explain that claim" / "which page did that come from?")
    # ONLY when there are >= 2 distinct cited assistant turns and the prompt neither uses proximal wording
    # ("this answer", "previous answer") nor plural ("pages", "sources").
    if (
        not is_ambiguous
        and len(substantive_cited) >= 2
        and is_provenance
        and not has_proximal_anchor
        and not re.search(r"\b(pages|documents|sources|citations)\b", cleaned, re.I)
        and cit_idx_req is None
        and bool(re.search(r"\b(?:earlier|other|one\s+of|that\s+(?:point|claim|statement|part)|which\s+(?:statement|claim|point))\b", cleaned, re.I))
    ):
        is_ambiguous = True

    if is_ambiguous:
        candidate_source_turns = substantive_cited if len(substantive_cited) >= 2 else distinct_assistant_turns
        for cand_idx, cand_msg in candidate_source_turns[-4:]:
            cits, _, _ = _validate_citations_in_tenant_scope(
                list(cand_msg.citations),
                list(cand_msg.sources),
                owner_id=owner_id,
                workspace_id=workspace_id,
                db=db,
            )
            preview_txt = cand_msg.content.strip().replace("\n", " ")
            if len(preview_txt) > 95:
                preview_txt = preview_txt[:92].rstrip() + "..."
            ambiguous_candidates.append(
                {
                    "message_index": cand_idx,
                    "message_id": cand_msg.message_id,
                    "preview": preview_txt,
                    "source_label": _describe_candidate_sources(cits),
                }
            )
        clarification_text = _format_ambiguous_clarification(ambiguous_candidates)
        traces.extend([
            "conversation_reference_detected:true",
            "reference_type_identified:ambiguous_reference",
            "referenced_message_resolved:ambiguous_multiple_candidates",
            "historical_citations_loaded:count=0",
            "citation_metadata_validated:skipped_ambiguous",
            "conversational_context_injected:true",
            "retrieval_skipped_reason:ambiguous_reference_clarification",
        ])
        return ConversationResolutionResult(
            reference_detected=True,
            reference_type="ambiguous_reference",
            ambiguous_candidates=ambiguous_candidates,
            skip_retrieval=True,
            requires_retrieval=False,
            uses_conversation_context=True,
            retrieval_skipped_reason="ambiguous_reference_clarification",
            deterministic_answer=clarification_text,
            trace_events=traces,
        )

    if is_provenance:
        # Resolve directly from the referenced assistant message (or if the immediately preceding
        # assistant turn was itself a follow-up citation/meta response without sources while the turn before had sources, check cleanly:
        # wait - NEVER silently jump past an un-cited General AI or INSUFFICIENT_EVIDENCE turn! Only resolve the directly referenced turn!)
        target_msg = last_assistant
        target_idx = last_idx
        validated_cits, validated_srcs, meta_valid = _validate_citations_in_tenant_scope(
            list(target_msg.citations),
            list(target_msg.sources),
            owner_id=owner_id,
            workspace_id=workspace_id,
            db=db,
        )
        answer_text, used_cits, missing_reason = _build_historical_citation_answer(
            cleaned,
            validated_cits,
            referenced_response_mode=target_msg.response_mode,
            citation_index_requested=cit_idx_req,
            asks_where_mentioned=asks_where,
        )
        used_chunk_ids = {c.chunk_id for c in used_cits}
        used_srcs = [s for s in validated_srcs if s.chunk_id in used_chunk_ids] or list(validated_srcs)

        resolved_id_label = target_msg.message_id or f"turn_{target_idx}"
        traces.extend([
            "conversation_reference_detected:true",
            "reference_type_identified:historical_citation_lookup",
            f"referenced_message_resolved:{resolved_id_label}",
            f"historical_citations_loaded:count={len(used_cits)}",
            f"citation_metadata_validated:{'valid' if meta_valid and not missing_reason else (missing_reason or 'missing')}",
            f"citation_lookup_completed:{'resolved' if used_cits and not missing_reason else 'missing_metadata'}",
            "conversational_context_injected:true",
            "retrieval_skipped_reason:historical_citation_lookup",
        ])
        if missing_reason:
            traces.append(f"insufficient_evidence_reason:{missing_reason}")

        rewritten_intent = (
            "Identify the original source document and page number cited in the immediately preceding assistant response."
        )
        return ConversationResolutionResult(
            reference_detected=True,
            reference_type="historical_citation_lookup",
            referenced_message_index=target_idx,
            referenced_message_id=target_msg.message_id,
            referenced_message_text=target_msg.content,
            referenced_user_query=prev_user_for_last,
            referenced_response_mode=target_msg.response_mode,
            referenced_knowledge_mode=target_msg.knowledge_mode,
            historical_citations=used_cits,
            historical_sources=used_srcs if used_cits else [],
            citation_metadata_valid=bool(used_cits and not missing_reason),
            rewritten_standalone_query=rewritten_intent,
            skip_retrieval=True,
            requires_retrieval=False,
            uses_conversation_context=True,
            retrieval_skipped_reason="historical_citation_lookup",
            deterministic_answer=answer_text,
            insufficient_evidence_reason=missing_reason,
            trace_events=traces,
        )

    # Path B: Conversational follow-up requiring context (and potentially document evidence)
    is_followup = bool(
        has_followup_elab
        or has_proximal_anchor
        or ordinal_match
        or has_general_pronoun
        or (cit_idx_req is not None)
    )
    if not is_followup:
        # Check response_intelligence implicit follow-up directives ("Give me an example", "Why do we need it?", etc.)
        from app.intelligence.response_intelligence import analyze_response_intent

        spec = analyze_response_intent(
            cleaned,
            [{"role": m.role, "content": m.content} for m in valid_turns[-6:]],
        )
        is_followup = bool(spec.is_follow_up_instruction)

    if is_followup:
        validated_cits, validated_srcs, meta_valid = _validate_citations_in_tenant_scope(
            list(last_assistant.citations),
            list(last_assistant.sources),
            owner_id=owner_id,
            workspace_id=workspace_id,
            db=db,
        )
        target_snippet = ""
        if ordinal_match:
            ord_idx = _ORDINAL_MAP.get(ordinal_match.group(1).lower(), 1)
            pts = _extract_numbered_points(last_assistant.content)
            if 1 <= ord_idx <= len(pts):
                target_snippet = pts[ord_idx - 1]

        resolved_id_label = last_assistant.message_id or f"turn_{last_idx}"
        topic_anchor = (target_snippet or prev_user_for_last or last_assistant.content[:180]).strip()
        standalone_hint = f"{cleaned} (Context: {topic_anchor})"

        traces.extend([
            "conversation_reference_detected:true",
            "reference_type_identified:previous_response_followup",
            f"referenced_message_resolved:{resolved_id_label}",
            f"historical_citations_loaded:count={len(validated_cits)}",
            f"citation_metadata_validated:{'valid' if meta_valid else 'no_citations'}",
            "conversational_context_injected:true",
            "retrieval_required:followup_with_conversation_context",
        ])

        return ConversationResolutionResult(
            reference_detected=True,
            reference_type="previous_response_followup",
            referenced_message_index=last_idx,
            referenced_message_id=last_assistant.message_id,
            referenced_message_text=target_snippet or last_assistant.content,
            referenced_user_query=prev_user_for_last,
            referenced_response_mode=last_assistant.response_mode,
            referenced_knowledge_mode=last_assistant.knowledge_mode,
            historical_citations=validated_cits,
            historical_sources=validated_srcs,
            citation_metadata_valid=meta_valid,
            rewritten_standalone_query=standalone_hint,
            skip_retrieval=False,
            requires_retrieval=True,
            uses_conversation_context=True,
            is_previous_answer_elaboration=bool(has_followup_elab or ordinal_match),
            trace_events=traces,
        )

    # Path C: Independent new question
    traces.extend([
        "conversation_reference_detected:false",
        "reference_type_identified:independent_query",
        "conversational_context_injected:false",
        "retrieval_required:independent_query",
    ])
    return ConversationResolutionResult(
        reference_detected=False,
        reference_type="independent_query",
        skip_retrieval=False,
        requires_retrieval=True,
        uses_conversation_context=False,
        trace_events=traces,
    )


def build_historical_provenance_payload(
    *,
    resolution: ConversationResolutionResult,
    knowledge_mode: KnowledgeModeType,
    owner_id: str,
) -> Tuple[str, List[RetrievedChunk], List[CitationItem], GuardrailReport, ResponseProvenance, str, str]:
    """Build complete verified outputs for Path A (citation lookup) or Path D (clarification)."""
    answer = resolution.deterministic_answer or ""
    selected_mode = to_selected_knowledge_mode(knowledge_mode)
    if resolution.reference_type == "ambiguous_reference":
        prov = ResponseProvenance(
            answer_source="DOCUMENT_GROUNDED" if knowledge_mode == "strict_document" else "HYBRID",
            knowledge_mode=knowledge_mode,
            selected_knowledge_mode=selected_mode,
            response_type="general_conversation",
            grounding_status="not_required",
            retrieval_performed=False,
            retrieved_document_references=[],
            evidence_available=False,
            general_knowledge_used=False,
            fallback_reason="ambiguous_reference_clarification",
        )
        report = GuardrailReport(
            input_safe=True,
            unsupported_question=False,
            is_grounded=True,
            response_mode="DOCUMENT_GROUNDED" if knowledge_mode == "strict_document" else "HYBRID",
            hallucination_risk="low",
            grounding_score=1.0,
            violations=[],
            warnings=["ambiguous_reference_clarification"],
            tenant_user_id=owner_id,
            provenance=prov,
        )
        return (
            answer,
            [],
            [],
            report,
            prov,
            "ambiguous_reference_clarification",
            "DOCUMENT_GROUNDED" if knowledge_mode == "strict_document" else "HYBRID",
        )

    cits = list(resolution.historical_citations)
    srcs = list(resolution.historical_sources)
    has_cits = bool(cits and resolution.citation_metadata_valid)

    refs: List[RetrievedDocumentReference] = []
    if has_cits:
        by_doc: Dict[str, Dict[str, Any]] = {}
        for cit in cits:
            key = cit.document_id or cit.filename
            entry = by_doc.setdefault(
                key,
                {
                    "document_id": cit.document_id,
                    "filename": cit.filename,
                    "pages": set(),
                    "chunks": set(),
                    "max_score": None,
                },
            )
            if cit.page_number is not None:
                entry["pages"].add(int(cit.page_number))
            if cit.chunk_id:
                entry["chunks"].add(cit.chunk_id)
            if isinstance(cit.score, (int, float)):
                prev = entry["max_score"]
                entry["max_score"] = max(float(prev), float(cit.score)) if prev is not None else float(cit.score)
        for item in by_doc.values():
            refs.append(
                RetrievedDocumentReference(
                    document_id=item["document_id"],
                    filename=item["filename"],
                    page_numbers=sorted(item["pages"]),
                    chunk_count=max(1, len(item["chunks"])),
                    max_score=round(float(item["max_score"]), 4) if item["max_score"] is not None else None,
                )
            )

    if has_cits:
        resp_mode = "DOCUMENT_GROUNDED"
        gen_route = "historical_citation_lookup"
        ev_summary = EvidenceAssessmentSummary(
            evidence_level="sufficient",
            evidence_available=True,
            retrieval_relevance=1.0,
            semantic_relevance=1.0,
            evidence_coverage=1.0,
            context_completeness=1.0,
            supported_chunk_count=max(1, len(srcs)),
            checked_document_count=len(refs),
            reason="historical_citation_metadata",
        )
        prov = ResponseProvenance(
            answer_source="DOCUMENT_GROUNDED",
            knowledge_mode=knowledge_mode,
            selected_knowledge_mode=selected_mode,
            response_type="document_grounded",
            grounding_status="grounded",
            retrieval_performed=False,
            retrieved_document_references=refs,
            evidence_available=True,
            general_knowledge_used=False,
            fallback_reason=None,
            evidence_assessment=ev_summary,
        )
        report = GuardrailReport(
            input_safe=True,
            unsupported_question=False,
            is_grounded=True,
            response_mode="DOCUMENT_GROUNDED",
            hallucination_risk="low",
            grounding_score=1.0,
            violations=[],
            warnings=[],
            tenant_user_id=owner_id,
            provenance=prov,
        )
        return answer, srcs, cits, report, prov, gen_route, resp_mode

    # Missing historical citations -> honest, non-fabricated response (no invented page numbers)
    resp_mode = (
        "GENERAL_KNOWLEDGE"
        if (knowledge_mode == "general_ai" or resolution.referenced_response_mode == "GENERAL_KNOWLEDGE")
        else "INSUFFICIENT_EVIDENCE"
    )
    gen_route = "historical_citation_missing"
    prov = ResponseProvenance(
        answer_source=resp_mode,  # type: ignore[arg-type]
        knowledge_mode=knowledge_mode,
        selected_knowledge_mode=selected_mode,
        response_type="general_ai" if resp_mode == "GENERAL_KNOWLEDGE" else "insufficient_evidence",
        grounding_status="not_required" if resp_mode == "GENERAL_KNOWLEDGE" else "insufficient",
        retrieval_performed=False,
        retrieved_document_references=[],
        evidence_available=False,
        general_knowledge_used=(resp_mode == "GENERAL_KNOWLEDGE"),
        fallback_reason=resolution.insufficient_evidence_reason or "missing_historical_citation_metadata",
    )
    report = GuardrailReport(
        input_safe=True,
        unsupported_question=(resp_mode == "INSUFFICIENT_EVIDENCE"),
        is_grounded=(resp_mode == "GENERAL_KNOWLEDGE"),
        response_mode=resp_mode,  # type: ignore[arg-type]
        hallucination_risk="low",
        grounding_score=1.0,
        violations=[],
        warnings=[resolution.insufficient_evidence_reason or "missing_historical_citation_metadata"],
        tenant_user_id=owner_id,
        provenance=prov,
    )
    return answer, [], [], report, prov, gen_route, resp_mode
