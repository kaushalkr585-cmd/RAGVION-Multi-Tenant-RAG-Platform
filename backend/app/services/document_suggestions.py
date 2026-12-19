"""Evidence-Grounded Document Suggestion Generation, Answerability Validation & Provenance Caching.

Generates 3-5 prompt suggestions strictly anchored in actual extracted document chunks,
validates answerability (including every component of multi-document comparisons) before
surfacing suggestions to users, and preserves chunk/document provenance for consistent retrieval.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import re
from threading import Lock
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.db.models import DocumentChunkRecord, DocumentRecord, Workspace
from app.generation.groq_client import GroqLLMClient
from app.guardrails.input_guard import InputGuardrail
from app.schemas.document import (
    GroundedSuggestionItem,
    SuggestionEvidenceRef,
    TextChunk,
)

logger = get_logger(__name__)

_CACHE_LOCK = Lock()
_MAX_CACHE_ENTRIES = 256
_CACHE_TTL_SECONDS = 3600.0
# Keyed by "<scope_prefix>|<fingerprint>" -> (expires_at_monotonic, grounded_items)
_SUGGESTION_CACHE: OrderedDict[str, Tuple[float, List[GroundedSuggestionItem]]] = OrderedDict()

_MAX_DOCS_IN_PROMPT = 8
_MAX_CHUNKS_PER_DOC_CONTEXT = 12
_MAX_TOTAL_EXCERPT_CHARS = 5600
_SUGGESTION_SCHEMA_VERSION = "v2-evidence"

_SUGGESTION_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "between", "both", "by",
        "can", "compare", "compared", "comparing", "comparison", "contrast",
        "could", "describe", "did", "differ", "difference", "differences", "do",
        "does", "document", "documents", "each", "either", "explain", "file",
        "files", "for", "from", "how", "identified", "identify", "in", "into",
        "is", "it", "its", "key", "main", "of", "on", "or", "other", "our",
        "paper", "papers", "provide", "provided", "relate", "reported", "rule",
        "rules", "say", "section", "should", "specific", "state", "summarize",
        "than", "that", "the", "their", "these", "they", "this", "those", "to",
        "uploaded", "versus", "vs", "what", "when", "where", "which", "while",
        "who", "why", "with", "within", "without", "would",
    }
)

_COMPARISON_CUE_PATTERN = re.compile(
    r"\b(?:compare[sd]?|comparison|versus|vs\.?|difference\s+between|differ(?:s|ence)?\s+from|contrast(?:ing)?)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ChunkSnippet:
    """Actual extracted chunk snippet with provenance metadata."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page_number: Optional[int]
    section: Optional[str]
    text: str


@dataclass(frozen=True)
class DocumentContextInput:
    """Normalized metadata and extracted chunks for one active indexed file."""

    document_id: str
    filename: str
    file_type: str
    chunk_count: int
    chunking_strategy: str
    sha256_hash: str = ""
    total_pages: Optional[int] = None
    updated_at: str = ""
    headings: List[str] = field(default_factory=list)
    excerpts: List[Tuple[Optional[int], str]] = field(default_factory=list)
    chunks: List[ChunkSnippet] = field(default_factory=list)


@dataclass(frozen=True)
class DocumentSuggestionsResult:
    """Result returned by evidence-grounded document suggestion generator."""

    state: Literal["empty", "ready", "error"]
    fingerprint: str
    document_count: int
    suggestions: List[str]
    grounded_suggestions: List[GroundedSuggestionItem] = field(default_factory=list)
    cached: bool = False
    error: Optional[str] = None


def clear_suggestion_cache() -> None:
    """Clear all cached document suggestion sets (primarily for test isolation)."""
    with _CACHE_LOCK:
        _SUGGESTION_CACHE.clear()


def invalidate_suggestion_cache_for_scope(scope_prefix: str) -> None:
    """Remove cached suggestion entries belonging to a specific user/workspace or guest scope."""
    prefix = f"{scope_prefix}|"
    with _CACHE_LOCK:
        stale = [k for k in _SUGGESTION_CACHE.keys() if k.startswith(prefix)]
        for key in stale:
            _SUGGESTION_CACHE.pop(key, None)


def _get_cached_suggestions(cache_key: str) -> Optional[List[GroundedSuggestionItem]]:
    now = time.monotonic()
    with _CACHE_LOCK:
        item = _SUGGESTION_CACHE.get(cache_key)
        if not item:
            return None
        expires_at, grounded = item
        if expires_at <= now:
            _SUGGESTION_CACHE.pop(cache_key, None)
            return None
        _SUGGESTION_CACHE.move_to_end(cache_key)
        return [g.model_copy(deep=True) for g in grounded]


def _set_cached_suggestions(cache_key: str, grounded: Sequence[GroundedSuggestionItem]) -> None:
    if not grounded:
        return
    expires_at = time.monotonic() + _CACHE_TTL_SECONDS
    with _CACHE_LOCK:
        _SUGGESTION_CACHE[cache_key] = (
            expires_at,
            [g.model_copy(deep=True) for g in grounded],
        )
        _SUGGESTION_CACHE.move_to_end(cache_key)
        while len(_SUGGESTION_CACHE) > _MAX_CACHE_ENTRIES:
            _SUGGESTION_CACHE.popitem(last=False)


def compute_collection_fingerprint(
    scope_prefix: str,
    contexts: Sequence[DocumentContextInput],
    count: int,
) -> str:
    """Build a deterministic SHA-256 fingerprint for an active document set."""
    ordered = sorted(contexts, key=lambda item: item.document_id)
    payload = {
        "v": _SUGGESTION_SCHEMA_VERSION,
        "scope": scope_prefix,
        "count": count,
        "docs": [
            {
                "id": item.document_id,
                "filename": item.filename,
                "sha256": item.sha256_hash,
                "chunks": item.chunk_count,
                "strategy": item.chunking_strategy,
                "updated_at": item.updated_at,
            }
            for item in ordered
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def _chunk_information_score(text: str, meta: Dict[str, Any], idx: int, total: int) -> float:
    """Score extracted chunks by factual density (numbers, policy/spec cues, headings, position)."""
    score = 0.0
    if idx == 0 or idx == total - 1:
        score += 1.5
    if (meta or {}).get("breadcrumb"):
        score += 1.0
    nums = re.findall(r"\b\d+(?:[.,-]\d+)?%?\b", text)
    score += min(3.0, len(nums) * 0.7)
    if re.search(
        r"\b(?:days?|weeks?|months?|years?|hours?|minutes?|sla|retention|policy|timeline|latency|recall|precision|plan|tier|limit|maximum|minimum)\b",
        text,
        flags=re.IGNORECASE,
    ):
        score += 1.5
    if 80 <= len(text) <= 900:
        score += 0.5
    return score


def _collect_doc_chunks_and_headings(
    document_id: str,
    filename: str,
    raw_chunks: Sequence[Tuple[str, int, Optional[int], str, Dict[str, Any]]],
    per_doc_char_budget: int,
) -> Tuple[List[str], List[Tuple[Optional[int], str]], List[ChunkSnippet]]:
    """Collect distinct headings and high-signal extracted chunks with exact IDs & text."""
    headings: List[str] = []
    seen_headings: Set[str] = set()
    cleaned_entries: List[Tuple[str, int, Optional[int], Optional[str], str, float]] = []
    total = len(raw_chunks)

    for pos, (chunk_id, chunk_index, page_num, raw_text, meta) in enumerate(raw_chunks):
        crumb_raw = str((meta or {}).get("breadcrumb") or "").strip()
        section: Optional[str] = None
        if crumb_raw:
            clean_crumb, _ = InputGuardrail.sanitize_context_text(crumb_raw)
            section = clean_crumb or None
            if clean_crumb and clean_crumb not in seen_headings and len(headings) < 8:
                headings.append(clean_crumb)
                seen_headings.add(clean_crumb)

        clean_text, _ = InputGuardrail.sanitize_context_text((raw_text or "").strip())
        normalized = re.sub(r"\s+", " ", clean_text).strip()
        if not normalized:
            continue
        sig_score = _chunk_information_score(normalized, meta or {}, pos, total)
        cleaned_entries.append((chunk_id, chunk_index, page_num, section, normalized, sig_score))

    if not cleaned_entries:
        return headings, [], []

    # Select balanced positional coverage + highest factual-density chunks
    picked_positions: Set[int] = set()
    if len(cleaned_entries) <= _MAX_CHUNKS_PER_DOC_CONTEXT:
        picked_positions = set(range(len(cleaned_entries)))
    else:
        for anchor in (0, len(cleaned_entries) // 2, len(cleaned_entries) - 1):
            picked_positions.add(anchor)
        ranked = sorted(
            range(len(cleaned_entries)),
            key=lambda i: cleaned_entries[i][5],
            reverse=True,
        )
        for i in ranked:
            if len(picked_positions) >= _MAX_CHUNKS_PER_DOC_CONTEXT:
                break
            picked_positions.add(i)

    ordered_picks = sorted(picked_positions)
    per_chunk_limit = max(240, min(520, per_doc_char_budget // max(1, min(len(ordered_picks), 4))))

    excerpts: List[Tuple[Optional[int], str]] = []
    snippets: List[ChunkSnippet] = []
    used_prompt_chars = 0

    for i in ordered_picks:
        chunk_id, chunk_index, page_num, section, text, _ = cleaned_entries[i]
        excerpt_text = text[:per_chunk_limit].rstrip()
        if len(text) > per_chunk_limit:
            excerpt_text = f"{excerpt_text}..."
        snippets.append(
            ChunkSnippet(
                chunk_id=chunk_id,
                document_id=document_id,
                filename=filename,
                chunk_index=chunk_index,
                page_number=page_num,
                section=section,
                text=text[:900],
            )
        )
        if used_prompt_chars < per_doc_char_budget:
            excerpts.append((page_num, excerpt_text))
            used_prompt_chars += len(excerpt_text)

    return headings, excerpts, snippets


def extract_authenticated_document_contexts(
    db: Session,
    owner_id: str,
    workspace_id: str,
    document_ids: Optional[Sequence[str]] = None,
) -> List[DocumentContextInput]:
    """Load completed, tenant-scoped documents and extracted chunks from SQL."""
    ws = (
        db.query(Workspace)
        .filter(
            Workspace.id == workspace_id,
            Workspace.owner_id == owner_id,
            Workspace.is_deleted.is_(False),
        )
        .first()
    )
    if not ws:
        return []

    if document_ids is not None and len(document_ids) == 0:
        return []

    query = db.query(DocumentRecord).filter(
        DocumentRecord.owner_id == owner_id,
        DocumentRecord.workspace_id == ws.id,
        DocumentRecord.is_deleted.is_(False),
        DocumentRecord.status == "completed",
    )
    if document_ids:
        query = query.filter(DocumentRecord.id.in_(list(document_ids)))

    doc_rows = query.order_by(DocumentRecord.created_at.desc()).all()
    if not doc_rows:
        return []

    selected_docs = doc_rows[:_MAX_DOCS_IN_PROMPT]
    selected_ids = [row.id for row in selected_docs]

    chunk_rows = (
        db.query(
            DocumentChunkRecord.id,
            DocumentChunkRecord.document_id,
            DocumentChunkRecord.chunk_index,
            DocumentChunkRecord.page_number,
            DocumentChunkRecord.text,
            DocumentChunkRecord.metadata_json,
        )
        .filter(
            DocumentChunkRecord.owner_id == owner_id,
            DocumentChunkRecord.workspace_id == ws.id,
            DocumentChunkRecord.document_id.in_(selected_ids),
        )
        .order_by(DocumentChunkRecord.document_id.asc(), DocumentChunkRecord.chunk_index.asc())
        .all()
    )

    chunks_by_doc: Dict[str, List[Tuple[str, int, Optional[int], str, Dict[str, Any]]]] = {}
    for chunk_id, doc_id, chunk_index, page_number, text, meta in chunk_rows:
        chunks_by_doc.setdefault(doc_id, []).append(
            (chunk_id, chunk_index, page_number, text, meta or {})
        )

    per_doc_budget = max(480, _MAX_TOTAL_EXCERPT_CHARS // max(1, len(selected_docs)))
    contexts: List[DocumentContextInput] = []
    for idx, row in enumerate(doc_rows):
        headings: List[str] = []
        excerpts: List[Tuple[Optional[int], str]] = []
        snippets: List[ChunkSnippet] = []
        if idx < _MAX_DOCS_IN_PROMPT:
            doc_chunks = chunks_by_doc.get(row.id, [])
            headings, excerpts, snippets = _collect_doc_chunks_and_headings(
                row.id, row.filename, doc_chunks, per_doc_budget
            )
        contexts.append(
            DocumentContextInput(
                document_id=row.id,
                filename=row.filename,
                file_type=row.file_type,
                chunk_count=row.chunk_count,
                chunking_strategy=row.chunking_strategy,
                sha256_hash=row.sha256_hash,
                total_pages=row.total_pages,
                updated_at=row.updated_at.isoformat() if row.updated_at else "",
                headings=headings,
                excerpts=excerpts,
                chunks=snippets,
            )
        )
    return contexts


def extract_guest_document_contexts(
    guest_id: str,
    guest_doc_ids: set[str],
    guest_doc_meta: Dict[str, Dict],
    bm25_chunks: Sequence[TextChunk],
    document_ids: Optional[Sequence[str]] = None,
) -> List[DocumentContextInput]:
    """Load temporary guest documents and chunks scoped strictly to guest_id."""
    if document_ids is not None and len(document_ids) == 0:
        return []

    allowed_ids = set(guest_doc_ids)
    if document_ids:
        allowed_ids = allowed_ids.intersection(set(document_ids))
    if not allowed_ids:
        return []

    chunks_by_doc: Dict[str, List[Tuple[str, int, Optional[int], str, Dict[str, Any]]]] = {}
    for chunk in bm25_chunks:
        meta = chunk.metadata or {}
        if meta.get("user_id") == guest_id and chunk.document_id in allowed_ids:
            chunks_by_doc.setdefault(chunk.document_id, []).append(
                (chunk.chunk_id, chunk.chunk_index, chunk.page_number, chunk.text, meta)
            )
    for doc_chunks in chunks_by_doc.values():
        doc_chunks.sort(key=lambda item: item[1])

    ordered_ids = sorted(allowed_ids)
    per_doc_budget = max(480, _MAX_TOTAL_EXCERPT_CHARS // max(1, min(len(ordered_ids), _MAX_DOCS_IN_PROMPT)))
    contexts: List[DocumentContextInput] = []
    for idx, doc_id in enumerate(ordered_ids):
        meta = guest_doc_meta.get(doc_id, {})
        filename = str(meta.get("filename") or doc_id)
        file_type = str(meta.get("file_type") or "file")
        doc_chunks = chunks_by_doc.get(doc_id, [])
        headings, excerpts, snippets = (
            _collect_doc_chunks_and_headings(doc_id, filename, doc_chunks, per_doc_budget)
            if idx < _MAX_DOCS_IN_PROMPT
            else ([], [], [])
        )
        contexts.append(
            DocumentContextInput(
                document_id=doc_id,
                filename=filename,
                file_type=file_type,
                chunk_count=len(doc_chunks),
                chunking_strategy="recursive",
                sha256_hash=str(meta.get("sha256") or ""),
                total_pages=meta.get("total_pages"),
                headings=headings,
                excerpts=excerpts,
                chunks=snippets,
            )
        )
    return contexts


def _extract_numeric_constraints(text: str) -> List[str]:
    """Extract normalized numbers, percentages, and hyphenated ranges (e.g. '180', '2-4')."""
    raw = re.findall(r"\b\d+(?:[.,-]\d+)?%?\b", (text or "").lower())
    constraints: List[str] = []
    for item in raw:
        norm = item.rstrip("%")
        if norm and norm not in constraints:
            constraints.append(norm)
    return constraints


def _numeric_supported(constraint: str, chunk_text_lower: str) -> bool:
    """Check if a numeric value or range (e.g. '2-4') is present in chunk text."""
    escaped = re.escape(constraint)
    if re.search(rf"(?<!\d){escaped}(?!\d)", chunk_text_lower):
        return True
    if "-" in constraint:
        parts = [p for p in constraint.split("-") if p]
        if len(parts) == 2:
            # Handle phrasing variants like "2 to 4 weeks" or "2–4"
            p0, p1 = re.escape(parts[0]), re.escape(parts[1])
            if re.search(rf"(?<!\d){p0}\s*(?:-|–|—|to)\s*{p1}(?!\d)", chunk_text_lower):
                return True
    return False


def _extract_content_terms(text: str) -> List[str]:
    """Extract meaningful non-stopword lexical tokens (len >= 3) from a question or component."""
    tokens = re.findall(r"\b[a-z0-9][a-z0-9_-]{1,}\b", (text or "").lower())
    out: List[str] = []
    for tok in tokens:
        if tok in _SUGGESTION_STOPWORDS or tok.isdigit():
            continue
        if len(tok) < 3:
            continue
        if tok not in out:
            out.append(tok)
    return out


def split_comparison_components(question: str) -> List[str]:
    """Split a comparative or multi-part question cleanly into atomic components."""
    q = re.sub(r"^\s*(?:how\s+does|how\s+do|how\s+can|what\s+is\s+the\s+difference\s+between|compare|contrast)\s+", "", (question or "").strip(), flags=re.IGNORECASE)
    q = q.rstrip("? ").strip()

    split_patterns = [
        r"\s+compar(?:e|ed)\s+(?:to|with)\s+",
        r"\s+(?:versus|vs\.?)\s+",
        r"\s+(?:compared\s+against|relative\s+to)\s+",
    ]
    for pat in split_patterns:
        parts = [p.strip(" ,;.") for p in re.split(pat, q, flags=re.IGNORECASE) if len(p.strip()) >= 6]
        if len(parts) >= 2:
            return parts[:3]

    # Pattern: "Compare X and Y" or "difference between X and Y" (avoid splitting "Security & Data Handling" / "X & Y")
    if _COMPARISON_CUE_PATTERN.search(question or ""):
        parts = [p.strip(" ,;.") for p in re.split(r"\s+and\s+", q, maxsplit=1, flags=re.IGNORECASE) if len(p.strip()) >= 6]
        if len(parts) >= 2:
            return parts[:2]

    return [question.strip()]


def _term_in_text(term: str, text_lower: str) -> bool:
    """Match an extracted token directly or via light suffix-insensitive stem for long words."""
    if term in text_lower:
        return True
    if len(term) >= 7:
        stem = term[:-2]
        if re.search(rf"\b{re.escape(stem)}", text_lower):
            return True
    return False


def _best_supporting_chunks_for_component(
    component_text: str,
    chunks: Sequence[ChunkSnippet],
    preferred_ids: Optional[Set[str]] = None,
) -> Tuple[bool, List[ChunkSnippet], str]:
    """Verify whether actual document chunks contain evidence supporting `component_text`."""
    num_constraints = _extract_numeric_constraints(component_text)
    terms = _extract_content_terms(component_text)
    if not terms and not num_constraints:
        return False, [], "No verifiable subject terms found in component."

    scored: List[Tuple[float, bool, int, ChunkSnippet]] = []
    for chunk in chunks:
        blob = f"{chunk.filename} {chunk.section or ''} {chunk.text}".lower()
        body_lower = chunk.text.lower()

        # Numeric constraints MUST appear in actual chunk text (not merely in filename)
        missing_nums = [n for n in num_constraints if not _numeric_supported(n, body_lower)]
        term_hits = sum(1 for t in terms if _term_in_text(t, blob))
        body_hits = sum(1 for t in terms if _term_in_text(t, body_lower))

        if terms and body_hits == 0 and term_hits == 0:
            continue

        req_hits = 1 if len(terms) <= 2 else max(2, int(len(terms) * 0.4 + 0.5))
        terms_ok = (len(terms) == 0) or (term_hits >= req_hits and body_hits >= 1)
        nums_ok = len(missing_nums) == 0

        bonus = 0.25 if (preferred_ids and chunk.chunk_id in preferred_ids) else 0.0
        score = (body_hits * 1.2 + term_hits * 0.4) / max(1, len(terms)) + bonus
        if nums_ok and num_constraints:
            score += 1.0
        scored.append((score, nums_ok and terms_ok, len(missing_nums), chunk))

    if not scored:
        return False, [], f"No chunk evidence found for '{component_text[:60]}'."

    scored.sort(key=lambda item: (item[1], -item[2], item[0]), reverse=True)
    exact_matches = [item[3] for item in scored if item[1]]
    if exact_matches:
        return True, exact_matches[:2], "Supported by retrieved chunk evidence."

    # Check if combining top chunks covers split terms + numbers within the same component
    top_chunks = [item[3] for item in scored[:2]]
    combined_body = " ".join(c.text.lower() for c in top_chunks)
    combined_blob = " ".join(f"{c.filename} {c.section or ''} {c.text}".lower() for c in top_chunks)
    all_nums_ok = all(_numeric_supported(n, combined_body) for n in num_constraints)
    total_term_hits = sum(1 for t in terms if _term_in_text(t, combined_blob))
    body_term_hits = sum(1 for t in terms if _term_in_text(t, combined_body))
    req_hits = 1 if len(terms) <= 2 else max(2, int(len(terms) * 0.45 + 0.5))
    if all_nums_ok and total_term_hits >= req_hits and body_term_hits >= 1:
        return True, top_chunks, "Supported across multi-chunk evidence."

    return False, [], f"Missing direct evidence for '{component_text[:60]}'."


def validate_suggestion_answerability(
    question: str,
    contexts: Sequence[DocumentContextInput],
    supporting_chunk_ids: Optional[Sequence[str]] = None,
    comparison_components: Optional[Sequence[str]] = None,
) -> GroundedSuggestionItem:
    """Validate whether a candidate suggestion is fully ANSWERABLE from extracted chunk content."""
    all_chunks: List[ChunkSnippet] = [
        chunk for doc in contexts for chunk in doc.chunks
    ]
    preferred_ids = set(supporting_chunk_ids or [])
    is_comparison = bool(_COMPARISON_CUE_PATTERN.search(question or "")) or (
        comparison_components is not None and len(comparison_components) >= 2
    )

    if not all_chunks:
        return GroundedSuggestionItem(
            question=question,
            answerability="UNANSWERABLE",
            is_comparison=is_comparison,
            coverage_summary="No extracted document chunks available to verify question.",
        )

    # Pure overview / summary prompts about an indexed document require no fabricated entity facts
    if not is_comparison and not _extract_numeric_constraints(question):
        q_lower = (question or "").lower()
        is_summary_style = bool(
            re.search(
                r"\b(summar(?:y|ize|ise)|key\s+(?:points?|findings?|topics?|details?)|main\s+(?:points?|rules?|facts?|topics?)|overview)\b",
                q_lower,
            )
        )
        if is_summary_style:
            doc_match_chunks = [
                ch for ch in all_chunks
                if ch.filename.lower() in q_lower
                or any(p in q_lower for p in re.split(r"[_\-. ]+", ch.filename.lower()) if len(p) >= 4)
            ]
            chosen = (
                [ch for ch in all_chunks if ch.chunk_id in preferred_ids]
                or doc_match_chunks
                or all_chunks[: min(3, len(all_chunks))]
            )[:3]
            if chosen:
                return GroundedSuggestionItem(
                    question=question,
                    answerability="ANSWERABLE",
                    is_comparison=False,
                    document_ids=list(dict.fromkeys(ch.document_id for ch in chosen)),
                    chunk_ids=[ch.chunk_id for ch in chosen],
                    components=[],
                    evidence=[
                        SuggestionEvidenceRef(
                            document_id=ch.document_id,
                            filename=ch.filename,
                            chunk_id=ch.chunk_id,
                            page_number=ch.page_number,
                            section=ch.section,
                            supporting_excerpt=ch.text[:220],
                        )
                        for ch in chosen
                    ],
                    coverage_summary="Grounded overview backed by indexed document chunks.",
                )

    components: List[str]
    if comparison_components and len(comparison_components) >= 2:
        components = [c.strip() for c in comparison_components if c and c.strip()]
    elif is_comparison:
        components = split_comparison_components(question)
    else:
        components = [question.strip()]

    verified_chunks: List[ChunkSnippet] = []
    seen_cids: Set[str] = set()
    supported_count = 0
    missing_reasons: List[str] = []

    for comp in components:
        ok, comp_chunks, reason = _best_supporting_chunks_for_component(
            comp, all_chunks, preferred_ids=preferred_ids
        )
        if ok:
            supported_count += 1
            for ch in comp_chunks:
                if ch.chunk_id not in seen_cids:
                    verified_chunks.append(ch)
                    seen_cids.add(ch.chunk_id)
        else:
            missing_reasons.append(reason)

    # For comparisons across multiple components, require distinct supporting chunks/evidence
    if is_comparison and len(components) >= 2:
        if supported_count == len(components) and len(verified_chunks) >= 2:
            status: Literal["ANSWERABLE", "PARTIALLY_ANSWERABLE", "UNANSWERABLE"] = "ANSWERABLE"
        elif supported_count == len(components) and len(verified_chunks) == 1:
            # Verify single chunk actually contains both components if within same doc/chunk
            status = "ANSWERABLE" if _best_supporting_chunks_for_component(question, verified_chunks)[0] else "PARTIALLY_ANSWERABLE"
        elif supported_count > 0:
            status = "PARTIALLY_ANSWERABLE"
        else:
            status = "UNANSWERABLE"
    else:
        if supported_count == len(components) and verified_chunks:
            status = "ANSWERABLE"
        else:
            # Check partial overlap vs complete unanswerable
            any_term = any(
                t in ch.text.lower()
                for t in _extract_content_terms(question)
                for ch in all_chunks
            )
            status = "PARTIALLY_ANSWERABLE" if any_term else "UNANSWERABLE"

    doc_ids = list(dict.fromkeys(ch.document_id for ch in verified_chunks))
    chunk_ids = [ch.chunk_id for ch in verified_chunks]
    evidence = [
        SuggestionEvidenceRef(
            document_id=ch.document_id,
            filename=ch.filename,
            chunk_id=ch.chunk_id,
            page_number=ch.page_number,
            section=ch.section,
            supporting_excerpt=ch.text[:220],
        )
        for ch in verified_chunks
    ]
    coverage = (
        f"Verified across {len(doc_ids)} document(s) and {len(chunk_ids)} chunk(s)."
        if status == "ANSWERABLE"
        else "; ".join(missing_reasons) or "Insufficient chunk evidence."
    )

    return GroundedSuggestionItem(
        question=question,
        answerability=status,
        is_comparison=is_comparison,
        document_ids=doc_ids,
        chunk_ids=chunk_ids,
        components=components if is_comparison else [],
        evidence=evidence,
        coverage_summary=coverage,
    )


def _build_llm_prompt(contexts: Sequence[DocumentContextInput], count: int) -> str:
    from xml.sax.saxutils import escape as xml_escape

    doc_blocks: List[str] = []
    for item in contexts[:_MAX_DOCS_IN_PROMPT]:
        safe_id = xml_escape(str(item.document_id), {'"': "&quot;"})
        safe_name = xml_escape(str(item.filename), {'"': "&quot;"})
        safe_type = xml_escape(str(item.file_type), {'"': "&quot;"})
        attrs = [f'id="{safe_id}"', f'name="{safe_name}"', f'type="{safe_type}"']
        if item.total_pages:
            attrs.append(f'pages="{item.total_pages}"')
        header = f"<document {' '.join(attrs)}>"
        lines = [header]
        if item.headings:
            lines.append(f"Headings: {' | '.join(xml_escape(str(h)) for h in item.headings)}")
        for chunk in item.chunks[:8]:
            page_attr = f' page="{chunk.page_number}"' if chunk.page_number else ""
            sec_attr = (
                f' section="{xml_escape(str(chunk.section), {chr(34): "&quot;"})}"'
                if chunk.section
                else ""
            )
            safe_cid = xml_escape(str(chunk.chunk_id), {'"': "&quot;"})
            safe_text = xml_escape(chunk.text[:420])
            lines.append(
                f'<chunk id="{safe_cid}"{page_attr}{sec_attr}>{safe_text}</chunk>'
            )
        lines.append("</document>")
        doc_blocks.append("\n".join(lines))

    multi_doc_guidance = (
        "When suggesting a cross-document comparison question, verify that BOTH compared policies, timelines, metrics, or concepts appear verbatim in separate <chunk> blocks and cite chunk IDs from BOTH documents."
        if len(contexts) > 1
        else f"Focus questions strictly on verified facts, policies, figures, or methods inside {xml_escape(str(contexts[0].filename))}'s <chunk> blocks."
    )

    return (
        f"Generate {count} concise user questions that are 100% ANSWERABLE strictly from the <chunk> passages inside <documents_context>.\n"
        "STRICT RULES:\n"
        "- Never invent numbers, durations, retention limits, timelines, policies, or company names not verbatim in a <chunk>.\n"
        "- Every factual claim inside a question MUST appear in its cited <chunk> blocks.\n"
        "- If comparing two items across documents, provide both components in 'comparison_components' and cite chunk IDs for BOTH.\n"
        "- Maximum 16 words per question. Every question must end with '?'.\n"
        f"- {multi_doc_guidance}\n"
        "Return ONLY a JSON array of objects:\n"
        '[{"question": "...", "supporting_chunk_ids": ["chunk_id_1"], "comparison_components": []}]\n\n'
        "<documents_context>\n"
        + "\n\n".join(doc_blocks)
        + "\n</documents_context>"
    )


def _parse_llm_candidates(raw: str, max_candidates: int) -> List[Dict[str, Any]]:
    """Parse JSON object list (or string fallback) into structured candidate dicts."""
    text = (raw or "").strip()
    if not text:
        return []

    parsed_items: List[Any] = []
    json_match = re.search(r"\[[\s\S]*\]", text)
    if json_match:
        try:
            loaded = json.loads(json_match.group(0))
            if isinstance(loaded, list):
                parsed_items = loaded
        except Exception:
            parsed_items = []

    if not parsed_items:
        parsed_items = [line for line in text.splitlines() if line.strip()]

    candidates: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for item in parsed_items:
        if isinstance(item, dict):
            raw_q = str(item.get("question") or "")
            cids = [str(c) for c in (item.get("supporting_chunk_ids") or []) if c]
            comps = [str(c) for c in (item.get("comparison_components") or []) if c]
        elif isinstance(item, str):
            raw_q = item
            cids = []
            comps = []
        else:
            continue

        q = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", raw_q).strip().strip('"\'` ')
        q = re.sub(r"\s+", " ", q).strip()
        if not q or len(q) < 12 or q.startswith("[Offline Mock"):
            continue
        if len(q) > 140:
            q = q[:137].rstrip(" ,;:")
        if not q.endswith("?"):
            q = f"{q.rstrip('.!')}?"
        norm = re.sub(r"\W+", " ", q.lower()).strip()
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append(
                {
                    "question": q,
                    "supporting_chunk_ids": cids,
                    "comparison_components": comps,
                }
            )
        if len(candidates) >= max_candidates:
            break

    return candidates


def _extract_topic_phrase_from_chunk(chunk: ChunkSnippet) -> Optional[str]:
    """Derive a concrete, chunk-grounded topic phrase directly from extracted text/section."""
    if chunk.section:
        clean_sec = chunk.section.split(">")[-1].strip()
        if 4 <= len(clean_sec) <= 55:
            return clean_sec

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if len(s.strip()) >= 20]
    for sent in sentences:
        terms = _extract_content_terms(sent)
        nums = _extract_numeric_constraints(sent)
        if nums and len(terms) >= 2:
            # Grounded numerical fact directly from chunk
            phrase_terms = terms[:4]
            return f"{' '.join(phrase_terms)} ({nums[0]})"
    for sent in sentences:
        terms = _extract_content_terms(sent)
        if len(terms) >= 3:
            return " ".join(terms[:4])
    return None


def build_grounded_fallback_suggestions(
    contexts: Sequence[DocumentContextInput],
    count: int = 4,
) -> List[GroundedSuggestionItem]:
    """Build strictly content-verified, chunk-backed suggestion items without inventing claims."""
    if not contexts:
        return []

    target = min(5, max(3, count))
    raw_candidates: List[Dict[str, Any]] = []

    # 1. Per-document fact / section candidates pulled strictly from real chunks
    for doc in contexts[:_MAX_DOCS_IN_PROMPT]:
        if not doc.chunks:
            continue
        # Prefer high-signal chunks containing numbers or section headings
        ranked_chunks = sorted(
            doc.chunks,
            key=lambda ch: (len(_extract_numeric_constraints(ch.text)) > 0, bool(ch.section), -ch.chunk_index),
            reverse=True,
        )
        for ch in ranked_chunks[:2]:
            terms = _extract_content_terms(ch.text)[:4]
            nums = _extract_numeric_constraints(ch.text)
            if ch.section:
                sec = ch.section.split(">")[-1].strip()
                raw_candidates.append(
                    {
                        "question": f"What does {doc.filename} specify about {sec}?",
                        "supporting_chunk_ids": [ch.chunk_id],
                        "comparison_components": [],
                    }
                )
            if nums and len(terms) >= 2:
                raw_candidates.append(
                    {
                        "question": f"What is stated about {' '.join(terms[:3])} ({nums[0]}) in {doc.filename}?",
                        "supporting_chunk_ids": [ch.chunk_id],
                        "comparison_components": [],
                    }
                )
            if len(terms) >= 3:
                raw_candidates.append(
                    {
                        "question": f"What details does {doc.filename} provide on {' '.join(terms[:3])}?",
                        "supporting_chunk_ids": [ch.chunk_id],
                        "comparison_components": [],
                    }
                )
        raw_candidates.extend(
            [
                {
                    "question": f"Summarize the key points and requirements documented in {doc.filename}.",
                    "supporting_chunk_ids": [doc.chunks[0].chunk_id],
                    "comparison_components": [],
                },
                {
                    "question": f"What main rules, metrics, or facts are covered in {doc.filename}?",
                    "supporting_chunk_ids": [doc.chunks[0].chunk_id],
                    "comparison_components": [],
                },
            ]
        )

    # 2. If 2+ documents have extracted topics, propose a verified comparison across two distinct docs
    docs_with_chunks = [d for d in contexts if d.chunks]
    if len(docs_with_chunks) >= 2:
        doc_a, doc_b = docs_with_chunks[0], docs_with_chunks[1]
        topic_a = _extract_topic_phrase_from_chunk(doc_a.chunks[0])
        topic_b = _extract_topic_phrase_from_chunk(doc_b.chunks[0])
        if topic_a and topic_b:
            comp_a = f"{topic_a} in {doc_a.filename}"
            comp_b = f"{topic_b} in {doc_b.filename}"
            raw_candidates.insert(
                0,
                {
                    "question": f"How does {comp_a} compare to {comp_b}?",
                    "supporting_chunk_ids": [doc_a.chunks[0].chunk_id, doc_b.chunks[0].chunk_id],
                    "comparison_components": [comp_a, comp_b],
                },
            )

    verified: List[GroundedSuggestionItem] = []
    seen_q: Set[str] = set()
    for cand in raw_candidates:
        validated = validate_suggestion_answerability(
            question=cand["question"],
            contexts=contexts,
            supporting_chunk_ids=cand["supporting_chunk_ids"],
            comparison_components=cand["comparison_components"],
        )
        norm = re.sub(r"\W+", " ", validated.question.lower()).strip()
        if validated.answerability == "ANSWERABLE" and norm not in seen_q:
            verified.append(validated)
            seen_q.add(norm)
        if len(verified) >= target:
            break

    return verified


def build_metadata_fallback_suggestions(
    contexts: Sequence[DocumentContextInput],
    count: int = 4,
) -> List[str]:
    """Return validated suggestion texts grounded in actual chunks (backward-compatible helper)."""
    return [item.question for item in build_grounded_fallback_suggestions(contexts, count=count)]


async def generate_document_suggestions(
    contexts: Sequence[DocumentContextInput],
    scope_prefix: str,
    llm_client: Optional[GroqLLMClient] = None,
    count: int = 4,
    force_refresh: bool = False,
) -> DocumentSuggestionsResult:
    """Generate and answerability-validate grounded suggestions from active documents."""
    clamped_count = min(5, max(3, count))
    if not contexts:
        return DocumentSuggestionsResult(
            state="empty",
            fingerprint=f"{scope_prefix}|empty",
            document_count=0,
            suggestions=[],
            grounded_suggestions=[],
            cached=False,
        )

    fingerprint = compute_collection_fingerprint(scope_prefix, contexts, clamped_count)
    cache_key = f"{scope_prefix}|{fingerprint}"

    if not force_refresh:
        cached = _get_cached_suggestions(cache_key)
        if cached:
            return DocumentSuggestionsResult(
                state="ready",
                fingerprint=fingerprint,
                document_count=len(contexts),
                suggestions=[item.question for item in cached],
                grounded_suggestions=cached,
                cached=True,
            )

    llm = llm_client or GroqLLMClient()
    grounded_fallback = build_grounded_fallback_suggestions(contexts, count=clamped_count)
    fallback_texts = [item.question for item in grounded_fallback]

    if llm.is_live or llm.allow_offline_mock:
        # Over-sample slightly so after dropping unanswerable/partial candidates we keep 3-5 clean chips
        prompt = _build_llm_prompt(contexts, count=min(7, clamped_count + 2))
        try:
            raw = await llm.generate_prompt(
                prompt=prompt,
                system_prompt=(
                    "You generate concise, strictly evidence-grounded questions for Ragvion. "
                    "Every factual detail and comparison element must exist verbatim in <documents_context>."
                ),
                temperature=0.2,
                model_override=llm.fast_model,
                max_tokens=480,
                timeout=10.0,
            )
            if raw.startswith("[Offline Mock LLM Mode]") and llm.allow_offline_mock:
                if grounded_fallback:
                    _set_cached_suggestions(cache_key, grounded_fallback)
                return DocumentSuggestionsResult(
                    state="ready",
                    fingerprint=fingerprint,
                    document_count=len(contexts),
                    suggestions=fallback_texts,
                    grounded_suggestions=grounded_fallback,
                    cached=False,
                )

            candidates = _parse_llm_candidates(raw, max_candidates=8)
            verified_items: List[GroundedSuggestionItem] = []
            seen_norm: Set[str] = set()
            rejected_count = 0

            for cand in candidates:
                validated = validate_suggestion_answerability(
                    question=cand["question"],
                    contexts=contexts,
                    supporting_chunk_ids=cand["supporting_chunk_ids"],
                    comparison_components=cand["comparison_components"],
                )
                norm = re.sub(r"\W+", " ", validated.question.lower()).strip()
                if validated.answerability == "ANSWERABLE" and norm not in seen_norm:
                    verified_items.append(validated)
                    seen_norm.add(norm)
                else:
                    rejected_count += 1
                    logger.info(
                        "[suggestions] Filtered unanswerable/partial candidate (%s): %s (%s)",
                        validated.answerability,
                        validated.question,
                        validated.coverage_summary,
                    )
                if len(verified_items) >= clamped_count:
                    break

            # Top up with strictly verified content-backed questions if LLM over-generated unanswerable claims
            if len(verified_items) < 3 and grounded_fallback:
                for fb in grounded_fallback:
                    norm = re.sub(r"\W+", " ", fb.question.lower()).strip()
                    if norm not in seen_norm:
                        verified_items.append(fb)
                        seen_norm.add(norm)
                    if len(verified_items) >= clamped_count:
                        break

            if verified_items:
                _set_cached_suggestions(cache_key, verified_items)
                return DocumentSuggestionsResult(
                    state="ready",
                    fingerprint=fingerprint,
                    document_count=len(contexts),
                    suggestions=[item.question for item in verified_items],
                    grounded_suggestions=verified_items,
                    cached=False,
                )

            logger.warning(
                "[suggestions] All %d LLM candidates failed answerability validation (rejected=%d).",
                len(candidates),
                rejected_count,
            )
            return DocumentSuggestionsResult(
                state="error",
                fingerprint=fingerprint,
                document_count=len(contexts),
                suggestions=fallback_texts,
                grounded_suggestions=grounded_fallback,
                cached=False,
                error="Could not validate answerable AI suggestions; showing verified document prompts.",
            )
        except Exception as exc:
            logger.warning(f"[suggestions] Failed generating document suggestions: {exc}")
            return DocumentSuggestionsResult(
                state="error",
                fingerprint=fingerprint,
                document_count=len(contexts),
                suggestions=fallback_texts,
                grounded_suggestions=grounded_fallback,
                cached=False,
                error="Unable to generate AI suggestions right now; showing verified document prompts.",
            )

    return DocumentSuggestionsResult(
        state="error",
        fingerprint=fingerprint,
        document_count=len(contexts),
        suggestions=fallback_texts,
        grounded_suggestions=grounded_fallback,
        cached=False,
        error="LLM provider is unavailable; showing verified document prompts.",
    )
