"""Exhaustive Multi-Record, Page-Scoped, and Duplicate-Aware Retrieval.

Handles structured queries that cannot be satisfied by top-K single-passage search
(for example: "List all companies and their HR email addresses from the first page",
"Find all EPAM entries", "List duplicate company names", or "Extract entries from all
three pages") without raising global top_k for ordinary factual lookups.

Strictly enforces (user_id, workspace_id, document_id/document_ids) isolation.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Set, Tuple

from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.chat import RetrievedChunk

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

_EXHAUSTIVE_INTENT_RE = re.compile(
    r"\b("
    r"(?:list|show|extract|give|return|print|fetch|get|enumerate|find|output)\s+(?:me\s+)?(?:all|every|each|complete|full)\b|"
    r"\ball\s+(?:the\s+)?(?:companies|company|emails?|hr\s+emails?|contacts?|entries|records|rows|recruiters?|names?|duplicates?|items?)\b|"
    r"\bevery\s+(?:company|email|contact|entry|record|row|recruiter|name)\b|"
    r"\bcomplete\s+(?:list|table|directory|entries|records)\b|"
    r"\bduplicate\s+(?:company|companies|names?|entries|emails?|records)\b|"
    r"\bappear(?:s|ing)?\s+(?:more\s+than\s+once|multiple\s+times|twice)\b|"
    r"\brepeated\s+(?:company|companies|names?|entries|emails?)\b|"
    r"\bfrom\s+(?:the\s+)?(?:first|second|third|fourth|fifth|last|all(?:\s+\w+)?)\s+pages?\b|"
    r"\b(?:on|in|from)\s+pages?\s+\d+\b|"
    r"\bacross\s+all\s+(?:\w+\s+)?pages?\b"
    r")",
    flags=re.IGNORECASE,
)

_DUPLICATES_INTENT_RE = re.compile(
    r"\b(duplicates?|repeated|more\s+than\s+once|multiple\s+times|same\s+company)\b",
    flags=re.IGNORECASE,
)

_ALL_PAGES_RE = re.compile(
    r"\b(all\s+(?:the\s+)?(?:\d+|two|three|four|five|six|seven|eight|nine|ten)?\s*pages?|entire\s+(?:document|pdf|file|table|directory)|whole\s+(?:document|pdf|file|table))\b",
    flags=re.IGNORECASE,
)

_ORDINAL_PAGE_MAP = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
}

_ENTITY_STOPWORDS = frozenset({
    "list", "show", "extract", "give", "return", "print", "fetch", "get", "enumerate",
    "find", "output", "all", "every", "each", "complete", "full", "the", "and", "or",
    "for", "with", "from", "into", "that", "this", "their", "your", "our", "its",
    "companies", "company", "email", "emails", "mail", "address", "addresses",
    "hr", "contact", "contacts", "recruiter", "recruiters", "entry", "entries",
    "record", "records", "row", "rows", "name", "names", "item", "items",
    "duplicate", "duplicates", "repeated", "appearing", "multiple", "times", "more",
    "than", "once", "same", "page", "pages", "first", "second", "third", "fourth",
    "fifth", "last", "one", "two", "three", "four", "five", "uploaded", "upload",
    "attached", "pdf", "doc", "docs", "docx", "file", "files", "document", "documents",
    "table", "directory", "entire", "whole", "across", "both", "in", "on", "of", "at",
    "to", "by", "me", "my", "please", "what", "are", "is", "id", "ids",
})


@dataclass
class ExhaustiveQuerySpec:
    """Structured plan for exhaustive, multi-record, or page-scoped document extraction."""

    is_exhaustive: bool = False
    target_pages: Optional[List[int]] = None  # None = all pages
    entity_terms: List[str] = field(default_factory=list)
    wants_duplicates: bool = False
    wants_contacts: bool = False


@dataclass
class StructuredContactRow:
    """Generic extracted table row binding optional serial number, company/name, email, and page."""

    row_number: Optional[int]
    company: str
    email: str
    page_number: int
    filename: str
    document_id: str


def _parse_target_pages(query: str) -> Optional[List[int]]:
    """Extract requested page numbers, or return None when all pages are requested."""
    q = query or ""
    if _ALL_PAGES_RE.search(q):
        return None

    pages: Set[int] = set()
    # Explicit range e.g. "pages 1-3" or "pages 1 to 3"
    for m in re.finditer(r"\bpages?\s+(\d+)\s*(?:-|–|to|through)\s*(\d+)\b", q, flags=re.IGNORECASE):
        lo, hi = int(m.group(1)), int(m.group(2))
        if 1 <= lo <= hi <= 200:
            pages.update(range(lo, hi + 1))

    # Explicit single / comma / "and" page numbers e.g. "page 2", "pages 1, 2 and 3"
    for m in re.finditer(r"\bpages?\s+((?:\d+(?:\s*(?:,|and)\s*)?)+)\b", q, flags=re.IGNORECASE):
        for num in re.findall(r"\d+", m.group(1)):
            n = int(num)
            if 1 <= n <= 200:
                pages.add(n)

    # Ordinal references e.g. "first page", "second page", "third page"
    for word, num in _ORDINAL_PAGE_MAP.items():
        if re.search(rf"\b{word}\s+page\b", q, flags=re.IGNORECASE):
            pages.add(num)

    return sorted(pages) if pages else None


def parse_exhaustive_query(query: str) -> ExhaustiveQuerySpec:
    """Detect whether a user query expects exhaustive multi-record/page-scoped extraction."""
    raw = (query or "").strip()
    if not raw or not _EXHAUSTIVE_INTENT_RE.search(raw):
        return ExhaustiveQuerySpec(is_exhaustive=False)

    wants_duplicates = bool(_DUPLICATES_INTENT_RE.search(raw))
    wants_contacts = bool(
        re.search(r"\b(email|e-mail|mail|hr|contact|recruiter|company|companies|entries|records|rows)\b", raw, flags=re.IGNORECASE)
    )
    target_pages = _parse_target_pages(raw)

    # Identify specific entity filter such as "EPAM" in "all EPAM entries"
    entity_terms: List[str] = []
    seen: Set[str] = set()
    for word in re.findall(r"\b[A-Za-z0-9][A-Za-z0-9\-]*\b", raw):
        low = word.lower()
        if low in _ENTITY_STOPWORDS or low.isdigit():
            continue
        if len(word) >= 2 and low not in seen:
            entity_terms.append(word)
            seen.add(low)

    return ExhaustiveQuerySpec(
        is_exhaustive=True,
        target_pages=target_pages,
        entity_terms=entity_terms,
        wants_duplicates=wants_duplicates,
        wants_contacts=wants_contacts,
    )


def extract_structured_rows(chunks: List[RetrievedChunk]) -> List[StructuredContactRow]:
    """Deterministically parse company/email table rows across chunks without duplicates."""
    rows: List[StructuredContactRow] = []
    seen_keys: Set[Tuple[str, str, int, str]] = set()

    for chunk in chunks:
        page_num = int(chunk.page_number or 1)
        filename = chunk.filename or "document"
        doc_id = chunk.document_id or ""
        for raw_line in (chunk.text or "").splitlines():
            line = raw_line.strip()
            if not line or "---" in line:
                continue
            email_match = _EMAIL_RE.search(line)
            if not email_match:
                continue
            email = email_match.group(0).strip()

            row_num: Optional[int] = None
            row_m = re.match(r"^(?:Row\s+)?(\d{1,5})\s*(?:\||\.|\s)\s*", line, flags=re.IGNORECASE)
            if row_m:
                row_num = int(row_m.group(1))

            company = ""
            # Handle labeled row format e.g. "Row 3 | COMPANY NAME: IBM | HR EMAIL ID: ..."
            if "|" in line:
                segments = [seg.strip() for seg in line.split("|") if seg.strip()]
                for seg in segments:
                    if email in seg:
                        continue
                    if re.fullmatch(r"(?:Row\s+)?\d{1,5}", seg, flags=re.IGNORECASE):
                        continue
                    if ":" in seg:
                        k, v = seg.split(":", 1)
                        k_low = k.strip().lower()
                        val = v.strip()
                        if val and any(tok in k_low for tok in ("company", "organization", "organisation", "firm", "name")):
                            company = val
                            break
                        if val and not company and not re.fullmatch(r"\d+", val):
                            company = val
                    elif not company and not re.fullmatch(r"\d+", seg):
                        company = seg
            else:
                # Fallback plain whitespace row: "3 IBM swati.sharma11@ibm.com"
                before_email = line[: email_match.start()].strip()
                before_email = re.sub(r"^(?:Row\s+)?\d{1,5}\s+", "", before_email, flags=re.IGNORECASE).strip()
                company = re.sub(r"\s+", " ", before_email).strip(" |-:,")

            dedupe_key = (company.lower().strip(), email.lower(), page_num, doc_id)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            rows.append(
                StructuredContactRow(
                    row_number=row_num,
                    company=company,
                    email=email,
                    page_number=page_num,
                    filename=filename,
                    document_id=doc_id,
                )
            )

    rows.sort(
        key=lambda r: (
            r.document_id,
            r.page_number,
            r.row_number if r.row_number is not None else 10**9,
            r.company.lower(),
            r.email.lower(),
        )
    )
    return rows


def find_duplicate_companies(
    rows: List[StructuredContactRow],
) -> Dict[str, List[StructuredContactRow]]:
    """Return companies appearing 2+ times across the extracted rows (case-insensitive)."""
    grouped: Dict[str, List[StructuredContactRow]] = defaultdict(list)
    for row in rows:
        key = re.sub(r"\s+", " ", (row.company or "").strip().lower())
        if key:
            grouped[key].append(row)
    return {
        items[0].company: items
        for items in grouped.values()
        if len(items) >= 2
    }


def filter_rows_by_entity(
    rows: List[StructuredContactRow],
    entity_terms: List[str],
) -> List[StructuredContactRow]:
    """Filter extracted rows matching any requested entity term (company or email domain)."""
    if not entity_terms:
        return rows
    low_terms = [t.lower() for t in entity_terms if t.strip()]
    return [
        r for r in rows
        if any(t in r.company.lower() or t in r.email.lower() for t in low_terms)
    ]


def build_exhaustive_summary_note(
    *,
    spec: ExhaustiveQuerySpec,
    chunks: List[RetrievedChunk],
) -> Optional[str]:
    """Create a deterministic completeness verification note attached alongside context passages."""
    rows = extract_structured_rows(chunks)
    if not rows:
        return None
    if spec.entity_terms:
        rows = filter_rows_by_entity(rows, spec.entity_terms)
    if not rows:
        return None

    pages_seen = sorted({r.page_number for r in rows})
    if spec.wants_duplicates:
        dups = find_duplicate_companies(rows)
        if not dups:
            return f"[Completeness check: {len(rows)} structured entries scanned across page(s) {pages_seen}; no duplicate company names found.]"
        lines = [
            f"[Completeness check: {len(dups)} duplicate company names found across {len(rows)} entries on page(s) {pages_seen}.]"
        ]
        for comp_name, items in sorted(dups.items(), key=lambda kv: kv[0].lower()):
            entries = "; ".join(
                f"{'Row ' + str(it.row_number) + ' ' if it.row_number is not None else ''}(p.{it.page_number}): {it.email}"
                for it in items
            )
            lines.append(f"- {comp_name} ({len(items)} entries): {entries}")
        return "\n".join(lines)

    return (
        f"[Completeness check: {len(rows)} structured record(s) extracted across page(s) {pages_seen}. "
        "Include EVERY matching record verbatim without omitting or collapsing duplicates.]"
    )


def retrieve_exhaustive_chunks(
    bm25_index: BM25Index,
    *,
    query: str,
    user_id: Optional[str],
    workspace_id: Optional[str],
    document_id: Optional[str] = None,
    document_ids: Optional[List[str]] = None,
    max_chunks: int = 80,
) -> Tuple[List[RetrievedChunk], ExhaustiveQuerySpec, Optional[str]]:
    """Retrieve all tenant-scoped chunks matching an exhaustive/page-scoped/entity query."""
    spec = parse_exhaustive_query(query)
    if not spec.is_exhaustive or not user_id:
        return [], spec, None

    # Ensure multi-worker deployments have up-to-date chunks from PostgreSQL/SQLite.
    if hasattr(bm25_index, "_maybe_sync_from_db"):
        bm25_index._maybe_sync_from_db(user_id=user_id, workspace_id=workspace_id)

    allowed_doc_ids: Optional[Set[str]] = None
    if document_id or document_ids:
        allowed_doc_ids = {d for d in (document_ids or []) if d}
        if document_id:
            allowed_doc_ids.add(document_id)

    raw_chunks = bm25_index.get_chunks_for_user(
        user_id=str(user_id),
        allowed_doc_ids=allowed_doc_ids,
        workspace_id=workspace_id,
    )
    if not raw_chunks:
        return [], spec, None

    filtered = raw_chunks
    if spec.target_pages:
        page_set = set(spec.target_pages)
        filtered = [c for c in filtered if int(c.page_number or 1) in page_set]

    if spec.entity_terms and not spec.wants_duplicates:
        low_terms = [t.lower() for t in spec.entity_terms]
        entity_hits = [
            c for c in filtered
            if any(t in (c.text or "").lower() for t in low_terms)
        ]
        # Keep only matching chunks when looking for a specific company (e.g. "all EPAM entries").
        if entity_hits:
            filtered = entity_hits
        else:
            # Entity genuinely absent from the requested scope -> return empty cleanly.
            return [], spec, None

    filtered.sort(
        key=lambda c: (
            str((c.metadata or {}).get("filename", "")),
            str(c.document_id or ""),
            int(c.page_number or 1),
            int(c.chunk_index or 0),
        )
    )

    limited = filtered[:max_chunks]
    results = [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            text=c.text,
            score=0.95,
            filename=(c.metadata or {}).get("filename", "unknown"),
            page_number=c.page_number,
            chunk_index=c.chunk_index,
            retrieval_method="bm25",
            original_rank=idx,
            final_rank=idx,
        )
        for idx, c in enumerate(limited, start=1)
    ]
    note = build_exhaustive_summary_note(spec=spec, chunks=results)
    return results, spec, note
