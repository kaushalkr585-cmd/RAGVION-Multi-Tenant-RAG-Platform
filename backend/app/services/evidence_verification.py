"""Live Evidence Verification & Comparative Context Assembly.

Re-verifies suggestion provenance against current PostgreSQL/SQLite and BM25
indexes under strict tenant, workspace, and active document isolation. Ensures
stale, deleted, deselected, or cross-tenant chunk references are never trusted
blindly while preserving live multi-document provenance during retrieval.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import DocumentChunkRecord, DocumentRecord
from app.guardrails.relevance import RelevanceGate
from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.chat import RetrievedChunk, SuggestionProvenanceInput

logger = get_logger(__name__)


@dataclass
class SuggestionEvidenceCheckResult:
    """Result of validating suggestion provenance against current live storage."""

    verified_chunks: List[RetrievedChunk] = field(default_factory=list)
    missing_or_stale_sources: List[str] = field(default_factory=list)
    had_provenance: bool = False
    all_requested_stale: bool = False
    stale_explanation: Optional[str] = None


def normalize_active_document_scope(
    document_id: Optional[str] = None,
    document_ids: Optional[Sequence[str]] = None,
) -> Optional[List[str]]:
    """Combine single `document_id` and multi `document_ids` into a deduplicated scope list, or None."""
    if document_id is None and document_ids is None:
        return None
    scoped: List[str] = []
    if document_id:
        scoped.append(document_id)
    if document_ids:
        for doc_id in document_ids:
            if doc_id and doc_id not in scoped:
                scoped.append(doc_id)
    return scoped


def _build_stale_explanation(missing_or_stale: List[str]) -> Optional[str]:
    if not missing_or_stale:
        return None
    unique_items = list(dict.fromkeys(missing_or_stale))
    joined = "; ".join(unique_items[:4])
    return (
        f"Previously referenced evidence could not be verified ({joined}) because the source "
        "document was deleted, deselected, or reindexed."
    )


def verify_live_suggestion_evidence_auth(
    provenance: Optional[SuggestionProvenanceInput],
    owner_id: str,
    workspace_id: Optional[str],
    active_document_id: Optional[str] = None,
    active_document_ids: Optional[Sequence[str]] = None,
) -> SuggestionEvidenceCheckResult:
    """Validate suggestion document and chunk provenance against live DB state for an auth user."""
    if provenance is None or (not provenance.document_ids and not provenance.chunk_ids):
        return SuggestionEvidenceCheckResult(had_provenance=False)

    requested_doc_ids = [d for d in provenance.document_ids if d]
    requested_chunk_ids = [c for c in provenance.chunk_ids if c]
    active_scope = normalize_active_document_scope(active_document_id, active_document_ids)
    active_scope_set: Optional[Set[str]] = set(active_scope) if active_scope is not None else None

    verified_chunks: List[RetrievedChunk] = []
    missing_or_stale: List[str] = []

    with SessionLocal() as bg_db:
        # 1. Inspect referenced documents within tenant ownership ONLY (never leak foreign filenames)
        owned_docs_by_id: Dict[str, DocumentRecord] = {}
        if requested_doc_ids:
            owned_rows = (
                bg_db.query(DocumentRecord)
                .filter(
                    DocumentRecord.id.in_(requested_doc_ids),
                    DocumentRecord.owner_id == owner_id,
                )
                .all()
            )
            owned_docs_by_id = {row.id: row for row in owned_rows}

        valid_doc_ids: Set[str] = set()
        for doc_id in requested_doc_ids:
            doc = owned_docs_by_id.get(doc_id)
            if doc is None:
                missing_or_stale.append("a previously referenced document is unavailable")
                continue
            if doc.is_deleted or doc.status != "completed":
                missing_or_stale.append(
                    f"document '{doc.filename}' has been deleted or is not ready"
                )
                continue
            if workspace_id and doc.workspace_id != workspace_id:
                missing_or_stale.append(
                    f"document '{doc.filename}' belongs to a different workspace"
                )
                continue
            if active_scope_set is not None and doc.id not in active_scope_set:
                missing_or_stale.append(
                    f"document '{doc.filename}' is not selected in the active scope"
                )
                continue
            valid_doc_ids.add(doc.id)

        # 2. Verify referenced chunk IDs strictly against live, non-deleted, completed chunks
        found_chunk_ids: Set[str] = set()
        if requested_chunk_ids:
            chunk_query = (
                bg_db.query(DocumentChunkRecord, DocumentRecord)
                .join(DocumentRecord, DocumentChunkRecord.document_id == DocumentRecord.id)
                .filter(
                    DocumentChunkRecord.id.in_(requested_chunk_ids),
                    DocumentRecord.owner_id == owner_id,
                    DocumentRecord.is_deleted.is_(False),
                    DocumentRecord.status == "completed",
                )
            )
            if workspace_id:
                chunk_query = chunk_query.filter(DocumentRecord.workspace_id == workspace_id)
            if active_scope_set is not None:
                if not active_scope_set:
                    chunk_rows: List[Any] = []
                else:
                    chunk_rows = chunk_query.filter(
                        DocumentRecord.id.in_(list(active_scope_set))
                    ).all()
            else:
                chunk_rows = chunk_query.all()

            for chunk_row, doc_row in chunk_rows:
                found_chunk_ids.add(chunk_row.id)
                verified_chunks.append(
                    RetrievedChunk(
                        chunk_id=chunk_row.id,
                        document_id=doc_row.id,
                        text=chunk_row.text,
                        score=0.92,
                        filename=doc_row.filename,
                        page_number=chunk_row.page_number,
                        chunk_index=chunk_row.chunk_index,
                        retrieval_method="dense",
                        dense_score=0.88,
                    )
                )

            stale_count = sum(1 for cid in requested_chunk_ids if cid not in found_chunk_ids)
            if stale_count > 0:
                missing_or_stale.append(
                    f"{stale_count} referenced passage(s) changed or removed after reindexing/deletion"
                )

    all_requested_stale = bool(
        (requested_doc_ids or requested_chunk_ids)
        and not verified_chunks
        and not valid_doc_ids
        and bool(missing_or_stale)
    )
    stale_explanation = _build_stale_explanation(missing_or_stale)
    if missing_or_stale:
        logger.info(
            f"Suggestion evidence verification detected stale/missing provenance "
            f"(owner={owner_id}, verified_chunks={len(verified_chunks)}, issues={missing_or_stale})"
        )
    return SuggestionEvidenceCheckResult(
        verified_chunks=verified_chunks,
        missing_or_stale_sources=missing_or_stale,
        had_provenance=True,
        all_requested_stale=all_requested_stale,
        stale_explanation=stale_explanation,
    )


def verify_live_suggestion_evidence_guest(
    provenance: Optional[SuggestionProvenanceInput],
    guest_id: str,
    guest_session_docs: Dict[str, Set[str]],
    guest_doc_meta: Dict[str, Dict[str, Dict[str, Any]]],
    bm25_index: BM25Index,
    active_document_id: Optional[str] = None,
    active_document_ids: Optional[Sequence[str]] = None,
) -> SuggestionEvidenceCheckResult:
    """Validate suggestion provenance against live guest session storage."""
    if provenance is None or (not provenance.document_ids and not provenance.chunk_ids):
        return SuggestionEvidenceCheckResult(had_provenance=False)

    requested_doc_ids = [d for d in provenance.document_ids if d]
    requested_chunk_ids = [c for c in provenance.chunk_ids if c]
    active_scope = normalize_active_document_scope(active_document_id, active_document_ids)
    active_scope_set: Optional[Set[str]] = set(active_scope) if active_scope is not None else None

    live_guest_docs = guest_session_docs.get(guest_id, set())
    meta_map = guest_doc_meta.get(guest_id, {})

    missing_or_stale: List[str] = []
    valid_doc_ids: Set[str] = set()
    for doc_id in requested_doc_ids:
        meta = meta_map.get(doc_id)
        fname = meta.get("filename") if isinstance(meta, dict) else None
        if doc_id not in live_guest_docs:
            label = f"document '{fname}'" if fname else "a previously referenced guest document"
            missing_or_stale.append(f"{label} is deleted or expired")
            continue
        if active_scope_set is not None and doc_id not in active_scope_set:
            label = f"document '{fname}'" if fname else "a guest document"
            missing_or_stale.append(f"{label} is not selected in the active scope")
            continue
        valid_doc_ids.add(doc_id)

    verified_chunks: List[RetrievedChunk] = []
    found_chunk_ids: Set[str] = set()
    if requested_chunk_ids:
        if hasattr(bm25_index, "get_chunks_for_user"):
            scoped_chunks = bm25_index.get_chunks_for_user(
                guest_id,
                allowed_doc_ids=live_guest_docs,
            )
        else:
            scoped_chunks = [
                c
                for c in bm25_index._chunks
                if c.metadata.get("user_id") == guest_id and c.document_id in live_guest_docs
            ]
        chunk_by_id = {c.chunk_id: c for c in scoped_chunks}
        for cid in requested_chunk_ids:
            chunk = chunk_by_id.get(cid)
            if chunk is None:
                continue
            if active_scope_set is not None and chunk.document_id not in active_scope_set:
                continue
            found_chunk_ids.add(cid)
            verified_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=0.92,
                    filename=chunk.metadata.get("filename", "unknown"),
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    retrieval_method="dense",
                    dense_score=0.88,
                )
            )
        stale_count = sum(1 for cid in requested_chunk_ids if cid not in found_chunk_ids)
        if stale_count > 0:
            missing_or_stale.append(
                f"{stale_count} referenced passage(s) removed after deletion/reindexing"
            )

    all_requested_stale = bool(
        (requested_doc_ids or requested_chunk_ids)
        and not verified_chunks
        and not valid_doc_ids
        and bool(missing_or_stale)
    )
    return SuggestionEvidenceCheckResult(
        verified_chunks=verified_chunks,
        missing_or_stale_sources=missing_or_stale,
        had_provenance=True,
        all_requested_stale=all_requested_stale,
        stale_explanation=_build_stale_explanation(missing_or_stale),
    )


def merge_verified_and_retrieved_chunks(
    verified_chunks: List[RetrievedChunk],
    retrieved_chunks: List[RetrievedChunk],
    limit: int = 10,
) -> List[RetrievedChunk]:
    """Merge freshly retrieved chunks with live verified provenance chunks without duplicates."""
    if not verified_chunks:
        return retrieved_chunks
    if not retrieved_chunks:
        return verified_chunks[:limit]

    merged: List[RetrievedChunk] = []
    seen_ids: Set[str] = set()

    # Keep top live retrieved passages while guaranteeing verified provenance chunks aren't dropped
    # when ranking weights skew toward one document in a multi-document comparison.
    by_verified_id = {c.chunk_id: c for c in verified_chunks}
    for c in retrieved_chunks:
        if c.chunk_id in seen_ids:
            continue
        seen_ids.add(c.chunk_id)
        if c.chunk_id in by_verified_id and c.dense_score is None:
            c.dense_score = by_verified_id[c.chunk_id].dense_score
        merged.append(c)

    # Interleave any verified provenance chunks that fresh retrieval omitted near the front
    missing_verified = [c for c in verified_chunks if c.chunk_id not in seen_ids]
    if missing_verified:
        final_list: List[RetrievedChunk] = []
        v_idx = 0
        r_idx = 0
        while len(final_list) < limit and (v_idx < len(missing_verified) or r_idx < len(merged)):
            if r_idx < len(merged):
                final_list.append(merged[r_idx])
                r_idx += 1
            if len(final_list) < limit and v_idx < len(missing_verified):
                vc = missing_verified[v_idx]
                if vc.chunk_id not in {x.chunk_id for x in final_list}:
                    final_list.append(vc)
                v_idx += 1
        return final_list[:limit]

    return merged[:limit]


def build_comparison_generation_query(
    base_query: str,
    chunks: List[RetrievedChunk],
    components: Optional[List[str]] = None,
    stale_note: Optional[str] = None,
) -> str:
    """Annotate comparative queries with explicit component attribution instructions."""
    parts: List[str] = []
    active_components = [c.strip() for c in (components or []) if c and c.strip()]
    if len(active_components) >= 2 and chunks:
        gate = RelevanceGate()
        covered, missing = gate.assess_component_coverage(active_components, chunks)
        if covered and missing:
            parts.append(
                "[Comparison Coverage Note: Provide the documented details with inline citations for the supported part(s): "
                + "; ".join(covered)
                + ". Explicitly state that the uploaded documents do not establish sufficient evidence for: "
                + "; ".join(missing)
                + ". Do not guess or invent the missing part.]"
            )
        elif len(covered) >= 2:
            parts.append(
                "[Comparison Instruction: Answer each comparison side explicitly, citing each supporting document and page separately.]"
            )
    if stale_note:
        parts.append(f"[Evidence Change Notice: {stale_note}]")
    if not parts:
        return base_query
    return f"{base_query}\n\n" + "\n".join(parts)
