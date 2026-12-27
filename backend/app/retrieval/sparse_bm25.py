"""BM25 Lexical Keyword Retrieval Engine (Per-Tenant / Per-Workspace Sharded).

Implements sparse keyword search using the BM25 Okapi algorithm with exact term
matching, term frequency saturation, and document length normalization.

Shards the inverted index by ``(user_id, workspace_id)`` so:
1. IDF statistics never leak across tenants or workspaces.
2. Indexing or deleting documents for one tenant only rebuilds that tenant's shard.
3. Lexical search scans only the requesting tenant's workspace corpus.
"""

from dataclasses import dataclass, field
import re
from threading import Lock, RLock
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from rank_bm25 import BM25Okapi

from app.core.logging import get_logger
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk

logger = get_logger(__name__)

_BM25_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "for", "with", "from", "that", "this",
        "these", "those", "what", "when", "where", "which", "who", "whom",
        "whose", "why", "how", "are", "was", "were", "have", "has", "had",
        "does", "did", "can", "could", "will", "would", "should", "about",
        "into", "their", "its", "our", "your", "in", "on", "at", "to", "of",
        "by", "as", "is", "be", "my", "me", "up", "if", "it", "no", "so",
        "do", "we", "us", "he", "am", "been", "being", "mentioned",
    }
)

_MAX_SCOPE_CACHE_ENTRIES = 512

ScopeKey = Tuple[str, str]


_EMAIL_TOKEN_RE = re.compile(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}")
_DOMAIN_TOKEN_RE = re.compile(r"\b[a-z0-9\-]+\.[a-z]{2,}\b")


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase words while preserving exact email addresses and domains."""
    if not text:
        return []
    low = text.lower()
    tokens = re.findall(r"\b\w+\b", low)
    # Preserve full emails and domain tokens so exact contact lookups match precisely.
    for email in _EMAIL_TOKEN_RE.findall(low):
        tokens.append(email)
        domain = email.split("@", 1)[1]
        tokens.append(domain)
        company_stem = domain.split(".", 1)[0]
        if len(company_stem) >= 2:
            tokens.append(company_stem)
    for dom in _DOMAIN_TOKEN_RE.findall(low):
        if dom not in tokens:
            tokens.append(dom)
    return tokens


def _chunk_scope(chunk: TextChunk) -> ScopeKey:
    meta = chunk.metadata or {}
    return (str(meta.get("user_id") or "default"), str(meta.get("workspace_id") or ""))


@dataclass
class _BM25Shard:
    k1: float
    b: float
    chunks: List[TextChunk] = field(default_factory=list)
    chunk_map: Dict[str, TextChunk] = field(default_factory=dict)
    chunk_idx_map: Dict[str, int] = field(default_factory=dict)
    tokenized_corpus: List[List[str]] = field(default_factory=list)
    bm25: Optional[BM25Okapi] = None

    def rebuild(self) -> None:
        self.chunk_map = {c.chunk_id: c for c in self.chunks}
        self.chunk_idx_map = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        self.bm25 = (
            BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
            if self.tokenized_corpus
            else None
        )


class BM25Index:
    """Thread-safe, per-(user_id, workspace_id) sharded BM25 Okapi index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, *, enable_db_sync: bool = False) -> None:
        self.k1 = k1
        self.b = b
        self._lock = RLock()
        self._db_sync_enabled = enable_db_sync
        self._db_sync_lock = Lock()
        self._scope_sync_ts: Dict[ScopeKey, float] = {}
        self._scope_sync_sig: Dict[ScopeKey, tuple[int, int, str]] = {}
        self._shards: Dict[ScopeKey, _BM25Shard] = {}

    @property
    def _chunks(self) -> List[TextChunk]:
        """Read-only snapshot of all loaded chunks (backward-compatible helper)."""
        with self._lock:
            out: List[TextChunk] = []
            for shard in self._shards.values():
                out.extend(shard.chunks)
            return out

    def get_chunks_for_user(
        self,
        user_id: str,
        allowed_doc_ids: Optional[Set[str]] = None,
        workspace_id: Optional[str] = None,
    ) -> List[TextChunk]:
        """Return a thread-safe snapshot of chunks scoped strictly to user_id."""
        uid = str(user_id)
        ws = str(workspace_id) if workspace_id is not None else None
        with self._lock:
            matched: List[TextChunk] = []
            for (s_uid, s_ws), shard in self._shards.items():
                if s_uid != uid:
                    continue
                if ws is not None and s_ws != ws:
                    continue
                for c in shard.chunks:
                    if allowed_doc_ids is not None and c.document_id not in allowed_doc_ids:
                        continue
                    matched.append(c)
            return matched

    def _get_or_create_shard(self, scope: ScopeKey) -> _BM25Shard:
        shard = self._shards.get(scope)
        if shard is None:
            shard = _BM25Shard(k1=self.k1, b=self.b)
            self._shards[scope] = shard
        return shard

    def _evict_scope_caches_if_needed(self) -> None:
        if len(self._scope_sync_ts) > _MAX_SCOPE_CACHE_ENTRIES:
            oldest = sorted(self._scope_sync_ts.items(), key=lambda kv: kv[1])
            for k, _ in oldest[: len(self._scope_sync_ts) - _MAX_SCOPE_CACHE_ENTRIES]:
                self._scope_sync_ts.pop(k, None)
                self._scope_sync_sig.pop(k, None)

    def _maybe_sync_from_db(
        self,
        *,
        user_id: Optional[str],
        workspace_id: Optional[str],
    ) -> None:
        """Check Postgres/SQLite chunk fingerprint and sync if another container modified indexed docs."""
        if not self._db_sync_enabled:
            return
        if not user_id or user_id == "ragvion_public_demo" or str(user_id).startswith("guest_"):
            return
        scope_key: ScopeKey = (str(user_id), str(workspace_id or ""))
        now = time.monotonic()
        with self._db_sync_lock:
            from app.core.config import get_settings

            min_interval = float(getattr(get_settings(), "BM25_DB_SYNC_INTERVAL_SECONDS", 5.0))
            last_checked = self._scope_sync_ts.get(scope_key, 0.0)
            if (now - last_checked) < min_interval:
                return
            self._scope_sync_ts[scope_key] = now
            self._evict_scope_caches_if_needed()
            try:
                from sqlalchemy import func
                from app.db.database import SessionLocal
                from app.db.models import DocumentChunkRecord, DocumentRecord

                with SessionLocal() as db:
                    doc_q = db.query(
                        func.count(DocumentRecord.id),
                        func.max(DocumentRecord.updated_at),
                    ).filter(DocumentRecord.owner_id == user_id)
                    chunk_q = db.query(func.count(DocumentChunkRecord.id)).filter(
                        DocumentChunkRecord.owner_id == user_id
                    )
                    if workspace_id:
                        doc_q = doc_q.filter(DocumentRecord.workspace_id == workspace_id)
                        chunk_q = chunk_q.filter(DocumentChunkRecord.workspace_id == workspace_id)
                    doc_cnt, max_doc_upd = doc_q.one()
                    chunk_cnt = int(chunk_q.scalar() or 0)
                    sig = (int(doc_cnt or 0), chunk_cnt, str(max_doc_upd or ""))
                    if self._scope_sync_sig.get(scope_key) == sig:
                        return
                    sync_bm25_index_from_db(
                        db,
                        self,
                        owner_id=user_id,
                        workspace_id=workspace_id,
                    )
                    self._scope_sync_sig[scope_key] = sig
            except Exception as exc:
                logger.debug("Skipped incremental BM25 DB sync for %s: %s", scope_key, exc)

    def _total_count_unlocked(self) -> int:
        return sum(len(shard.chunks) for shard in self._shards.values())

    def index_chunks(self, chunks: List[TextChunk]) -> int:
        """Add or update chunks inside their owning (user_id, workspace_id) shard."""
        if not chunks:
            with self._lock:
                return self._total_count_unlocked()

        with self._lock:
            touched_shards: Set[ScopeKey] = set()
            for chunk in chunks:
                scope = _chunk_scope(chunk)
                shard = self._get_or_create_shard(scope)
                existing_idx = shard.chunk_idx_map.get(chunk.chunk_id)
                if existing_idx is not None:
                    shard.chunks[existing_idx] = chunk
                    shard.tokenized_corpus[existing_idx] = tokenize(chunk.text)
                else:
                    idx = len(shard.chunks)
                    shard.chunks.append(chunk)
                    shard.tokenized_corpus.append(tokenize(chunk.text))
                    shard.chunk_idx_map[chunk.chunk_id] = idx
                shard.chunk_map[chunk.chunk_id] = chunk
                touched_shards.add(scope)

            for scope in touched_shards:
                shard = self._shards[scope]
                if shard.tokenized_corpus:
                    shard.bm25 = BM25Okapi(shard.tokenized_corpus, k1=self.k1, b=self.b)

            total = self._total_count_unlocked()
            logger.info(
                f"Indexed {len(chunks)} chunks in BM25 (shards_touched={len(touched_shards)}, total indexed: {total})"
            )
            return total

    def sync_scope_chunks(
        self,
        upserts: List[TextChunk],
        removed_document_ids: Optional[set[str]] = None,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> tuple[int, int]:
        """Incrementally upsert active chunks and purge deleted documents across relevant shards."""
        with self._lock:
            removed = 0
            dirty_shards: Set[ScopeKey] = set()

            if removed_document_ids:
                for scope, shard in list(self._shards.items()):
                    if owner_id and scope[0] != str(owner_id):
                        continue
                    if workspace_id and scope[1] != str(workspace_id):
                        continue
                    kept_chunks: List[TextChunk] = []
                    kept_tokens: List[List[str]] = []
                    shard_removed = 0
                    for chunk, tokens in zip(shard.chunks, shard.tokenized_corpus):
                        if chunk.document_id in removed_document_ids:
                            shard_removed += 1
                        else:
                            kept_chunks.append(chunk)
                            kept_tokens.append(tokens)
                    if shard_removed > 0:
                        removed += shard_removed
                        shard.chunks = kept_chunks
                        shard.tokenized_corpus = kept_tokens
                        if shard.chunks:
                            dirty_shards.add(scope)
                        else:
                            del self._shards[scope]

            added_or_updated = 0
            for chunk in upserts:
                scope = _chunk_scope(chunk)
                shard = self._get_or_create_shard(scope)
                existing_idx = shard.chunk_idx_map.get(chunk.chunk_id)
                if existing_idx is not None:
                    prev = shard.chunks[existing_idx]
                    if prev.text != chunk.text or prev.metadata != chunk.metadata:
                        shard.chunks[existing_idx] = chunk
                        shard.chunk_map[chunk.chunk_id] = chunk
                        if prev.text != chunk.text:
                            shard.tokenized_corpus[existing_idx] = tokenize(chunk.text)
                            dirty_shards.add(scope)
                        added_or_updated += 1
                else:
                    idx = len(shard.chunks)
                    shard.chunks.append(chunk)
                    shard.tokenized_corpus.append(tokenize(chunk.text))
                    shard.chunk_idx_map[chunk.chunk_id] = idx
                    shard.chunk_map[chunk.chunk_id] = chunk
                    added_or_updated += 1
                    dirty_shards.add(scope)

            for scope in dirty_shards:
                shard = self._shards.get(scope)
                if shard is not None:
                    shard.rebuild()
            return added_or_updated, removed

    def _select_shards_unlocked(
        self,
        *,
        user_id: Optional[str],
        workspace_id: Optional[str],
    ) -> List[_BM25Shard]:
        if user_id and workspace_id:
            shard = self._shards.get((str(user_id), str(workspace_id)))
            return [shard] if shard is not None else []
        if user_id:
            uid = str(user_id)
            return [s for (s_uid, _), s in self._shards.items() if s_uid == uid]
        if workspace_id:
            ws = str(workspace_id)
            return [s for (_, s_ws), s in self._shards.items() if s_ws == ws]
        return list(self._shards.values())

    def search(
        self,
        query: str,
        top_k: int = 4,
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Execute BM25 keyword matching isolated within the target tenant/workspace shard(s)."""
        self._maybe_sync_from_db(user_id=user_id, workspace_id=workspace_id)
        with self._lock:
            if not self._shards:
                return []
            if document_ids is not None and not any(document_ids) and not document_id:
                return []

            shards = self._select_shards_unlocked(user_id=user_id, workspace_id=workspace_id)
            if not shards:
                return []

            allowed_doc_ids: Optional[set[str]] = None
            if document_id or document_ids:
                allowed_doc_ids = set(d for d in (document_ids or []) if d)
                if document_id:
                    allowed_doc_ids.add(document_id)

            tokenized_query = tokenize(query)
            if not tokenized_query:
                return []
            scoring_tokens = [
                t for t in tokenized_query
                if t not in _BM25_STOPWORDS
                and (len(t) >= 3 or "@" in t or "." in t or t in {"hr", "ey", "hp", "ge", "ai", "ml"})
            ] or tokenized_query
            token_set = set(scoring_tokens)

            scored_candidates: List[tuple[float, TextChunk]] = []
            for shard in shards:
                if not shard.bm25 or not shard.chunks:
                    continue
                raw_scores = shard.bm25.get_scores(scoring_tokens)
                for i, (score, chunk) in enumerate(zip(raw_scores, shard.chunks)):
                    if allowed_doc_ids is not None and chunk.document_id not in allowed_doc_ids:
                        continue
                    if user_id and chunk.metadata.get("user_id", "default") != user_id:
                        continue
                    if workspace_id and chunk.metadata.get("workspace_id") != workspace_id:
                        continue
                    chunk_tokens = shard.tokenized_corpus[i]
                    chunk_token_set = set(chunk_tokens)
                    meaningful_matches = [
                        t
                        for t in chunk_tokens
                        if t in token_set
                        and t not in _BM25_STOPWORDS
                        and (len(t) >= 3 or "@" in t or t in {"hr", "ey", "hp", "ge", "ai", "ml"})
                    ]
                    exact_email_hit = any("@" in t and t in chunk_token_set for t in token_set)
                    exact_domain_hit = any("." in t and "@" not in t and t in chunk_token_set for t in token_set)
                    if meaningful_matches or exact_email_hit or exact_domain_hit:
                        assigned_score = float(score) if score > 0.0 else 0.06
                        if exact_email_hit:
                            assigned_score += 4.0
                        elif exact_domain_hit:
                            assigned_score += 1.5
                        scored_candidates.append((assigned_score, chunk))

            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            top_candidates = scored_candidates[:top_k]

            return [
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=round(score, 4),
                    filename=chunk.metadata.get("filename", "unknown"),
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    retrieval_method="bm25",
                    source_url=chunk.metadata.get("source_url"),
                    page_title=chunk.metadata.get("page_title"),
                    source_type=chunk.metadata.get("source_type") or chunk.metadata.get("source"),
                    crawl_collection_id=chunk.metadata.get("crawl_collection_id"),
                )
                for score, chunk in top_candidates
            ]

    def count(self) -> int:
        """Return the total number of indexed passages across all shards."""
        with self._lock:
            return self._total_count_unlocked()

    def shard_count(self) -> int:
        """Return the number of active tenant/workspace shards."""
        with self._lock:
            return len(self._shards)

    def delete_by_document(self, document_id: str, user_id: str) -> int:
        """Remove chunks belonging to document_id owned strictly by user_id and rebuild affected shard(s)."""
        if not user_id or not str(user_id).strip():
            raise ValueError("user_id is required for scoped BM25 document deletion.")
        uid = str(user_id)
        with self._lock:
            total_removed = 0
            for scope in [s for s in self._shards if s[0] == uid]:
                shard = self._shards[scope]
                kept_chunks: List[TextChunk] = []
                kept_tokens: List[List[str]] = []
                shard_removed = 0
                for chunk, tokens in zip(shard.chunks, shard.tokenized_corpus):
                    if chunk.document_id == document_id:
                        shard_removed += 1
                    else:
                        kept_chunks.append(chunk)
                        kept_tokens.append(tokens)
                if shard_removed:
                    total_removed += shard_removed
                    shard.chunks = kept_chunks
                    shard.tokenized_corpus = kept_tokens
                    if shard.chunks:
                        shard.rebuild()
                    else:
                        del self._shards[scope]
            return total_removed

    def delete_by_user(self, user_id: str) -> int:
        """Remove all shards belonging to a specific tenant user_id."""
        uid = str(user_id)
        with self._lock:
            removed = 0
            for scope in [s for s in self._shards if s[0] == uid]:
                removed += len(self._shards[scope].chunks)
                del self._shards[scope]
            for scope in [s for s in self._scope_sync_ts if s[0] == uid]:
                self._scope_sync_ts.pop(scope, None)
                self._scope_sync_sig.pop(scope, None)
            return removed

    def clear(self) -> None:
        """Clear all indexed data from all in-memory BM25 shards."""
        with self._lock:
            self._shards.clear()
            self._scope_sync_ts.clear()
            self._scope_sync_sig.clear()

    def has_document(self, document_id: str) -> bool:
        """Return True if at least one chunk for document_id is loaded in any shard."""
        with self._lock:
            return any(
                c.document_id == document_id
                for shard in self._shards.values()
                for c in shard.chunks
            )


def sync_bm25_index_from_db(
    db: Any,
    bm25_index: BM25Index,
    *,
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> int:
    """Hydrate and synchronize a BM25Index with persisted chunks in PostgreSQL/SQLite."""
    from app.db.models import DocumentChunkRecord, DocumentRecord

    active_q = (
        db.query(DocumentChunkRecord, DocumentRecord.filename)
        .join(DocumentRecord, DocumentChunkRecord.document_id == DocumentRecord.id)
        .filter(DocumentRecord.is_deleted.is_(False), DocumentRecord.status == "completed")
    )
    removed_q = db.query(DocumentRecord.id).filter(
        (DocumentRecord.is_deleted.is_(True)) | (DocumentRecord.status != "completed")
    )
    if owner_id:
        active_q = active_q.filter(DocumentChunkRecord.owner_id == owner_id)
        removed_q = removed_q.filter(DocumentRecord.owner_id == owner_id)
    if workspace_id:
        active_q = active_q.filter(DocumentChunkRecord.workspace_id == workspace_id)
        removed_q = removed_q.filter(DocumentRecord.workspace_id == workspace_id)

    rows = active_q.all()
    removed_doc_ids = {doc_id for (doc_id,) in removed_q.all()}

    upserts = [
        TextChunk(
            chunk_id=r.id,
            document_id=r.document_id,
            text=r.text,
            chunk_index=r.chunk_index,
            page_number=r.page_number,
            char_count=r.char_count,
            metadata={
                **(r.metadata_json or {}),
                "filename": (r.metadata_json or {}).get("filename") or doc_filename,
                "user_id": r.owner_id,
                "workspace_id": r.workspace_id,
            },
        )
        for r, doc_filename in rows
    ]

    added_or_updated, removed = bm25_index.sync_scope_chunks(
        upserts=upserts,
        removed_document_ids=removed_doc_ids,
        owner_id=owner_id,
        workspace_id=workspace_id,
    )
    if added_or_updated or removed:
        logger.info(
            "Synchronized BM25 index from persisted chunks (upserted=%s, removed=%s, total=%s)",
            added_or_updated,
            removed,
            bm25_index.count(),
        )
    return bm25_index.count()
