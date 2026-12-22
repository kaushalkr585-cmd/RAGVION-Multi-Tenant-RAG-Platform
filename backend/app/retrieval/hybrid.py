"""Unified Hybrid Retrieval Orchestrator.

Combines Dense Semantic Vector Search (Qdrant), Sparse Lexical Search (BM25),
Reciprocal Rank Fusion (RRF), and Cross-Encoder neural reranking with configurable
strategy dispatching and score threshold gating.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from collections import OrderedDict
import re
from threading import Lock
import time
from typing import Any, Callable, Dict, Generator, List, Optional
from app.core.config import get_settings
from app.core.logging import get_logger
from app.embeddings.base import BaseEmbeddingProvider
from app.reranking.base import BaseReranker
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import RetrievedChunk
from app.schemas.retrieval import (
    RetrievalComparisonResponse,
    RetrievalMetrics,
    RetrievalResponse,
    RetrievalStrategy,
    StrategyComparisonItem,
)

logger = get_logger(__name__)
_HYBRID_SEARCH_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ragvion-hybrid")

_TARGETED_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "what", "when", "where",
    "which", "who", "whom", "whose", "why", "how", "are", "was", "were", "have",
    "has", "had", "does", "did", "can", "could", "will", "would", "should", "find",
    "give", "tell", "show", "pull", "fetch", "get", "extract", "search", "lookup",
    "please", "uploaded", "upload", "attached", "file", "files", "pdf", "pdfs",
    "doc", "docs", "docx", "xlsx", "csv", "document", "documents", "address",
    "listed", "present", "available", "me", "my", "our", "your", "of", "in", "on",
    "at", "to", "is", "be", "an", "a", "it",
})
_CONTACT_INTENT_RE = re.compile(
    r"\b(email|e-mail|mail|contact|hr|recruiter|recruiting|talent|hiring|reach\s+out|careers?)\b",
    flags=re.IGNORECASE,
)
_EMAIL_EXTRACT_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def build_targeted_entity_query(query: str) -> Optional[str]:
    """Build a focused secondary lexical query for entity/email/table lookups when initial recall is weak."""
    raw = (query or "").strip()
    if not raw:
        return None
    emails = _EMAIL_EXTRACT_RE.findall(raw)
    words = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9\-]*\b", raw)
    entities = [
        w for w in words
        if w.lower() not in _TARGETED_STOPWORDS
        and (len(w) >= 3 or w.isupper() or w.lower() in {"hr", "ey", "hp", "ge", "ai", "ml"})
    ]
    is_contact = bool(_CONTACT_INTENT_RE.search(raw))
    if not emails and not entities:
        return None
    terms: List[str] = []
    seen: set[str] = set()
    for t in [*emails, *entities]:
        low = t.lower()
        if low not in seen:
            terms.append(t)
            seen.add(low)
    if is_contact:
        for syn in ("email", "hr", "contact", "recruiter"):
            if syn not in seen:
                terms.append(syn)
                seen.add(syn)
    expanded = " ".join(terms[:12]).strip()
    return expanded if expanded and expanded.lower() != raw.lower() else None


def _deduplicate_chunks(chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """Remove duplicate or near-identical passages by chunk ID, prefix, or high token overlap."""
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    accepted_token_sets: List[set[str]] = []
    unique: List[RetrievedChunk] = []
    for c in chunks:
        if c.chunk_id in seen_ids:
            continue
        words = (c.text or "").strip().lower().split()
        norm_prefix = " ".join(words[:30])
        if norm_prefix and norm_prefix in seen_prefixes:
            continue
        token_set = set(words)
        is_near_duplicate = False
        if len(token_set) >= 12:
            for prev_tokens in accepted_token_sets:
                union_len = len(token_set | prev_tokens)
                if union_len > 0 and (len(token_set & prev_tokens) / union_len) >= 0.85:
                    is_near_duplicate = True
                    break
        if is_near_duplicate:
            continue
        seen_ids.add(c.chunk_id)
        if norm_prefix:
            seen_prefixes.add(norm_prefix)
        if token_set:
            accepted_token_sets.append(token_set)
        unique.append(c)
    return unique


_DIVERSITY_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "for", "with", "from", "that", "this", "these",
    "those", "to", "in", "on", "of", "at", "by", "as", "is", "are", "was", "were",
    "be", "been", "being", "my", "your", "our", "their", "its", "me", "us", "you",
    "what", "where", "when", "which", "who", "how", "why", "can", "could", "would",
    "should", "will", "find", "give", "show", "tell", "write", "draft", "create",
    "generate", "make", "using", "about", "into", "please", "uploaded", "upload",
    "attached", "pdf", "doc", "docs", "docx", "file", "files", "document", "documents",
    "address", "professional", "cold", "outreach", "highlighting", "based", "from",
    "mentioned", "listed", "present", "available", "names", "name", "extract",
})


def _query_content_terms(query: str) -> set[str]:
    return {
        t for t in re.findall(r"\b[a-z0-9]+\b", (query or "").lower())
        if t not in _DIVERSITY_STOPWORDS and (len(t) >= 3 or t in {"hr", "ey", "hp", "ge", "ai", "ml"})
    }


def select_diverse_across_documents(
    *,
    query: str,
    ranked_chunks: List[RetrievedChunk],
    top_k: int,
    document_ids: Optional[List[str]] = None,
) -> List[RetrievedChunk]:
    """Ensure multi-document queries do not let one repetitive PDF starve other relevant docs.

    Uses relevance-gated marginal query-term coverage: an unrepresented document earns a
    reserved slot only when its top candidate clears a quality bar AND covers at least one
    query content term not already covered by higher-ranked selected chunks.
    """
    if not ranked_chunks or top_k <= 0:
        return []
    distinct_docs = list(dict.fromkeys(c.document_id for c in ranked_chunks if c.document_id))
    multi_doc_active = len(distinct_docs) >= 2 or (document_ids is not None and len(document_ids) >= 2)
    if not multi_doc_active or top_k < 2:
        selected_single = ranked_chunks[:top_k]
        return [
            item.model_copy(update={"final_rank": final_rank})
            for final_rank, item in enumerate(selected_single, start=1)
        ]

    query_terms = _query_content_terms(query)
    top_score = max(float(c.score or 0.0) for c in ranked_chunks) or 1.0

    def _chunk_filename_terms(c: RetrievedChunk) -> set[str]:
        fname_words = set(re.findall(r"[a-z0-9]+", (c.filename or "").lower()))
        return {t for t in query_terms if t in fname_words}

    def _chunk_body_terms(c: RetrievedChunk) -> set[str]:
        low = (c.text or "").lower()
        return {t for t in query_terms if t in low}

    def _chunk_terms(c: RetrievedChunk) -> set[str]:
        # Include filename word tokens generically so queries referencing a document
        # by filename/type (e.g. "resume", "policy", "invoice") credit that document.
        return _chunk_body_terms(c) | _chunk_filename_terms(c)

    # If the query explicitly names a strict subset of active documents by filename token
    # (e.g., "... in my resume?"), deprioritize chunks from non-targeted documents that
    # have zero body-term matches so they cannot crowd out additional chunks from the
    # targeted document (cross-document queries where the other doc actually matches a
    # query term like "ibm" or "email" remain completely unaffected).
    targeted_docs = {
        c.document_id for c in ranked_chunks if c.document_id and _chunk_filename_terms(c)
    }
    ordered_pool = ranked_chunks
    if query_terms and targeted_docs and len(targeted_docs) < len(distinct_docs):
        primary_chunks = [
            c for c in ranked_chunks
            if c.document_id in targeted_docs or bool(_chunk_body_terms(c))
        ]
        secondary_chunks = [
            c for c in ranked_chunks
            if c.document_id not in targeted_docs and not _chunk_body_terms(c)
        ]
        if primary_chunks and secondary_chunks:
            ordered_pool = primary_chunks + secondary_chunks

    top_rerank = max((float(c.rerank_score) for c in ordered_pool if c.rerank_score is not None), default=0.0)

    def _passes_diversity_floor(c: RetrievedChunk, has_uncovered_filename_match: bool = False) -> bool:
        if has_uncovered_filename_match:
            if c.dense_score is not None and float(c.dense_score) >= 0.50:
                return True
            if c.dense_score is None and float(c.score or 0.0) >= top_score * 0.25:
                return True
        if c.rerank_score is not None:
            # Accept if strong cross-encoder match OR competitive relative to top rerank + strong dense match.
            rel_rerank_ok = top_rerank > 0.0 and float(c.rerank_score) >= top_rerank * 0.40
            dense_ok = c.dense_score is not None and float(c.dense_score) >= 0.48
            return (float(c.rerank_score) >= 0.30 or (rel_rerank_ok and dense_ok)) and float(c.score or 0.0) >= top_score * 0.28
        if c.dense_score is not None:
            return float(c.dense_score) >= 0.45 and float(c.score or 0.0) >= top_score * 0.45
        return float(c.score or 0.0) >= top_score * 0.50

    selected: List[RetrievedChunk] = [ordered_pool[0]]
    selected_ids: set[str] = {ordered_pool[0].chunk_id}
    covered_docs: set[str] = {ordered_pool[0].document_id}
    covered_terms: set[str] = _chunk_terms(ordered_pool[0])

    # Reserve at most 1 slot per additional relevant document that adds uncovered query evidence.
    if query_terms:
        for candidate in ordered_pool[1:]:
            if len(selected) >= top_k:
                break
            if candidate.document_id in covered_docs or candidate.chunk_id in selected_ids:
                continue
            cand_fname_terms = _chunk_filename_terms(candidate)
            has_uncovered_fname = bool(cand_fname_terms - covered_terms)
            if not _passes_diversity_floor(candidate, has_uncovered_filename_match=has_uncovered_fname):
                continue
            cand_terms = _chunk_terms(candidate)
            if cand_terms - covered_terms:
                selected.append(candidate)
                selected_ids.add(candidate.chunk_id)
                covered_docs.add(candidate.document_id)
                covered_terms.update(cand_terms)

    # Fill remaining slots strictly in prioritized ranked order.
    for candidate in ordered_pool:
        if len(selected) >= top_k:
            break
        if candidate.chunk_id not in selected_ids:
            selected.append(candidate)
            selected_ids.add(candidate.chunk_id)

    return [
        item.model_copy(update={"final_rank": final_rank})
        for final_rank, item in enumerate(selected, start=1)
    ]


class HybridRetriever:
    """Enterprise multi-stage retrieval orchestrator."""

    def __init__(
        self,
        vector_store: QdrantVectorStore,
        embedder: BaseEmbeddingProvider,
        bm25_index: BM25Index,
        reranker: Optional[BaseReranker] = None,
    ) -> None:
        """Initialize hybrid retriever with underlying storage and models."""
        self.vector_store = vector_store
        self.embedder = embedder
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.settings = get_settings()
        self._query_embedding_cache: OrderedDict[tuple[str, str], tuple[float, ...]] = OrderedDict()
        self._query_embedding_lock = Lock()

    def _embed_query_cached(self, query: str) -> List[float]:
        """Reuse workspace-independent query vectors without holding the cache lock during inference."""
        model_name = str(getattr(self.embedder, "_model_name", type(self.embedder).__name__))
        fingerprint = hashlib.sha256(query.encode("utf-8")).hexdigest()
        key = (model_name, fingerprint)
        with self._query_embedding_lock:
            cached = self._query_embedding_cache.get(key)
            if cached is not None:
                self._query_embedding_cache.move_to_end(key)
                return list(cached)

        # Compute expensive ONNX embedding inference OUTSIDE the global cache lock
        vector = tuple(float(value) for value in self.embedder.embed_query(query))
        with self._query_embedding_lock:
            self._query_embedding_cache[key] = vector
            self._query_embedding_cache.move_to_end(key)
            if len(self._query_embedding_cache) > 1024:
                self._query_embedding_cache.popitem(last=False)
        return list(vector)

    def _calibrated_hybrid_rerank(
        self,
        *,
        query: str,
        rerank_pool: List[RetrievedChunk],
        top_k: int,
        dense_rank_by_id: Dict[str, int],
        bm25_rank_by_id: Dict[str, int],
        document_ids: Optional[List[str]] = None,
    ) -> List[RetrievedChunk]:
        """Blend calibrated cross-encoder scores with RRF consensus while preserving high-consensus anchors."""
        if not rerank_pool or not self.reranker:
            return []

        if hasattr(self.reranker, "score_candidates"):
            scored_triples = self.reranker.score_candidates(query=query, chunks=rerank_pool)
        else:
            fallback_res = self.reranker.rerank(
                query=query, chunks=rerank_pool, top_k=len(rerank_pool)
            )
            by_id = {c.chunk_id: c.score for c in fallback_res}
            scored_triples = [
                (
                    float(by_id.get(c.chunk_id, 0.0)),
                    max(0.0, min(1.0, float(by_id.get(c.chunk_id, 0.0)))),
                    c,
                )
                for c in rerank_pool
            ]

        raw_vals = [raw for raw, _, _ in scored_triples]
        min_raw = min(raw_vals) if raw_vals else 0.0
        max_raw = max(raw_vals) if raw_vals else 0.0
        span = max_raw - min_raw

        max_rrf = max(
            (float(c.rrf_score if c.rrf_score is not None else c.score) for c in rerank_pool),
            default=1.0,
        ) or 1.0

        blended_items: List[tuple[float, int, str, RetrievedChunk]] = []
        for idx, (raw_ce, cal_ce, chunk) in enumerate(scored_triples, start=1):
            orig_rank = chunk.original_rank or idx
            orig_rrf = float(chunk.rrf_score if chunk.rrf_score is not None else chunk.score)

            pool_minmax = ((raw_ce - min_raw) / span) if span > 1e-9 else cal_ce
            ce_norm = max(0.0, min(1.0, 0.85 * cal_ce + 0.15 * pool_minmax))

            rrf_rel = orig_rrf / max_rrf
            rank_decay = 1.0 / (1.0 + 0.35 * max(0, orig_rank - 1))
            rrf_norm = 0.55 * rrf_rel + 0.45 * rank_decay

            in_dense = chunk.chunk_id in dense_rank_by_id
            in_bm25 = chunk.chunk_id in bm25_rank_by_id
            bm25_r = bm25_rank_by_id.get(chunk.chunk_id, 9999)
            consensus_bonus = 0.12 if (in_dense and in_bm25) else 0.0
            anchor_bonus = (
                0.15
                if (orig_rank <= top_k and ((in_dense and in_bm25) or bm25_r <= 2))
                else 0.0
            )
            tail_adjustment = -0.08 if (orig_rank > top_k and cal_ce < 0.75) else 0.0

            raw_final = max(
                0.0,
                0.50 * ce_norm
                + 0.50 * rrf_norm
                + consensus_bonus
                + anchor_bonus
                + tail_adjustment,
            )
            final_score = min(1.0, raw_final)
            rerank_method = (
                "heuristic_overlap"
                if bool(getattr(self.reranker, "_fallback_mode", False))
                else "cross_encoder"
            )
            updated = chunk.model_copy(
                update={
                    "score": round(final_score, 4),
                    "retrieval_method": rerank_method,
                    "original_rank": orig_rank,
                    "rrf_score": round(orig_rrf, 6),
                    "rerank_score": round(ce_norm, 4),
                }
            )
            blended_items.append((round(raw_final, 6), -orig_rank, chunk.chunk_id, updated))

        blended_items.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        deduped_pool = _deduplicate_chunks([item[3] for item in blended_items])
        return select_diverse_across_documents(
            query=query,
            ranked_chunks=deduped_pool,
            top_k=top_k,
            document_ids=document_ids,
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        strategy: RetrievalStrategy = "hybrid",
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """Execute retrieval across the chosen strategy.
        
        Args:
            query: User search query.
            top_k: Number of final passages to return.
            strategy: 'dense', 'bm25', 'hybrid', or 'hybrid_rerank'.
            document_id: Optional document scope filter.
            document_ids: Optional list of active documents to restrict retrieval scope.
            user_id: Optional tenant scope filter for document access isolation.
            workspace_id: Optional workspace scope filter.
            score_threshold: Minimum acceptable relevance score.
            
        Returns:
            Ranked list of context passages.
        """
        response = self.search_with_metrics(
            query=query,
            top_k=top_k,
            strategy=strategy,
            document_id=document_id,
            document_ids=document_ids,
            user_id=user_id,
            workspace_id=workspace_id,
            score_threshold=score_threshold,
        )
        return response.results

    def search_with_metrics(
        self,
        query: str,
        top_k: int = 4,
        strategy: RetrievalStrategy = "hybrid",
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
        stage_callback: Optional[Callable[..., None]] = None,
    ) -> RetrievalResponse:
        """Execute retrieval and compute granular stage latencies and candidate metrics."""
        start_time = time.perf_counter()
        embed_latency_ms: Optional[float] = None
        dense_latency_ms: Optional[float] = None
        bm25_latency_ms: Optional[float] = None
        rerank_latency_ms: Optional[float] = None
        dense_search_executed = False
        bm25_executed = False
        reranking_executed = False
        total_candidates = 0

        @contextmanager
        def measured_stage(name: str, metadata: Optional[Dict[str, Any]] = None) -> Generator[None, None, None]:
            started_perf = time.perf_counter()
            started_at = datetime.now(timezone.utc)
            status_value = "completed"
            error_message = None
            try:
                yield
            except Exception as exc:
                status_value = "failed"
                error_message = str(exc)
                raise
            finally:
                ended_at = datetime.now(timezone.utc)
                duration_ms = (time.perf_counter() - started_perf) * 1000.0
                if stage_callback:
                    stage_callback(
                        name=name,
                        start_time=started_at,
                        end_time=ended_at,
                        duration_ms=duration_ms,
                        metadata=metadata or {},
                        status=status_value,
                        status_message=error_message,
                    )

        # Effective score threshold from param or global settings
        cutoff = score_threshold if score_threshold is not None else self.settings.RETRIEVAL_SCORE_THRESHOLD

        if strategy == "dense":
            te = time.perf_counter()
            with measured_stage("Query Embedding", {"provider": type(self.embedder).__name__}):
                query_vector = self._embed_query_cached(query)
            embed_latency_ms = (time.perf_counter() - te) * 1000.0
            t0 = time.perf_counter()
            with measured_stage("Vector Search", {"top_k": top_k}):
                results = self.vector_store.search(
                    query_vector=query_vector,
                    top_k=top_k,
                    document_id=document_id,
                    document_ids=document_ids,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
            for rank_idx, r in enumerate(results, start=1):
                r.dense_score = r.score
                r.original_rank = rank_idx
                r.final_rank = rank_idx
            dense_latency_ms = (time.perf_counter() - t0) * 1000.0
            dense_search_executed = True
            total_candidates = len(results)

        elif strategy == "bm25":
            t0 = time.perf_counter()
            with measured_stage("BM25 Retrieval", {"top_k": top_k}):
                results = self.bm25_index.search(
                    query=query,
                    top_k=top_k,
                    document_id=document_id,
                    document_ids=document_ids,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
            for rank_idx, r in enumerate(results, start=1):
                r.original_rank = rank_idx
                r.final_rank = rank_idx
            bm25_latency_ms = (time.perf_counter() - t0) * 1000.0
            bm25_executed = True
            total_candidates = len(results)

        elif strategy in ("hybrid", "hybrid_rerank"):
            candidate_pool_size = max(top_k * 5, 20)

            # Run BM25 lexical search concurrently while embedding + Qdrant vector search execute
            def _run_bm25():
                b_started_at = datetime.now(timezone.utc)
                b_t0 = time.perf_counter()
                b_status = "completed"
                b_err: Optional[str] = None
                b_res: List[RetrievedChunk] = []
                try:
                    b_res = self.bm25_index.search(
                        query=query,
                        top_k=candidate_pool_size,
                        document_id=document_id,
                        document_ids=document_ids,
                        user_id=user_id,
                        workspace_id=workspace_id,
                    )
                except Exception as exc:
                    b_status = "failed"
                    b_err = str(exc)
                    raise
                finally:
                    b_dur = (time.perf_counter() - b_t0) * 1000.0
                    b_ended_at = datetime.now(timezone.utc)
                return b_res, b_dur, b_started_at, b_ended_at, b_status, b_err

            bm25_future = _HYBRID_SEARCH_POOL.submit(_run_bm25)

            # Stage 1: Query Embedding + Dense Retrieval
            te = time.perf_counter()
            with measured_stage("Query Embedding", {"provider": type(self.embedder).__name__}):
                query_vector = self._embed_query_cached(query)
            embed_latency_ms = (time.perf_counter() - te) * 1000.0
            t0 = time.perf_counter()
            with measured_stage("Vector Search", {"top_k": candidate_pool_size}):
                dense_candidates = self.vector_store.search(
                    query_vector=query_vector,
                    top_k=candidate_pool_size,
                    document_id=document_id,
                    document_ids=document_ids,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
            dense_latency_ms = (time.perf_counter() - t0) * 1000.0
            dense_search_executed = True

            # Join Stage 2: BM25 Sparse Retrieval
            bm25_candidates, bm25_latency_ms, b_started_at, b_ended_at, b_status, b_err = (
                bm25_future.result()
            )
            bm25_executed = True
            if stage_callback:
                stage_callback(
                    name="BM25 Retrieval",
                    start_time=b_started_at,
                    end_time=b_ended_at,
                    duration_ms=bm25_latency_ms,
                    metadata={"top_k": candidate_pool_size},
                    status=b_status,
                    status_message=b_err,
                )

            # Stage 2b: When 2-6 documents are active in scope, supplement the global pool
            # with per-document candidates so a large/repetitive PDF cannot crowd other docs out.
            suppl_doc_ids: List[str] = []
            if document_ids and 2 <= len(document_ids) <= 6:
                suppl_doc_ids = list(dict.fromkeys(d for d in document_ids if d))
            elif document_id is None and document_ids is None and user_id and hasattr(self.bm25_index, "get_chunks_for_user"):
                user_doc_ids = list(
                    dict.fromkeys(
                        c.document_id
                        for c in self.bm25_index.get_chunks_for_user(
                            user_id=user_id,
                            workspace_id=workspace_id,
                        )
                        if getattr(c, "document_id", None)
                    )
                )
                if 2 <= len(user_doc_ids) <= 6:
                    suppl_doc_ids = user_doc_ids

            if suppl_doc_ids:
                per_doc_k = max(top_k, 4)
                existing_dense_ids = {c.chunk_id for c in dense_candidates}
                existing_bm25_ids = {c.chunk_id for c in bm25_candidates}
                for sub_doc_id in suppl_doc_ids:
                    if sum(1 for c in dense_candidates if c.document_id == sub_doc_id) < 2:
                        extra_dense = self.vector_store.search(
                            query_vector=query_vector,
                            top_k=per_doc_k,
                            document_id=sub_doc_id,
                            document_ids=None,
                            user_id=user_id,
                            workspace_id=workspace_id,
                        )
                        for ec in extra_dense:
                            if ec.chunk_id not in existing_dense_ids:
                                dense_candidates.append(ec)
                                existing_dense_ids.add(ec.chunk_id)
                    if sum(1 for c in bm25_candidates if c.document_id == sub_doc_id) < 2:
                        extra_bm25 = self.bm25_index.search(
                            query=query,
                            top_k=per_doc_k,
                            document_id=sub_doc_id,
                            document_ids=None,
                            user_id=user_id,
                            workspace_id=workspace_id,
                        )
                        for ec in extra_bm25:
                            if ec.chunk_id not in existing_bm25_ids:
                                bm25_candidates.append(ec)
                                existing_bm25_ids.add(ec.chunk_id)
                dense_candidates.sort(key=lambda c: float(c.score or 0.0), reverse=True)
                bm25_candidates.sort(key=lambda c: float(c.score or 0.0), reverse=True)

            # Stage 3: Reciprocal Rank Fusion (preserving underlying Qdrant cosine score)
            dense_score_by_id = {c.chunk_id: c.score for c in dense_candidates}
            dense_rank_by_id = {c.chunk_id: i for i, c in enumerate(dense_candidates, start=1)}
            bm25_rank_by_id = {c.chunk_id: i for i, c in enumerate(bm25_candidates, start=1)}
            with measured_stage("Reciprocal Rank Fusion", {"rrf_k": self.settings.RRF_K}):
                fused_candidates = reciprocal_rank_fusion(
                    ranked_lists=[dense_candidates, bm25_candidates],
                    k=self.settings.RRF_K,
                )
            for orig_rank, fc in enumerate(fused_candidates, start=1):
                fc.dense_score = dense_score_by_id.get(fc.chunk_id)
                fc.original_rank = orig_rank
                fc.rrf_score = round(fc.score, 6)
            fused_candidates = _deduplicate_chunks(fused_candidates)
            total_candidates = len(fused_candidates)

            if strategy == "hybrid_rerank" and self.reranker:
                # Stage 4: Calibrated Cross-Encoder Reranking blended with RRF Consensus
                t2 = time.perf_counter()
                rerank_pool = fused_candidates[:candidate_pool_size]
                if suppl_doc_ids:
                    # Guarantee every active document with fused hits has representation in rerank_pool.
                    pool_ids = {c.chunk_id for c in rerank_pool}
                    per_doc_keep = max(top_k, 3)
                    for sub_doc_id in suppl_doc_ids:
                        doc_in_pool = sum(1 for c in rerank_pool if c.document_id == sub_doc_id)
                        if doc_in_pool < per_doc_keep:
                            for fc in fused_candidates:
                                if fc.document_id == sub_doc_id and fc.chunk_id not in pool_ids:
                                    rerank_pool.append(fc)
                                    pool_ids.add(fc.chunk_id)
                                    doc_in_pool += 1
                                    if doc_in_pool >= per_doc_keep:
                                        break
                with measured_stage("Cross-Encoder Reranking", {"candidate_count": len(rerank_pool), "top_k": top_k}):
                    results = self._calibrated_hybrid_rerank(
                        query=query,
                        rerank_pool=rerank_pool,
                        top_k=top_k,
                        dense_rank_by_id=dense_rank_by_id,
                        bm25_rank_by_id=bm25_rank_by_id,
                        document_ids=suppl_doc_ids or document_ids,
                    )
                rerank_latency_ms = (time.perf_counter() - t2) * 1000.0
                reranking_executed = True
            else:
                results = select_diverse_across_documents(
                    query=query,
                    ranked_chunks=fused_candidates,
                    top_k=top_k,
                    document_ids=suppl_doc_ids or document_ids,
                )

        else:
            raise ValueError(f"Unsupported retrieval strategy: '{strategy}'")

        # Apply score threshold gating
        if cutoff > 0.0:
            with measured_stage("Relevance Filtering", {"score_threshold": cutoff, "input_count": len(results)}):
                results = [c for c in results if c.score >= cutoff]
                for final_idx, r in enumerate(results, start=1):
                    r.final_rank = final_idx

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        metrics = RetrievalMetrics(
            strategy=strategy,
            total_candidates_considered=total_candidates,
            returned_count=len(results),
            latency_ms=round(total_latency_ms, 2),
            embed_latency_ms=round(embed_latency_ms, 2) if embed_latency_ms is not None else None,
            dense_latency_ms=round(dense_latency_ms, 2) if dense_latency_ms is not None else None,
            bm25_latency_ms=round(bm25_latency_ms, 2) if bm25_latency_ms is not None else None,
            rerank_latency_ms=round(rerank_latency_ms, 2) if rerank_latency_ms is not None else None,
            dense_search_executed=dense_search_executed,
            bm25_executed=bm25_executed,
            reranking_executed=reranking_executed,
        )

        logger.info(
            f"Executed strategy '{strategy}' for query: '{query[:60]}' | "
            f"returned={len(results)} | latency={metrics.latency_ms}ms"
        )

        return RetrievalResponse(
            query=query,
            strategy=strategy,
            results=results,
            metrics=metrics,
        )

    def search_secondary_targeted(
        self,
        *,
        query: str,
        top_k: int = 4,
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Run a focused tenant-scoped lexical secondary retrieval pass before declaring absence."""
        targeted_q = build_targeted_entity_query(query)
        if not targeted_q:
            return []
        pool_k = max(top_k * 2, 8)
        bm25_hits = self.bm25_index.search(
            query=targeted_q,
            top_k=pool_k,
            document_id=document_id,
            document_ids=document_ids,
            user_id=user_id,
            workspace_id=workspace_id,
        )
        # Prefer rows containing exact email matches or strong entity matches when contact info is requested.
        is_contact = bool(_CONTACT_INTENT_RE.search(query or ""))
        if is_contact and bm25_hits:
            raw_entities = [
                w.lower()
                for w in re.findall(r"\b[A-Za-z0-9][A-Za-z0-9\-]*\b", query or "")
                if w.lower() not in _TARGETED_STOPWORDS
                and w.lower() not in {"email", "mail", "hr", "contact", "recruiter", "recruiting", "talent", "hiring"}
                and (len(w) >= 3 or w.isupper() or w.lower() in {"ey", "hp", "ge"})
            ]
            def _rank_key(c: RetrievedChunk) -> tuple[int, int, float]:
                low_text = (c.text or "").lower()
                has_email = 1 if _EMAIL_EXTRACT_RE.search(c.text or "") else 0
                has_entity = 1 if (not raw_entities or any(e in low_text for e in raw_entities)) else 0
                return (has_email and has_entity, has_entity, float(c.score))
            bm25_hits.sort(key=_rank_key, reverse=True)
        for rank_idx, item in enumerate(bm25_hits[:top_k], start=1):
            item.original_rank = rank_idx
            item.final_rank = rank_idx
        return bm25_hits[:top_k]

    def compare_strategies(
        self,
        query: str,
        top_k: int = 4,
        document_id: Optional[str] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> RetrievalComparisonResponse:
        """Run all 4 strategies on the same query to compare ranking, overlap, and latencies."""
        strategies: List[RetrievalStrategy] = ["dense", "bm25", "hybrid", "hybrid_rerank"]
        outputs: Dict[str, StrategyComparisonItem] = {}

        for strat in strategies:
            resp = self.search_with_metrics(
                query=query,
                top_k=top_k,
                strategy=strat,
                document_id=document_id,
                user_id=user_id,
                workspace_id=workspace_id,
            )
            top_chunk = resp.results[0] if resp.results else None
            outputs[strat] = StrategyComparisonItem(
                strategy=strat,
                chunks=resp.results,
                top_chunk_id=top_chunk.chunk_id if top_chunk else None,
                top_chunk_score=top_chunk.score if top_chunk else None,
                latency_ms=resp.metrics.latency_ms,
            )

        # Compute Jaccard overlap between retrieved chunk ID sets
        dense_ids = set(c.chunk_id for c in outputs["dense"].chunks)
        bm25_ids = set(c.chunk_id for c in outputs["bm25"].chunks)
        hybrid_ids = set(c.chunk_id for c in outputs["hybrid"].chunks)
        rerank_ids = set(c.chunk_id for c in outputs["hybrid_rerank"].chunks)

        def jaccard(s1: set, s2: set) -> float:
            if not s1 and not s2:
                return 1.0
            union = s1.union(s2)
            if not union:
                return 0.0
            return round(len(s1.intersection(s2)) / len(union), 4)

        overlap_analysis: Dict[str, Any] = {
            "dense_count": len(dense_ids),
            "bm25_count": len(bm25_ids),
            "dense_bm25_overlap_ratio": jaccard(dense_ids, bm25_ids),
            "hybrid_dense_overlap_ratio": jaccard(hybrid_ids, dense_ids),
            "hybrid_bm25_overlap_ratio": jaccard(hybrid_ids, bm25_ids),
            "rerank_vs_hybrid_overlap_ratio": jaccard(rerank_ids, hybrid_ids),
            "rank_agreement_top_1": (
                outputs["dense"].top_chunk_id == outputs["bm25"].top_chunk_id
            ),
        }

        summary = (
            f"Comparison completed for query '{query[:50]}...'. "
            f"Dense & BM25 overlap is {round(overlap_analysis['dense_bm25_overlap_ratio'] * 100, 1)}%. "
            f"Hybrid RRF combined both into {len(hybrid_ids)} distinct chunks. "
            f"Cross-Encoder reranked the candidate pool in {outputs['hybrid_rerank'].latency_ms} ms."
        )

        return RetrievalComparisonResponse(
            query=query,
            strategies=outputs,
            overlap_analysis=overlap_analysis,
            summary=summary,
        )
