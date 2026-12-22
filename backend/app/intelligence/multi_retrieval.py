"""Multi-Query Retrieval Execution and Fusion.

Executes multiple query variants (sub-queries from decomposition, HyDE passages,
or multi-query rephrasings) concurrently and aggregates results via Reciprocal Rank Fusion.
"""

import asyncio
from typing import List, Optional
from app.core.logging import get_logger
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid import HybridRetriever, select_diverse_across_documents
from app.schemas.chat import RetrievedChunk
from app.schemas.retrieval import RetrievalStrategy

logger = get_logger(__name__)


class MultiQueryRetriever:
    """Dispatches multiple queries in parallel and fuses the retrieved chunk candidate pools."""

    def __init__(self, hybrid_retriever: HybridRetriever) -> None:
        """Initialize with underlying HybridRetriever orchestrator."""
        self.retriever = hybrid_retriever

    async def execute_multi_search(
        self,
        queries: List[str],
        top_k: int = 4,
        strategy: RetrievalStrategy = "hybrid",
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
        original_query: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Execute searches for all queries and return deduplicated, unified-score results capped at top_k."""
        if not queries:
            return []
        if len(queries) == 1:
            return await asyncio.to_thread(
                self.retriever.search,
                query=queries[0],
                top_k=top_k,
                strategy=strategy,
                document_id=document_id,
                document_ids=document_ids,
                user_id=user_id,
                workspace_id=workspace_id,
                score_threshold=score_threshold,
            )

        # Run retrieval for each query in thread pool to prevent blocking event loop
        loop = asyncio.get_running_loop()
        per_query_k = max(top_k * 2, 8)
        search_tasks = [
            loop.run_in_executor(
                None,
                lambda q=query: self.retriever.search(
                    query=q,
                    top_k=per_query_k,
                    strategy=strategy,
                    document_id=document_id,
                    document_ids=document_ids,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    score_threshold=score_threshold,
                ),
            )
            for query in queries
        ]

        candidate_lists = await asyncio.gather(*search_tasks)

        # Preserve best underlying dense cosine score & sub-query ranks before fusion
        dense_by_id: dict[str, Optional[float]] = {}
        dense_rank_by_id: dict[str, int] = {}
        bm25_rank_by_id: dict[str, int] = {}
        for lst in candidate_lists:
            for rank_idx, c in enumerate(lst, start=1):
                if c.dense_score is not None:
                    prev = dense_by_id.get(c.chunk_id)
                    if prev is None or c.dense_score > prev:
                        dense_by_id[c.chunk_id] = c.dense_score
                if c.retrieval_method in ("dense", "rrf", "cross_encoder") and c.chunk_id not in dense_rank_by_id:
                    dense_rank_by_id[c.chunk_id] = rank_idx
                if c.retrieval_method in ("bm25", "rrf", "cross_encoder") and c.chunk_id not in bm25_rank_by_id:
                    bm25_rank_by_id[c.chunk_id] = rank_idx

        # Fuse candidate pools across all queries using Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(ranked_lists=candidate_lists, k=self.retriever.settings.RRF_K)
        for orig_rank, c in enumerate(fused, start=1):
            if c.chunk_id in dense_by_id:
                c.dense_score = dense_by_id[c.chunk_id]
            c.original_rank = orig_rank
            c.rrf_score = round(c.score, 6)

        if strategy == "hybrid_rerank" and self.retriever.reranker is not None:
            rerank_query = original_query or " ; ".join(q.strip() for q in queries if q and q.strip())
            rerank_pool = fused[: max(top_k * 4, 16)]
            final_results = await asyncio.to_thread(
                lambda: self.retriever._calibrated_hybrid_rerank(
                    query=rerank_query,
                    rerank_pool=rerank_pool,
                    top_k=top_k,
                    dense_rank_by_id=dense_rank_by_id,
                    bm25_rank_by_id=bm25_rank_by_id,
                )
            )
        else:
            fused.sort(key=lambda c: (c.score, -(c.original_rank or 9999), c.chunk_id), reverse=True)
            final_results = select_diverse_across_documents(
                query=original_query or " ".join(queries),
                ranked_chunks=fused,
                top_k=top_k,
                document_ids=document_ids,
            )

        logger.info(
            f"Multi-query fusion completed across {len(queries)} queries (strategy={strategy}): "
            f"returned {len(final_results)} sorted chunks (top_k={top_k})"
        )
        return final_results
