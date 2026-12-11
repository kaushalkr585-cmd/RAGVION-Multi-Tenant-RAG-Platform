"""Multi-Query Retrieval Execution and Fusion.

Executes multiple query variants (sub-queries from decomposition, HyDE passages,
or multi-query rephrasings) concurrently and aggregates results via Reciprocal Rank Fusion.
"""

import asyncio
from typing import List, Optional
from app.core.logging import get_logger
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid import HybridRetriever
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
    ) -> List[RetrievedChunk]:
        """Execute searches for all queries and fuse candidate lists with balanced RRF coverage."""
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
        per_query_k = max(top_k, 8)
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

        # Preserve best underlying dense cosine score before RRF assigns rank-based score
        dense_by_id: dict[str, Optional[float]] = {}
        for lst in candidate_lists:
            for c in lst:
                if c.dense_score is not None:
                    prev = dense_by_id.get(c.chunk_id)
                    if prev is None or c.dense_score > prev:
                        dense_by_id[c.chunk_id] = c.dense_score

        # Fuse candidate pools across all queries using Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(ranked_lists=candidate_lists, k=60)
        for c in fused:
            if c.chunk_id in dense_by_id:
                c.dense_score = dense_by_id[c.chunk_id]

        # Interleave top unique hits from every component query first so one side of a
        # multi-document comparison never crowds out the other component.
        target_limit = max(top_k, min(10, len(queries) * 3))
        balanced: List[RetrievedChunk] = []
        seen_ids: set[str] = set()
        max_per_list = max(2, target_limit // max(1, len(candidate_lists)))
        for idx in range(max_per_list):
            for lst in candidate_lists:
                if idx < len(lst):
                    cand = lst[idx]
                    if cand.chunk_id not in seen_ids:
                        seen_ids.add(cand.chunk_id)
                        balanced.append(cand)
                        if len(balanced) >= target_limit:
                            break
            if len(balanced) >= target_limit:
                break

        for cand in fused:
            if cand.chunk_id not in seen_ids:
                seen_ids.add(cand.chunk_id)
                balanced.append(cand)
                if len(balanced) >= target_limit:
                    break

        logger.info(
            f"Multi-query fusion completed across {len(queries)} queries: "
            f"retrieved {len(balanced)} balanced consensus chunks"
        )
        return balanced
