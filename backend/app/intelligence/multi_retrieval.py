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
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """Execute searches for all queries and fuse candidate lists with RRF."""
        if not queries:
            return []
        if len(queries) == 1:
            return await asyncio.to_thread(
                self.retriever.search,
                query=queries[0],
                top_k=top_k,
                strategy=strategy,
                document_id=document_id,
                user_id=user_id,
                workspace_id=workspace_id,
                score_threshold=score_threshold,
            )

        # Run retrieval for each query in thread pool to prevent blocking event loop
        loop = asyncio.get_event_loop()
        search_tasks = [
            loop.run_in_executor(
                None,
                lambda q=query: self.retriever.search(
                    query=q,
                    top_k=max(top_k * 2, 8),
                    strategy=strategy,
                    document_id=document_id,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    score_threshold=score_threshold,
                ),
            )
            for query in queries
        ]

        candidate_lists = await asyncio.gather(*search_tasks)

        # Fuse candidate pools across all queries using Reciprocal Rank Fusion
        fused = reciprocal_rank_fusion(ranked_lists=candidate_lists, k=60)
        final_chunks = fused[:top_k]

        logger.info(
            f"Multi-query fusion completed across {len(queries)} queries: "
            f"retrieved {len(final_chunks)} consensus chunks"
        )
        return final_chunks
