"""Abstract Base Class for Reranking Models.

Defines the interface for neural and algorithmic candidate rerankers.
"""

from abc import ABC, abstractmethod
from typing import List
from app.schemas.chat import RetrievedChunk


class BaseReranker(ABC):
    """Abstract contract for query-chunk reranking stages."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 4,
    ) -> List[RetrievedChunk]:
        """Score and re-order candidate passages against the query.
        
        Args:
            query: The user query string.
            chunks: Candidate passages retrieved by upstream retrieval stages.
            top_k: Number of highest-relevance passages to retain.
            
        Returns:
            Sorted list of RetrievedChunk objects with updated reranker scores.
        """
        pass
