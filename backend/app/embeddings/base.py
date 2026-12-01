"""Abstract Base Class for Embedding Providers.

Defines the interface for text-to-vector embedding models.
"""

from abc import ABC, abstractmethod
from typing import List


class BaseEmbeddingProvider(ABC):
    """Abstract contract for text vectorization models."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimensionality of this embedding model."""
        raise NotImplementedError

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Compute dense vector embeddings for a list of document strings."""
        raise NotImplementedError

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Compute a dense vector embedding for a single user query."""
        raise NotImplementedError
