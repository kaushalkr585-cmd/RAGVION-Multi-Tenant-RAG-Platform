"""FastEmbed BGE Embedding Provider.

Executes BAAI/bge-small-en-v1.5 using ONNX Runtime on CPU for low-memory,
high-throughput vector generation (~90MB RAM footprint).
"""

from typing import List, Optional
from fastembed import TextEmbedding
from app.core.config import get_settings
from app.core.errors import EmbeddingError
from app.embeddings.base import BaseEmbeddingProvider


class FastEmbedBGEProvider(BaseEmbeddingProvider):
    """Concrete embedding provider powered by FastEmbed's quantized ONNX runtime."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        settings = get_settings()
        self._model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self._dimension = settings.EMBEDDING_DIMENSION
        try:
            try:
                self._model = TextEmbedding(
                    model_name=self._model_name, local_files_only=True
                )
            except Exception:
                self._model = TextEmbedding(model_name=self._model_name)
        except Exception as e:
            raise EmbeddingError(
                f"Failed to initialize FastEmbed model '{self._model_name}': {str(e)}"
            ) from e

    @property
    def dimension(self) -> int:
        """Vector length produced by the model (384 for bge-small)."""
        return self._dimension

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate dense embeddings for a batch of text chunks.
        
        Args:
            texts: List of text strings to embed.
            
        Returns:
            List of 384-dimensional floating point vectors.
        """
        if not texts:
            return []
        try:
            # Smaller ONNX batches avoid worst-case sequence padding across 256-chunk default batches
            try:
                embeddings_generator = self._model.embed(texts, batch_size=32)
            except TypeError:
                embeddings_generator = self._model.embed(texts)
            return [vec.tolist() for vec in embeddings_generator]
        except Exception as e:
            raise EmbeddingError(f"Batch document embedding failed: {str(e)}") from e

    def embed_query(self, query: str) -> List[float]:
        """Generate a dense embedding for a single user query string.
        
        Args:
            query: User prompt or question string.
            
        Returns:
            384-dimensional floating point vector.
        """
        if not query or not query.strip():
            raise EmbeddingError("Cannot embed empty query string.")
        try:
            embeddings_generator = self._model.embed([query])
            return next(iter(embeddings_generator)).tolist()
        except Exception as e:
            raise EmbeddingError(f"Query embedding failed: {str(e)}") from e
