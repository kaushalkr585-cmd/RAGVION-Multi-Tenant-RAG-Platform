"""Chunking Strategy Factory.

Provides a unified factory method to instantiate any of the 4 chunking algorithms
(Fixed, Recursive, Semantic, Agentic) by name.
"""

from typing import Literal, Optional
from app.chunking.agentic import AgenticChunker
from app.chunking.base import BaseChunker
from app.chunking.fixed import FixedSizeChunker
from app.chunking.recursive import RecursiveChunker
from app.chunking.semantic import SemanticChunker

ChunkingStrategy = Literal["fixed", "recursive", "semantic", "agentic"]


def get_chunker(
    strategy: ChunkingStrategy = "recursive",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    **kwargs,
) -> BaseChunker:
    """Instantiate a chunker implementation matching the requested strategy name.
    
    Args:
        strategy: One of 'fixed', 'recursive', 'semantic', or 'agentic'.
        chunk_size: Target size in characters per chunk.
        chunk_overlap: Overlap in characters between adjacent chunks.
        **kwargs: Additional strategy-specific arguments (e.g. percentile_threshold).
        
    Returns:
        Concrete BaseChunker instance.
        
    Raises:
        ValueError: If an unrecognized strategy name is provided.
    """
    strategy_clean = strategy.lower().strip()

    if strategy_clean == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif strategy_clean == "recursive":
        return RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    elif strategy_clean == "semantic":
        percentile = kwargs.get("percentile_threshold", 85.0)
        min_size = kwargs.get("min_chunk_size", min(150, max(50, chunk_size // 3)))
        max_size = kwargs.get("max_chunk_size", max(chunk_size, 800))
        embedder = kwargs.get("embedder") or kwargs.get("embedding_provider")
        return SemanticChunker(
            embedding_provider=embedder,
            percentile_threshold=percentile,
            min_chunk_size=min_size,
            max_chunk_size=max_size,
        )
    elif strategy_clean == "agentic":
        llm_client = kwargs.get("llm_client")
        return AgenticChunker(
            llm_client=llm_client,
            chunk_size=max(chunk_size, 600),
            chunk_overlap=chunk_overlap,
        )
    else:
        valid_strategies = ["fixed", "recursive", "semantic", "agentic"]
        raise ValueError(
            f"Unknown chunking strategy '{strategy}'. Supported strategies: {valid_strategies}"
        )
