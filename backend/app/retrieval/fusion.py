"""Reciprocal Rank Fusion (RRF) Implementation.

Merges and ranks candidate chunks retrieved from multiple disparate retrieval
systems (e.g., Dense Vector Search and BM25 Lexical Search) using rank reciprocal scoring.
"""

from typing import Dict, List, Optional
from app.schemas.chat import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievedChunk]],
    k: int = 60,
    weights: Optional[List[float]] = None,
) -> List[RetrievedChunk]:
    """Combine multiple ranked candidate lists into a single consensus ranking via RRF.
    
    Formula:
        RRF_Score(d) = sum_{m in M} ( w_m / (k + rank_m(d)) )
        
    Where:
        - M is the set of retrieval systems.
        - rank_m(d) is the 1-based rank position of document d in system m.
        - k is a smoothing constant that prevents high ranks from dominating (default: 60).
        - w_m is an optional importance multiplier for retrieval system m (default: 1.0).

    Args:
        ranked_lists: List of candidate chunk lists, each sorted by their native scores.
        k: Smoothing constant parameter (default: 60).
        weights: Optional per-system weight multipliers matching `ranked_lists` length.

    Returns:
        Consolidated, deduplicated list of RetrievedChunk objects sorted descending by RRF score.
    """
    if not ranked_lists:
        return []

    if weights is None:
        weights = [1.0] * len(ranked_lists)
    elif len(weights) != len(ranked_lists):
        raise ValueError(
            f"Weights count ({len(weights)}) must match ranked lists count ({len(ranked_lists)})."
        )

    # Accumulate RRF score per chunk_id and store best chunk metadata + dense score
    scores: Dict[str, float] = {}
    chunk_store: Dict[str, RetrievedChunk] = {}
    dense_scores: Dict[str, float] = {}

    for system_idx, candidate_list in enumerate(ranked_lists):
        weight = weights[system_idx]
        for rank_0, chunk in enumerate(candidate_list):
            rank_1 = rank_0 + 1  # 1-based rank
            rrf_contribution = weight / (k + rank_1)

            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + rrf_contribution

            if chunk.dense_score is not None:
                prev_dense = dense_scores.get(chunk.chunk_id)
                if prev_dense is None or chunk.dense_score > prev_dense:
                    dense_scores[chunk.chunk_id] = chunk.dense_score
            elif chunk.retrieval_method == "dense":
                prev_dense = dense_scores.get(chunk.chunk_id)
                if prev_dense is None or chunk.score > prev_dense:
                    dense_scores[chunk.chunk_id] = chunk.score

            # Keep candidate reference (prefer earlier / higher scoring metadata)
            if chunk.chunk_id not in chunk_store:
                chunk_store[chunk.chunk_id] = chunk

    # Sort chunks descending by computed RRF score
    sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    fused_results: List[RetrievedChunk] = []
    for chunk_id, fused_score in sorted_items:
        original = chunk_store[chunk_id]
        fused_chunk = RetrievedChunk(
            chunk_id=original.chunk_id,
            document_id=original.document_id,
            text=original.text,
            score=round(fused_score, 6),
            dense_score=dense_scores.get(chunk_id),
            filename=original.filename,
            page_number=original.page_number,
            chunk_index=original.chunk_index,
            retrieval_method="rrf",
        )
        fused_results.append(fused_chunk)

    return fused_results
