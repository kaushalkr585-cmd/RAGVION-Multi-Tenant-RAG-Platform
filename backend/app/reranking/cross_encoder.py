"""Cross-Encoder Neural Reranking Engine.

Implements deep full-sequence cross-attention reranking between the user query
and candidate passages using sentence-transformers CrossEncoder models.
"""

import math
from threading import Lock
from typing import Any, List, Optional
from app.core.config import get_settings
from app.core.logging import get_logger
from app.reranking.base import BaseReranker
from app.schemas.chat import RetrievedChunk

logger = get_logger(__name__)


class CrossEncoderReranker(BaseReranker):
    """Neural cross-encoder reranker with full query-document cross-attention."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        lazy_load: bool = True,
        offline_fallback: bool = True,
        force_fallback: bool = False,
    ) -> None:
        """Initialize CrossEncoder reranker.
        
        Args:
            model_name: Hugging Face model identifier (e.g. 'cross-encoder/ms-marco-MiniLM-L-6-v2').
            lazy_load: Defer heavy PyTorch model download/instantiation until first rerank call.
            offline_fallback: If True, falls back to token overlap scoring if weights cannot be loaded.
            force_fallback: If True, enforces heuristic fallback scoring directly (useful for tests).
        """
        settings = get_settings()
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self.offline_fallback = offline_fallback
        self.force_fallback = force_fallback or (settings.APP_ENV == "testing")
        self._model = None
        self._is_loaded = False
        self._fallback_mode = False
        self._load_lock = Lock()

        if not lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        """Thread-safe CrossEncoder initialization (prefers local HuggingFace cache to skip network stall)."""
        if self._is_loaded:
            return

        with self._load_lock:
            if self._is_loaded:
                return

            if self.force_fallback:
                logger.info("Test/offline environment detected: using heuristic cross-encoder scorer.")
                self._fallback_mode = True
                self._is_loaded = True
                return

            try:
                from sentence_transformers import CrossEncoder

                logger.info(f"Loading CrossEncoder model: {self.model_name}")
                try:
                    self._model = CrossEncoder(
                        self.model_name,
                        max_length=512,
                        local_files_only=True,
                    )
                except Exception:
                    self._model = CrossEncoder(self.model_name, max_length=512)
                self._is_loaded = True
                logger.info(f"CrossEncoder model loaded successfully: {self.model_name}")
            except Exception as e:
                if self.offline_fallback:
                    logger.warning(
                        f"CrossEncoder weights unavailable or offline ({e}). Activating heuristic fallback mode."
                    )
                    self._fallback_mode = True
                    self._is_loaded = True
                else:
                    raise RuntimeError(
                        f"Failed to load CrossEncoder model '{self.model_name}': {str(e)}"
                    ) from e

    def _predict_scores(self, pairs: List[List[str]]) -> Any:
        """Run fast inference without tqdm overhead or autograd tracking."""
        try:
            import torch

            with torch.inference_mode():
                return self._model.predict(pairs, show_progress_bar=False, batch_size=32)
        except Exception:
            return self._model.predict(pairs, show_progress_bar=False)

    def warmup(self) -> None:
        """Load weights and run a 1-pair dummy pass so first user rerank has zero cold stall."""
        self._ensure_loaded()
        if not self._fallback_mode and self._model is not None:
            try:
                self._predict_scores([["warmup query", "warmup passage"]])
            except Exception as exc:
                logger.debug(f"CrossEncoder warmup dummy pass skipped: {exc}")

    def _heuristic_rerank_score(self, query: str, text: str) -> float:
        """Lightweight token overlap scoring for testing or offline environments."""
        q_tokens = set(query.lower().split())
        t_tokens = text.lower().split()
        if not q_tokens or not t_tokens:
            return 0.0
        matches = sum(1 for t in t_tokens if t in q_tokens)
        return float(matches) / math.sqrt(len(t_tokens) + 1.0)

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 4,
    ) -> List[RetrievedChunk]:
        """Rerank candidate passages with full cross-attention scoring.
        
        Args:
            query: User search query.
            chunks: Candidate passages from dense/sparse/hybrid retrieval.
            top_k: Maximum number of top passages to retain.
            
        Returns:
            Passages re-ordered descending by cross-encoder relevance score.
        """
        if not chunks:
            return []

        self._ensure_loaded()

        # If in fallback mode or model unavailable, apply heuristic overlap scoring
        if self._fallback_mode or self._model is None:
            scored_candidates = []
            for chunk in chunks:
                score = self._heuristic_rerank_score(query, chunk.text)
                scored_candidates.append((score, chunk))
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            
            reranked: List[RetrievedChunk] = []
            for score, chunk in scored_candidates[:top_k]:
                reranked.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        text=chunk.text,
                        score=round(score, 4),
                        dense_score=chunk.dense_score,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        retrieval_method="cross_encoder",
                    )
                )
            return reranked

        # Full neural CrossEncoder inference
        pairs = [[query, chunk.text] for chunk in chunks]
        raw_scores = self._predict_scores(pairs)

        # Handle single float vs numpy array outputs
        if not hasattr(raw_scores, "__iter__"):
            raw_scores = [raw_scores]

        scored_candidates = [
            (float(score), chunk) for score, chunk in zip(raw_scores, chunks)
        ]
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        reranked_chunks: List[RetrievedChunk] = []
        for score, chunk in scored_candidates[:top_k]:
            reranked_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=round(score, 4),
                    dense_score=chunk.dense_score,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    retrieval_method="cross_encoder",
                )
            )

        return reranked_chunks
