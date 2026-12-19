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

    def _calibrate_score(self, raw_score: float) -> float:
        """Map raw cross-encoder logit or heuristic overlap score monotonically into (0, 1]."""
        if self._fallback_mode:
            if raw_score <= 0.0:
                return 0.0
            return float(raw_score / (raw_score + 0.5))
        clamped = max(-20.0, min(20.0, float(raw_score)))
        return float(1.0 / (1.0 + math.exp(-clamped)))

    def score_candidates(
        self, query: str, chunks: List[RetrievedChunk]
    ) -> List[tuple[float, float, RetrievedChunk]]:
        """Score all candidate chunks returning (raw_score, calibrated_score, chunk)."""
        if not chunks:
            return []
        self._ensure_loaded()
        if self._fallback_mode or self._model is None:
            raw_scores = [self._heuristic_rerank_score(query, chunk.text) for chunk in chunks]
        else:
            pairs = [[query, chunk.text] for chunk in chunks]
            raw_out = self._predict_scores(pairs)
            if not hasattr(raw_out, "__iter__"):
                raw_out = [raw_out]
            raw_scores = [float(s) for s in raw_out]

        return [
            (float(raw), self._calibrate_score(float(raw)), chunk)
            for raw, chunk in zip(raw_scores, chunks)
        ]

    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 4,
    ) -> List[RetrievedChunk]:
        """Rerank candidate passages with calibrated cross-attention scoring."""
        if not chunks:
            return []

        scored = self.score_candidates(query=query, chunks=chunks)
        scored.sort(key=lambda x: (x[1], x[0], -(x[2].original_rank or 9999)), reverse=True)

        method_label = (
            "heuristic_overlap"
            if (self._fallback_mode or self._model is None)
            else "cross_encoder"
        )
        reranked_chunks: List[RetrievedChunk] = []
        for rank_idx, (raw_score, cal_score, chunk) in enumerate(scored[:top_k], start=1):
            reranked_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=round(cal_score, 4),
                    dense_score=chunk.dense_score,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    retrieval_method=method_label,
                    original_rank=chunk.original_rank,
                    rrf_score=chunk.rrf_score,
                    rerank_score=round(cal_score, 4),
                    final_rank=rank_idx,
                )
            )
        return reranked_chunks
