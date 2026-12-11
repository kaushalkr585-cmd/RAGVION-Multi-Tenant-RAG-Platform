"""BM25 Lexical Keyword Retrieval Engine.

Implements sparse keyword search using the BM25 Okapi algorithm with exact term
matching, term frequency saturation, and document length normalization.
"""

import re
from typing import Dict, List, Optional
from rank_bm25 import BM25Okapi

from app.core.logging import get_logger
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk

logger = get_logger(__name__)

_BM25_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "these", "those",
        "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
        "are", "was", "were", "have", "has", "had", "does", "did", "can", "could",
        "will", "would", "should", "about", "into", "their", "its", "our", "your",
    }
)


def tokenize(text: str) -> List[str]:
    """Tokenize input text into lowercase alphanumeric terms.
    
    Uses regex tokenization to isolate word boundaries and strip punctuation,
    making lexical retrieval robust across casing and formatting differences.
    """
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """In-memory BM25 Okapi inverted index for exact lexical passage retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Initialize BM25 index with Okapi hyperparameters.
        
        Args:
            k1: Term frequency saturation constant (default: 1.5).
            b: Document length normalization weight (default: 0.75).
        """
        self.k1 = k1
        self.b = b
        self._chunks: List[TextChunk] = []
        self._chunk_map: Dict[str, TextChunk] = {}
        self._tokenized_corpus: List[List[str]] = []
        self._bm25: Optional[BM25Okapi] = None

    def index_chunks(self, chunks: List[TextChunk]) -> int:
        """Add or update chunks in the BM25 index and refresh the inverted index.
        
        Args:
            chunks: List of TextChunk objects to index.
            
        Returns:
            Total number of indexed chunks currently in the index.
        """
        if not chunks:
            return len(self._chunks)

        for chunk in chunks:
            if chunk.chunk_id in self._chunk_map:
                # Update existing chunk in place
                idx = next(i for i, c in enumerate(self._chunks) if c.chunk_id == chunk.chunk_id)
                self._chunks[idx] = chunk
                self._tokenized_corpus[idx] = tokenize(chunk.text)
            else:
                self._chunks.append(chunk)
                self._tokenized_corpus.append(tokenize(chunk.text))
            self._chunk_map[chunk.chunk_id] = chunk

        # Re-build BM25Okapi model over active tokenized corpus
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b)

        logger.info(
            f"Indexed {len(chunks)} chunks in BM25 (total indexed: {len(self._chunks)})"
        )
        return len(self._chunks)

    def search(
        self,
        query: str,
        top_k: int = 4,
        document_id: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """Execute BM25 keyword matching against the corpus.
        
        Args:
            query: Raw user query string.
            top_k: Maximum number of highest-scoring passages to return.
            document_id: Optional filter to restrict results to a specific document.
            document_ids: Optional filter to restrict results to multiple active documents.
            user_id: Optional tenant filter enforcing per-user document isolation.
            workspace_id: Optional workspace filter enforcing workspace isolation.
            
        Returns:
            Ranked list of RetrievedChunk objects with BM25 scores.
        """
        if not self._bm25 or not self._chunks:
            return []
        if document_ids is not None and not any(document_ids) and not document_id:
            return []

        allowed_doc_ids: Optional[set[str]] = None
        if document_id or document_ids:
            allowed_doc_ids = set(d for d in (document_ids or []) if d)
            if document_id:
                allowed_doc_ids.add(document_id)

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return []

        raw_scores = self._bm25.get_scores(tokenized_query)
        token_set = set(tokenized_query)

        # Pair chunks with scores and apply document_id & user_id & workspace_id filters
        scored_candidates: List[tuple[float, TextChunk]] = []
        for i, (score, chunk) in enumerate(zip(raw_scores, self._chunks)):
            if allowed_doc_ids is not None and chunk.document_id not in allowed_doc_ids:
                continue
            if user_id and chunk.metadata.get("user_id", "default") != user_id:
                continue
            if workspace_id and not allowed_doc_ids and chunk.metadata.get("workspace_id") and chunk.metadata.get("workspace_id") != workspace_id:
                continue
            # Retain chunks with positive score OR at least one meaningful non-stopword match
            chunk_tokens = self._tokenized_corpus[i]
            meaningful_matches = [
                t
                for t in chunk_tokens
                if t in token_set and len(t) >= 3 and t not in _BM25_STOPWORDS
            ]
            if score > 0.0 or meaningful_matches:
                # If mathematical IDF was <= 0 due to 100% corpus frequency, assign small floor only for meaningful terms
                assigned_score = float(score) if score > 0.0 else 0.06
                scored_candidates.append((assigned_score, chunk))

        # Sort descending by BM25 score
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        top_candidates = scored_candidates[:top_k]

        retrieved: List[RetrievedChunk] = []
        for score, chunk in top_candidates:
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    text=chunk.text,
                    score=round(score, 4),
                    filename=chunk.metadata.get("filename", "unknown"),
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    retrieval_method="bm25",
                )
            )

        return retrieved

    def count(self) -> int:
        """Return the total number of indexed passages."""
        return len(self._chunks)

    def delete_by_document(self, document_id: str) -> int:
        """Remove all chunks belonging to a specific document_id and rebuild index."""
        remaining = [chunk for chunk in self._chunks if chunk.document_id != document_id]
        removed = len(self._chunks) - len(remaining)
        self._chunks = remaining
        self._chunk_map = {c.chunk_id: c for c in remaining}
        self._tokenized_corpus = [tokenize(c.text) for c in remaining]
        self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b) if remaining else None
        return removed

    def delete_by_user(self, user_id: str) -> int:
        """Remove all chunks belonging to a specific tenant user_id and rebuild index."""
        remaining = [
            chunk for chunk in self._chunks if chunk.metadata.get("user_id", "default") != user_id
        ]
        removed = len(self._chunks) - len(remaining)
        self._chunks = remaining
        self._chunk_map = {c.chunk_id: c for c in remaining}
        self._tokenized_corpus = [tokenize(c.text) for c in remaining]
        self._bm25 = BM25Okapi(self._tokenized_corpus, k1=self.k1, b=self.b) if remaining else None
        return removed

    def clear(self) -> None:
        """Clear all indexed data from the in-memory BM25 store."""
        self._chunks.clear()
        self._chunk_map.clear()
        self._tokenized_corpus.clear()
        self._bm25 = None
