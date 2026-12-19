"""Semantic Distance Boundary Chunker.

Detects topic shifts by computing cosine distance spikes between consecutive sentence vectors
using the BGE embedding model. Splits chunks dynamically where semantic discontinuity occurs.
"""

import re
from typing import Dict, List, Optional
import numpy as np

from app.chunking.base import BaseChunker
from app.chunking.recursive import RecursiveChunker
from app.embeddings.base import BaseEmbeddingProvider
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.schemas.document import Document, TextChunk


class SemanticChunker(BaseChunker):
    """Dynamically slices text at semantic boundary shifts identified by vector distance peaks."""

    # Sentence boundary regex that respects standard punctuation while avoiding splitting common acronyms
    SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

    def __init__(
        self,
        embedding_provider: Optional[BaseEmbeddingProvider] = None,
        percentile_threshold: float = 85.0,
        min_chunk_size: int = 150,
        max_chunk_size: int = 1200,
    ) -> None:
        """Initialize semantic chunker.
        
        Args:
            embedding_provider: Embedding model provider for sentence vectorization.
            percentile_threshold: Cutoff percentile (e.g. 85.0 means top 15% distance spikes trigger splits).
            min_chunk_size: Minimum character length to prevent single-sentence micro-chunks.
            max_chunk_size: Hard ceiling to prevent overly long chunks when topic shifts are absent.
        """
        # Pass max_chunk_size as chunk_size to BaseChunker
        super().__init__(chunk_size=max_chunk_size, chunk_overlap=0)
        self.embedder = embedding_provider or FastEmbedBGEProvider()
        self.percentile_threshold = percentile_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self._fallback_splitter = RecursiveChunker(chunk_size=max_chunk_size, chunk_overlap=0)

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split raw text into clean, non-empty semantic units (sentences, bullets, or bounded lines)."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        units: List[str] = []

        for p in paragraphs:
            raw_sents = self.SENTENCE_SPLIT_REGEX.split(p)
            for s in raw_sents:
                clean_s = s.strip()
                if not clean_s:
                    continue
                # Documents with single newlines (bullets, resumes, tables, code) lack double-newlines/periods.
                # Break multi-line blocks cleanly on newlines if they are large or multi-item lists.
                if "\n" in clean_s and len(clean_s) > self.min_chunk_size:
                    lines = [ln.strip() for ln in clean_s.split("\n") if ln.strip()]
                    for ln in lines:
                        if len(ln) > self.max_chunk_size:
                            units.extend(self._fallback_splitter._recursive_split(ln, self._fallback_splitter.separators))
                        else:
                            units.append(ln)
                elif len(clean_s) > self.max_chunk_size:
                    units.extend(self._fallback_splitter._recursive_split(clean_s, self._fallback_splitter.separators))
                else:
                    units.append(clean_s)
        return units

    def _calculate_cosine_distances(self, embeddings: List[List[float]]) -> List[float]:
        """Compute cosine distances between adjacent vectors: D_i = 1 - cosine_sim(v_i, v_i+1)."""
        distances: List[float] = []
        for i in range(len(embeddings) - 1):
            v1 = np.array(embeddings[i], dtype=np.float32)
            v2 = np.array(embeddings[i + 1], dtype=np.float32)
            
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            if norm1 == 0 or norm2 == 0:
                sim = 0.0
            else:
                sim = float(np.dot(v1, v2) / (norm1 * norm2))
            
            # Clamp between -1.0 and 1.0 to guard against floating-point imprecision
            sim = max(-1.0, min(1.0, sim))
            distances.append(1.0 - sim)
        return distances

    def _segment_sentences(self, sentences: List[str]) -> List[str]:
        """Group sentences into cohesive chunks based on semantic distance spikes."""
        if not sentences:
            return []
        if len(sentences) == 1:
            if len(sentences[0]) > self.max_chunk_size:
                return self._fallback_splitter._recursive_split(
                    sentences[0], self._fallback_splitter.separators
                )
            return sentences

        # Step 1: Compute embeddings for all individual sentences
        embeddings = self.embedder.embed_documents(sentences)
        
        # Step 2: Compute semantic distance between consecutive sentences
        distances = self._calculate_cosine_distances(embeddings)
        
        if not distances:
            return [" ".join(sentences)]

        # Step 3: Compute the distance cutoff threshold
        threshold = float(np.percentile(distances, self.percentile_threshold))

        # Step 4: Group sentences based on threshold and size boundaries
        chunks_text: List[str] = []
        current_sentences: List[str] = [sentences[0]]
        current_len = len(sentences[0])

        for i, dist in enumerate(distances):
            next_sentence = sentences[i + 1]
            next_len = len(next_sentence)
            projected_len = current_len + 1 + next_len

            # Check if this boundary exceeds the semantic distance threshold
            is_semantic_breakpoint = dist >= threshold
            exceeds_max_limit = projected_len > self.max_chunk_size
            meets_min_size = current_len >= self.min_chunk_size

            # Split if a topic shift is detected AND the current buffer has sufficient context,
            # OR if adding the next sentence would exceed the hard maximum limit.
            if (is_semantic_breakpoint and meets_min_size) or exceeds_max_limit:
                chunk_str = " ".join(current_sentences).strip()
                if chunk_str:
                    chunks_text.append(chunk_str)
                current_sentences = [next_sentence]
                current_len = next_len
            else:
                current_sentences.append(next_sentence)
                current_len = projected_len

        if current_sentences:
            chunk_str = " ".join(current_sentences).strip()
            if chunk_str:
                chunks_text.append(chunk_str)

        return chunks_text

    def chunk_document(
        self,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
    ) -> List[TextChunk]:
        """Segment document into semantically bounded chunks."""
        all_chunks: List[TextChunk] = []
        global_idx = 0
        doc_headings = self.extract_headings(document.text)

        if page_texts and len(page_texts) > 0:
            for page_num in sorted(page_texts.keys()):
                p_text = page_texts[page_num].strip()
                if not p_text:
                    continue

                page_headings = self.extract_headings(p_text) or doc_headings
                sentences = self._split_into_sentences(p_text)
                segments = self._segment_sentences(sentences)

                char_offset = 0
                for seg in segments:
                    breadcrumb = self.get_breadcrumb_for_offset(page_headings, char_offset)
                    chunk = TextChunk(
                        document_id=document.document_id,
                        text=seg,
                        chunk_index=global_idx,
                        page_number=page_num,
                        char_count=len(seg),
                        metadata={
                            "filename": document.metadata.filename,
                            "file_type": document.metadata.file_type,
                            "sha256": document.metadata.sha256_hash,
                            "breadcrumb": breadcrumb,
                            "strategy": "semantic",
                            "percentile_threshold": self.percentile_threshold,
                        },
                    )
                    all_chunks.append(chunk)
                    global_idx += 1
                    char_offset += len(seg)
        else:
            sentences = self._split_into_sentences(document.text)
            segments = self._segment_sentences(sentences)
            char_offset = 0
            for seg in segments:
                breadcrumb = self.get_breadcrumb_for_offset(doc_headings, char_offset)
                chunk = TextChunk(
                    document_id=document.document_id,
                    text=seg,
                    chunk_index=global_idx,
                    page_number=1,
                    char_count=len(seg),
                    metadata={
                        "filename": document.metadata.filename,
                        "file_type": document.metadata.file_type,
                        "sha256": document.metadata.sha256_hash,
                        "breadcrumb": breadcrumb,
                        "strategy": "semantic",
                        "percentile_threshold": self.percentile_threshold,
                    },
                )
                all_chunks.append(chunk)
                global_idx += 1
                char_offset += len(seg)

        return self.inherit_document_metadata(document, all_chunks)
