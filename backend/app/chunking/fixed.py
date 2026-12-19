"""Fixed-Size Sliding Character Window Chunker.

Slices text mechanically into fixed character-length windows with configurable character overlap.
Serves as the empirical baseline for chunking benchmarks.
"""

from typing import Dict, List, Optional
from app.chunking.base import BaseChunker
from app.schemas.document import Document, TextChunk


class FixedSizeChunker(BaseChunker):
    """Mechanical sliding window chunker operating strictly on character offsets."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def _slice_string(self, text: str, page_num: Optional[int], document_id: str, doc_metadata: dict, start_idx: int) -> List[TextChunk]:
        """Slide a window across a single string block."""
        chunks: List[TextChunk] = []
        step = self.chunk_size - self.chunk_overlap
        text_len = len(text)
        
        if text_len == 0:
            return []

        headings = self.extract_headings(text)
        chunk_idx = start_idx

        for start in range(0, text_len, step):
            end = min(start + self.chunk_size, text_len)
            segment = text[start:end].strip()
            
            if not segment:
                continue

            breadcrumb = self.get_breadcrumb_for_offset(headings, start)
            
            chunk = TextChunk(
                document_id=document_id,
                text=segment,
                chunk_index=chunk_idx,
                page_number=page_num,
                char_count=len(segment),
                metadata={
                    "filename": doc_metadata.get("filename", "unknown"),
                    "file_type": doc_metadata.get("file_type", ""),
                    "sha256": doc_metadata.get("sha256", ""),
                    "breadcrumb": breadcrumb,
                    "strategy": "fixed",
                },
            )
            chunks.append(chunk)
            chunk_idx += 1

            if end >= text_len:
                break

        return chunks

    def chunk_document(
        self,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
    ) -> List[TextChunk]:
        """Split document into fixed-size chunks, respecting page boundaries if available."""
        all_chunks: List[TextChunk] = []
        global_idx = 0
        doc_meta = {
            "filename": document.metadata.filename,
            "file_type": document.metadata.file_type,
            "sha256": document.metadata.sha256_hash,
        }

        if page_texts and len(page_texts) > 0:
            for page_num in sorted(page_texts.keys()):
                p_text = page_texts[page_num].strip()
                if not p_text:
                    continue
                page_chunks = self._slice_string(
                    text=p_text,
                    page_num=page_num,
                    document_id=document.document_id,
                    doc_metadata=doc_meta,
                    start_idx=global_idx,
                )
                all_chunks.extend(page_chunks)
                global_idx += len(page_chunks)
        else:
            all_chunks = self._slice_string(
                text=document.text,
                page_num=1,
                document_id=document.document_id,
                doc_metadata=doc_meta,
                start_idx=0,
            )

        return self.inherit_document_metadata(document, all_chunks)
