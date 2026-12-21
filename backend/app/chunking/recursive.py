"""Recursive Syntactic Character Chunker.

Recursively splits text using a hierarchical list of linguistic delimiters (paragraphs,
sentences, words) while enforcing target chunk size and character overlap constraints.
Enhanced with structural heading breadcrumb extraction.
"""

import re
from typing import Dict, List, Optional
from app.chunking.base import BaseChunker
from app.schemas.document import Document, TextChunk


class RecursiveChunker(BaseChunker):
    """Hierarchical text segmenter that respects natural document structure."""

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.separators = separators or self.DEFAULT_SEPARATORS

    def _split_text_with_separator(self, text: str, separator: str) -> List[str]:
        """Split text by separator, preserving the separator if non-empty."""
        if not separator:
            return list(text)
        return text.split(separator)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively break text down into substrings that fit within chunk_size."""
        final_chunks: List[str] = []
        
        # Determine the current separator to attempt
        sep = separators[-1]
        new_separators: List[str] = []
        for i, s in enumerate(separators):
            if s == "":
                sep = s
                break
            if s in text:
                sep = s
                new_separators = separators[i + 1:]
                break

        splits = self._split_text_with_separator(text, sep)
        
        good_splits: List[str] = []
        current_chunk: List[str] = []
        current_length = 0

        for s in splits:
            s_len = len(s)
            
            if s_len > self.chunk_size:
                if current_chunk:
                    merged = sep.join(current_chunk).strip()
                    if merged:
                        good_splits.append(merged)
                    current_chunk = []
                    current_length = 0
                
                if new_separators:
                    sub_chunks = self._recursive_split(s, new_separators)
                    good_splits.extend(sub_chunks)
                else:
                    for start in range(0, s_len, self.chunk_size - self.chunk_overlap):
                        slice_text = s[start : start + self.chunk_size].strip()
                        if slice_text:
                            good_splits.append(slice_text)
                continue

            projected_len = current_length + s_len + (len(sep) if current_chunk else 0)
            if projected_len <= self.chunk_size:
                current_chunk.append(s)
                current_length = projected_len
            else:
                if current_chunk:
                    merged = sep.join(current_chunk).strip()
                    if merged:
                        good_splits.append(merged)
                
                overlap_tokens: List[str] = []
                overlap_len = 0
                for item in reversed(current_chunk):
                    if overlap_len + len(item) <= self.chunk_overlap:
                        overlap_tokens.insert(0, item)
                        overlap_len += len(item) + len(sep)
                    else:
                        break
                
                current_chunk = overlap_tokens + [s]
                current_length = sum(len(x) for x in current_chunk) + (len(sep) * (len(current_chunk) - 1))

        if current_chunk:
            merged = sep.join(current_chunk).strip()
            if merged:
                good_splits.append(merged)

        return [c for c in good_splits if c.strip()]

    def _split_preserving_tables(self, text: str) -> List[str]:
        """Keep Markdown/row-delimited table blocks intact with repeated headers across splits."""
        if "|" not in text:
            return self._recursive_split(text, self.separators)

        lines = text.splitlines()
        segments: List[str] = []
        prose_buf: List[str] = []
        table_buf: List[str] = []

        def _is_table_line(ln: str) -> bool:
            s = ln.strip()
            return bool(s) and ("|" in s) and (
                s.count("|") >= 1 and (s.startswith("Row ") or s.startswith("|") or s.count("|") >= 2 or "---" in s)
            )

        def _flush_prose() -> None:
            if not prose_buf:
                return
            block = "\n".join(prose_buf).strip()
            prose_buf.clear()
            if block:
                segments.extend(self._recursive_split(block, self.separators))

        def _flush_table() -> None:
            if not table_buf:
                return
            rows = [r.strip() for r in table_buf if r.strip()]
            table_buf.clear()
            if not rows:
                return
            header_lines: List[str] = []
            data_rows = rows
            if len(rows) >= 2 and re.match(r"^[\|\s:\-]+$", rows[1]):
                header_lines = rows[:2]
                data_rows = rows[2:]
            header_prefix = "\n".join(header_lines)
            header_cost = (len(header_prefix) + 1) if header_prefix else 0
            current_rows: List[str] = []
            current_len = header_cost
            for row in data_rows:
                row_cost = len(row) + 1
                if current_rows and current_len + row_cost > self.chunk_size:
                    chunk_body = (
                        f"{header_prefix}\n" + "\n".join(current_rows)
                        if header_prefix
                        else "\n".join(current_rows)
                    )
                    segments.append(chunk_body.strip())
                    current_rows = [row]
                    current_len = header_cost + row_cost
                else:
                    current_rows.append(row)
                    current_len += row_cost
            if current_rows:
                chunk_body = (
                    f"{header_prefix}\n" + "\n".join(current_rows)
                    if header_prefix
                    else "\n".join(current_rows)
                )
                segments.append(chunk_body.strip())
            elif header_prefix:
                segments.append(header_prefix.strip())

        for ln in lines:
            if _is_table_line(ln):
                _flush_prose()
                table_buf.append(ln)
            else:
                if table_buf and not ln.strip():
                    _flush_table()
                elif table_buf:
                    _flush_table()
                prose_buf.append(ln)
        _flush_prose()
        _flush_table()
        return [s for s in segments if s.strip()]

    def chunk_document(
        self,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
    ) -> List[TextChunk]:
        """Produce structured TextChunk instances from a Document entity with breadcrumb tracking."""
        chunks: List[TextChunk] = []
        global_index = 0
        doc_headings = self.extract_headings(document.text)

        if page_texts and len(page_texts) > 0:
            for page_num in sorted(page_texts.keys()):
                p_text = page_texts[page_num].strip()
                if not p_text:
                    continue
                
                page_headings = self.extract_headings(p_text) or doc_headings
                raw_segments = self._split_preserving_tables(p_text)
                
                char_offset = 0
                for seg in raw_segments:
                    breadcrumb = self.get_breadcrumb_for_offset(page_headings, char_offset)
                    chunk = TextChunk(
                        document_id=document.document_id,
                        text=seg,
                        chunk_index=global_index,
                        page_number=page_num,
                        char_count=len(seg),
                        metadata={
                            "filename": document.metadata.filename,
                            "file_type": document.metadata.file_type,
                            "sha256": document.metadata.sha256_hash,
                            "breadcrumb": breadcrumb,
                            "strategy": "recursive",
                        },
                    )
                    chunks.append(chunk)
                    global_index += 1
                    char_offset += len(seg)
        else:
            raw_segments = self._split_preserving_tables(document.text)
            char_offset = 0
            for seg in raw_segments:
                breadcrumb = self.get_breadcrumb_for_offset(doc_headings, char_offset)
                chunk = TextChunk(
                    document_id=document.document_id,
                    text=seg,
                    chunk_index=global_index,
                    page_number=1,
                    char_count=len(seg),
                    metadata={
                        "filename": document.metadata.filename,
                        "file_type": document.metadata.file_type,
                        "sha256": document.metadata.sha256_hash,
                        "breadcrumb": breadcrumb,
                        "strategy": "recursive",
                    },
                )
                chunks.append(chunk)
                global_index += 1
                char_offset += len(seg)

        return self.inherit_document_metadata(document, chunks)
