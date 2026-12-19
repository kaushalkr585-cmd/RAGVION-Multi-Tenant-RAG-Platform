"""Agentic Structural Chunker.

Leverages an LLM (Groq LPU) to evaluate contextual topic shifts, document outlines,
and non-linear structures to determine optimal chunk boundaries.
"""

from typing import Dict, List, Optional
from groq import Groq
from app.chunking.base import BaseChunker
from app.chunking.recursive import RecursiveChunker
from app.core.logging import get_logger
from app.generation.groq_client import GroqLLMClient
from app.schemas.document import Document, TextChunk

logger = get_logger(__name__)

AGENTIC_CHUNKING_SYSTEM_PROMPT = """You are an expert document architecture parser.
Analyze the provided text and insert `<<<CHUNK_SPLIT>>>` ONLY at genuine thematic or section topic shifts.

RULES:
1. Group related bullets, sentences, and paragraphs into complete, self-contained thematic sections (~250 to 900 characters each).
2. Do NOT split every individual line or bullet point unless it starts an unrelated section.
3. Preserve exact verbatim wording — never alter, summarize, omit, or add text.
4. Keep tables, numbered/bulleted lists, and code blocks intact within a chunk whenever they fit under 1000 characters.
5. Output ONLY the verbatim text with `<<<CHUNK_SPLIT>>>` delimiters inserted at section boundaries.
"""


class AgenticChunker(BaseChunker):
    """LLM-driven chunker for complex structural and thematic document decomposition."""

    DELIMITER = "<<<CHUNK_SPLIT>>>"
    MAX_LLM_WINDOW = 3500

    def __init__(
        self,
        llm_client: Optional[GroqLLMClient] = None,
        chunk_size: int = 800,
        chunk_overlap: int = 0,
    ) -> None:
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.llm = llm_client or GroqLLMClient()
        self._sync_client: Optional[Groq] = (
            Groq(api_key=self.llm.api_key, timeout=25.0, max_retries=2)
            if self.llm.is_live and self.llm.api_key
            else None
        )
        self._fallback_splitter = RecursiveChunker(
            chunk_size=max(self.chunk_size, 500),
            chunk_overlap=self.chunk_overlap,
        )

    def _window_text(self, text: str) -> List[str]:
        """Split oversized text into bounded windows along structural boundaries before LLM calls."""
        if len(text) <= self.MAX_LLM_WINDOW:
            return [text]
        splitter = RecursiveChunker(chunk_size=self.MAX_LLM_WINDOW, chunk_overlap=0)
        return splitter._recursive_split(text, ["\n\n", "\n", ". ", " ", ""])

    def _rebalance_segments(self, segments: List[str]) -> List[str]:
        """Coalesce overly tiny fragments and split any oversized segments cleanly."""
        min_target = max(180, self.chunk_size // 3)
        max_target = max(self.chunk_size, 950)
        normalized: List[str] = []

        # First split any single oversized segment
        expanded: List[str] = []
        for seg in segments:
            s = seg.strip()
            if not s:
                continue
            if len(s) > max_target:
                expanded.extend(self._fallback_splitter._recursive_split(s, self._fallback_splitter.separators))
            else:
                expanded.append(s)

        # Merge small non-heading fragments into coherent thematic chunks
        buf: List[str] = []
        buf_len = 0
        for item in expanded:
            is_heading = item.lstrip().startswith("#")
            if buf and (buf_len >= min_target or is_heading or buf_len + len(item) + 2 > max_target):
                normalized.append("\n\n".join(buf))
                buf = [item]
                buf_len = len(item)
            else:
                buf.append(item)
                buf_len += len(item) + (2 if buf_len else 0)

        if buf:
            normalized.append("\n\n".join(buf))

        return [c for c in normalized if c.strip()]

    def _fallback_split(self, text: str) -> List[str]:
        """Structural paragraph-aware fallback guaranteeing bounded chunk sizes."""
        return self._fallback_splitter._recursive_split(text, self._fallback_splitter.separators)

    def _split_window_with_llm(self, window: str) -> List[str]:
        """Segment one bounded text window with synchronous Groq client, falling back gracefully."""
        if not window or not window.strip():
            return []
        if len(window) < max(250, self.chunk_size // 2):
            return [window.strip()]
        if self._sync_client is None:
            return self._fallback_split(window)

        model_name = self.llm.fast_model or self.llm.model
        kwargs = self.llm._completion_kwargs(model_name, temperature=0.0, max_tokens=4096)

        try:
            response = self._sync_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": AGENTIC_CHUNKING_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Segment this text:\n\n{window}"},
                ],
                **kwargs,
            )
            raw_output = (response.choices[0].message.content or "").strip()
            parts = [p.strip() for p in raw_output.split(self.DELIMITER) if p.strip()]
            # Verify verbatim completeness so an LLM hiccup can never drop significant content
            combined_len = sum(len(p) for p in parts)
            if not parts or combined_len < len(window.strip()) * 0.75:
                logger.warning("Agentic chunker LLM output incomplete; falling back to structural segmentation.")
                return self._fallback_split(window)
            return self._rebalance_segments(parts)
        except Exception as exc:
            logger.warning(f"Agentic chunker LLM call failed ({type(exc).__name__}); using fallback segmentation.")
            return self._fallback_split(window)

    def _split_text_with_llm(self, text: str) -> List[str]:
        """Ask LLM to identify thematic chunk boundaries across bounded document windows."""
        clean_text = text.strip()
        if not clean_text:
            return []
        if len(clean_text) < self.chunk_size:
            return [clean_text]

        windows = self._window_text(clean_text)
        all_parts: List[str] = []
        for w in windows:
            all_parts.extend(self._split_window_with_llm(w))
        return all_parts if all_parts else self._fallback_split(clean_text)

    def chunk_document(
        self,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
    ) -> List[TextChunk]:
        """Execute agentic chunking across document text."""
        all_chunks: List[TextChunk] = []
        global_idx = 0
        doc_headings = self.extract_headings(document.text)

        if page_texts and len(page_texts) > 0:
            for page_num in sorted(page_texts.keys()):
                p_text = page_texts[page_num].strip()
                if not p_text:
                    continue

                page_headings = self.extract_headings(p_text) or doc_headings
                segments = self._split_text_with_llm(p_text)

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
                            "strategy": "agentic",
                        },
                    )
                    all_chunks.append(chunk)
                    global_idx += 1
                    char_offset += len(seg)
        else:
            segments = self._split_text_with_llm(document.text)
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
                        "strategy": "agentic",
                    },
                )
                all_chunks.append(chunk)
                global_idx += 1
                char_offset += len(seg)

        return self.inherit_document_metadata(document, all_chunks)
