"""Source Document Citation Extraction and Attribution Binding.

Parses inline bracketed source references from generated answers and maps them
to structured, frontend-clickable CitationItem objects with page numbers and quotes.
"""

import re
from typing import Dict, List, Tuple
from app.ingestion.cleaner import TextCleaner
from app.schemas.chat import RetrievedChunk
from app.schemas.guardrails import CitationItem

# Matches [Source 1], [Source 2, Page 4], [1], or 【1】
SOURCE_REF_PATTERN = re.compile(
    r"[\[\【](?:Source\s*)?(\d+)(?:\s*,\s*(?:Page|p\.?)\s*\d+)?[\]\】]",
    flags=re.IGNORECASE,
)


class CitationExtractor:
    """Extracts and validates inline citations against retrieved context passages."""

    @staticmethod
    def extract_citations(
        answer: str,
        chunks: List[RetrievedChunk],
        snippet_length: int = 180,
    ) -> Tuple[List[CitationItem], List[int], List[int]]:
        """Parse citation markers in answer and match against retrieved chunks.
        
        Args:
            answer: Synthesized LLM text response.
            chunks: Ordered list of RetrievedChunk objects supplied in prompt context.
            snippet_length: Character length for clickable UI quote preview.
            
        Returns:
            Tuple of:
                - citations: Ordered list of verified clickable CitationItem objects.
                - valid_indices: List of 1-based source numbers that exist in chunks.
                - invalid_indices: List of phantom source numbers cited by LLM that do not exist.
        """
        if not answer or not chunks:
            return [], [], []

        raw_matches = SOURCE_REF_PATTERN.findall(answer)
        seen_valid: Dict[int, CitationItem] = {}
        invalid_indices: List[int] = []

        for match in raw_matches:
            try:
                idx = int(match)
            except ValueError:
                continue

            if 1 <= idx <= len(chunks):
                if idx not in seen_valid:
                    chunk = chunks[idx - 1]
                    snippet = TextCleaner.clean(chunk.text or "")
                    if len(snippet) > snippet_length:
                        cut = snippet[:snippet_length].rstrip()
                        word_boundary = cut.rsplit(" ", 1)[0] if " " in cut else cut
                        snippet = (word_boundary if len(word_boundary) > snippet_length // 2 else cut).rstrip(".,;:- ") + "..."

                    seen_valid[idx] = CitationItem(
                        citation_index=idx,
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        quote_snippet=snippet,
                        score=chunk.score,
                        retrieval_method=chunk.retrieval_method,
                    )
            else:
                if idx not in invalid_indices:
                    invalid_indices.append(idx)

        valid_indices = sorted(seen_valid.keys())
        citations = [seen_valid[i] for i in valid_indices]
        return citations, valid_indices, sorted(invalid_indices)
