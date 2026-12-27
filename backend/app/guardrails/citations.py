"""Source Document Citation Extraction and Attribution Binding.

Parses inline bracketed source references from generated answers and maps them
to structured, frontend-clickable CitationItem objects with page numbers and quotes.
"""

import re
from typing import Dict, List, Optional, Tuple
from app.ingestion.cleaner import TextCleaner
from app.schemas.chat import RetrievedChunk
from app.schemas.guardrails import CitationItem

# Matches explicit [Source 1], [Source 1, Page 4], [1, page 2], 【1, page 2】, 【N, p. M】, [1], 【1】
SOURCE_BLOCK_PATTERN = re.compile(
    r"[\[\【]([^\]\】]{1,80})[\]\】]",
    flags=re.IGNORECASE,
)
EXPLICIT_SOURCE_ITEM_PATTERN = re.compile(
    r"source\s*(\d+)(?:\s*(?:,|at|on|;|-)?\s*(?:page|pg\.?|p\.?)\s*(\d+))?",
    flags=re.IGNORECASE,
)
NUMBER_PAGE_PAIR_PATTERN = re.compile(
    r"(?:^|[;,])\s*(\d{1,3})\s*(?:,|;|-|\bat\b|\bon\b)?\s*(?:page|pg\.?|p\.?)\s*(\d{1,5})\b",
    flags=re.IGNORECASE,
)
# Keep backward-compatible regex export for callers inspecting single refs
SOURCE_REF_PATTERN = re.compile(
    r"[\[\【](?:Source\s*)?(\d+)(?:\s*(?:,|;|-|\bat\b|\bon\b)?\s*(?:Page|pg\.?|p\.?)\s*\d+)?[\]\】]",
    flags=re.IGNORECASE,
)


def _extract_refs_from_block(block: str, max_chunks: int) -> List[Tuple[int, Optional[int]]]:
    """Parse one bracketed citation block into (1-based index, optional cited page) pairs."""
    text = block.strip()
    if not text:
        return []

    explicit_matches = EXPLICIT_SOURCE_ITEM_PATTERN.findall(text)
    if explicit_matches:
        pairs: List[Tuple[int, Optional[int]]] = []
        for idx_str, page_str in explicit_matches:
            pairs.append((int(idx_str), int(page_str) if page_str else None))
        # Also parse trailing list indices in "[Source 1, 2, 3]" when no "Page" keyword follows
        if not re.search(r"\b(?:page|pg\.?|p\.?)\b", text, flags=re.IGNORECASE):
            extra_nums = [int(n) for n in re.findall(r"\b(\d+)\b", text)]
            seen_idxs = {idx for idx, _ in pairs}
            for num in extra_nums:
                if num not in seen_idxs:
                    pairs.append((num, None))
                    seen_idxs.add(num)
        return pairs

    # Support [N, page M], 【N, page M】, 【N, p. M】, [N, p. M] without requiring "Source"
    if re.search(r"\b(?:page|pg\.?|p\.?)\s*\d+\b", text, flags=re.IGNORECASE):
        page_pairs = NUMBER_PAGE_PAIR_PATTERN.findall(text)
        if page_pairs:
            return [(int(idx_str), int(page_str)) for idx_str, page_str in page_pairs]

    # Bare [1], [1, 2], 【1】 — guard against matching years [2024] or huge numbers unrelated to chunks
    if re.fullmatch(r"\d+(?:\s*,\s*\d+)*", text):
        nums = [int(n) for n in re.findall(r"\d+", text)]
        ceiling = max(max_chunks, 25)
        if all(1 <= n <= ceiling for n in nums):
            return [(n, None) for n in nums]
    return []


class CitationExtractor:
    """Extracts and validates inline citations against retrieved context passages."""

    @staticmethod
    def _strip_code_and_json_for_scan(text: str) -> str:
        """Ignore fenced/inline code blocks and raw JSON arrays so array literals like [1, 2] aren't misread as citations."""
        import json as _json

        stripped = (text or "").strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                _json.loads(stripped)
                return ""
            except Exception:
                pass
        no_fences = re.sub(r"```[\s\S]*?```", " ", text or "")
        return re.sub(r"`[^`\n]+`", " ", no_fences)

    @staticmethod
    def extract_citations_detailed(
        answer: str,
        chunks: List[RetrievedChunk],
        snippet_length: int = 180,
    ) -> Tuple[List[CitationItem], List[int], List[int], List[int]]:
        """Parse citation markers with page-number verification against retrieved chunk metadata."""
        if not answer or not chunks:
            return [], [], [], []

        scan_text = CitationExtractor._strip_code_and_json_for_scan(answer)
        if not scan_text:
            return [], [], [], []

        seen_valid: Dict[int, CitationItem] = {}
        invalid_indices: List[int] = []
        page_mismatches: List[int] = []

        for block in SOURCE_BLOCK_PATTERN.findall(scan_text):
            refs = _extract_refs_from_block(block, max_chunks=len(chunks))
            for idx, cited_page in refs:
                if 1 <= idx <= len(chunks):
                    chunk = chunks[idx - 1]
                    if (
                        cited_page is not None
                        and chunk.page_number is not None
                        and cited_page != chunk.page_number
                        and idx not in page_mismatches
                    ):
                        page_mismatches.append(idx)

                    if idx not in seen_valid:
                        snippet = TextCleaner.clean(chunk.text or "")
                        if len(snippet) > snippet_length:
                            cut = snippet[:snippet_length].rstrip()
                            word_boundary = cut.rsplit(" ", 1)[0] if " " in cut else cut
                            snippet = (
                                (word_boundary if len(word_boundary) > snippet_length // 2 else cut).rstrip(".,;:- ")
                                + "..."
                            )

                        seen_valid[idx] = CitationItem(
                            citation_index=idx,
                            chunk_id=chunk.chunk_id,
                            document_id=chunk.document_id,
                            filename=chunk.filename,
                            page_number=chunk.page_number,
                            quote_snippet=snippet,
                            score=chunk.score,
                            retrieval_method=chunk.retrieval_method,
                            source_url=chunk.source_url,
                            page_title=chunk.page_title,
                            source_type=chunk.source_type,
                        )
                else:
                    if idx not in invalid_indices:
                        invalid_indices.append(idx)

        valid_indices = sorted(seen_valid.keys())
        citations = [seen_valid[i] for i in valid_indices]
        return citations, valid_indices, sorted(invalid_indices), sorted(page_mismatches)

    @staticmethod
    def extract_citations(
        answer: str,
        chunks: List[RetrievedChunk],
        snippet_length: int = 180,
    ) -> Tuple[List[CitationItem], List[int], List[int]]:
        """Parse citation markers in answer and match against retrieved chunks."""
        citations, valid_indices, invalid_indices, _ = CitationExtractor.extract_citations_detailed(
            answer=answer,
            chunks=chunks,
            snippet_length=snippet_length,
        )
        return citations, valid_indices, invalid_indices
