"""Abstract Base Class for Chunking Strategies.

Defines the interface that all text segmentation implementations (Recursive, Fixed, Semantic,
Agentic) must satisfy, along with structural heading breadcrumb utilities.
"""

from abc import ABC, abstractmethod
import re
from typing import Dict, List, Optional
from app.schemas.document import Document, TextChunk


class BaseChunker(ABC):
    """Abstract contract for chunking algorithms with metadata and structural preservation."""

    # Matches Markdown style headings: # Heading 1, ## Heading 2, etc.
    HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

    # Matches standalone plain-text section headings common in PDFs, resumes, and reports.
    PLAIN_HEADING_PATTERN = re.compile(
        r"^(?:professional\s+summary|executive\s+summary|summary|objective|profile|about(?:\s+me)?|"
        r"technical\s+skills|core\s+competencies|skills(?:\s*&\s*tools)?|technologies|tech\s+stack|"
        r"(?:academic\s+|personal\s+|key\s+|selected\s+|featured\s+)?projects?|"
        r"(?:work\s+|professional\s+|industry\s+|relevant\s+)?experience|"
        r"internships?|employment(?:\s+history)?|"
        r"education|academic\s+background|"
        r"certifications?|licenses?(?:\s*&\s*certifications?)?|courses?|"
        r"achievements?|accomplishments?|honors?(?:\s*&\s*awards?)?|awards?|recognition|"
        r"publications?|research|extracurriculars?|leadership|activities|volunteer(?:ing)?|"
        r"contact(?:\s+information)?|languages|interests|references)\s*:?$",
        re.IGNORECASE | re.MULTILINE,
    )

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        """Initialize chunker with window parameters.
        
        Args:
            chunk_size: Target size in characters per chunk.
            chunk_overlap: Overlap in characters between adjacent chunks.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def chunk_document(
        self,
        document: Document,
        page_texts: Optional[Dict[int, str]] = None,
    ) -> List[TextChunk]:
        """Split a document into an ordered list of TextChunk objects.
        
        Args:
            document: Cleaned Document entity containing full text and metadata.
            page_texts: Optional page-indexed text mapping for assigning page numbers.
            
        Returns:
            List of TextChunk instances with preserved metadata.
        """
        raise NotImplementedError

    @classmethod
    def extract_headings(cls, text: str) -> List[Dict[str, any]]:
        """Extract Markdown-style headings and their character offsets for breadcrumb tracking.
        
        Returns:
            List of dictionaries containing level (1-6), title, and start character offset.
        """
        headings = []
        for match in cls.HEADING_PATTERN.finditer(text):
            level = len(match.group(1))
            title = match.group(2).strip()
            headings.append({
                "level": level,
                "title": title,
                "start": match.start(),
            })
        if not headings:
            for match in cls.PLAIN_HEADING_PATTERN.finditer(text):
                raw_title = match.group(0).strip().rstrip(":").strip()
                if 2 <= len(raw_title) <= 60:
                    headings.append({
                        "level": 1,
                        "title": raw_title,
                        "start": match.start(),
                    })
        return headings

    @classmethod
    def get_breadcrumb_for_offset(cls, headings: List[Dict[str, any]], offset: int) -> str:
        """Construct a hierarchical breadcrumb string for a given character offset in text.
        
        Example output: "System Architecture > Retrieval > Hybrid Search"
        """
        active_hierarchy: Dict[int, str] = {}
        for h in headings:
            if h["start"] <= offset:
                active_hierarchy[h["level"]] = h["title"]
                # Clear deeper levels when an equal or higher-level heading appears
                deeper_levels = [lvl for lvl in active_hierarchy if lvl > h["level"]]
                for lvl in deeper_levels:
                    del active_hierarchy[lvl]
            else:
                break

        if not active_hierarchy:
            return ""

        sorted_levels = sorted(active_hierarchy.keys())
        return " > ".join(active_hierarchy[lvl] for lvl in sorted_levels)

    @staticmethod
    def inherit_document_metadata(document: Document, chunks: List[TextChunk]) -> List[TextChunk]:
        """Propagate tenant/workspace/source metadata from parent Document onto every chunk."""
        extra = getattr(document.metadata, "extra", None) or {}
        inherited: Dict[str, object] = {}
        for key in ("user_id", "workspace_id", "source_type", "source"):
            val = extra.get(key)
            if val is not None and val != "":
                inherited[key] = val
        if "source_type" not in inherited and getattr(document.metadata, "source", None):
            inherited["source_type"] = document.metadata.source
        if not inherited:
            return chunks
        for chunk in chunks:
            for key, val in inherited.items():
                chunk.metadata.setdefault(key, val)
        return chunks
