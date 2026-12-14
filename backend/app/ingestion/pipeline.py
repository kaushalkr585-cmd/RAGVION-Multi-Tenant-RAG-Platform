"""Document Ingestion Orchestration Pipeline.

Coordinates binary reception or streamed disk storage, size validation, SHA-256 hashing,
parsing, and cleaning into a standardized Document entity.
Supports large files up to 50 MB - 200 MB+ with configurable MAX_UPLOAD_SIZE_MB.
"""

import hashlib
import os
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union
from app.core.config import get_settings
from app.core.errors import FileSizeLimitError
from app.ingestion.cleaner import TextCleaner
from app.ingestion.parsers import PDFParser, get_parser_for_filename, validate_file_content
from app.schemas.document import Document, DocumentMetadata


class IngestionPipeline:
    """Orchestrates intake, verification, extraction, and sanitization of raw document uploads."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def process_file(
        self,
        file_bytes: Optional[bytes] = None,
        filename: str = "document",
        custom_metadata: Optional[Dict[str, str]] = None,
        document_id: Optional[str] = None,
        content_type: Optional[str] = None,
        file_path: Optional[Union[str, Path]] = None,
        on_extract_progress: Optional[Callable[[int, int], None]] = None,
        on_stage_change: Optional[Callable[[str, Optional[int]], None]] = None,
    ) -> Tuple[Document, Dict[int, str]]:
        """Execute complete ingestion pipeline for a raw file from memory or disk path.
        
        Args:
            file_bytes: Optional in-memory binary contents.
            filename: Original name of the file.
            custom_metadata: Optional key-value metadata to attach to the document.
            document_id: Optional existing document ID.
            content_type: Optional MIME type hint.
            file_path: Optional path to stored file on disk for large streaming files.
            
        Returns:
            Tuple of:
                - Document: Fully parsed, cleaned, and typed document entity.
                - page_texts: Mapping of page_num -> cleaned page text.
        """
        # Step 1: Enforce upload size restrictions
        if file_path is not None:
            p = Path(file_path)
            file_size = p.stat().st_size
        elif file_bytes is not None:
            file_size = len(file_bytes)
        else:
            raise ValueError(f"Neither file_bytes nor file_path provided for '{filename}'.")

        if file_size > self.settings.MAX_UPLOAD_SIZE_BYTES:
            max_mb = self.settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
            actual_mb = file_size / (1024 * 1024)
            raise FileSizeLimitError(
                f"File '{filename}' size ({actual_mb:.2f} MB) exceeds maximum allowed limit ({max_mb:.1f} MB)."
            )

        # Step 1b: Validate file content header
        validate_file_content(
            filename=filename,
            file_bytes=file_bytes,
            file_path=file_path,
            content_type=content_type,
        )

        # Step 2: Compute cryptographic SHA-256 hash
        if file_path is not None:
            hasher = hashlib.sha256()
            with open(file_path, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    hasher.update(chunk)
            sha256_hash = hasher.hexdigest()
        else:
            sha256_hash = hashlib.sha256(file_bytes or b"").hexdigest()

        # Step 3: Determine file extension type
        _, ext = os.path.splitext(filename)
        file_type = ext.lstrip(".").lower()

        # Step 4: Dispatch to appropriate format parser
        parser = get_parser_for_filename(filename)
        if on_stage_change:
            on_stage_change(
                "pdf_extraction" if file_type == "pdf" else "document_extraction",
                None,
            )
        file_input = file_path if file_path is not None else (file_bytes or b"")
        if isinstance(parser, PDFParser) and on_extract_progress is not None:
            raw_text, total_pages, raw_page_texts = parser.parse(
                file_input, filename, progress_callback=on_extract_progress
            )
        else:
            raw_text, total_pages, raw_page_texts = parser.parse(file_input, filename)

        # Step 5: Execute text cleaning and normalization
        if on_stage_change:
            on_stage_change("text_cleaning", total_pages)
        cleaned_text = TextCleaner.clean(raw_text)

        # Step 6: Also clean individual page strings
        cleaned_page_texts: Dict[int, str] = {}
        for page_num, p_text in raw_page_texts.items():
            cleaned_page_texts[page_num] = TextCleaner.clean(p_text)

        # Step 7: Construct typed DocumentMetadata schema
        metadata = DocumentMetadata(
            filename=filename,
            file_type=file_type,
            file_size_bytes=file_size,
            sha256_hash=sha256_hash,
            total_pages=total_pages,
            extra=custom_metadata or {},
        )

        # Step 8: Construct and return unified Document instance
        doc_kwargs = {"text": cleaned_text, "metadata": metadata}
        if document_id:
            doc_kwargs["document_id"] = document_id
        document = Document(**doc_kwargs)

        return document, cleaned_page_texts
