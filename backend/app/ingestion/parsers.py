"""Document Format Parsers.

Extracts text and page-level structural mappings from PDF, DOCX, TXT, Markdown, CSV, and XLSX files.
Supports both in-memory byte buffers and streaming on-disk file paths for memory-efficient handling
of large documents up to 50 MB - 200 MB+.
"""

import csv
import io
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union
from docx import Document as DocxDocument
import openpyxl
from pypdf import PdfReader

from app.core.errors import DocumentParsingError, InvalidFileTypeError

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".xlsx"}

FileInputType = Union[bytes, str, Path]


def validate_file_content(
    filename: str,
    file_bytes: Optional[bytes] = None,
    file_path: Optional[Union[str, Path]] = None,
    content_type: Optional[str] = None,
) -> None:
    """Validate extension, non-empty content, MIME hints, and magic-byte headers from bytes or file path."""
    lower = filename.lower()
    if not any(lower.endswith(ext) for ext in ALLOWED_EXTENSIONS):
        raise InvalidFileTypeError(
            f"Unsupported file format for '{filename}'. Supported: .pdf, .docx, .txt, .md, .csv, .xlsx"
        )

    header_bytes: bytes = b""
    if file_bytes is not None:
        if not file_bytes:
            raise DocumentParsingError(f"Uploaded file '{filename}' is empty (0 bytes).")
        header_bytes = file_bytes[:8192]
    elif file_path is not None:
        p = Path(file_path)
        if not p.exists() or p.stat().st_size == 0:
            raise DocumentParsingError(f"Uploaded file '{filename}' is empty (0 bytes).")
        with open(p, "rb") as f:
            header_bytes = f.read(8192)
    else:
        raise DocumentParsingError(f"No file bytes or path provided for validation of '{filename}'.")

    if lower.endswith(".pdf"):
        if not header_bytes.lstrip().startswith(b"%PDF-"):
            raise DocumentParsingError(f"File '{filename}' does not contain a valid PDF header.")
    elif lower.endswith((".docx", ".xlsx")):
        if not header_bytes.startswith(b"PK\x03\x04"):
            raise DocumentParsingError(f"File '{filename}' does not appear to be a valid Office Open XML container.")
    elif lower.endswith((".txt", ".md", ".markdown", ".csv")):
        if b"\x00" in header_bytes[:4096]:
            raise DocumentParsingError(f"Text/CSV file '{filename}' contains unexpected null binary bytes.")

    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        disallowed = {"application/x-msdownload", "application/x-executable", "application/x-sh"}
        if ct in disallowed:
            raise InvalidFileTypeError(f"Executable MIME type '{ct}' is blocked.")


class BaseParser:
    """Base interface for file format parsers."""

    def parse(self, file_input: FileInputType, filename: str) -> Tuple[str, Optional[int], Dict[int, str]]:
        """Parse raw bytes or file path into text and page mappings."""
        raise NotImplementedError


class PDFParser(BaseParser):
    """Extracts text from PDF documents page by page using pypdf."""

    def parse(
        self,
        file_input: FileInputType,
        filename: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[str, Optional[int], Dict[int, str]]:
        try:
            if isinstance(file_input, (str, Path)):
                reader = PdfReader(str(file_input))
            else:
                reader = PdfReader(io.BytesIO(file_input))

            if getattr(reader, "is_encrypted", False):
                raise DocumentParsingError(
                    f"PDF file '{filename}' is encrypted or password-protected and cannot be indexed."
                )

            total_pages = len(reader.pages)
            if total_pages == 0:
                raise DocumentParsingError(f"PDF file '{filename}' contains 0 pages.")

            page_texts: Dict[int, str] = {}
            full_text_parts: List[str] = []
            page_errors = 0
            report_every = max(1, total_pages // 8)

            for idx, page in enumerate(reader.pages):
                page_num = idx + 1
                try:
                    extracted = page.extract_text() or ""
                except Exception as page_exc:
                    page_errors += 1
                    extracted = ""
                page_texts[page_num] = extracted
                if extracted.strip():
                    full_text_parts.append(extracted)
                if progress_callback and (page_num % report_every == 0 or page_num == total_pages):
                    try:
                        progress_callback(page_num, total_pages)
                    except Exception:
                        pass

            if not full_text_parts:
                if page_errors >= total_pages:
                    raise DocumentParsingError(
                        f"PDF file '{filename}' appears corrupted and could not be extracted."
                    )
                raise DocumentParsingError(
                    f"PDF file '{filename}' contains no extractable text (it may be scanned or image-only)."
                )

            full_text = "\n\n".join(full_text_parts)
            return full_text, total_pages, page_texts

        except Exception as e:
            if isinstance(e, DocumentParsingError):
                raise e
            raise DocumentParsingError(f"Failed to parse PDF '{filename}': {str(e)}") from e


class DocxParser(BaseParser):
    """Extracts text and table content from Microsoft Word DOCX files."""

    def parse(self, file_input: FileInputType, filename: str) -> Tuple[str, Optional[int], Dict[int, str]]:
        try:
            if isinstance(file_input, (str, Path)):
                doc = DocxDocument(str(file_input))
            else:
                doc = DocxDocument(io.BytesIO(file_input))

            parts: List[str] = []
            for p in doc.paragraphs:
                text = p.text.strip()
                if text:
                    parts.append(text)

            for table in doc.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        parts.append(" | ".join(row_cells))

            full_text = "\n\n".join(parts)
            return full_text, None, {1: full_text}

        except Exception as e:
            raise DocumentParsingError(f"Failed to parse DOCX '{filename}': {str(e)}") from e


class PlainTextParser(BaseParser):
    """Extracts text from plain UTF-8 encoded text or Markdown files."""

    def parse(self, file_input: FileInputType, filename: str) -> Tuple[str, Optional[int], Dict[int, str]]:
        try:
            if isinstance(file_input, (str, Path)):
                p = Path(file_input)
                try:
                    text = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    text = p.read_text(encoding="latin-1", errors="replace")
            else:
                try:
                    text = file_input.decode("utf-8")
                except UnicodeDecodeError:
                    text = file_input.decode("latin-1")
            return text, None, {1: text}
        except Exception as e:
            raise DocumentParsingError(f"Failed to decode text file '{filename}': {str(e)}") from e


class CSVParser(BaseParser):
    """Extracts structured row-by-row representations from CSV spreadsheets."""

    def parse(self, file_input: FileInputType, filename: str) -> Tuple[str, Optional[int], Dict[int, str]]:
        try:
            if isinstance(file_input, (str, Path)):
                try:
                    raw = Path(file_input).read_text(encoding="utf-8-sig")
                except UnicodeDecodeError:
                    raw = Path(file_input).read_text(encoding="latin-1", errors="replace")
            else:
                try:
                    raw = file_input.decode("utf-8-sig")
                except UnicodeDecodeError:
                    raw = file_input.decode("latin-1")

            reader = csv.reader(io.StringIO(raw))
            rows = list(reader)
            if not rows:
                raise DocumentParsingError(f"CSV file '{filename}' has no rows.")

            headers = [h.strip() or f"col_{i+1}" for i, h in enumerate(rows[0])]
            data_rows = rows[1:] if len(rows) > 1 else []
            lines: List[str] = [f"Columns: {' | '.join(headers)}"]
            for idx, row in enumerate(data_rows, start=1):
                pairs = []
                for col_i, val in enumerate(row):
                    val_clean = val.strip()
                    if val_clean:
                        col_name = headers[col_i] if col_i < len(headers) else f"col_{col_i+1}"
                        pairs.append(f"{col_name}: {val_clean}")
                if pairs:
                    lines.append(f"Row {idx}: " + " ; ".join(pairs))

            full_text = "\n".join(lines)
            return full_text, None, {1: full_text}
        except DocumentParsingError:
            raise
        except Exception as e:
            raise DocumentParsingError(f"Failed to parse CSV '{filename}': {str(e)}") from e


class XLSXParser(BaseParser):
    """Extracts workbook sheets and tabular cells from Excel XLSX files."""

    def parse(self, file_input: FileInputType, filename: str) -> Tuple[str, Optional[int], Dict[int, str]]:
        try:
            source = str(file_input) if isinstance(file_input, (str, Path)) else io.BytesIO(file_input)
            wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
            sheet_texts: Dict[int, str] = {}
            all_sections: List[str] = []

            for sheet_idx, sheet_name in enumerate(wb.sheetnames, start=1):
                ws = wb[sheet_name]
                rows = list(ws.iter_rows(values_only=True))
                non_empty_rows = [
                    [("" if v is None else str(v).strip()) for v in r]
                    for r in rows
                    if any(v is not None and str(v).strip() for v in r)
                ]
                if not non_empty_rows:
                    continue

                headers = [h or f"col_{i+1}" for i, h in enumerate(non_empty_rows[0])]
                lines: List[str] = [f"Sheet: {sheet_name}", f"Columns: {' | '.join(headers)}"]
                for row_i, row in enumerate(non_empty_rows[1:], start=1):
                    pairs = []
                    for col_i, val in enumerate(row):
                        if val:
                            col_name = headers[col_i] if col_i < len(headers) else f"col_{col_i+1}"
                            pairs.append(f"{col_name}: {val}")
                    if pairs:
                        lines.append(f"Row {row_i}: " + " ; ".join(pairs))

                section = "\n".join(lines)
                sheet_texts[sheet_idx] = section
                all_sections.append(section)

            wb.close()
            full_text = "\n\n".join(all_sections)
            if not full_text.strip():
                raise DocumentParsingError(f"XLSX workbook '{filename}' contains no readable text.")
            return full_text, len(sheet_texts) or 1, sheet_texts or {1: full_text}
        except DocumentParsingError:
            raise
        except Exception as e:
            raise DocumentParsingError(f"Failed to parse XLSX '{filename}': {str(e)}") from e


def get_parser_for_filename(filename: str) -> BaseParser:
    """Factory function returning the appropriate parser strategy for a filename."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        return PDFParser()
    elif lower.endswith(".docx"):
        return DocxParser()
    elif lower.endswith((".txt", ".md", ".markdown")):
        return PlainTextParser()
    elif lower.endswith(".csv"):
        return CSVParser()
    elif lower.endswith(".xlsx"):
        return XLSXParser()
    else:
        raise InvalidFileTypeError(
            f"Unsupported file format for '{filename}'. Supported formats are: .pdf, .docx, .txt, .md, .csv, .xlsx"
        )
