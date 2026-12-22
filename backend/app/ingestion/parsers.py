"""Document Format Parsers.

Extracts text and page-level structural mappings from PDF, DOCX, TXT, Markdown, CSV, and XLSX files.
Supports both in-memory byte buffers and streaming on-disk file paths for memory-efficient handling
of large documents up to 50 MB - 200 MB+.
"""

import csv
import io
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union
import zipfile
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
import openpyxl
from pypdf import PdfReader

from app.core.config import get_settings
from app.core.errors import DocumentParsingError, FileSizeLimitError, InvalidFileTypeError
from app.core.logging import get_logger

logger = get_logger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".xlsx"}

FileInputType = Union[bytes, str, Path]


def validate_zip_archive_safety(
    filename: str,
    file_bytes: Optional[bytes] = None,
    file_path: Optional[Union[str, Path]] = None,
) -> None:
    """Validate OOXML (.docx/.xlsx) ZIP central directory against ZIP bombs, path traversal, and corruption."""
    settings = get_settings()
    max_uncompressed = int(getattr(settings, "MAX_OOXML_UNCOMPRESSED_BYTES", 150 * 1024 * 1024))
    max_entries = int(getattr(settings, "MAX_OOXML_ENTRY_COUNT", 10000))
    max_ratio = float(getattr(settings, "MAX_OOXML_COMPRESSION_RATIO", 100.0))

    source = str(file_path) if file_path is not None else io.BytesIO(file_bytes or b"")
    try:
        with zipfile.ZipFile(source, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_entries:
                raise DocumentParsingError(
                    f"Archive '{filename}' contains {len(infos)} entries, exceeding maximum allowed ({max_entries})."
                )
            total_uncompressed = 0
            total_compressed = 0
            for info in infos:
                entry_name = info.filename or ""
                if entry_name.startswith(("/", "\\")) or ".." in Path(entry_name).parts:
                    raise DocumentParsingError(
                        f"Archive '{filename}' contains unsafe entry path '{entry_name}'."
                    )
                if info.flag_bits & 0x1:
                    raise DocumentParsingError(
                        f"Archive '{filename}' contains encrypted entries and cannot be processed."
                    )
                total_uncompressed += max(0, int(info.file_size))
                total_compressed += max(0, int(info.compress_size))
                if total_uncompressed > max_uncompressed:
                    raise FileSizeLimitError(
                        f"Archive '{filename}' uncompressed contents exceed maximum allowed limit "
                        f"({max_uncompressed / (1024 * 1024):.1f} MB)."
                    )
            if total_uncompressed > (10 * 1024 * 1024):
                denom = max(1, total_compressed)
                ratio = total_uncompressed / denom
                if ratio > max_ratio:
                    raise DocumentParsingError(
                        f"Archive '{filename}' suspicious compression ratio ({ratio:.1f}:1) rejected as potential ZIP bomb."
                    )
    except (DocumentParsingError, FileSizeLimitError):
        raise
    except zipfile.BadZipFile as exc:
        raise DocumentParsingError(
            f"File '{filename}' is not a valid ZIP/OOXML container: {exc}"
        ) from exc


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
        validate_zip_archive_safety(filename=filename, file_bytes=file_bytes, file_path=file_path)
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
    """Extracts text and tables page-by-page with optional OCR fallback for scanned pages."""

    @staticmethod
    def _ocr_page_with_fitz(fitz_page: object) -> str:
        """Render a single scanned/low-text PDF page and run OCR if pytesseract/Tesseract are ready."""
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return ""
        try:
            pix = fitz_page.get_pixmap(dpi=200)  # type: ignore[attr-defined]
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img) or ""
            return text.strip()
        except Exception as exc:
            logger.debug("Optional PDF page OCR skipped/unavailable: %s", exc)
            return ""

    @staticmethod
    def _extract_pypdf_page_with_tables(page: object) -> str:
        """Extract text from a pypdf page while keeping tabular rows & header labels intact."""
        raw_layout = ""
        try:
            raw_layout = page.extract_text(extraction_mode="layout") or ""  # type: ignore[attr-defined]
        except TypeError:
            raw_layout = ""
        except Exception:
            raw_layout = ""

        if not raw_layout.strip():
            raw_layout = page.extract_text() or ""  # type: ignore[attr-defined]

        if not raw_layout.strip():
            return ""

        # Reconstruct multi-column lines separated by 2+ spaces or tabs into clean pipe-delimited rows
        # so company names, roles, and email addresses remain tightly bound on the same row.
        lines = raw_layout.splitlines()
        col_split_re = re.compile(r"\s{2,}|\t+")
        email_re = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

        parsed_lines: List[tuple[bool, List[str], str]] = []
        for raw_ln in lines:
            stripped = raw_ln.strip()
            if not stripped:
                parsed_lines.append((False, [], ""))
                continue
            parts = [re.sub(r"\s+", " ", p).strip() for p in col_split_re.split(stripped) if p.strip()]
            is_tabular = len(parts) >= 2 and (
                len(parts) >= 3
                or bool(email_re.search(stripped))
                or any(k in stripped.lower() for k in ("company", "email", "contact", "hr", "name", "role", "phone", "s.no", "sr."))
            )
            parsed_lines.append((is_tabular, parts, re.sub(r"\s+", " ", stripped)))

        tabular_count = sum(1 for is_t, _, _ in parsed_lines if is_t)
        if tabular_count < 2:
            # Return normalized whitespace text while preserving single-line email bindings
            return "\n".join(ln for _, _, ln in parsed_lines if ln).strip()

        out_blocks: List[str] = []
        table_buf: List[List[str]] = []

        def _flush_table() -> None:
            if not table_buf:
                return
            max_cols = max(len(r) for r in table_buf)
            padded = [r + [""] * (max_cols - len(r)) for r in table_buf]
            # Detect header row if first row has no email address and contains typical header keywords
            header_row: Optional[List[str]] = None
            data_start = 0
            first_joined = " ".join(padded[0]).lower()
            if (
                len(padded) >= 2
                and not email_re.search(first_joined)
                and any(
                    kw in first_joined
                    for kw in ("company", "organization", "organisation", "email", "mail", "contact", "hr", "recruiter", "name", "role", "position", "location", "s.no", "sr")
                )
            ):
                header_row = padded[0]
                data_start = 1

            md_lines: List[str] = []
            if header_row:
                md_lines.append(" | ".join(header_row))
                md_lines.append(" | ".join(["---"] * max_cols))
            for row_idx, row in enumerate(padded[data_start:], start=1):
                if header_row:
                    # Emit compact row label binding header -> value so retrieval keeps entity+email paired
                    pairs = [
                        f"{h}: {v}" if h else v
                        for h, v in zip(header_row, row)
                        if v
                    ]
                    if pairs:
                        md_lines.append(f"Row {row_idx} | " + " | ".join(pairs))
                else:
                    md_lines.append(f"Row {row_idx} | " + " | ".join(cell for cell in row if cell))
            if md_lines:
                out_blocks.append("\n".join(md_lines))
            table_buf.clear()

        for is_t, parts, plain in parsed_lines:
            if is_t:
                table_buf.append(parts)
            else:
                if table_buf:
                    if not plain:
                        continue
                    _flush_table()
                if plain:
                    out_blocks.append(plain)
        _flush_table()
        return "\n\n".join(out_blocks).strip()

    @staticmethod
    def _format_table_markdown(rows: List[List[Optional[str]]]) -> str:
        cleaned_rows: List[List[str]] = []
        for row in rows:
            cleaned = [
                re.sub(r"\s+", " ", str(cell or "")).strip()
                for cell in row
            ]
            if any(cleaned):
                cleaned_rows.append(cleaned)
        if not cleaned_rows:
            return ""
        max_cols = max(len(r) for r in cleaned_rows)
        padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
        header = padded[0]
        lines = [" | ".join(header)]
        if len(padded) > 1:
            lines.append(" | ".join(["---"] * max_cols))
            for row_idx, r in enumerate(padded[1:], start=1):
                pairs = [
                    f"{h}: {v}" if h else v
                    for h, v in zip(header, r)
                    if v
                ]
                if pairs:
                    lines.append(f"Row {row_idx} | " + " | ".join(pairs))
                else:
                    lines.append(" | ".join(r))
        return "\n".join(lines)

    @staticmethod
    def _reconstruct_borderless_fitz_tables(fitz_page: object) -> str:
        """Group PyMuPDF word coordinates by Y-baseline so borderless tables stay row-aligned."""
        if not hasattr(fitz_page, "get_text"):
            return ""
        try:
            words = fitz_page.get_text("words") or []  # type: ignore[attr-defined]
        except Exception:
            return ""
        if not words:
            return ""

        # Group words sharing the same horizontal row baseline (tolerance 3.5pt)
        rows_by_y: List[tuple[float, List[tuple[float, float, str]]]] = []
        for w in words:
            if len(w) < 5:
                continue
            x0, y0, x1, text = float(w[0]), float(w[1]), float(w[2]), str(w[4] or "").strip()
            if not text:
                continue
            placed = False
            for idx, (row_y, row_words) in enumerate(rows_by_y):
                if abs(y0 - row_y) <= 3.5:
                    row_words.append((x0, x1, text))
                    placed = True
                    break
            if not placed:
                rows_by_y.append((y0, [(x0, x1, text)]))

        rows_by_y.sort(key=lambda item: item[0])
        email_re = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

        parsed_lines: List[tuple[bool, List[str], str]] = []
        for _, row_words in rows_by_y:
            row_words.sort(key=lambda item: item[0])
            cells: List[str] = []
            cur_words = [row_words[0][2]]
            prev_x1 = row_words[0][1]
            for x0, x1, txt in row_words[1:]:
                gap = x0 - prev_x1
                if gap >= 12.0:
                    cells.append(" ".join(cur_words).strip())
                    cur_words = [txt]
                else:
                    cur_words.append(txt)
                prev_x1 = max(prev_x1, x1)
            cells.append(" ".join(cur_words).strip())
            cells = [c for c in cells if c]
            joined = " ".join(cells)
            is_tabular = len(cells) >= 2 and (
                len(cells) >= 3
                or bool(email_re.search(joined))
                or any(
                    k in joined.lower()
                    for k in ("company", "email", "contact", "hr", "name", "role", "phone", "s.no", "sr.")
                )
            )
            parsed_lines.append((is_tabular, cells, joined))

        if sum(1 for is_t, _, _ in parsed_lines if is_t) < 2:
            return ""

        out_blocks: List[str] = []
        table_buf: List[List[str]] = []

        def _flush() -> None:
            if not table_buf:
                return
            max_cols = max(len(r) for r in table_buf)
            padded = [r + [""] * (max_cols - len(r)) for r in table_buf]
            first_joined = " ".join(padded[0]).lower()
            has_header = (
                len(padded) >= 2
                and not email_re.search(first_joined)
                and any(
                    kw in first_joined
                    for kw in ("company", "organization", "organisation", "email", "mail", "contact", "hr", "recruiter", "name", "role", "position", "location", "s.no", "sr")
                )
            )
            if has_header:
                header = padded[0]
                non_empty_header = [h for h in header if h.strip()]
                md_lines = [" | ".join(header), " | ".join(["---"] * max_cols)]
                for fallback_idx, row in enumerate(padded[1:], start=1):
                    # Preserve actual leading serial number (e.g. 1..30) when present.
                    first_cell = row[0].strip()
                    if first_cell.isdigit():
                        row_label = f"Row {int(first_cell)}"
                        # Align header labels accurately when the leading serial column had no header text.
                        target_headers = (
                            non_empty_header
                            if len(non_empty_header) == len([v for v in row[1:] if v.strip()])
                            else header[1:]
                        )
                        pairs = [
                            f"{h}: {v}" if h else v
                            for h, v in zip(target_headers, [v for v in row[1:] if v.strip()] if target_headers is non_empty_header else row[1:])
                            if v
                        ]
                    else:
                        row_label = f"Row {fallback_idx}"
                        pairs = [
                            f"{h}: {v}" if h else v
                            for h, v in zip(header, row)
                            if v
                        ]
                    md_lines.append(f"{row_label} | " + " | ".join(pairs) if pairs else " | ".join(row))
                out_blocks.append("\n".join(md_lines))
            else:
                # Continuation page with no repeated header: preserve exact serial row number!
                md_lines = []
                for fallback_idx, row in enumerate(padded, start=1):
                    non_empty = [c for c in row if c]
                    if not non_empty:
                        continue
                    if non_empty[0].isdigit() and len(non_empty) >= 2:
                        row_num = int(non_empty[0])
                        md_lines.append(f"Row {row_num} | " + " | ".join(non_empty[1:]))
                    else:
                        md_lines.append(f"Row {fallback_idx} | " + " | ".join(non_empty))
                if md_lines:
                    out_blocks.append("\n".join(md_lines))
            table_buf.clear()

        for is_t, cells, plain in parsed_lines:
            if is_t:
                table_buf.append(cells)
            else:
                _flush()
                if plain:
                    out_blocks.append(plain)
        _flush()
        return "\n\n".join(out_blocks).strip()

    @staticmethod
    def _extract_fitz_page_content(fitz_page: object) -> str:
        """Extract page text preserving tables as Markdown WITHOUT duplicating table text twice."""
        table_blocks: List[str] = []
        table_bboxes: List[tuple[float, float, float, float]] = []
        if hasattr(fitz_page, "find_tables"):
            try:
                email_re = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
                finder = fitz_page.find_tables()  # type: ignore[attr-defined]
                for tbl in getattr(finder, "tables", []) or []:
                    extracted_rows = tbl.extract() or []
                    # Guard against PyMuPDF collapsing multiple borderless rows into one giant cell.
                    merged_rows_detected = any(
                        len(email_re.findall(str(cell or ""))) >= 3
                        for row in extracted_rows
                        for cell in (row or [])
                    )
                    if merged_rows_detected:
                        table_blocks.clear()
                        table_bboxes.clear()
                        break
                    md_table = PDFParser._format_table_markdown(extracted_rows)
                    if md_table:
                        table_blocks.append(md_table)
                        bbox = getattr(tbl, "bbox", None)
                        if bbox and len(bbox) == 4:
                            table_bboxes.append(tuple(float(v) for v in bbox))
            except Exception:
                pass

        if table_bboxes and hasattr(fitz_page, "get_text"):
            try:
                # Filter out text blocks whose center lies inside a detected table bounding box
                blocks = fitz_page.get_text("blocks") or []  # type: ignore[attr-defined]
                prose_parts: List[str] = []
                for blk in blocks:
                    if len(blk) < 5:
                        continue
                    bx0, by0, bx1, by1, btext = blk[0], blk[1], blk[2], blk[3], str(blk[4] or "").strip()
                    if not btext:
                        continue
                    cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
                    in_table = any(
                        tx0 - 2.0 <= cx <= tx1 + 2.0 and ty0 - 2.0 <= cy <= ty1 + 2.0
                        for tx0, ty0, tx1, ty1 in table_bboxes
                    )
                    if not in_table:
                        prose_parts.append(btext)
                base_text = "\n\n".join(prose_parts).strip()
            except Exception:
                base_text = (fitz_page.get_text("text") or "").strip()  # type: ignore[attr-defined]
        else:
            # No bordered tables detected: try coordinate-based borderless table reconstruction first.
            reconstructed = PDFParser._reconstruct_borderless_fitz_tables(fitz_page)
            if reconstructed:
                return reconstructed
            base_text = (fitz_page.get_text("text") or "").strip()  # type: ignore[attr-defined]

        if table_blocks and base_text:
            return f"{base_text}\n\n" + "\n\n".join(table_blocks)
        if table_blocks:
            return "\n\n".join(table_blocks)
        return base_text

    def _run_optional_ocr(self, fitz_doc: Optional[object], page_index: int) -> str:
        if fitz_doc is not None:
            return self._ocr_page_with_fitz(fitz_doc[page_index])  # type: ignore[index]
        return ""

    def parse(
        self,
        file_input: FileInputType,
        filename: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[str, Optional[int], Dict[int, str]]:
        settings = get_settings()
        ocr_enabled = bool(getattr(settings, "PDF_OCR_ENABLED", True))
        min_page_chars = int(getattr(settings, "PDF_OCR_MIN_PAGE_CHARS", 30))
        max_ocr_pages = int(getattr(settings, "PDF_OCR_MAX_PAGES", 25))

        fitz_doc = None
        reader = None
        try:
            try:
                import fitz  # type: ignore

                fitz_doc = (
                    fitz.open(str(file_input))
                    if isinstance(file_input, (str, Path))
                    else fitz.open(stream=file_input, filetype="pdf")
                )
                if getattr(fitz_doc, "needs_pass", False):
                    raise DocumentParsingError(
                        f"PDF file '{filename}' is encrypted or password-protected and cannot be indexed."
                    )
                total_pages = len(fitz_doc)
            except DocumentParsingError:
                raise
            except Exception:
                fitz_doc = None

            if fitz_doc is None:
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
            ocr_pages_used = 0
            report_every = max(1, total_pages // 8)

            for idx in range(total_pages):
                page_num = idx + 1
                extracted = ""
                try:
                    if fitz_doc is not None:
                        extracted = self._extract_fitz_page_content(fitz_doc[idx])
                    elif reader is not None:
                        extracted = self._extract_pypdf_page_with_tables(reader.pages[idx])
                except Exception:
                    page_errors += 1
                    extracted = ""

                compact_len = len("".join(extracted.split()))
                if compact_len < min_page_chars and ocr_enabled and ocr_pages_used < max_ocr_pages:
                    ocr_pages_used += 1
                    ocr_text = self._run_optional_ocr(fitz_doc, idx)
                    if ocr_text and len("".join(ocr_text.split())) > compact_len:
                        extracted = (
                            f"{extracted.strip()}\n\n{ocr_text}".strip()
                            if extracted.strip()
                            else ocr_text
                        )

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
                    f"PDF file '{filename}' contains no extractable text (it may be scanned or image-only, "
                    "and OCR did not recover readable content)."
                )

            full_text = "\n\n".join(full_text_parts)
            return full_text, total_pages, page_texts

        except Exception as e:
            if isinstance(e, DocumentParsingError):
                raise e
            raise DocumentParsingError(f"Failed to parse PDF '{filename}': {str(e)}") from e
        finally:
            if fitz_doc is not None:
                try:
                    fitz_doc.close()
                except Exception:
                    pass


class DocxParser(BaseParser):
    """Extracts paragraphs and tables from Microsoft Word DOCX files in true document reading order."""

    def parse(self, file_input: FileInputType, filename: str) -> Tuple[str, Optional[int], Dict[int, str]]:
        try:
            if isinstance(file_input, (str, Path)):
                validate_zip_archive_safety(filename=filename, file_path=file_input)
                doc = DocxDocument(str(file_input))
            else:
                validate_zip_archive_safety(filename=filename, file_bytes=file_input)
                doc = DocxDocument(io.BytesIO(file_input))

            parts: List[str] = []
            for child in doc.element.body:
                tag = child.tag or ""
                if tag.endswith("}p"):
                    para = Paragraph(child, doc)
                    text = para.text.strip()
                    if text:
                        parts.append(text)
                elif tag.endswith("}tbl"):
                    table = Table(child, doc)
                    for row in table.rows:
                        seen_cells: set[int] = set()
                        row_cells: List[str] = []
                        for cell in row.cells:
                            tc_id = id(cell._tc)
                            if tc_id in seen_cells:
                                continue
                            seen_cells.add(tc_id)
                            cell_text = re.sub(r"\s+", " ", cell.text).strip()
                            if cell_text:
                                row_cells.append(cell_text)
                        if row_cells:
                            parts.append(" | ".join(row_cells))

            full_text = "\n\n".join(parts)
            if not full_text.strip():
                raise DocumentParsingError(f"DOCX document '{filename}' contains no extractable text.")
            return full_text, None, {1: full_text}

        except (DocumentParsingError, FileSizeLimitError):
            raise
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
            if isinstance(file_input, (str, Path)):
                validate_zip_archive_safety(filename=filename, file_path=file_input)
                source = str(file_input)
            else:
                validate_zip_archive_safety(filename=filename, file_bytes=file_input)
                source = io.BytesIO(file_input)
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
