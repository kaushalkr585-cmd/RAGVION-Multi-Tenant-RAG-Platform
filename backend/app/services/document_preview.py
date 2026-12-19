"""Format-specific document preview extraction and secure raw file serving helpers."""

from __future__ import annotations

import base64
import csv
import io
import mimetypes
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import HTTPException, status
import openpyxl
from pypdf import PdfReader

from app.services.document_ingestion import STORAGE_ROOT

MAX_TEXT_PREVIEW_CHARS = 500_000
MAX_DOCX_BLOCKS = 1_500
MAX_TABLE_ROWS = 500
MAX_TABLE_COLS = 100

MEDIA_TYPE_BY_EXT: Dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def resolve_safe_storage_path(
    storage_path: Optional[str],
    tenant_root: Optional[Path] = None,
) -> Path:
    """Resolve and validate that a stored document path exists strictly within STORAGE_ROOT (and tenant_root when given)."""
    if not storage_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original source file is unavailable for this document.",
        )

    root = STORAGE_ROOT.resolve()
    try:
        resolved = Path(storage_path).resolve()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored file path could not be resolved.",
        ) from exc

    if not resolved.is_relative_to(root):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access to requested file path is denied.",
        )

    if tenant_root is not None:
        resolved_tenant = tenant_root.resolve()
        if not resolved_tenant.is_relative_to(root) or not resolved.is_relative_to(resolved_tenant):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access to requested tenant file path is denied.",
            )

    if not resolved.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Original file is no longer present on storage.",
        )
    return resolved


def guess_media_type(filename: str, fallback: Optional[str] = None) -> str:
    """Return an accurate MIME type for inline serving and downloads."""
    ext = Path(filename).suffix.lower()
    if ext in MEDIA_TYPE_BY_EXT:
        return MEDIA_TYPE_BY_EXT[ext]
    if fallback:
        return fallback
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _read_text_with_fallback(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="replace")


def _extract_paragraph_runs(paragraph: Paragraph) -> List[Dict[str, Any]]:
    runs_out: List[Dict[str, Any]] = []
    for run in paragraph.runs:
        text = run.text
        if not text:
            continue
        font_name = (run.font.name or "").lower()
        is_code = any(k in font_name for k in ("mono", "courier", "consolas", "menlo", "jetbrains"))
        entry: Dict[str, Any] = {"text": text}
        if run.bold:
            entry["bold"] = True
        if run.italic:
            entry["italic"] = True
        if run.underline:
            entry["underline"] = True
        if is_code:
            entry["code"] = True

        if runs_out and (
            runs_out[-1].get("bold") == entry.get("bold")
            and runs_out[-1].get("italic") == entry.get("italic")
            and runs_out[-1].get("underline") == entry.get("underline")
            and runs_out[-1].get("code") == entry.get("code")
        ):
            runs_out[-1]["text"] += text
        else:
            runs_out.append(entry)

    if not runs_out and paragraph.text:
        runs_out.append({"text": paragraph.text})
    return runs_out


def _docx_heading_level(style_name: str) -> Optional[int]:
    lower = style_name.strip().lower()
    if lower == "title":
        return 1
    if lower == "subtitle":
        return 2
    match = re.match(r"heading\s*(\d+)", lower)
    if match:
        return max(1, min(6, int(match.group(1))))
    return None


def _is_docx_list_item(paragraph: Paragraph, style_name: str) -> tuple[bool, bool]:
    lower = style_name.strip().lower()
    has_num_pr = paragraph._p.pPr is not None and paragraph._p.pPr.numPr is not None
    is_list_style = "list" in lower
    if not has_num_pr and not is_list_style:
        return False, False
    is_ordered = any(tok in lower for tok in ("number", "ordered", "decimal"))
    return True, is_ordered


def _build_docx_preview(path: Path) -> Dict[str, Any]:
    doc = DocxDocument(str(path))
    blocks: List[Dict[str, Any]] = []
    truncated = False

    for child in doc.element.body:
        if len(blocks) >= MAX_DOCX_BLOCKS:
            truncated = True
            break

        tag = child.tag
        if tag.endswith("}p"):
            para = Paragraph(child, doc)
            runs = _extract_paragraph_runs(para)
            plain = "".join(r["text"] for r in runs).strip()
            if not plain:
                continue

            style_name = para.style.name if para.style and para.style.name else ""
            heading_level = _docx_heading_level(style_name)
            if heading_level is not None:
                blocks.append({"type": "heading", "level": heading_level, "runs": runs})
                continue

            is_list, is_ordered = _is_docx_list_item(para, style_name)
            if is_list:
                if blocks and blocks[-1]["type"] == "list" and blocks[-1]["ordered"] == is_ordered:
                    blocks[-1]["items"].append(runs)
                else:
                    blocks.append({"type": "list", "ordered": is_ordered, "items": [runs]})
                continue

            blocks.append({"type": "paragraph", "runs": runs})

        elif tag.endswith("}tbl"):
            table = Table(child, doc)
            rows_data: List[List[str]] = []
            for row in table.rows[:MAX_TABLE_ROWS]:
                row_vals = [cell.text.strip() for cell in row.cells[:MAX_TABLE_COLS]]
                if any(row_vals):
                    rows_data.append(row_vals)
            if rows_data:
                blocks.append({"type": "table", "rows": rows_data})

    return {
        "kind": "docx",
        "blocks": blocks,
        "truncated": truncated,
    }


def _normalize_table_rows(raw_rows: List[List[str]], sheet_name: str) -> Dict[str, Any]:
    if not raw_rows:
        return {
            "name": sheet_name,
            "columns": [],
            "rows": [],
            "total_rows": 0,
            "truncated": False,
        }

    col_count = min(MAX_TABLE_COLS, max((len(r) for r in raw_rows), default=0))
    header_raw = raw_rows[0][:col_count]
    columns = [
        (cell.strip() if cell and cell.strip() else f"Column {idx + 1}")
        for idx, cell in enumerate(header_raw)
    ]
    if len(columns) < col_count:
        columns.extend(f"Column {idx + 1}" for idx in range(len(columns), col_count))

    data_rows_raw = raw_rows[1:]
    total_rows = len(data_rows_raw)
    truncated = total_rows > MAX_TABLE_ROWS or any(len(r) > MAX_TABLE_COLS for r in raw_rows)
    sliced_rows: List[List[str]] = []
    for row in data_rows_raw[:MAX_TABLE_ROWS]:
        padded = [str(cell).strip() if cell is not None else "" for cell in row[:col_count]]
        if len(padded) < col_count:
            padded.extend([""] * (col_count - len(padded)))
        sliced_rows.append(padded)

    return {
        "name": sheet_name,
        "columns": columns,
        "rows": sliced_rows,
        "total_rows": total_rows,
        "truncated": truncated,
    }


def _build_csv_preview(path: Path, filename: str) -> Dict[str, Any]:
    raw = _read_text_with_fallback(path)
    reader = csv.reader(io.StringIO(raw))
    rows = [[cell for cell in row] for row in reader]
    return {
        "kind": "table",
        "sheets": [_normalize_table_rows(rows, filename)],
    }


def _build_xlsx_preview(path: Path) -> Dict[str, Any]:
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    sheets: List[Dict[str, Any]] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            raw_rows: List[List[str]] = []
            for idx, row in enumerate(ws.iter_rows(values_only=True)):
                if idx > MAX_TABLE_ROWS + 1:
                    break
                vals = ["" if v is None else str(v) for v in row[:MAX_TABLE_COLS]]
                if any(v.strip() for v in vals):
                    raw_rows.append(vals)

            if raw_rows or len(wb.sheetnames) == 1:
                # Estimate total non-empty rows only up to a quick cap when truncated
                normalized = _normalize_table_rows(raw_rows, sheet_name)
                if len(raw_rows) > MAX_TABLE_ROWS:
                    normalized["truncated"] = True
                sheets.append(normalized)
    finally:
        wb.close()

    if not sheets:
        sheets.append({"name": "Sheet1", "columns": [], "rows": [], "total_rows": 0, "truncated": False})

    return {
        "kind": "table",
        "sheets": sheets,
    }


def build_document_preview(
    *,
    document_id: str,
    filename: str,
    storage_path: Path,
    file_size_bytes: Optional[int] = None,
    mime_type: Optional[str] = None,
    include_base64: bool = False,
) -> Dict[str, Any]:
    """Build structured preview metadata/content directly from the stored file without base64 PDF bloat."""
    ext = Path(filename).suffix.lower()
    resolved_size = file_size_bytes if file_size_bytes is not None else storage_path.stat().st_size
    resolved_mime = guess_media_type(filename, mime_type)

    base: Dict[str, Any] = {
        "document_id": document_id,
        "filename": filename,
        "file_type": ext.lstrip(".") or "file",
        "file_size_bytes": resolved_size,
        "mime_type": resolved_mime,
    }

    if ext == ".pdf":
        total_pages: Optional[int] = None
        try:
            reader = PdfReader(str(storage_path))
            total_pages = len(reader.pages)
        except Exception:
            total_pages = None
        out: Dict[str, Any] = {
            **base,
            "kind": "pdf",
            "total_pages": total_pages,
            "stream_binary": True,
        }
        if include_base64:
            out["pdf_base64"] = base64.b64encode(storage_path.read_bytes()).decode("ascii")
        return out

    if ext in {".docx", ".xlsx"}:
        from app.ingestion.parsers import validate_zip_archive_safety

        validate_zip_archive_safety(filename=filename, file_path=storage_path)

    if ext == ".docx":
        return {**base, **_build_docx_preview(storage_path)}

    if ext in {".md", ".markdown"}:
        text = _read_text_with_fallback(storage_path)
        truncated = len(text) > MAX_TEXT_PREVIEW_CHARS
        return {
            **base,
            "kind": "markdown",
            "content": text[:MAX_TEXT_PREVIEW_CHARS],
            "total_chars": len(text),
            "truncated": truncated,
        }

    if ext == ".txt":
        text = _read_text_with_fallback(storage_path)
        truncated = len(text) > MAX_TEXT_PREVIEW_CHARS
        return {
            **base,
            "kind": "text",
            "content": text[:MAX_TEXT_PREVIEW_CHARS],
            "total_chars": len(text),
            "truncated": truncated,
        }

    if ext == ".csv":
        return {**base, **_build_csv_preview(storage_path, filename)}

    if ext == ".xlsx":
        return {**base, **_build_xlsx_preview(storage_path)}

    return {
        **base,
        "kind": "unsupported",
        "message": f"Inline preview is not supported for '{ext or 'this'}' files. Download the file to open it locally.",
    }
