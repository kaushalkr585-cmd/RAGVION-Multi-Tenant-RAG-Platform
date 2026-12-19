"""Milestone 8 regression tests: Document ingestion, PDF/DOCX extraction, ZIP safety, preview streaming, and Drive deletion."""

import io
import zipfile
from typing import Any, Dict, List
from unittest.mock import patch

import fitz
import pytest
from docx import Document as DocxWriter
from fastapi.testclient import TestClient

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_google_drive_client,
    get_vector_store,
)
from app.core.errors import DocumentParsingError, FileSizeLimitError
from app.core.security import create_access_token, encrypt_oauth_token
from app.db.database import SessionLocal
from app.db.models import DocumentChunkRecord, DocumentRecord, DriveIntegrationRecord, User
from app.ingestion.parsers import (
    DocxParser,
    PDFParser,
    validate_file_content,
    validate_zip_archive_safety,
)
from app.main import app


def _make_text_pdf_bytes(pages: List[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)
        if text:
            page.insert_text((50, 72), text, fontsize=11)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_scanned_page_pixmap_bytes() -> bytes:
    """Render text onto a raster PNG pixmap without an embedded PDF text layer."""
    tmp = fitz.open()
    page = tmp.new_page(width=400, height=200)
    page.insert_text((30, 80), "Scanned OCR Evidence Page 9942", fontsize=14)
    pix = page.get_pixmap(dpi=150)
    png_bytes = pix.tobytes("png")
    tmp.close()
    return png_bytes


def _make_image_only_pdf_bytes(num_pages: int = 1) -> bytes:
    png_bytes = _make_scanned_page_pixmap_bytes()
    doc = fitz.open()
    for _ in range(num_pages):
        page = doc.new_page(width=595, height=842)
        page.insert_image(fitz.Rect(50, 50, 450, 250), stream=png_bytes)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_partially_scanned_5_page_pdf_bytes() -> bytes:
    png_bytes = _make_scanned_page_pixmap_bytes()
    doc = fitz.open()
    for idx in range(5):
        page = doc.new_page(width=595, height=842)
        if idx == 2:
            # Page 3 (0-indexed 2) is image-only scanned content
            page.insert_image(fitz.Rect(50, 50, 450, 250), stream=png_bytes)
        else:
            page.insert_text(
                (50, 72),
                f"Standard digital text content on page {idx + 1} covering quarterly revenue metrics.",
                fontsize=11,
            )
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_table_heavy_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Draw an explicit bordered 3x2 table grid
    x_coords = [50, 220, 390, 540]
    y_coords = [80, 115, 150, 185]
    for y in y_coords:
        page.draw_line((x_coords[0], y), (x_coords[-1], y))
    for x in x_coords:
        page.draw_line((x, y_coords[0]), (x, y_coords[-1]))
    rows = [
        ["Quarter", "Revenue", "Retention"],
        ["Q1-2026", "$1.8M", "96.4%"],
        ["Q2-2026", "$2.4M", "97.8%"],
    ]
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            page.insert_text((x_coords[c_idx] + 8, y_coords[r_idx] + 22), cell, fontsize=10)
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_docx_with_interleaved_tables_bytes() -> bytes:
    buf = io.BytesIO()
    doc = DocxWriter()
    doc.add_paragraph("Section 1: Executive Introduction before the pricing matrix.")
    table = doc.add_table(rows=2, cols=3)
    table.cell(0, 0).text = "Tier"
    table.cell(0, 1).text = "Limit"
    table.cell(0, 2).text = "SLA"
    # Merge row 1 col 0 and col 1 to verify merged-cell deduplication
    merged = table.cell(1, 0).merge(table.cell(1, 1))
    merged.text = "Enterprise Plan"
    table.cell(1, 2).text = "99.99%"
    doc.add_paragraph("Section 2: Closing compliance summary after the pricing matrix.")
    doc.save(buf)
    return buf.getvalue()


def _create_user_and_token(email: str, full_name: str = "M8 User") -> tuple[str, str]:
    with SessionLocal() as db:
        user = db.query(User).filter(User.email == email).first()
        if user is None:
            user = User(email=email, name=full_name, password_hash="unused-test-password-hash")
            db.add(user)
            db.commit()
            db.refresh(user)
        token = create_access_token(
            user_id=user.id,
            email=user.email,
            token_version=user.token_version,
        )
        return user.id, token


def test_normal_text_pdf_skips_ocr() -> None:
    pdf_bytes = _make_text_pdf_bytes([
        "Ragvion normal digital PDF page one contains full searchable compliance prose.",
        "Ragvion normal digital PDF page two verifies page boundary fidelity.",
    ])
    parser = PDFParser()
    ocr_calls: List[int] = []
    with patch.object(
        PDFParser,
        "_run_optional_ocr",
        side_effect=lambda fitz_doc, page_index: ocr_calls.append(page_index) or "",
    ):
        full_text, total_pages, page_texts = parser.parse(pdf_bytes, "normal.pdf")

    assert total_pages == 2
    assert ocr_calls == []
    assert "page one" in page_texts[1]
    assert "page two" in page_texts[2]
    assert "searchable compliance prose" in full_text


def test_scanned_pdf_ocr_recovery_and_failure_error() -> None:
    scanned_bytes = _make_image_only_pdf_bytes(num_pages=1)
    parser = PDFParser()

    # Successful OCR fallback
    with patch.object(
        PDFParser,
        "_run_optional_ocr",
        return_value="Recovered scanned contract clause 42.",
    ) as mock_ocr:
        full_text, total_pages, page_texts = parser.parse(scanned_bytes, "scanned.pdf")
        assert mock_ocr.call_count == 1
        assert total_pages == 1
        assert "Recovered scanned contract clause 42." in full_text
        assert "Recovered scanned contract clause 42." in page_texts[1]

    # When OCR produces nothing (e.g. tesseract absent or unreadable), raise informative DocumentParsingError
    with patch.object(PDFParser, "_run_optional_ocr", return_value=""):
        with pytest.raises(DocumentParsingError) as exc_info:
            parser.parse(scanned_bytes, "unreadable_scan.pdf")
        assert "scanned or image-only" in exc_info.value.message.lower()


def test_partially_scanned_five_page_pdf_selective_ocr() -> None:
    pdf_bytes = _make_partially_scanned_5_page_pdf_bytes()
    parser = PDFParser()
    ocr_indices: List[int] = []

    def _selective_ocr(_fitz_doc: object, page_index: int) -> str:
        ocr_indices.append(page_index)
        return f"OCR extracted appendix table on page {page_index + 1}."

    with patch.object(PDFParser, "_run_optional_ocr", side_effect=_selective_ocr):
        full_text, total_pages, page_texts = parser.parse(pdf_bytes, "mixed_5_pages.pdf")

    assert total_pages == 5
    # Only page index 2 (human page 3) had insufficient digital text
    assert ocr_indices == [2]
    assert set(page_texts.keys()) == {1, 2, 3, 4, 5}
    assert "page 1" in page_texts[1]
    assert "OCR extracted appendix table on page 3." in page_texts[3]
    assert "page 5" in page_texts[5]
    assert "OCR extracted appendix table on page 3." in full_text


def test_table_heavy_pdf_extraction() -> None:
    table_pdf = _make_table_heavy_pdf_bytes()
    parser = PDFParser()
    full_text, total_pages, page_texts = parser.parse(table_pdf, "quarterly_tables.pdf")
    assert total_pages == 1
    assert "Q1-2026" in full_text
    assert "$2.4M" in full_text
    assert "97.8%" in page_texts[1]


def test_docx_interleaved_paragraphs_tables_and_merged_cells() -> None:
    docx_bytes = _make_docx_with_interleaved_tables_bytes()
    parser = DocxParser()
    full_text, total_pages, _page_texts = parser.parse(docx_bytes, "policy.docx")

    assert total_pages is None
    intro_pos = full_text.index("Section 1: Executive Introduction")
    table_pos = full_text.index("Enterprise Plan | 99.99%")
    outro_pos = full_text.index("Section 2: Closing compliance summary")
    assert intro_pos < table_pos < outro_pos
    assert full_text.count("Enterprise Plan") == 1


def test_zip_bomb_and_path_traversal_ooxml_rejected() -> None:
    # Real high-compression-ratio DOCX bomb (~20MB zeros compressing into ~20KB zip)
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", b"0" * (20 * 1024 * 1024))
    bomb_bytes = bomb_buf.getvalue()

    with pytest.raises((DocumentParsingError, FileSizeLimitError)) as bomb_exc:
        validate_file_content("bomb.docx", file_bytes=bomb_bytes)
    assert "compression ratio" in bomb_exc.value.message.lower()

    # Path traversal archive entry inside OOXML container
    traversal_buf = io.BytesIO()
    with zipfile.ZipFile(traversal_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../../evil.xml", "<payload/>")
    with pytest.raises(DocumentParsingError) as trav_exc:
        validate_zip_archive_safety("evil.docx", file_bytes=traversal_buf.getvalue())
    assert "unsafe entry path" in trav_exc.value.message.lower()


def test_malformed_pdf_and_docx_failures_reported_cleanly(client: TestClient) -> None:
    _uid, token = _create_user_and_token("m8-malformed@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    bad_pdf_resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("corrupt.pdf", b"%PDF-1.4\n%%%corrupted_binary_junk_without_xref", "application/pdf")},
    )
    assert bad_pdf_resp.status_code == 422
    assert bad_pdf_resp.json()["detail"]

    empty_docx = io.BytesIO()
    DocxWriter().save(empty_docx)
    bad_docx_resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={
            "file": (
                "empty.docx",
                empty_docx.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert bad_docx_resp.status_code == 422
    assert "no extractable text" in bad_docx_resp.json()["detail"].lower()


def test_large_document_workspace_metadata_and_binary_pdf_preview(client: TestClient) -> None:
    uid, token = _create_user_and_token("m8-large@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    # Create a distinct secondary workspace for metadata propagation verification
    ws_resp = client.post(
        "/api/v1/workspaces",
        headers=headers,
        json={"name": "M8 Isolated Legal Vault", "description": "Milestone 8 isolation test"},
    )
    assert ws_resp.status_code in (200, 201), ws_resp.text
    workspace_id = ws_resp.json()["id"]

    # Large multi-page (~2MB+ text density) PDF
    large_pages = [
        f"Large contract clause {i} governs tenant data residency and cryptographic audit trails. " + ("X " * 8000)
        for i in range(1, 7)
    ]
    large_pdf = _make_text_pdf_bytes(large_pages)
    doc_id = None
    try:
        upload_resp = client.post(
            f"/api/v1/documents/upload?workspace_id={workspace_id}",
            headers=headers,
            files={"file": ("large_contract.pdf", large_pdf, "application/pdf")},
        )
        assert upload_resp.status_code in (200, 201), upload_resp.text
        upload_data = upload_resp.json()
        doc_id = upload_data["document_id"]
        assert upload_data["total_pages"] == 6
        assert upload_data["indexed_chunks"] >= 6

        # Verify SQL + BM25 + Qdrant chunk tenant metadata inheritance
        with SessionLocal() as db:
            chunks = (
                db.query(DocumentChunkRecord)
                .filter(DocumentChunkRecord.document_id == doc_id)
                .all()
            )
            assert len(chunks) >= 6
            assert all(c.owner_id == uid and c.workspace_id == workspace_id for c in chunks)
            assert any(c.page_number and c.page_number > 1 for c in chunks)

        bm25_provider = app.dependency_overrides.get(get_bm25_index, get_bm25_index)
        bm25_idx = bm25_provider()
        bm25_matches = [c for c in bm25_idx._chunks if c.document_id == doc_id]
        assert bm25_matches and all(
            c.metadata.get("user_id") == uid and c.metadata.get("workspace_id") == workspace_id
            for c in bm25_matches
        )

        # Verify lightweight JSON preview (no huge base64 blob) + binary streaming /content
        preview_resp = client.get(f"/api/v1/documents/{doc_id}/preview", headers=headers)
        assert preview_resp.status_code == 200, preview_resp.text
        preview_data = preview_resp.json()
        assert preview_data["kind"] == "pdf"
        assert preview_data["stream_binary"] is True
        assert preview_data["total_pages"] == 6
        assert "pdf_base64" not in preview_data

        content_resp = client.get(f"/api/v1/documents/{doc_id}/content", headers=headers)
        assert content_resp.status_code == 200
        assert content_resp.headers["content-type"].startswith("application/pdf")
        assert content_resp.content.startswith(b"%PDF")
    finally:
        if doc_id:
            client.delete(f"/api/v1/documents/{doc_id}", headers=headers)


class _FakeDriveSyncClient:
    """In-memory mock GoogleDriveClient returning one deleted/removed remote file."""

    mock_mode = False

    def list_changes(self, **kwargs: Any) -> tuple[List[Dict[str, Any]], str]:
        return (
            [
                {
                    "fileId": "drive-file-trashed-1",
                    "removed": True,
                    "file": {"id": "drive-file-trashed-1", "name": "deleted_policy.txt", "trashed": True},
                },
            ],
            "tok-m8-2",
        )


def test_google_drive_sync_purges_trashed_remote_document(client: TestClient) -> None:
    uid, token = _create_user_and_token("m8-drive@example.com")
    headers = {"Authorization": f"Bearer {token}"}

    # Upload a document and bind it as a synced Google Drive file
    upload_resp = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("drive_note.txt", b"Drive synchronized compliance clause Z-771.", "text/plain")},
    )
    assert upload_resp.status_code in (200, 201), upload_resp.text
    doc_id = upload_resp.json()["document_id"]

    with SessionLocal() as db:
        doc_row = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        assert doc_row is not None
        doc_row.source = "google_drive"
        doc_row.drive_file_id = "drive-file-trashed-1"
        drive_row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == uid).first()
        if drive_row is None:
            drive_row = DriveIntegrationRecord(
                owner_id=uid,
                connected=True,
                auth_mode="oauth",
                encrypted_access_token=encrypt_oauth_token("fake-drive-access"),
                encrypted_refresh_token=encrypt_oauth_token("fake-drive-refresh"),
                drive_changes_page_token="tok-m8-1",
                folder_id="",
            )
            db.add(drive_row)
        else:
            drive_row.connected = True
            drive_row.folder_id = ""
            drive_row.drive_changes_page_token = "tok-m8-1"
            drive_row.encrypted_access_token = encrypt_oauth_token("fake-drive-access")
        db.commit()

    app.dependency_overrides[get_google_drive_client] = lambda: _FakeDriveSyncClient()
    try:
        with patch("app.api.v1.connectors._resolve_creds_for_user", return_value=None):
            sync_resp = client.post(
                "/api/v1/connectors/gdrive/sync",
                headers=headers,
                json={},
            )
        assert sync_resp.status_code == 200, sync_resp.text
        body = sync_resp.json()
        assert body["failed_imports"] == 0

        with SessionLocal() as db:
            refreshed = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
            assert refreshed is not None
            assert refreshed.is_deleted is True
            assert refreshed.status == "deleted"
            remaining_chunks = (
                db.query(DocumentChunkRecord)
                .filter(DocumentChunkRecord.document_id == doc_id)
                .count()
            )
            assert remaining_chunks == 0
            drive_updated = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == uid).first()
            assert drive_updated is not None
            assert drive_updated.drive_changes_page_token == "tok-m8-2"

        bm25_provider = app.dependency_overrides.get(get_bm25_index, get_bm25_index)
        bm25_idx = bm25_provider()
        assert not any(c.document_id == doc_id for c in bm25_idx._chunks)
    finally:
        app.dependency_overrides.pop(get_google_drive_client, None)
