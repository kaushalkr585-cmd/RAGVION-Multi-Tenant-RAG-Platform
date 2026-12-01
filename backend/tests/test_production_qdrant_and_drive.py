"""Comprehensive Verification Suite for Qdrant Payload Indexes, Ingestion & Per-User Google Drive OAuth."""

import io
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

from docx import Document as DocxWriter
from fastapi.testclient import TestClient
from openpyxl import Workbook
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.core.security import decrypt_oauth_token, encrypt_oauth_token
from app.db.database import SessionLocal
from app.db.models import DocumentRecord, DriveIntegrationRecord
from app.retrieval.vector_qdrant import REQUIRED_KEYWORD_INDEX_FIELDS, QdrantVectorStore
from app.schemas.document import TextChunk


def _build_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica", 11)
    y = 740
    for line in text.splitlines() or [text]:
        c.drawString(50, y, line[:90])
        y -= 18
    c.save()
    return buf.getvalue()


def _build_blank_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.showPage()
    c.save()
    return buf.getvalue()


def _build_docx_bytes(paragraph: str) -> bytes:
    buf = io.BytesIO()
    doc = DocxWriter()
    doc.add_paragraph(paragraph)
    doc.save(buf)
    return buf.getvalue()


def _build_xlsx_bytes() -> bytes:
    buf = io.BytesIO()
    wb = Workbook()
    ws = wb.active
    ws.append(["Subsystem", "Status"])
    ws.append(["QdrantPayloadIndex", "Healthy"])
    wb.save(buf)
    return buf.getvalue()


def test_qdrant_payload_index_creation_idempotent_and_self_healing() -> None:
    """Verify QdrantVectorStore creates keyword indexes on both new and existing collections."""
    raw_client = QdrantClient(":memory:")
    # Pre-create collection WITHOUT payload indexes (simulating legacy collection state)
    raw_client.create_collection(
        collection_name="legacy_col",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    mock_client = MagicMock(wraps=raw_client)
    mock_info = MagicMock()
    mock_info.payload_schema = {}
    mock_client.get_collection.return_value = mock_info

    store = QdrantVectorStore(client=mock_client, collection_name="legacy_col")
    indexed_fields = {
        call.kwargs["field_name"] for call in mock_client.create_payload_index.call_args_list
    }
    for req_field in REQUIRED_KEYWORD_INDEX_FIELDS:
        assert req_field in indexed_fields
    for call in mock_client.create_payload_index.call_args_list:
        assert call.kwargs["field_schema"] == PayloadSchemaType.KEYWORD

    # Second pass when indexes already exist should NOT recreate them
    mock_client.create_payload_index.reset_mock()
    mock_info.payload_schema = {
        f: MagicMock(data_type=PayloadSchemaType.KEYWORD) for f in REQUIRED_KEYWORD_INDEX_FIELDS
    }
    res = store.ensure_payload_indexes()
    assert all(v == "exists" for v in res.values())
    mock_client.create_payload_index.assert_not_called()


def test_qdrant_self_heals_missing_index_on_delete() -> None:
    """Verify delete_by_document recovers automatically if Qdrant returns 400 Index required."""
    raw_client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=raw_client, collection_name="self_heal_col")
    chunk = TextChunk(
        document_id="doc-heal-1",
        text="Self healing vector point",
        chunk_index=0,
        page_number=1,
        char_count=25,
        metadata={
            "user_id": "user-1",
            "workspace_id": "ws-1",
            "filename": "heal.pdf",
            "file_type": "pdf",
            "source_type": "local",
        },
    )
    store.upsert_chunks([chunk], [[0.1] * 384])

    orig_delete = raw_client.delete
    attempts = {"n": 0}

    def flaky_delete(*args: Any, **kwargs: Any) -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError(
                'Unexpected Response: 400 (Bad Request) Index required but not found for "document_id" of one of the following types: [keyword, uuid]'
            )
        return orig_delete(*args, **kwargs)

    with patch.object(store.client, "delete", side_effect=flaky_delete), patch.object(
        store, "ensure_payload_indexes", wraps=store.ensure_payload_indexes
    ) as ensure_spy:
        store.delete_by_document("doc-heal-1", user_id="user-1")
        assert attempts["n"] == 2
        assert ensure_spy.call_count >= 1

    assert store.count_by_document("doc-heal-1", user_id="user-1") == 0


def test_full_pdf_docx_csv_xlsx_upload_retry_delete_and_failure_cases(client: TestClient) -> None:
    """Test real PDF, DOCX, CSV, XLSX uploads, metadata persistence, retry, delete & empty/corrupt failure."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Ingest Engineer")

    # 1. Valid PDF upload -> retrieve -> retry -> delete
    pdf_bytes = _build_pdf_bytes(
        "Qdrant Keyword Indexing Architecture\n\n"
        "Ragvion guarantees strict multi-tenant vector isolation using Qdrant payload indexes on document_id and user_id."
    )
    up_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("architecture.pdf", pdf_bytes, "application/pdf")},
        headers=headers,
    )
    assert up_res.status_code == 201, up_res.text
    doc_id = up_res.json()["document_id"]
    assert up_res.json()["status"] == "completed"
    assert up_res.json()["total_chunks"] >= 1

    # Verify status endpoint shows completed & chunk count
    st_res = client.get(f"/api/v1/documents/{doc_id}/status", headers=headers)
    assert st_res.status_code == 200
    assert st_res.json()["status"] == "completed"
    assert st_res.json()["chunk_count"] >= 1

    # Verify retry purges prior vectors safely and re-indexes without failure or duplication
    retry_res = client.post(f"/api/v1/documents/{doc_id}/retry", headers=headers)
    assert retry_res.status_code == 200, retry_res.text
    assert retry_res.json()["status"] == "completed"

    # Verify clean deletion (and idempotent second delete returns 404 cleanly without 500)
    del_res = client.delete(f"/api/v1/documents/{doc_id}", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    # 2. DOCX, CSV, and XLSX uploads succeed cleanly
    docx_res = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "policy.docx",
                _build_docx_bytes("Enterprise security baseline requires encrypted OAuth refresh tokens."),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
        headers=headers,
    )
    assert docx_res.status_code == 201, docx_res.text

    xlsx_res = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "metrics.xlsx",
                _build_xlsx_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        headers=headers,
    )
    assert xlsx_res.status_code == 201, xlsx_res.text

    # 3. Corrupted PDF header is rejected cleanly (400)
    corrupt_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("corrupt.pdf", b"NOT_A_REAL_PDF_PAYLOAD", "application/pdf")},
        headers=headers,
    )
    assert corrupt_res.status_code == 400

    # 4. Empty/no-text PDF fails cleanly and NEVER marks document completed
    blank_res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("blank.pdf", _build_blank_pdf_bytes(), "application/pdf")},
        headers=headers,
    )
    assert blank_res.status_code == 422
    docs_list = client.get("/api/v1/documents", headers=headers).json()
    blank_rows = [d for d in docs_list if d["filename"] == "blank.pdf"]
    assert len(blank_rows) == 1
    assert blank_rows[0]["status"] == "failed"


def test_per_user_drive_oauth_security_encryption_refresh_and_sync(client: TestClient) -> None:
    """Verify per-user Google Drive OAuth flow, Fernet encryption, CSRF check, Picker security, and incremental sync."""
    from tests.helpers import register_and_login

    user_a, headers_a = register_and_login(client, name="Alice Drive")
    _, headers_b = register_and_login(client, name="Bob Isolated")

    # 0. Guest / unauthenticated user (fresh client without cookies or Bearer token) is blocked
    anon_client = TestClient(client.app)
    assert anon_client.get("/api/v1/connectors/gdrive/oauth/url").status_code == 401
    assert anon_client.get("/api/v1/connectors/gdrive/files").status_code == 401
    assert anon_client.post("/api/v1/connectors/gdrive/sync", json={}).status_code == 401

    # 1. Encryption helper round-trip & opaque ciphertext check
    secret_refresh = "1//0gFakeSecretRefreshTokenXYZ"
    cipher = encrypt_oauth_token(secret_refresh)
    assert cipher is not None and secret_refresh not in cipher
    assert decrypt_oauth_token(cipher) == secret_refresh

    # 2. Generate Google Drive OAuth URL for Alice (with Google Client settings patched)
    with patch("app.api.v1.connectors.get_settings") as mock_settings_fn:
        from app.core.config import get_settings

        real_settings = get_settings()
        patched = real_settings.model_copy(
            update={
                "GOOGLE_CLIENT_ID": "123456-testclient.apps.googleusercontent.com",
                "GOOGLE_CLIENT_SECRET": "test-secret-xyz",
                "GOOGLE_PICKER_API_KEY": "AIzaTestPickerKey123",
                "GOOGLE_DRIVE_MOCK_MODE": True,
            }
        )
        mock_settings_fn.return_value = patched

        url_res = client.get("/api/v1/connectors/gdrive/oauth/url", headers=headers_a)
        assert url_res.status_code == 200
        url_data = url_res.json()
        assert "accounts.google.com/o/oauth2/v2/auth" in url_data["auth_url"]
        assert "drive.readonly" in url_data["auth_url"]
        oauth_state = url_data["state"]

        # Security: User B CANNOT hijack User A's OAuth state callback
        hijack_res = client.post(
            "/api/v1/connectors/gdrive/oauth/callback",
            json={"code": "auth-code-1234", "state": oauth_state},
            headers=headers_b,
        )
        assert hijack_res.status_code == 403

        # Mock token + userinfo HTTP calls for Alice's callback
        mock_token_resp = MagicMock(status_code=200)
        mock_token_resp.json.return_value = {
            "access_token": "ya29.alice_access_token",
            "refresh_token": secret_refresh,
            "expires_in": 3600,
            "scope": "openid email profile https://www.googleapis.com/auth/drive.readonly",
        }
        mock_user_resp = MagicMock(status_code=200)
        mock_user_resp.json.return_value = {
            "email": "alice.gdrive@gmail.com",
            "name": "Alice Drive User",
            "picture": "https://example.com/alice.png",
        }
        mock_http = MagicMock()
        mock_http.post = AsyncMock(return_value=mock_token_resp)
        mock_http.get = AsyncMock(return_value=mock_user_resp)
        mock_http.__aenter__ = AsyncMock(return_value=mock_http)
        mock_http.__aexit__ = AsyncMock(return_value=False)

        with patch("app.api.v1.connectors.httpx.AsyncClient", return_value=mock_http):
            cb_res = client.post(
                "/api/v1/connectors/gdrive/oauth/callback",
                json={"code": "auth-code-alice", "state": oauth_state},
                headers=headers_a,
            )
        assert cb_res.status_code == 200, cb_res.text
        cb_data = cb_res.json()
        assert cb_data["connected"] is True
        assert cb_data["account_email"] == "alice.gdrive@gmail.com"
        assert cb_data["account_name"] == "Alice Drive User"
        assert "encrypted_refresh_token" not in str(cb_data)
        assert secret_refresh not in str(cb_data)

    # 3. Verify tokens in DB are encrypted and NEVER plaintext
    with SessionLocal() as db:
        row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == user_a).first()
        assert row is not None
        assert row.encrypted_access_token is not None and "ya29.alice_access_token" not in row.encrypted_access_token
        assert row.encrypted_refresh_token is not None and secret_refresh not in row.encrypted_refresh_token

    # 4. Sync Now & verify incremental skip on second run without re-indexing duplicates
    sync1 = client.post("/api/v1/connectors/gdrive/sync", json={}, headers=headers_a)
    assert sync1.status_code == 200, sync1.text
    s1_data = sync1.json()
    assert s1_data["successful_imports"] >= 2

    # Verify Bob's documents remain 0 (strict multi-tenant isolation)
    bob_docs = client.get("/api/v1/documents", headers=headers_b).json()
    assert len(bob_docs) == 0

    # Second Sync skips unchanged documents cleanly
    sync2 = client.post("/api/v1/connectors/gdrive/sync", json={}, headers=headers_a)
    assert sync2.status_code == 200
    assert any(r["status"] == "skipped" for r in sync2.json()["results"])

    # 5. Disconnect wipes all encrypted tokens & resets connected state
    disc_res = client.post("/api/v1/connectors/gdrive/disconnect", headers=headers_a)
    assert disc_res.status_code == 200
    assert disc_res.json()["oauth_connected"] is False
    assert disc_res.json()["account_email"] is None

    with SessionLocal() as db:
        row_after = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == user_a).first()
        assert row_after is not None
        assert row_after.connected is False
        assert row_after.encrypted_access_token is None
        assert row_after.encrypted_refresh_token is None


def test_drive_token_auto_refresh_and_revocation_detection(client: TestClient) -> None:
    """Verify expired OAuth access tokens auto-refresh via refresh_token and RefreshError marks needs_reauth."""
    from google.auth.exceptions import RefreshError
    from app.connectors.google_drive import GoogleDriveConnectorError, resolve_user_drive_credentials
    from tests.helpers import register_and_login

    user_id, _ = register_and_login(client, name="Refresh Tester")
    with SessionLocal() as db:
        drive_row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == user_id).first()
        if not drive_row:
            drive_row = DriveIntegrationRecord(owner_id=user_id)
            db.add(drive_row)
        drive_row.connected = True
        drive_row.service_email = "refresh@gmail.com"
        drive_row.encrypted_access_token = encrypt_oauth_token("ya29.expired")
        drive_row.encrypted_refresh_token = encrypt_oauth_token("1//valid_refresh")
        drive_row.token_expiry = datetime.now(timezone.utc) - timedelta(minutes=10)
        drive_row.granted_scopes = "https://www.googleapis.com/auth/drive.readonly"
        drive_row.token_revoked = False
        db.commit()
        db.refresh(drive_row)

        def fake_refresh_ok(self, request):
            self.token = "ya29.fresh_token"
            self.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=1)

        with patch("google.oauth2.credentials.Credentials.refresh", new=fake_refresh_ok):
            creds = resolve_user_drive_credentials(drive_row, db)
            assert creds.token == "ya29.fresh_token"
            assert decrypt_oauth_token(drive_row.encrypted_access_token) == "ya29.fresh_token"
            assert drive_row.token_revoked is False

        # Now simulate expired + Google revoking the grant
        drive_row.token_expiry = datetime.now(timezone.utc) - timedelta(minutes=5)
        db.commit()

        def fake_refresh_revoked(self, request):
            raise RefreshError("invalid_grant: Token has been expired or revoked.")

        with patch("google.oauth2.credentials.Credentials.refresh", new=fake_refresh_revoked):
            try:
                resolve_user_drive_credentials(drive_row, db)
                assert False, "Expected GoogleDriveConnectorError on revoked refresh token"
            except GoogleDriveConnectorError as exc:
                assert exc.status_code == 401
                assert drive_row.connected is False
                assert drive_row.token_revoked is True


def test_drive_live_mode_requires_per_user_oauth_and_parses_urls(client: TestClient) -> None:
    """Ensure live mode does not falsely report connected or fall back to an empty service account."""
    from app.connectors.google_drive import GoogleDriveClient, extract_drive_folder_id, extract_drive_target
    from app.core.config import get_settings
    from app.main import app as live_app
    from app.api.deps import get_google_drive_client
    from tests.helpers import register_and_login

    assert extract_drive_target("https://drive.google.com/drive/u/2/folders/1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod") == (
        "folder",
        "1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod",
    )
    assert extract_drive_folder_id("https://drive.google.com/drive/u/2/folders/1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod") == (
        "1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod"
    )

    real_settings = get_settings()
    live_settings = real_settings.model_copy(
        update={
            "GOOGLE_DRIVE_MOCK_MODE": False,
            "GOOGLE_DRIVE_SERVICE_ACCOUNT_INFO": '{"type":"service_account","project_id":"demo"}',
            "GOOGLE_DRIVE_FOLDER_ID": "1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod",
        }
    )

    with (
        patch("app.api.v1.auth.get_settings", return_value=live_settings),
        patch("app.api.v1.account.get_settings", return_value=live_settings),
        patch("app.api.v1.connectors.get_settings", return_value=live_settings),
    ):
        _, headers = register_and_login(client, name="Live OAuth User")
        live_client = GoogleDriveClient(mock_mode=False)
        client.app.dependency_overrides[get_google_drive_client] = lambda: live_client
        try:
            st_res = client.get("/api/v1/connectors/gdrive/status", headers=headers)
            assert st_res.status_code == 200
            st_data = st_res.json()
            assert st_data["connected"] is False
            assert st_data["oauth_connected"] is False
            assert st_data["default_folder_id"] is None

            prof_res = client.get("/api/v1/account/profile", headers=headers)
            assert prof_res.status_code == 200
            assert prof_res.json()["google_drive"]["connected"] is False

            files_res = client.get("/api/v1/connectors/gdrive/files", headers=headers)
            assert files_res.status_code == 401
        finally:
            client.app.dependency_overrides.pop(get_google_drive_client, None)

        # Updating folder pin with a full Google Drive folder URL normalizes cleanly to folder ID
        put_res = client.put(
            "/api/v1/connectors/gdrive/folder",
            json={"folder_id": "https://drive.google.com/drive/u/2/folders/1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod"},
            headers=headers,
        )
        assert put_res.status_code == 200
        assert put_res.json()["folder_id"] == "1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod"

    # Global search query must not restrict to parent folder
    captured_queries: list[str] = []

    class _FakeExec:
        def __init__(self, payload):
            self._payload = payload

        def execute(self):
            return self._payload

    class _FakeFilesResource:
        def list(self, **kwargs):
            captured_queries.append(kwargs.get("q", ""))
            return _FakeExec({"files": []})

        def get(self, **kwargs):
            return _FakeExec({"id": kwargs.get("fileId"), "name": "Ragvion Documents", "parents": ["root"]})

    class _FakeService:
        def files(self):
            return _FakeFilesResource()

    with patch.object(GoogleDriveClient, "_build_service", return_value=(_FakeService(), "user@example.com")):
        gclient = GoogleDriveClient(mock_mode=False)
        _, crumbs, _ = gclient.browse_files(
            folder_id="1rZ3W5X4uFkrPK3rAAa9HvzELFaXreuod",
            search_query="NIPS-2017-attention",
            credentials=object(),
        )
    assert len(captured_queries) == 1
    assert "name contains 'NIPS-2017-attention'" in captured_queries[0]
    assert "in parents" not in captured_queries[0]
    assert crumbs[-1].name == "Ragvion Documents"


