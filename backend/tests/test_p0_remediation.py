"""Regression tests for P0-A security and data-integrity remediation fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
import uuid

from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.core.security import (
    ACCESS_COOKIE_NAME,
    AUTH_CSRF_COOKIE_NAME,
    GUEST_CSRF_COOKIE_NAME,
    GUEST_SESSION_COOKIE_NAME,
    REFRESH_COOKIE_NAME,
    get_client_ip,
    validate_guest_csrf,
    validate_origin_for_cookie_mutation,
)
from app.db.database import SessionLocal
from app.db.models import (
    DocumentChunkRecord,
    DocumentRecord,
    DriveIntegrationRecord,
    EvaluationRunRecord,
    User,
    UserSession,
    Workspace,
)
from app.guardrails.output_guard import OutputGuardrail
from app.schemas.chat import RetrievedChunk
from app.schemas.connectors import GoogleDriveFile
from app.services.document_ingestion import STORAGE_ROOT, process_document_lifecycle
from app.services.document_preview import resolve_safe_storage_path
from app.worker import recover_stale_runs
from tests.helpers import create_guest_session, register_and_login


def _make_request(method: str = "POST", headers: dict[str, str] | None = None, cookies: dict[str, str] | None = None) -> Request:
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    if cookies:
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
        raw_headers.append((b"cookie", cookie_str.encode()))
    scope = {
        "type": "http",
        "method": method,
        "scheme": "https",
        "path": "/api/v1/test",
        "headers": raw_headers,
        "client": ("10.0.0.5", 12345),
    }
    return Request(scope)


def test_h01_refresh_and_logout_csrf_enforcement(client: TestClient) -> None:
    c = TestClient(client.app)
    email = f"csrf_{uuid.uuid4().hex[:8]}@example.com"
    reg = c.post("/api/v1/auth/register", json={"name": "CSRF User", "email": email, "password": "StrongPassword123!"})
    assert reg.status_code == 201
    cookie_refresh = c.cookies.get(REFRESH_COOKIE_NAME)
    assert cookie_refresh

    # 1. Mixing bogus JSON refresh_token with cookie must NOT rotate/revoke cookie session
    mixed = c.post("/api/v1/auth/refresh", json={"refresh_token": "bogus-token"})
    assert mixed.status_code == 401
    # Original cookie session must still exist and remain valid
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email).first()
        active_sessions = db.query(UserSession).filter(UserSession.user_id == user.id, UserSession.revoked.is_(False)).count()
        assert active_sessions >= 1
    finally:
        db.close()

    # 2. Cookie-only refresh with CSRF cookie removed MUST fail 403
    no_csrf_client = TestClient(client.app)
    no_csrf_client.cookies.set(REFRESH_COOKIE_NAME, cookie_refresh)
    assert no_csrf_client.post("/api/v1/auth/refresh").status_code == 403

    # 3. Cookie-only logout with CSRF cookie removed MUST fail 403
    access_cookie = c.cookies.get(ACCESS_COOKIE_NAME)
    no_csrf_logout = TestClient(client.app)
    no_csrf_logout.cookies.set(ACCESS_COOKIE_NAME, access_cookie)
    no_csrf_logout.cookies.set(REFRESH_COOKIE_NAME, cookie_refresh)
    assert no_csrf_logout.post("/api/v1/auth/logout").status_code == 403

    # 4. Sec-Fetch-Site: cross-site is rejected
    cross_req = _make_request(headers={"Sec-Fetch-Site": "cross-site"})
    try:
        validate_origin_for_cookie_mutation(cross_req)
        raise AssertionError("Expected 403 for cross-site Sec-Fetch-Site")
    except HTTPException as exc:
        assert exc.status_code == 403

    # 5. Guest CSRF fails closed when session cookie present and csrf cookie omitted
    guest_req = _make_request(cookies={GUEST_SESSION_COOKIE_NAME: "signed-val"})
    try:
        validate_guest_csrf(guest_req)
        raise AssertionError("Expected 403 for missing guest CSRF cookie")
    except HTTPException as exc:
        assert exc.status_code == 403


def test_h02_client_ip_prefers_x_real_ip_and_rightmost_xff() -> None:
    req_xff = _make_request(headers={"X-Forwarded-For": "1.2.3.4, 203.0.113.9"})
    assert get_client_ip(req_xff) == "203.0.113.9"

    req_real = _make_request(headers={"X-Forwarded-For": "1.2.3.4, 5.6.7.8", "X-Real-IP": "198.51.100.7"})
    assert get_client_ip(req_real) == "198.51.100.7"


def test_h03_guest_doc_id_validation_and_tenant_root_containment(client: TestClient) -> None:
    guest = TestClient(client.app)
    gid, csrf_headers = create_guest_session(guest)

    # Traversal-like document ID must be rejected
    bad = guest.get("/api/v1/guest/documents/..foo/preview")
    assert bad.status_code == 400
    bad_del = guest.delete("/api/v1/guest/documents/..foo", headers=csrf_headers)
    assert bad_del.status_code == 400

    # resolve_safe_storage_path must deny sibling tenant file inside STORAGE_ROOT
    other_dir = STORAGE_ROOT / f"tenant_other_{uuid.uuid4().hex[:8]}"
    guest_dir = STORAGE_ROOT / "guest" / gid
    other_dir.mkdir(parents=True, exist_ok=True)
    guest_dir.mkdir(parents=True, exist_ok=True)
    other_file = other_dir / "secret.txt"
    other_file.write_text("tenant secret", encoding="utf-8")
    try:
        try:
            resolve_safe_storage_path(str(other_file), tenant_root=guest_dir)
            raise AssertionError("Expected 403 when file is outside tenant_root")
        except HTTPException as exc:
            assert exc.status_code == 403
    finally:
        other_file.unlink(missing_ok=True)
        other_dir.rmdir()
        try:
            guest_dir.rmdir()
        except OSError:
            pass


def test_h04_google_oauth_unverified_pre_account_takeover_blocked(client: TestClient) -> None:
    victim_email = f"victim_{uuid.uuid4().hex[:8]}@example.com"
    attacker_password = "AttackerPassword123!"
    reg = client.post(
        "/api/v1/auth/register",
        json={"name": "PreReg", "email": victim_email, "password": attacker_password},
    )
    assert reg.status_code == 201
    attacker_access = reg.json()["access_token"]

    # Confirm user is unverified initially
    db = SessionLocal()
    try:
        u = db.query(User).filter(User.email == victim_email).first()
        assert u is not None and not u.is_verified
        uid = u.id
    finally:
        db.close()

    # Victim signs in with Google OAuth (verified email)
    from app.core.security import create_oauth_state_token
    state = create_oauth_state_token(redirect_to="/", purpose="login")
    fake_id_claims = {"sub": f"gsub-{uuid.uuid4().hex[:10]}", "email": victim_email, "email_verified": True}
    fake_userinfo = {
        "sub": fake_id_claims["sub"],
        "email": victim_email,
        "email_verified": True,
        "name": "Victim Real",
    }

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResp(200, {"id_token": "fake.id.token", "access_token": "fake.access"})

        async def get(self, *args, **kwargs):
            return _FakeResp(200, fake_userinfo)

    with (
        patch("app.api.v1.auth.get_settings") as mock_settings,
        patch("app.api.v1.auth.httpx.AsyncClient", _FakeAsyncClient),
        patch("app.api.v1.auth._verify_google_id_token", return_value=fake_id_claims),
    ):
        from app.core.config import get_settings as real_get_settings
        s = real_get_settings().model_copy(
            update={"GOOGLE_CLIENT_ID": "test-client-id", "GOOGLE_CLIENT_SECRET": "test-secret"}
        )
        mock_settings.return_value = s
        cb = client.post(
            "/api/v1/auth/google/callback",
            json={"code": "abcd1234", "state": state},
        )
        assert cb.status_code == 200, cb.text

    # Attacker's pre-registered password AND old JWT MUST be revoked
    assert client.post("/api/v1/auth/login", json={"email": victim_email, "password": attacker_password}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {attacker_access}"}).status_code == 401

    db = SessionLocal()
    try:
        u = db.query(User).filter(User.id == uid).first()
        assert u is not None
        assert u.is_verified is True
        assert u.password_hash is None
        assert u.google_sub == fake_id_claims["sub"]
    finally:
        db.close()


def test_c02_h08_drive_sync_truncation_skips_deletion_and_no_double_count(client: TestClient) -> None:
    uid, headers = register_and_login(client, name="Drive Truncate")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]

    db = SessionLocal()
    try:
        doc = DocumentRecord(
            owner_id=uid,
            workspace_id=ws_id,
            filename="keep_me_beyond_500.pdf",
            file_type="pdf",
            source="google_drive",
            drive_file_id="drive-file-501",
            sha256_hash="a" * 64,
            status="completed",
            is_deleted=False,
        )
        db.add(doc)
        drive = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == uid).first()
        if drive is None:
            drive = DriveIntegrationRecord(owner_id=uid, workspace_id=ws_id, connected=True, auth_mode="oauth")
            db.add(drive)
        else:
            drive.workspace_id = ws_id
            drive.connected = True
            drive.auth_mode = "oauth"
        db.commit()
        doc_id = doc.id
    finally:
        db.close()

    fake_file = GoogleDriveFile(
        id="drive-file-1",
        name="file1.txt",
        mime_type="text/plain",
        size_bytes=10,
        modified_time="2026-12-01T00:00:00Z",
    )

    class _TruncatedClient:
        mock_mode = False

        def list_files_paginated(self, **kwargs):
            return [fake_file], True

        def get_changes_start_token(self, **kwargs):
            return "tok"

    from app.api.deps import get_google_drive_client
    from app.schemas.connectors import GoogleDriveImportResult
    fake_result = GoogleDriveImportResult(file_id="drive-file-1", filename="file1.txt", status="success", document_id="new-doc")

    client.app.dependency_overrides[get_google_drive_client] = lambda: _TruncatedClient()
    try:
        with (
            patch("app.api.v1.connectors._resolve_creds_for_user", return_value=object()),
            patch("app.api.v1.connectors._sync_single_drive_file", return_value=fake_result),
        ):
            res = client.post("/api/v1/connectors/gdrive/sync", headers=headers, json={})
            assert res.status_code == 200, res.text
    finally:
        client.app.dependency_overrides.pop(get_google_drive_client, None)

    db = SessionLocal()
    try:
        kept = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        assert kept is not None and kept.is_deleted is False
        drive_row = db.query(DriveIntegrationRecord).filter(DriveIntegrationRecord.owner_id == uid).first()
        # Only 1 completed doc row exists in DB (not double-counted as 1 + 1 = 2)
        assert drive_row.indexed_count == 1
    finally:
        db.close()


def test_c03_reingestion_preserves_existing_chunks_when_parse_fails(client: TestClient) -> None:
    uid, headers = register_and_login(client, name="Safe Reingest")
    ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]

    upload = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        params={"workspace_id": ws_id, "async_process": "false"},
        files={"file": ("notes.txt", b"Important alpha fact about Ragvion indexing safety.", "text/plain")},
    )
    assert upload.status_code == 201, upload.text
    doc_id = upload.json()["document_id"]

    db = SessionLocal()
    try:
        before_chunks = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).count()
        assert before_chunks >= 1
    finally:
        db.close()

    from app.api.deps import get_bm25_index, get_embedding_provider, get_ingestion_pipeline, get_vector_store
    with patch.object(get_ingestion_pipeline(), "process_file", side_effect=RuntimeError("simulated parse crash")):
        resp, err = process_document_lifecycle(
            doc_id=doc_id,
            file_bytes=b"bad replacement",
            ingestion=get_ingestion_pipeline(),
            embedder=get_embedding_provider(),
            vector_store=get_vector_store(),
            bm25_index=get_bm25_index(),
        )
    assert resp is None and "simulated parse crash" in (err or "")

    db = SessionLocal()
    try:
        after_chunks = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).count()
        assert after_chunks == before_chunks
    finally:
        db.close()


def test_c04_output_guard_reads_tuple_calibrated_score() -> None:
    class _FakeNLIScorer:
        _fallback_mode = False

        def score_candidates(self, claim, chunks):
            # (raw_score, calibrated_score, chunk) — calibrated score < 0.08 rejects entailment
            return [(-4.2, 0.015, chunks[0])]

    guard = OutputGuardrail(nli_scorer=_FakeNLIScorer())
    chunk = RetrievedChunk(
        chunk_id="c1",
        document_id="d1",
        text="Ragvion supports hybrid dense and BM25 retrieval with Qdrant.",
        score=0.9,
        filename="spec.txt",
        chunk_index=0,
    )
    entailed, score, reason = guard._verify_claim_against_texts(
        claim_clean="Ragvion supports hybrid dense and BM25 retrieval.",
        target_texts=[chunk.text],
        query="What retrieval does Ragvion support?",
        verified_query_nums=set(),
    )
    assert entailed is False
    assert reason == "nli_contradiction_or_non_entailment"
    assert abs(score - 0.015) < 1e-6


def test_h05_recover_stale_runs_dead_letters_after_max_retries(client: TestClient) -> None:
    uid, _ = register_and_login(client, name="Eval Retry")
    stale_time = datetime.now(timezone.utc) - timedelta(hours=1)
    run_id = str(uuid.uuid4())

    db = SessionLocal()
    try:
        db.add(
            EvaluationRunRecord(
                id=run_id,
                owner_id=uid,
                status="running",
                worker_id="dead-worker",
                heartbeat_at=stale_time,
                lifecycle_epoch=1,
                metrics_json={"recovery_attempts": 2},
            )
        )
        db.commit()
    finally:
        db.close()

    recover_stale_runs()

    db = SessionLocal()
    try:
        row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
        assert row is not None
        assert row.status == "failed"
        assert row.last_transition_source == "WORKER_LOST_MAX_RETRIES"
        assert row.worker_id is None
        assert row.metrics_json["recovery_attempts"] == 3
    finally:
        db.close()


def test_h09_avatar_and_benchmark_reject_oversized_uploads_with_413(client: TestClient) -> None:
    _, headers = register_and_login(client, name="Size Cap")

    oversized_avatar = b"\x89PNG\r\n\x1a\n" + (b"0" * (5 * 1024 * 1024 + 1024))
    res_av = client.post(
        "/api/v1/account/avatar",
        headers=headers,
        files={"file": ("big.png", oversized_avatar, "image/png")},
    )
    assert res_av.status_code == 413

    with patch("app.api.v1.documents.get_settings") as mock_settings:
        from app.core.config import get_settings as real_get_settings
        mock_settings.return_value = real_get_settings().model_copy(
            update={"MAX_UPLOAD_SIZE_MB": 1, "MAX_UPLOAD_SIZE_BYTES": 1024}
        )
        res_bm = client.post(
            "/api/v1/documents/benchmark",
            headers=headers,
            files={"file": ("big.txt", b"a" * 2048, "text/plain")},
        )
        assert res_bm.status_code == 413
