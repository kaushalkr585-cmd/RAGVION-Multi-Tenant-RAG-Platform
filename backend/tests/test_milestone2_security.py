"""Milestone 2 Security Regression Tests.

Covers:
- BUG-08: Strict workspace & tenant isolation across dense, bm25, hybrid, hybrid_rerank, chat, and retrieval.
- BUG-09: Protocol-relative and external open-redirect sanitization.
- Google OAuth ID token & strict email_verified=True enforcement.
- Production configuration fail-fast validation.
"""

import io
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.api.v1 import auth as auth_module
from app.chunking.factory import get_chunker
from app.core.config import Settings
from app.core.security import sanitize_redirect_path, verify_oauth_state_token
from app.db.database import SessionLocal
from app.db.models import DocumentChunkRecord, User
from app.schemas.document import Document, DocumentMetadata
from tests.helpers import register_and_login


def test_bug08_workspace_filtering_enforced_across_all_strategies_and_endpoints(
    client: TestClient,
) -> None:
    """Supplying another workspace's document_id/document_ids must never bypass workspace isolation."""
    base = TestClient(client.app)
    _, headers_a = register_and_login(base, name="Workspace Tester A")
    _, headers_b = register_and_login(base, name="Workspace Tester B")

    ws1 = base.post("/api/v1/workspaces", json={"name": "Alpha WS"}, headers=headers_a).json()["id"]
    ws2 = base.post("/api/v1/workspaces", json={"name": "Beta WS"}, headers=headers_a).json()["id"]

    up1 = base.post(
        f"/api/v1/documents/upload?workspace_id={ws1}",
        headers=headers_a,
        files={
            "file": (
                "alpha.txt",
                io.BytesIO(b"Alpha workspace secret token is ALPHA-101."),
                "text/plain",
            )
        },
    )
    up2 = base.post(
        f"/api/v1/documents/upload?workspace_id={ws2}",
        headers=headers_a,
        files={
            "file": (
                "beta.txt",
                io.BytesIO(b"Beta workspace confidential formula is BETA-909."),
                "text/plain",
            )
        },
    )
    assert up1.status_code == 201 and up2.status_code == 201
    doc1 = up1.json()["document_id"]
    doc2 = up2.json()["document_id"]

    with SessionLocal() as db:
        chunk2 = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc2).first()
        assert chunk2 is not None
        chunk2_id = chunk2.id

    # 1. All 4 retrieval strategies in ws1 must NOT return doc2 even when doc2 is explicitly supplied
    from app.api.deps import get_hybrid_retriever
    from app.main import app

    retriever = (app.dependency_overrides.get(get_hybrid_retriever) or get_hybrid_retriever)()
    me_a = base.get("/api/v1/auth/me", headers=headers_a).json()["id"]
    for strat in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        res = retriever.search_with_metrics(
            query="BETA-909 confidential formula",
            top_k=4,
            strategy=strat,  # type: ignore[arg-type]
            document_id=doc2,
            document_ids=[doc2],
            user_id=me_a,
            workspace_id=ws1,
        )
        assert res.results == [], f"Strategy {strat} leaked ws2 document into ws1!"

        # Legitimate query in ws1 for doc1 succeeds
        res_ok = retriever.search_with_metrics(
            query="ALPHA-101 secret token",
            top_k=4,
            strategy=strat,  # type: ignore[arg-type]
            document_id=doc1,
            user_id=me_a,
            workspace_id=ws1,
        )
        assert any(r.document_id == doc1 for r in res_ok.results), f"Strategy {strat} missed ws1 doc1!"

    # 2. /retrieval/search rejects cross-workspace document_id and foreign workspace_id
    assert (
        base.post(
            "/api/v1/retrieval/search",
            headers=headers_a,
            json={"query": "BETA-909", "workspace_id": ws1, "document_id": doc2, "strategy": "hybrid"},
        ).status_code
        == 404
    )
    assert (
        base.post(
            "/api/v1/retrieval/search",
            headers=headers_b,
            json={"query": "ALPHA-101", "workspace_id": ws1, "strategy": "hybrid"},
        ).status_code
        == 404
    )

    # 3. /chat/completions & /chat/stream in ws1 with doc2 + suggestion_evidence never leak BETA-909
    conv1 = base.post(
        "/api/v1/chat/conversations",
        headers=headers_a,
        json={"title": "WS1 Isolation", "workspace_id": ws1},
    ).json()["id"]

    comp_res = base.post(
        "/api/v1/chat/completions",
        headers=headers_a,
        json={
            "conversation_id": conv1,
            "workspace_id": ws1,
            "message": "What is the Beta workspace confidential formula?",
            "knowledge_mode": "strict_document",
            "document_id": doc2,
            "document_ids": [doc2],
            "suggestion_evidence": {
                "document_ids": [doc2],
                "chunk_ids": [chunk2_id],
                "components": [],
            },
        },
    )
    assert comp_res.status_code == 200
    comp_data = comp_res.json()
    assert comp_data["sources"] == []
    assert "BETA-909" not in comp_data["answer"]

    stream_res = base.post(
        "/api/v1/chat/stream",
        headers=headers_a,
        json={
            "conversation_id": conv1,
            "workspace_id": ws1,
            "message": "What is the Beta workspace confidential formula?",
            "knowledge_mode": "strict_document",
            "document_ids": [doc2],
        },
    )
    assert stream_res.status_code == 200
    assert "BETA-909" not in stream_res.text
    assert "beta.txt" not in stream_res.text


def test_chunkers_propagate_tenant_and_workspace_metadata() -> None:
    """Every chunker inherits user_id and workspace_id automatically from parent Document."""
    doc = Document(
        document_id="doc-meta-1",
        text="First paragraph about distributed retrieval.\n\nSecond paragraph about tenant isolation.",
        metadata=DocumentMetadata(
            filename="guide.md",
            file_type="md",
            file_size_bytes=96,
            sha256_hash="a" * 64,
            extra={"user_id": "tenant-xyz", "workspace_id": "ws-xyz", "source_type": "local"},
        ),
    )
    for strat in ("recursive", "fixed", "semantic", "agentic"):
        chunker = get_chunker(strategy=strat, chunk_size=120, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)
        assert chunks
        for c in chunks:
            assert c.metadata.get("user_id") == "tenant-xyz"
            assert c.metadata.get("workspace_id") == "ws-xyz"


def test_bug09_oauth_open_redirect_sanitization(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Protocol-relative, backslash, encoded, and external redirects are neutralized to '/'."""
    for bad in [
        "//evil.example",
        "/\\evil.example",
        "/%2f/evil.example",
        "/%5cevil.example",
        "https://evil.example/phish",
        "javascript:alert(1)",
        "/path\r\nSet-Cookie: a=b",
        "evil.example",
    ]:
        assert sanitize_redirect_path(bad) == "/", f"Failed to reject unsafe redirect: {bad!r}"

    for good in ["/", "/?tab=documents", "/eval?run=abc-123", "/auth/callback"]:
        assert sanitize_redirect_path(good) == good

    monkeypatch.setattr(auth_module.get_settings(), "GOOGLE_CLIENT_ID", "test-google-client-id")
    monkeypatch.setattr(auth_module.get_settings(), "GOOGLE_CLIENT_SECRET", "test-google-secret")

    anon = TestClient(client.app)
    res = anon.get("/api/v1/auth/google/url?redirect_to=//evil.example")
    assert res.status_code == 200, res.text
    state_claims = verify_oauth_state_token(res.json()["state"])
    assert state_claims["redirect_to"] == "/"

    # Connector OAuth URL also sanitizes redirect_to
    _, headers = register_and_login(anon, name="Drive Redirect User")
    drive_res = anon.get(
        "/api/v1/connectors/gdrive/oauth/url?redirect_to=/\\evil.example",
        headers=headers,
    )
    assert drive_res.status_code == 200, drive_res.text
    drive_claims = verify_oauth_state_token(drive_res.json()["state"])
    assert drive_claims["redirect_to"] == "/?tab=documents"


def test_google_oauth_requires_verified_id_token_and_email_verified_true(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Google OAuth callback rejects unverified emails, missing/invalid ID tokens, and sub hijack."""
    monkeypatch.setattr(auth_module.get_settings(), "GOOGLE_CLIENT_ID", "test-google-client-id")
    monkeypatch.setattr(auth_module.get_settings(), "GOOGLE_CLIENT_SECRET", "test-google-secret")

    anon = TestClient(client.app)
    url_res = anon.get("/api/v1/auth/google/url?redirect_to=/workspace")
    assert url_res.status_code == 200
    valid_state = url_res.json()["state"]

    # Create existing password user to verify unverified Google login cannot hijack it
    victim_email = "oauth_victim@example.com"
    reg = anon.post(
        "/api/v1/auth/register",
        json={"name": "Victim", "email": victim_email, "password": "StrongPassword123!"},
    )
    assert reg.status_code == 201

    def _mock_httpx_factory(token_payload: dict, userinfo_payload: dict):
        mock_http = AsyncMock()
        tok_resp = MagicMock(status_code=200)
        tok_resp.json.return_value = token_payload
        ui_resp = MagicMock(status_code=200)
        ui_resp.json.return_value = userinfo_payload
        mock_http.post.return_value = tok_resp
        mock_http.get.return_value = ui_resp
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=mock_http)
        cm.__aexit__ = AsyncMock(return_value=False)
        return cm

    # 1. Missing id_token rejected (401)
    with patch("app.api.v1.auth.httpx.AsyncClient", return_value=_mock_httpx_factory({"access_token": "at"}, {})):
        res_no_id = anon.post(
            "/api/v1/auth/google/callback",
            json={"code": "oauth_code_1", "state": valid_state},
        )
        assert res_no_id.status_code == 401

    # 2. Unverified email_verified=False in ID token rejected (403)
    with (
        patch(
            "app.api.v1.auth.httpx.AsyncClient",
            return_value=_mock_httpx_factory(
                {"access_token": "at", "id_token": "fake.jwt.token"},
                {"sub": "sub-1", "email": victim_email, "email_verified": False},
            ),
        ),
        patch(
            "app.api.v1.auth.google_id_token.verify_oauth2_token",
            return_value={
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id",
                "sub": "sub-1",
                "email": victim_email,
                "email_verified": False,
            },
        ),
    ):
        res_unverified = anon.post(
            "/api/v1/auth/google/callback",
            json={"code": "oauth_code_2", "state": valid_state},
        )
        assert res_unverified.status_code == 403

    with SessionLocal() as db:
        v_row = db.query(User).filter(User.email == victim_email).first()
        assert v_row is not None
        assert v_row.google_sub is None
        assert v_row.is_verified is False

    # 3. Verified Google ID token succeeds
    with (
        patch(
            "app.api.v1.auth.httpx.AsyncClient",
            return_value=_mock_httpx_factory(
                {"access_token": "at", "id_token": "valid.jwt.token"},
                {"sub": "sub-verified-1", "email": victim_email, "email_verified": True, "name": "Victim"},
            ),
        ),
        patch(
            "app.api.v1.auth.google_id_token.verify_oauth2_token",
            return_value={
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id",
                "sub": "sub-verified-1",
                "email": victim_email,
                "email_verified": True,
            },
        ),
    ):
        res_ok = anon.post(
            "/api/v1/auth/google/callback",
            json={"code": "oauth_code_3", "state": valid_state},
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["redirect_to"] == "/workspace"

    # 4. Different google_sub claiming the same email is rejected (409)
    with (
        patch(
            "app.api.v1.auth.httpx.AsyncClient",
            return_value=_mock_httpx_factory(
                {"access_token": "at", "id_token": "valid2.jwt.token"},
                {"sub": "sub-attacker-2", "email": victim_email, "email_verified": True},
            ),
        ),
        patch(
            "app.api.v1.auth.google_id_token.verify_oauth2_token",
            return_value={
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id",
                "sub": "sub-attacker-2",
                "email": victim_email,
                "email_verified": True,
            },
        ),
    ):
        res_hijack = anon.post(
            "/api/v1/auth/google/callback",
            json={"code": "oauth_code_4", "state": valid_state},
        )
        assert res_hijack.status_code == 409


def test_production_config_validation_rejects_insecure_defaults() -> None:
    """Production Settings fail fast when JWT secret, CORS, or Drive key are insecure."""
    with pytest.raises(ValidationError):
        Settings(APP_ENV="production", _env_file=None)

    with pytest.raises(ValidationError):
        Settings(APP_ENV="production", JWT_SECRET_KEY="too-short", _env_file=None)

    with pytest.raises(ValidationError):
        Settings(
            APP_ENV="production",
            JWT_SECRET_KEY="a" * 64,
            CORS_ORIGINS="*",
            FRONTEND_URL="https://ragvion.in",
            _env_file=None,
        )

    with pytest.raises(ValidationError):
        Settings(
            APP_ENV="production",
            JWT_SECRET_KEY="a" * 64,
            CORS_ORIGINS="https://ragvion.in",
            FRONTEND_URL="https://ragvion.in",
            GOOGLE_CLIENT_ID="cid",
            GOOGLE_CLIENT_SECRET="csec",
            GOOGLE_DRIVE_MOCK_MODE=False,
            DRIVE_TOKEN_ENCRYPTION_KEY="",
            _env_file=None,
        )

    ok = Settings(
        APP_ENV="production",
        JWT_SECRET_KEY="a" * 64,
        CORS_ORIGINS="https://ragvion.in",
        FRONTEND_URL="https://ragvion.in",
        DEBUG=False,
        GOOGLE_CLIENT_ID="cid",
        GOOGLE_CLIENT_SECRET="csec",
        GOOGLE_DRIVE_MOCK_MODE=False,
        DRIVE_TOKEN_ENCRYPTION_KEY="b" * 64,
        _env_file=None,
    )
    assert ok.APP_ENV == "production"
