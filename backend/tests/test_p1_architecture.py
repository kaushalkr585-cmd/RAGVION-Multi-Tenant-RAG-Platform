"""Regression tests for P1 architecture and reliability remediation fixes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import threading
from unittest.mock import patch
import uuid

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core.security import DistributedRateLimiter
from app.db.database import SessionLocal
from app.db.models import AuditLogRecord, RateLimitRecord, ResponseFeedbackRecord
from app.generation.groq_client import _get_groq_semaphore
from app.intelligence.memory import ConversationMemoryManager
from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.document import TextChunk
from app.services.feedback_email import deliver_feedback_notification
from tests.helpers import register_and_login


def _make_chunk(cid: str, doc_id: str, text: str, user_id: str, workspace_id: str) -> TextChunk:
    return TextChunk(
        chunk_id=cid,
        document_id=doc_id,
        text=text,
        chunk_index=0,
        page_number=1,
        char_count=len(text),
        metadata={"user_id": user_id, "workspace_id": workspace_id, "filename": f"{doc_id}.txt"},
    )


def test_c05_bm25_sharding_prevents_cross_tenant_idf_leakage_and_scopes_deletion() -> None:
    idx = BM25Index()
    # Tenant A has 2 small chunks containing "quantum" once
    idx.index_chunks(
        [
            _make_chunk("a1", "da1", "quantum computing overview alpha", "user_a", "ws_a"),
            _make_chunk("a2", "da2", "classical database indexing guide", "user_a", "ws_a"),
        ]
    )
    baseline_a = idx.search("quantum", top_k=2, user_id="user_a", workspace_id="ws_a")
    assert len(baseline_a) == 1
    baseline_score = baseline_a[0].score

    # Tenant B floods their own shard with 50 docs containing "quantum"
    idx.index_chunks(
        [
            _make_chunk(f"b{i}", f"db{i}", "quantum noise tenant b document", "user_b", "ws_b")
            for i in range(50)
        ]
    )
    assert idx.shard_count() == 2

    # Tenant A's BM25 score MUST be completely unaffected by Tenant B's corpus (zero IDF leak!)
    after_b = idx.search("quantum", top_k=2, user_id="user_a", workspace_id="ws_a")
    assert len(after_b) == 1
    assert after_b[0].score == baseline_score

    # Cross-tenant delete_by_document leaves Tenant A untouched
    assert idx.delete_by_document("da1", user_id="user_b") == 0
    assert idx.has_document("da1") is True
    assert idx.delete_by_document("da1", user_id="user_a") == 1
    assert idx.has_document("da1") is False


def test_h22_groq_semaphore_is_loop_scoped() -> None:
    async def _get_sem_id() -> int:
        s1 = _get_groq_semaphore("interactive")
        s2 = _get_groq_semaphore("interactive")
        assert s1 is s2
        return id(s1)

    sem_id_1 = asyncio.run(_get_sem_id())
    sem_id_2 = asyncio.run(_get_sem_id())
    assert sem_id_1 != sem_id_2


def test_atomic_db_rate_limiter_enforces_limit_under_threads() -> None:
    limiter = DistributedRateLimiter()
    limiter._force_enable = True
    bucket = f"p1_atomic_rl:{uuid.uuid4().hex[:10]}"
    allowed = 0
    blocked = 0
    lock = threading.Lock()

    def _worker() -> None:
        nonlocal allowed, blocked
        try:
            limiter.check(bucket, max_requests=3, window_seconds=60, enforce_in_tests=True)
            with lock:
                allowed += 1
        except HTTPException as exc:
            if exc.status_code == 429:
                with lock:
                    blocked += 1

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert allowed == 3
    assert blocked == 5

    db = SessionLocal()
    try:
        db.query(RateLimitRecord).filter(RateLimitRecord.bucket_key == bucket).delete()
        db.commit()
    finally:
        db.close()


def test_memory_manager_caps_lru_session_modes() -> None:
    mgr = ConversationMemoryManager()
    mgr._MAX_CACHED_SESSIONS = 10
    for i in range(25):
        mgr.set_last_mode(f"conv_{i}", "rag")
    assert len(mgr._session_modes) == 10
    assert "conv_0" not in mgr._session_modes
    assert "conv_24" in mgr._session_modes


def test_workspace_audit_records_real_resource_id_and_counts_match(client: TestClient) -> None:
    uid, headers = register_and_login(client, name="Workspace Audit")
    create_res = client.post("/api/v1/workspaces", headers=headers, json={"name": "Research WS"})
    assert create_res.status_code == 201, create_res.text
    ws_id = create_res.json()["id"]
    assert ws_id

    # Verify audit row actually recorded ws_id (not None!)
    db = SessionLocal()
    try:
        audit = (
            db.query(AuditLogRecord)
            .filter(
                AuditLogRecord.user_id == uid,
                AuditLogRecord.action == "workspace.create",
                AuditLogRecord.resource_id == ws_id,
            )
            .first()
        )
        assert audit is not None
    finally:
        db.close()

    # Upload 1 doc into new workspace and check grouped counts in list_workspaces
    up = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        params={"workspace_id": ws_id, "async_process": "false"},
        files={"file": ("ws_doc.txt", b"Workspace grouped count verification text.", "text/plain")},
    )
    assert up.status_code == 201, up.text
    ws_list = client.get("/api/v1/workspaces", headers=headers).json()
    matched = [w for w in ws_list if w["id"] == ws_id]
    assert len(matched) == 1 and matched[0]["document_count"] == 1


def test_h20_feedback_email_does_not_hold_db_session_across_http(client: TestClient) -> None:
    fb_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        db.add(
            ResponseFeedbackRecord(
                id=fb_id,
                response_id=str(uuid.uuid4()),
                submitter_key="test:sub",
                feedback_type="negative",
                original_question="Q?",
                response_content="A.",
                notification_status="pending",
                created_at=datetime.now(timezone.utc),
                updated_at=datetime.now(timezone.utc),
            )
        )
        db.commit()
    finally:
        db.close()

    active_sessions = 0
    sessions_during_http = -1
    from app.services import feedback_email as fe_mod
    real_session_local = fe_mod.SessionLocal

    class _CountingSession:
        def __init__(self):
            self._inner = real_session_local()

        def __enter__(self):
            nonlocal active_sessions
            active_sessions += 1
            return self._inner.__enter__()

        def __exit__(self, *args):
            nonlocal active_sessions
            active_sessions -= 1
            return self._inner.__exit__(*args)

    class _FakeResp:
        is_success = True
        status_code = 200

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            nonlocal sessions_during_http
            sessions_during_http = active_sessions
            return _FakeResp()

    from app.core.config import get_settings
    fake_settings = get_settings().model_copy(
        update={
            "RESEND_API_KEY": "test-key",
            "OWNER_NOTIFICATION_EMAIL": "owner@example.com",
            "EMAIL_FROM": "noreply@example.com",
        }
    )
    with (
        patch("app.services.feedback_email.get_settings", return_value=fake_settings),
        patch("app.services.feedback_email.SessionLocal", _CountingSession),
        patch("app.services.feedback_email.httpx.AsyncClient", _FakeAsyncClient),
    ):
        asyncio.run(deliver_feedback_notification(fb_id))

    assert sessions_during_http == 0
    db = SessionLocal()
    try:
        row = db.query(ResponseFeedbackRecord).filter_by(id=fb_id).first()
        assert row is not None and row.notification_status == "sent"
    finally:
        db.close()
