"""Multi-Container State Consistency & Recovery Tests (Milestone 7).

Verifies:
1. Worker-ingested documents become searchable on fresh/separate backend BM25 replicas, and
   deletions propagate cleanly without leaving stale in-memory BM25 results.
2. Cross-process pause/cancel signaling via RunControlRegistry + PostgreSQL/SQLite DB.
3. Startup recovery (`recover_stale_ingestion_jobs(startup=True)`) respects `lease_expires_at`
   and never steals active healthy workers' jobs while still recovering expired leases.
4. Strict Qdrant + SQL deletion consistency (failed Qdrant purge aborts soft-delete and returns 502).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import uuid
from fastapi.testclient import TestClient

from app.api.deps import get_vector_store
from app.db.database import SessionLocal
from app.db.models import (
    DocumentChunkRecord,
    DocumentIngestionJobRecord,
    DocumentRecord,
    EvaluationRunRecord,
)
from app.evaluation.progress import RunControlRegistry
from app.main import app
from app.retrieval.sparse_bm25 import BM25Index
from app.services.ingestion_worker import recover_stale_ingestion_jobs
from tests.helpers import register_and_login


def test_split_brain_bm25_sync_across_worker_and_replica(client: TestClient) -> None:
    base = TestClient(client.app)
    uid, headers = register_and_login(base, name="BM25 Sync User")
    ws_id = base.post("/api/v1/workspaces", json={"name": "Shared Search Vault"}, headers=headers).json()["id"]

    # Simulate Container A (ingestion worker) committing completed chunks directly to DB
    doc_id = f"doc-worker-{uuid.uuid4().hex[:8]}"
    chunk_id = f"chk-worker-{uuid.uuid4().hex[:8]}"
    unique_token = f"zephyrquota{uuid.uuid4().hex[:6]}"
    with SessionLocal() as db:
        db.add(
            DocumentRecord(
                id=doc_id,
                owner_id=uid,
                workspace_id=ws_id,
                filename="worker_ingested.md",
                file_type="md",
                file_size_bytes=256,
                sha256_hash=f"hash-{doc_id}",
                chunk_count=1,
                status="completed",
                progress_pct=100,
                is_deleted=False,
            )
        )
        db.flush()
        db.add(
            DocumentChunkRecord(
                id=chunk_id,
                document_id=doc_id,
                owner_id=uid,
                workspace_id=ws_id,
                chunk_index=0,
                page_number=1,
                text=f"Enterprise quota policy uses {unique_token} limits.",
                char_count=52,
                metadata_json={"filename": "worker_ingested.md", "user_id": uid, "workspace_id": ws_id},
            )
        )
        db.commit()

    # Container B has a completely empty in-memory BM25Index with enable_db_sync=True
    replica_b_bm25 = BM25Index(enable_db_sync=True)
    assert replica_b_bm25.count() == 0

    hits = replica_b_bm25.search(unique_token, top_k=3, user_id=uid, workspace_id=ws_id)
    assert len(hits) == 1
    assert hits[0].document_id == doc_id

    # Simulate Container A deleting the document in DB -> Replica B must purge it on next search
    with SessionLocal() as db:
        row = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        row.is_deleted = True
        row.updated_at = datetime.now(timezone.utc) + timedelta(seconds=1)
        db.commit()

    replica_b_bm25._scope_sync_ts.clear()  # bypass 0.25s throttle deterministically in test
    hits_after_delete = replica_b_bm25.search(unique_token, top_k=3, user_id=uid, workspace_id=ws_id)
    assert hits_after_delete == []


def test_cross_process_run_control_pause_and_cancel_propagation(client: TestClient) -> None:
    base = TestClient(client.app)
    uid, _ = register_and_login(base, name="Run Ctrl User")
    run_id = uuid.uuid4().hex
    with SessionLocal() as db:
        db.add(
            EvaluationRunRecord(
                id=run_id,
                owner_id=uid,
                status="running",
                lifecycle_epoch=1,
                configuration_json={},
                metrics_json={},
                summary_json=[],
            )
        )
        db.commit()

    # Simulate separate evaluation-worker registry instance (no shared in-memory state with API)
    worker_ctrl = RunControlRegistry()
    assert worker_ctrl.is_pause_requested(run_id, epoch=1) is False
    assert worker_ctrl.is_cancelled(run_id, epoch=1) is False

    # API container writes 'pausing' to shared DB
    with SessionLocal() as db:
        row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
        row.status = "pausing"
        db.commit()

    worker_ctrl._last_db_sync.clear()
    assert worker_ctrl.is_pause_requested(run_id, epoch=1) is True

    # API container writes 'cancelling' to shared DB
    with SessionLocal() as db:
        row = db.query(EvaluationRunRecord).filter(EvaluationRunRecord.id == run_id).first()
        row.status = "cancelling"
        db.commit()

    worker_ctrl._last_db_sync.clear()
    assert worker_ctrl.is_cancelled(run_id, epoch=1) is True


def test_startup_recovery_respects_active_lease_expires_at(client: TestClient) -> None:
    base = TestClient(client.app)
    uid, headers = register_and_login(base, name="Lease Guard User")
    ws_id = base.post("/api/v1/workspaces", json={"name": "Lease Vault"}, headers=headers).json()["id"]

    now = datetime.now(timezone.utc)
    active_doc_id = f"doc-active-{uuid.uuid4().hex[:8]}"
    expired_doc_id = f"doc-expired-{uuid.uuid4().hex[:8]}"
    active_job_id = f"job-active-{uuid.uuid4().hex[:8]}"
    expired_job_id = f"job-expired-{uuid.uuid4().hex[:8]}"

    with SessionLocal() as db:
        for did, fname in [(active_doc_id, "healthy.txt"), (expired_doc_id, "crashed.txt")]:
            db.add(
                DocumentRecord(
                    id=did,
                    owner_id=uid,
                    workspace_id=ws_id,
                    filename=fname,
                    file_type="txt",
                    file_size_bytes=64,
                    sha256_hash=f"hash-{did}",
                    status="processing",
                    is_deleted=False,
                )
            )
        db.flush()
        db.add(
            DocumentIngestionJobRecord(
                id=active_job_id,
                document_id=active_doc_id,
                owner_id=uid,
                workspace_id=ws_id,
                status="processing",
                worker_id="healthy-worker-1",
                lease_expires_at=now + timedelta(seconds=60),
                heartbeat_at=now,
            )
        )
        db.flush()
        db.add(
            DocumentIngestionJobRecord(
                id=expired_job_id,
                document_id=expired_doc_id,
                owner_id=uid,
                workspace_id=ws_id,
                status="processing",
                worker_id="dead-worker-2",
                lease_expires_at=now - timedelta(seconds=30),
                heartbeat_at=now - timedelta(seconds=120),
            )
        )
        db.commit()

    try:
        # Startup recovery runs on another restarting container -> MUST NOT steal healthy active job
        recovered = recover_stale_ingestion_jobs(startup=True)
        assert recovered >= 1

        with SessionLocal() as db:
            active_job = db.query(DocumentIngestionJobRecord).filter(DocumentIngestionJobRecord.id == active_job_id).first()
            expired_job = db.query(DocumentIngestionJobRecord).filter(DocumentIngestionJobRecord.id == expired_job_id).first()
            assert active_job.status == "processing"
            assert active_job.worker_id == "healthy-worker-1"
            assert expired_job.status == "queued"
            assert expired_job.worker_id is None
    finally:
        with SessionLocal() as db:
            db.query(DocumentIngestionJobRecord).filter(
                DocumentIngestionJobRecord.id.in_([active_job_id, expired_job_id])
            ).delete(synchronize_session=False)
            db.query(DocumentRecord).filter(
                DocumentRecord.id.in_([active_doc_id, expired_doc_id])
            ).delete(synchronize_session=False)
            db.commit()


def test_qdrant_delete_failure_prevents_silent_sql_orphan(client: TestClient) -> None:
    base = TestClient(client.app)
    uid, headers = register_and_login(base, name="Strict Purge User")
    ws_id = base.post("/api/v1/workspaces", json={"name": "Purge Vault"}, headers=headers).json()["id"]

    up = base.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}&async_process=false",
        headers=headers,
        files={"file": ("strict_delete.txt", b"Strict Qdrant purge verification text.", "text/plain")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    class _FailingVectorStore:
        def delete_by_document(self, document_id: str, user_id: str) -> None:
            raise RuntimeError("Simulated Qdrant Cloud outage")

    orig_vs = app.dependency_overrides.get(get_vector_store)
    app.dependency_overrides[get_vector_store] = lambda: _FailingVectorStore()
    try:
        del_res = base.delete(f"/api/v1/documents/{doc_id}", headers=headers)
        assert del_res.status_code == 502
    finally:
        if orig_vs is not None:
            app.dependency_overrides[get_vector_store] = orig_vs
        else:
            app.dependency_overrides.pop(get_vector_store, None)

    # Document must NOT be silently marked is_deleted=True when Qdrant deletion failed
    with SessionLocal() as db:
        doc = db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).first()
        chunks_left = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).count()
        assert doc is not None
        assert doc.is_deleted is False
        assert chunks_left >= 1
