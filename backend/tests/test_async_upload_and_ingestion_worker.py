"""Comprehensive Tests for Non-Blocking HTTP 202 Uploads, Durable Ingestion Worker, & Recovery."""

from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import time
from typing import List

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.api.deps import get_bm25_index, get_vector_store
from app.db.database import SessionLocal
from app.db.models import DocumentChunkRecord, DocumentIngestionJobRecord, DocumentRecord
from app.main import app
from app.services.document_ingestion import deterministic_chunk_id, stream_upload_file
from app.services.ingestion_worker import (
    claim_next_ingestion_job,
    drain_ingestion_queue,
    process_next_queued_ingestion_job,
    recover_stale_ingestion_jobs,
)
from tests.helpers import register_and_login


def _make_text_pdf_bytes(paragraphs: List[str], pad_to_bytes: int = 0) -> bytes:
    """Create a valid PDF with extractable text objects and optional trailing PDF comment padding."""
    lines = []
    for p in paragraphs:
        clean = p.replace("(", "[").replace(")", "]").replace("\\", "")
        lines.append(clean)

    # Minimal valid single-page PDF with Helvetica text
    stream_ops = ["BT", "/F1 11 Tf", "50 740 Td"]
    for idx, line in enumerate(lines):
        if idx > 0:
            stream_ops.append("0 -18 Td")
        stream_ops.append(f"({line}) Tj")
    stream_ops.append("ET")
    stream_bytes = "\n".join(stream_ops).encode("latin-1")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1") + stream_bytes + b"\nendstream\nendobj\n",
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    if pad_to_bytes > len(out):
        # Insert an unreferenced valid stream object before xref so startxref remains within 1KB of EOF
        out = bytearray(b"%PDF-1.4\n")
        pad_size = pad_to_bytes - 512
        if pad_size > 0:
            pad_payload = b"0" * pad_size
            objs.append(
                f"6 0 obj\n<< /Length {len(pad_payload)} >>\nstream\n".encode("latin-1")
                + pad_payload
                + b"\nendstream\nendobj\n"
            )
        offsets = []
        for obj in objs:
            offsets.append(len(out))
            out.extend(obj)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
        for off in offsets:
            out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
        out.extend(
            f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
                "latin-1"
            )
        )
    return bytes(out)


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_encrypted_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret_pw")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_async_upload_returns_202_immediately_and_worker_tracks_real_stages(client: TestClient):
    """Verify /upload?async_process=true returns HTTP 202 quickly and worker updates stage/chunk metrics."""
    paragraphs = [
        f"Ragvion durability paragraph {i}: hybrid search combines BM25 lexical scoring with 384-d BGE embeddings via RRF."
        for i in range(45)
    ]
    pdf_bytes = _make_text_pdf_bytes(paragraphs)

    t0 = time.perf_counter()
    resp = client.post(
        "/api/v1/documents/upload?strategy=recursive&chunk_size=250&chunk_overlap=25&async_process=true",
        files={"file": ("Research_Paper.pdf", pdf_bytes, "application/pdf")},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert resp.status_code == 202, resp.text
    assert elapsed_ms < 5000.0
    body = resp.json()
    assert body["status"] == "queued"
    assert body["message"] == "Document uploaded and queued for processing."
    assert body["job_id"]
    doc_id = body["document_id"]

    # Immediately verify DB & status endpoint reflect queued job before worker execution
    st_queued = client.get(f"/api/v1/documents/{doc_id}/status")
    assert st_queued.status_code == 200
    st_q_data = st_queued.json()
    assert st_q_data["status"] == "queued"
    assert st_q_data["current_stage"] == "uploaded"
    assert st_q_data["progress_percentage"] == 5

    # Run durable worker synchronously in test
    outcome = process_next_queued_ingestion_job()
    assert outcome == "completed"

    st_done = client.get(f"/api/v1/documents/{doc_id}/status")
    assert st_done.status_code == 200
    done_data = st_done.json()
    assert done_data["status"] == "completed"
    assert done_data["current_stage"] == "ready"
    assert done_data["progress_percentage"] == 100
    assert done_data["progress_pct"] == 100
    assert done_data["total_chunks"] > 0
    assert done_data["processed_chunks"] == done_data["total_chunks"]
    assert done_data["started_at"] is not None
    assert done_data["completed_at"] is not None

    # Batch status endpoint returns matching persisted status
    batch_res = client.post(
        "/api/v1/documents/status/batch",
        json={"document_ids": [doc_id]},
    )
    assert batch_res.status_code == 200
    statuses = batch_res.json()["statuses"]
    assert len(statuses) == 1
    assert statuses[0]["document_id"] == doc_id
    assert statuses[0]["status"] == "completed"


def test_large_multi_mb_pdf_async_uploads_and_stream_limits(client: TestClient, tmp_path: Path):
    """Test 1 MB, 5 MB, 12 MB HTTP async uploads return 202 fast and 25 MB / 49 MB stream safely."""
    import asyncio
    from starlette.datastructures import UploadFile

    for size_mb in (1, 5, 12):
        target_bytes = size_mb * 1024 * 1024
        pdf_bytes = _make_text_pdf_bytes(
            [f"Large PDF payload size check {size_mb} MB for asynchronous RAG ingestion."],
            pad_to_bytes=target_bytes,
        )
        t0 = time.perf_counter()
        up = client.post(
            "/api/v1/documents/upload?strategy=recursive&chunk_size=500&async_process=true",
            files={"file": (f"large_{size_mb}mb.pdf", pdf_bytes, "application/pdf")},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert up.status_code == 202, f"Failed for {size_mb}MB: {up.text}"
        assert elapsed_ms < 10000.0
        assert up.json()["status"] == "queued"

    processed = drain_ingestion_queue(max_jobs=10)
    assert processed == 3

    docs = client.get("/api/v1/documents").json()
    for size_mb in (1, 5, 12):
        match = next(d for d in docs if d["filename"] == f"large_{size_mb}mb.pdf")
        assert match["status"] == "completed"
        assert match["file_size_bytes"] >= size_mb * 1024 * 1024

    # Verify streaming disk intake directly at 25 MB and 49 MB (< 50 MB cap) cleanly without buffering twice
    for large_mb in (25, 49):
        raw_stream = io.BytesIO(
            _make_text_pdf_bytes([f"Streamed {large_mb} MB test"], pad_to_bytes=large_mb * 1024 * 1024)
        )
        upload = UploadFile(filename=f"stream_{large_mb}mb.pdf", file=raw_stream)
        dest = tmp_path / f"stream_{large_mb}mb.pdf"
        written, digest = asyncio.run(
            stream_upload_file(upload, dest, max_bytes=50 * 1024 * 1024)
        )
        assert written >= large_mb * 1024 * 1024
        assert len(digest) == 64
        dest.unlink()


def test_encrypted_and_scanned_pdfs_fail_permanently_without_retries(client: TestClient):
    """Verify encrypted, blank/scanned, and malformed PDFs fail terminally with clear diagnostics."""
    enc_res = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("locked.pdf", _make_encrypted_pdf_bytes(), "application/pdf")},
    )
    assert enc_res.status_code == 202
    enc_id = enc_res.json()["document_id"]

    blank_res = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("scanned.pdf", _make_blank_pdf_bytes(), "application/pdf")},
    )
    assert blank_res.status_code == 202
    blank_id = blank_res.json()["document_id"]

    corrupt_res = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("corrupt_body.pdf", b"%PDF-1.4\n%%%not-valid-xref-trailer", "application/pdf")},
    )
    assert corrupt_res.status_code == 202
    corrupt_id = corrupt_res.json()["document_id"]

    drain_ingestion_queue(max_jobs=10)

    for doc_id, expected_marker in (
        (enc_id, "encrypted"),
        (blank_id, "no extractable text"),
        (corrupt_id, "failed to parse pdf"),
    ):
        st = client.get(f"/api/v1/documents/{doc_id}/status").json()
        assert st["status"] == "failed"
        assert st["current_stage"] == "failed"
        assert st["retry_count"] == 0  # Non-retryable parse errors fail immediately
        err_lower = (st["error_message"] or st["error_details"] or "").lower()
        assert expected_marker in err_lower or "failed" in err_lower


def test_idempotency_and_deterministic_vectors_prevent_duplicates(client: TestClient):
    """Verify Idempotency-Key deduplicates uploads and retries produce zero duplicate Qdrant vectors."""
    pdf_bytes = _make_text_pdf_bytes(
        [
            "Deterministic chunking idempotency ensures Qdrant point IDs use UUID5.",
            "Re-running ingestion after retries never creates duplicate vectors in the vector database.",
        ]
    )

    r1 = client.post(
        "/api/v1/documents/upload?async_process=true",
        headers={"Idempotency-Key": "upload-idem-xyz-001"},
        files={"file": ("idem.pdf", pdf_bytes, "application/pdf")},
    )
    r2 = client.post(
        "/api/v1/documents/upload?async_process=true",
        headers={"Idempotency-Key": "upload-idem-xyz-001"},
        files={"file": ("idem.pdf", pdf_bytes, "application/pdf")},
    )
    assert r1.status_code == 202
    assert r2.status_code == 202
    assert r1.json()["document_id"] == r2.json()["document_id"]
    doc_id = r1.json()["document_id"]

    assert drain_ingestion_queue(max_jobs=5) == 1

    vector_store = app.dependency_overrides[get_vector_store]()
    with SessionLocal() as db:
        chunk_rows = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).all()
        assert len(chunk_rows) > 0
        for row in chunk_rows:
            assert row.id == deterministic_chunk_id(doc_id, row.chunk_index)
    initial_qdrant_count = vector_store.count_by_document(doc_id)
    assert initial_qdrant_count == len(chunk_rows)

    # Trigger explicit async retry and verify vector count does not double
    retry_resp = client.post(f"/api/v1/documents/{doc_id}/retry?async_process=true")
    assert retry_resp.status_code == 202
    drain_ingestion_queue(max_jobs=5)
    assert vector_store.count_by_document(doc_id) == initial_qdrant_count


def test_transient_embedding_failure_retries_then_succeeds(client: TestClient, monkeypatch):
    """Simulate transient embedding error on attempt 1 and verify exponential retry recovers cleanly."""
    from app.api.deps import get_embedding_provider

    pdf_bytes = _make_text_pdf_bytes(["Transient embedding outage resilience validation content."])
    up = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("retry_embed.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 202
    doc_id = up.json()["document_id"]

    real_embedder = app.dependency_overrides[get_embedding_provider]()
    original_embed = real_embedder.embed_documents
    attempts = {"count": 0}

    def flaky_embed(texts):
        attempts["count"] += 1
        if attempts["count"] <= 3:
            raise ConnectionError("Temporary upstream connection reset during embedding batch.")
        return original_embed(texts)

    monkeypatch.setattr(real_embedder, "embed_documents", flaky_embed)

    outcome = process_next_queued_ingestion_job()
    assert outcome == "requeued"

    st_requeued = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert st_requeued["status"] == "queued"
    assert st_requeued["retry_count"] == 1

    # Make retry immediately due for test speed
    with SessionLocal() as db:
        job = (
            db.query(DocumentIngestionJobRecord)
            .filter(DocumentIngestionJobRecord.document_id == doc_id)
            .first()
        )
        assert job is not None
        job.next_retry_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()

    monkeypatch.setattr(real_embedder, "embed_documents", original_embed)
    assert process_next_queued_ingestion_job() == "completed"
    st_final = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert st_final["status"] == "completed"


def test_qdrant_failure_rolls_back_and_never_marks_completed(client: TestClient, monkeypatch):
    """Simulate Qdrant outage during indexing and assert partial cleanup + failed status."""
    pdf_bytes = _make_text_pdf_bytes(["Qdrant upsert failure atomicity test document."])
    up = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("qdrant_fail.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 202
    doc_id = up.json()["document_id"]

    vector_store = app.dependency_overrides[get_vector_store]()

    def broken_upsert(*args, **kwargs):
        raise RuntimeError("Qdrant cluster unreachable (HTTP 503)")

    monkeypatch.setattr(vector_store, "upsert_chunks", broken_upsert)
    with SessionLocal() as db:
        job = (
            db.query(DocumentIngestionJobRecord)
            .filter(DocumentIngestionJobRecord.document_id == doc_id)
            .first()
        )
        job.max_retries = 0
        db.commit()

    outcome = process_next_queued_ingestion_job()
    assert outcome == "failed"

    st = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert st["status"] == "failed"
    assert st["current_stage"] == "failed"
    assert "qdrant cluster unreachable" in (st["error_message"] or "").lower()
    with SessionLocal() as db:
        assert (
            db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).count()
            == 0
        )


def test_worker_restart_recovers_expired_lease_without_duplicate_claim(client: TestClient):
    """Simulate worker crash mid-processing and verify lease reaper re-queues cleanly once."""
    pdf_bytes = _make_text_pdf_bytes(["Crash recovery lease expiration test document."])
    up = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("lease_recovery.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 202
    doc_id = up.json()["document_id"]

    # First claim succeeds, second concurrent claim cannot double-claim
    claimed = claim_next_ingestion_job("crashed-worker-1")
    assert claimed is not None
    assert claim_next_ingestion_job("worker-2") is None

    # Simulate stale expired lease left behind after worker process died
    with SessionLocal() as db:
        job = (
            db.query(DocumentIngestionJobRecord)
            .filter(DocumentIngestionJobRecord.document_id == doc_id)
            .first()
        )
        assert job is not None
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=30)
        db.commit()

    recovered = recover_stale_ingestion_jobs(startup=False)
    assert recovered == 1

    assert process_next_queued_ingestion_job("healthy-worker-2") == "completed"
    st = client.get(f"/api/v1/documents/{doc_id}/status").json()
    assert st["status"] == "completed"
    assert st["retry_count"] >= 1


def test_cancel_and_multi_tenant_isolation(client: TestClient):
    """Verify tenant isolation across status/batch/cancel and clean cancellation semantics."""
    pdf_bytes = _make_text_pdf_bytes(["Tenant A confidential roadmap content."])
    up_a = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("tenant_a.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_a.status_code == 202
    doc_a_id = up_a.json()["document_id"]

    # Register second isolated user B
    _, headers_b = register_and_login(client, name="Tenant B User")
    client_b = TestClient(app)
    client_b.headers.update(headers_b)

    assert client_b.get(f"/api/v1/documents/{doc_a_id}/status").status_code == 404
    assert client_b.post(f"/api/v1/documents/{doc_a_id}/cancel").status_code == 404
    batch_b = client_b.post(
        "/api/v1/documents/status/batch", json={"document_ids": [doc_a_id]}
    )
    assert batch_b.status_code == 200
    assert batch_b.json()["statuses"] == []

    # Owner A cancels queued job cleanly
    cancel_a = client.post(f"/api/v1/documents/{doc_a_id}/cancel")
    assert cancel_a.status_code == 200
    assert cancel_a.json()["status"] == "cancelled"
    assert cancel_a.json()["current_stage"] == "cancelled"

    # Worker skips cancelled jobs
    assert process_next_queued_ingestion_job() is None

    # Test cross-container BM25 hydration when DB chunks exist but BM25 memory dropped them
    up_sync = client.post(
        "/api/v1/documents/upload?async_process=true",
        files={"file": ("bm25_sync.pdf", _make_text_pdf_bytes(["Cross-container BM25 sync check."]), "application/pdf")},
    )
    sync_doc_id = up_sync.json()["document_id"]
    assert process_next_queued_ingestion_job() == "completed"
    me_res = client.get("/api/v1/auth/me")
    assert me_res.status_code == 200
    owner_id = me_res.json()["id"]
    bm25_idx = app.dependency_overrides[get_bm25_index]()
    bm25_idx.delete_by_document(sync_doc_id, user_id=owner_id)
    assert not bm25_idx.has_document(sync_doc_id)

    st_sync = client.get(f"/api/v1/documents/{sync_doc_id}/status")
    assert st_sync.status_code == 200
    assert bm25_idx.has_document(sync_doc_id)
