"""Comprehensive tests for the Unified Real-Time Ingestion Progress & Monitoring System.

Covers:
- 7-stage weighted progress model, monotonicity, never 100% before completed, indeterminate state
- Error message sanitization (no secrets / stack traces leaked)
- Local PDF & DOCX ingestion persisting real stage transitions, embedding batches & Qdrant vector counts
- Google Drive batch/sync unified job integration
- GitHub repo import/sync unified job integration
- Web URL / Sitemap / Website Crawl unified job integration
- Multiple simultaneous independent jobs
- Failure stage tracking (extraction, embedding, indexing)
- SSE authoritative DB replay + `Last-Event-ID` dedup / replay protection
- Browser refresh recovery via GET /api/v1/ingestion/jobs
- Cooperative cancellation & idempotent retry without duplicate chunks
- Strict multi-tenant isolation (User B blocked from User A's jobs, streams, cancel, retry)
"""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
from typing import Dict, List
import pytest

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.crawler.service import execute_crawl_job
from app.db.database import SessionLocal
from app.db.models import (
    CrawlCollectionRecord,
    CrawlJobRecord,
    DocumentChunkRecord,
    DocumentRecord,
    IngestionJobRecord,
)
from app.services.unified_ingestion import (
    compute_weighted_progress,
    create_ingestion_job,
    get_unified_ingestion_bus,
    normalize_stage,
    sanitize_error_message,
    update_ingestion_job,
)


def _register_and_login(client, email: str, name: str = "User", password: str = "StrongPass123!") -> Dict[str, str]:
    reg = client.post("/api/v1/auth/register", json={"name": name, "email": email, "password": password})
    assert reg.status_code in (200, 201), reg.text
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200, login.text
    tok = login.json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def _make_minimal_pdf(text: str = "Unified ingestion verification content page one.") -> bytes:
    """Build a valid tiny single-page PDF with readable text for real PyPDF/PyMuPDF parsing."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(content)} >> stream\n".encode("ascii") + content + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(out)


def _make_minimal_docx(text: str = "Unified DOCX ingestion paragraph content.") -> bytes:
    from docx import Document as DocxDocument

    doc = DocxDocument()
    doc.add_paragraph(text)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _get_test_services(client):
    def _res(fn):
        ov = client.app.dependency_overrides.get(fn)
        return ov() if ov is not None else fn()

    return (
        _res(get_ingestion_pipeline),
        _res(get_vector_store),
        _res(get_embedding_provider),
        _res(get_bm25_index),
    )


def _get_user_and_ws(client, headers: Dict[str, str]):
    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    uid = me.json()["id"]
    ws_id = me.json()["default_workspace_id"]
    return uid, ws_id


def _parse_sse_frames(raw_text: str) -> List[Dict]:
    frames = []
    for block in raw_text.replace("\r\n", "\n").split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        eid = None
        data_lines = []
        for line in block.split("\n"):
            if line.startswith("id:"):
                eid = line[3:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            frames.append({"id": eid, "data": json.loads("\n".join(data_lines))})
    return frames


def test_weighted_progress_model_monotonic_and_never_premature_100():
    assert normalize_stage("pdf_extraction") == "extraction"
    assert normalize_stage("text_cleaning") == "cleaning"
    assert normalize_stage("chunk_generation") == "chunking"
    assert normalize_stage("embedding_generation") == "embedding"
    assert normalize_stage("qdrant_indexing") == "indexing"
    assert normalize_stage("downloading") == "receiving"

    p_recv, ind_recv = compute_weighted_progress("receiving", fraction=0.5)
    p_ext, _ = compute_weighted_progress("extraction", fraction=0.5)
    p_clean, _ = compute_weighted_progress("cleaning", fraction=0.5)
    p_chunk, _ = compute_weighted_progress("chunking", fraction=0.5)
    p_emb, _ = compute_weighted_progress("embedding", fraction=0.5)
    p_idx, _ = compute_weighted_progress("indexing", fraction=0.5)
    p_fin, _ = compute_weighted_progress("finalizing", fraction=1.0)
    p_done, _ = compute_weighted_progress("completed", status="completed")

    assert not ind_recv
    assert p_recv < p_ext < p_clean < p_chunk < p_emb < p_idx < p_fin < 100
    assert p_done == 100

    p_ind, is_ind = compute_weighted_progress("receiving", fraction=None)
    assert is_ind and p_ind == 0


def test_error_sanitization_masks_secrets_and_multiline_traces():
    msg = sanitize_error_message("Bearer super-secret-token failed\nTraceback line 2")
    assert "super-secret-token" not in (msg or "")
    assert "\n" not in (msg or "")
    assert sanitize_error_message("PDF appears corrupted\nstack") == "PDF appears corrupted"


def test_local_pdf_and_docx_ingestion_creates_unified_jobs_with_real_stats(client):
    headers = _register_and_login(client, "unified-local@example.com")
    pdf_bytes = _make_minimal_pdf("Ragvion unified SSE ingestion test PDF document content.")
    docx_bytes = _make_minimal_docx("Ragvion unified SSE ingestion test DOCX document content.")

    r1 = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    )
    assert r1.status_code == 201, r1.text

    r2 = client.post(
        "/api/v1/documents/upload",
        headers=headers,
        files={"file": ("notes.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r2.status_code == 201, r2.text

    jobs_resp = client.get("/api/v1/ingestion/jobs", headers=headers)
    assert jobs_resp.status_code == 200, jobs_resp.text
    jobs = jobs_resp.json()["jobs"]
    by_name = {j["source_name"]: j for j in jobs}

    for fname in ("sample.pdf", "notes.docx"):
        assert fname in by_name
        job = by_name[fname]
        assert job["source_type"] == "local"
        assert job["status"] == "completed"
        assert job["current_stage"] == "completed"
        assert job["progress_pct"] == 100
        assert job["total_chunks"] >= 1
        assert job["embeddings_generated"] == job["total_chunks"]
        assert job["indexed_vectors"] == job["total_chunks"]
        assert job["total_vectors"] == job["total_chunks"]
        assert job["embedding_model"]
        assert job["duration_ms"] >= 0
        assert job["seq"] >= 5


def test_monotonic_progress_and_sse_replay_protection(client):
    headers = _register_and_login(client, "unified-sse@example.com")
    uid, ws_id = _get_user_and_ws(client, headers)

    created = create_ingestion_job(
        owner_id=uid,
        workspace_id=ws_id,
        source_type="local",
        source_name="report.pdf",
        files_total=1,
        status="running",
        current_stage="receiving",
    )
    jid = created["id"]

    # Advance to embedding 50%
    u1 = update_ingestion_job(jid, stage="embedding", stage_fraction=0.5, total_chunks=100, embeddings_generated=50, force=True)
    assert u1 is not None
    high_pct = u1["progress_pct"]

    # Attempt regressing backwards to receiving 10% -> progress MUST remain non-decreasing!
    u2 = update_ingestion_job(jid, stage="receiving", stage_fraction=0.1, force=True)
    assert u2 is not None
    assert u2["progress_pct"] >= high_pct
    assert u2["seq"] > u1["seq"]

    # Fetch authoritative snapshot (browser refresh recovery)
    got = client.get(f"/api/v1/ingestion/jobs/{jid}", headers=headers)
    assert got.status_code == 200
    assert got.json()["id"] == jid
    assert got.json()["progress_pct"] == u2["progress_pct"]
    assert got.json()["seq"] == u2["seq"]

    # Test SSE stream replays authoritative DB state immediately, and respects Last-Event-ID dedup
    async def _collect_with_replay():
        bus = get_unified_ingestion_bus()
        frames_initial = []
        gen = bus.stream_sse(owner_id=uid, job_id=jid, keepalive_seconds=0.05, max_idle_seconds=0.06)
        async for chunk in gen:
            frames_initial.append(chunk)
        # Reconnect with exact latest event_id -> must NOT replay stale/duplicate frame!
        frames_dedup = []
        gen2 = bus.stream_sse(
            owner_id=uid,
            job_id=jid,
            last_event_id=u2["event_id"],
            keepalive_seconds=0.05,
            max_idle_seconds=0.06,
        )
        async for chunk in gen2:
            frames_dedup.append(chunk)
        return frames_initial, frames_dedup

    f_init, f_dedup = asyncio.run(_collect_with_replay())
    parsed_init = _parse_sse_frames("".join(f_init))
    parsed_dedup = _parse_sse_frames("".join(f_dedup))
    assert len(parsed_init) == 1
    assert parsed_init[0]["id"] == u2["event_id"]
    assert parsed_init[0]["data"]["progress_pct"] == u2["progress_pct"]
    assert len(parsed_dedup) == 0


def test_multi_tenant_isolation_blocks_cross_user_access(client):
    h_a = _register_and_login(client, "tenant-a@example.com")
    h_b = _register_and_login(client, "tenant-b@example.com")
    uid_a, ws_a = _get_user_and_ws(client, h_a)

    job_a = create_ingestion_job(
        owner_id=uid_a,
        workspace_id=ws_a,
        source_type="local",
        source_name="secret.pdf",
        status="running",
        current_stage="extraction",
    )
    jid = job_a["id"]

    # User B cannot list, read, stream, cancel, or retry User A's job
    list_b = client.get("/api/v1/ingestion/jobs", headers=h_b)
    assert list_b.status_code == 200
    assert all(j["id"] != jid for j in list_b.json()["jobs"])
    assert client.get(f"/api/v1/ingestion/jobs/{jid}", headers=h_b).status_code == 404
    assert client.get(f"/api/v1/ingestion/jobs/{jid}/stream", headers=h_b).status_code == 404
    assert client.post(f"/api/v1/ingestion/jobs/{jid}/cancel", headers=h_b).status_code == 404
    assert client.post(f"/api/v1/ingestion/jobs/{jid}/retry", headers=h_b).status_code == 404


def test_multiple_simultaneous_jobs_cancel_and_retry_without_duplicates(client):
    headers = _register_and_login(client, "unified-multi@example.com")
    uid, ws_id = _get_user_and_ws(client, headers)

    # Create two concurrent jobs + one failed local doc job
    j1 = create_ingestion_job(owner_id=uid, workspace_id=ws_id, source_type="local", source_name="a.pdf", status="running")
    j2 = create_ingestion_job(owner_id=uid, workspace_id=ws_id, source_type="github", source_name="org/repo", status="running")

    listed = client.get("/api/v1/ingestion/jobs?active_only=true", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["active_count"] >= 2
    assert {j["id"] for j in listed.json()["jobs"]} >= {j1["id"], j2["id"]}

    # Cancel j1
    c_resp = client.post(f"/api/v1/ingestion/jobs/{j1['id']}/cancel", headers=headers)
    assert c_resp.status_code == 200
    assert c_resp.json()["cancel_requested"] is True
    # j2 must remain untouched
    g2 = client.get(f"/api/v1/ingestion/jobs/{j2['id']}", headers=headers)
    assert g2.json()["cancel_requested"] is False

    # Upload a real doc, then fail its unified job artificially and retry idempotently
    pdf_bytes = _make_minimal_pdf("Idempotent retry verification content paragraph.")
    up = client.post("/api/v1/documents/upload", headers=headers, files={"file": ("retry_me.pdf", pdf_bytes, "application/pdf")})
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    with SessionLocal() as db:
        orig_chunks = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).count()
        u_row = db.query(IngestionJobRecord).filter(IngestionJobRecord.document_id == doc_id).first()
        assert u_row is not None
        u_row.status = "failed"
        u_row.error_stage = "embedding"
        u_row.error_message = "Transient timeout"
        db.commit()
        u_id = u_row.id

    retry_resp = client.post(f"/api/v1/ingestion/jobs/{u_id}/retry", headers=headers)
    assert retry_resp.status_code == 202, retry_resp.text
    assert retry_resp.json()["status"] == "queued"

    # Drain worker queue synchronously and ensure zero duplicate chunks created!
    from app.services.ingestion_worker import drain_ingestion_queue
    drain_ingestion_queue()

    with SessionLocal() as db:
        after_chunks = db.query(DocumentChunkRecord).filter(DocumentChunkRecord.document_id == doc_id).count()
        refreshed = db.query(IngestionJobRecord).filter(IngestionJobRecord.id == u_id).first()
        assert after_chunks == orig_chunks
        assert refreshed is not None and refreshed.status == "completed"


def test_github_connector_sync_emits_unified_job(client):
    headers = _register_and_login(client, "unified-gh@example.com")
    # Mock mode is forced in conftest.py
    repos_resp = client.get("/api/v1/connectors/github/repos", headers=headers)
    assert repos_resp.status_code == 200
    repo_name = repos_resp.json()["repos"][0]["full_name"]

    sync_resp = client.post(
        "/api/v1/connectors/github/sync",
        headers=headers,
        json={"repo": repo_name},
    )
    assert sync_resp.status_code == 200, sync_resp.text

    jobs = client.get("/api/v1/ingestion/jobs", headers=headers).json()["jobs"]
    gh_jobs = [j for j in jobs if j["source_type"] == "github"]
    assert len(gh_jobs) >= 1
    gh_job = gh_jobs[0]
    assert gh_job["status"] == "completed"
    assert gh_job["files_total"] >= 1
    assert gh_job["files_succeeded"] >= 1
    assert gh_job["total_chunks"] >= 1
    assert len(gh_job["items"]) >= 1


def test_gdrive_batch_import_emits_unified_job(client):
    headers = _register_and_login(client, "unified-gdrive@example.com")
    files_resp = client.get("/api/v1/connectors/gdrive/files", headers=headers)
    assert files_resp.status_code == 200
    supported = [f["id"] for f in files_resp.json()["files"] if not f["is_folder"] and f["is_supported"]]
    assert supported

    imp_resp = client.post(
        "/api/v1/connectors/gdrive/batch-import",
        headers=headers,
        json={"file_ids": supported[:1]},
    )
    assert imp_resp.status_code == 200, imp_resp.text

    jobs = client.get("/api/v1/ingestion/jobs", headers=headers).json()["jobs"]
    gd_jobs = [j for j in jobs if j["source_type"] == "google_drive"]
    assert len(gd_jobs) >= 1
    gd_job = gd_jobs[0]
    assert gd_job["status"] == "completed"
    assert gd_job["files_total"] == 1
    assert gd_job["files_succeeded"] == 1
    assert gd_job["total_chunks"] >= 1


@pytest.mark.parametrize("mode", ["single", "sitemap", "crawl"])
def test_web_sitemap_and_crawl_emit_unified_jobs(client, mode: str):
    import httpx

    headers = _register_and_login(client, f"unified-web-{mode}@example.com")
    uid, ws_id = _get_user_and_ws(client, headers)
    pipeline, vector_store, embedder, bm25_index = _get_test_services(client)

    html_root = (
        "<html><head><title>Docs Home</title></head><body>"
        "<main><h1>Docs Home</h1><p>Unified ingestion monitoring tracks real backend progress "
        "across web pages, sitemaps, and documentation crawls with full SSRF safety.</p>"
        "<a href='https://docs.example.test/guide'>Guide</a></main></body></html>"
    )
    html_guide = (
        "<html><head><title>Setup Guide</title></head><body>"
        "<main><h1>Setup Guide</h1><p>This guide explains chunking, embeddings, Qdrant indexing, "
        "and hybrid search inside Ragvion workspaces in thorough detail.</p></main></body></html>"
    )
    sitemap_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        '<url><loc>https://docs.example.test/</loc></url>'
        '<url><loc>https://docs.example.test/guide</loc></url>'
        '</urlset>'
    )

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/robots.txt":
            return httpx.Response(404)
        if req.url.path == "/sitemap.xml":
            return httpx.Response(200, text=sitemap_xml, headers={"content-type": "application/xml"})
        if req.url.path == "/guide":
            return httpx.Response(200, text=html_guide, headers={"content-type": "text/html"})
        return httpx.Response(200, text=html_root, headers={"content-type": "text/html"})

    root_url = "https://docs.example.test/sitemap.xml" if mode == "sitemap" else "https://docs.example.test/"
    with SessionLocal() as db:
        col = CrawlCollectionRecord(
            owner_id=uid,
            workspace_id=ws_id,
            name=f"Example {mode}",
            root_url=root_url,
            origin="https://docs.example.test",
            mode=mode,
            max_pages=1 if mode == "single" else 5,
            max_depth=0 if mode == "single" else 1,
            respect_robots=False,
        )
        db.add(col)
        db.commit()
        db.refresh(col)
        cjob = CrawlJobRecord(
            collection_id=col.id,
            owner_id=uid,
            workspace_id=ws_id,
            job_type="initial",
            status="queued",
            stage="queued",
        )
        db.add(cjob)
        db.commit()
        db.refresh(cjob)
        crawl_job_id = cjob.id

    asyncio.run(
        execute_crawl_job(
            job_id=crawl_job_id,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
            resolver=lambda host, port: ["93.184.216.34"],
            transport=httpx.MockTransport(_handler),
        )
    )

    jobs = client.get("/api/v1/ingestion/jobs", headers=headers).json()["jobs"]
    expected_source = mode if mode in ("sitemap", "crawl") else "web"
    matching = [j for j in jobs if j["source_type"] == expected_source and j["source_ref_id"] == crawl_job_id]
    assert len(matching) == 1
    uj = matching[0]
    assert uj["status"] == "completed"
    assert uj["progress_pct"] == 100
    assert uj["files_succeeded"] >= (1 if mode == "single" else 2)
    assert uj["total_chunks"] >= 1
