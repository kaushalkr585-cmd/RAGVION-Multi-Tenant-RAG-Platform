"""Regression tests for unified real-time document upload & ingestion progress."""

from __future__ import annotations

import asyncio
import json
import uuid
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.connectors.google_drive import GoogleDriveClient
from app.services.ingestion_progress import (
    IngestionProgressBus,
    build_progress_event,
    get_ingestion_progress_bus,
    publish_document_progress,
)
from tests.helpers import create_guest_session, register_and_login


def test_progress_bus_clamps_premature_100_and_preserves_indeterminate() -> None:
    premature = build_progress_event(
        document_id="doc-1",
        filename="paper.pdf",
        user_id="u1",
        workspace_id="w1",
        phase="ingestion",
        status="processing",
        stage="indexing",
        progress=100,
    )
    assert premature["progress"] == 99

    completed = build_progress_event(
        document_id="doc-1",
        filename="paper.pdf",
        user_id="u1",
        workspace_id="w1",
        phase="ingestion",
        status="completed",
        stage="completed",
        progress=100,
    )
    assert completed["progress"] == 100

    indeterminate = build_progress_event(
        document_id="gdrive:abc",
        filename="remote.pdf",
        user_id="u1",
        workspace_id="w1",
        phase="upload",
        status="downloading",
        stage="downloading",
        progress=None,
    )
    assert indeterminate["progress"] is None


def test_progress_bus_stream_sse_replays_without_deadlock_and_isolates_scopes() -> None:
    bus = IngestionProgressBus()
    bus.publish(
        "user:tenant-a",
        build_progress_event(
            document_id="doc-a",
            filename="a.pdf",
            user_id="tenant-a",
            workspace_id="ws-a",
            phase="ingestion",
            status="processing",
            stage="embedding",
            progress=60,
        ),
    )
    bus.publish(
        "user:tenant-b",
        build_progress_event(
            document_id="doc-b",
            filename="b.pdf",
            user_id="tenant-b",
            workspace_id="ws-b",
            phase="ingestion",
            status="processing",
            stage="embedding",
            progress=70,
        ),
    )

    async def _collect() -> list[dict]:
        out: list[dict] = []
        gen = bus.stream_sse(scope_key="user:tenant-a", workspace_id="ws-a", keepalive_seconds=0.05)
        frame = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        assert frame.startswith("event: progress\ndata: ")
        payload = json.loads(frame.split("data: ", 1)[1].strip())
        out.append(payload)

        # Publish live update while subscribed
        bus.publish(
            "user:tenant-a",
            build_progress_event(
                document_id="doc-a",
                filename="a.pdf",
                user_id="tenant-a",
                workspace_id="ws-a",
                phase="ingestion",
                status="completed",
                stage="completed",
                progress=100,
            ),
        )
        live_frame = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
        out.append(json.loads(live_frame.split("data: ", 1)[1].strip()))
        await gen.aclose()
        return out

    events = asyncio.run(_collect())
    assert len(events) == 2
    assert all(e["document_id"] == "doc-a" for e in events)
    assert events[0]["progress"] == 60
    assert events[1]["progress"] == 100
    assert events[1]["status"] == "completed"


def test_authenticated_progress_stream_requires_auth_and_scopes_workspace(client: TestClient) -> None:
    # Unauthenticated request rejected (use fresh unauthenticated client; fixture `client` is pre-authenticated)
    anon = TestClient(client.app)
    unauth = anon.get("/api/v1/documents/progress/stream")
    assert unauth.status_code == 401

    user_a, headers_a = register_and_login(anon, f"prog_a_{uuid.uuid4().hex[:8]}@example.com")
    anon_b = TestClient(client.app)
    user_b, _headers_b = register_and_login(anon_b, f"prog_b_{uuid.uuid4().hex[:8]}@example.com")

    publish_document_progress(
        scope_key=f"user:{user_a}",
        document_id="doc-a-only",
        filename="secret_a.txt",
        user_id=user_a,
        workspace_id="ws-check",
        phase="ingestion",
        status="processing",
        stage="chunking",
        progress=40,
    )
    publish_document_progress(
        scope_key=f"user:{user_b}",
        document_id="doc-b-only",
        filename="secret_b.txt",
        user_id=user_b,
        workspace_id="ws-check",
        phase="ingestion",
        status="processing",
        stage="chunking",
        progress=50,
    )

    bus = get_ingestion_progress_bus()
    snaps_a = bus.list_snapshots(f"user:{user_a}")
    assert any(s["document_id"] == "doc-a-only" for s in snaps_a)
    assert all(s["document_id"] != "doc-b-only" for s in snaps_a)

    # Confirm user A cannot pass another user's workspace_id
    bad_ws = anon.get(
        "/api/v1/documents/progress/stream?workspace_id=nonexistent-ws-id",
        headers=headers_a,
    )
    assert bad_ws.status_code in (403, 404)


def test_guest_upload_emits_real_phase2_stages_and_isolates_sessions(client: TestClient) -> None:
    guest_a = TestClient(client.app)
    guest_b = TestClient(client.app)
    gid_a, csrf_headers_a = create_guest_session(guest_a)
    gid_b, _csrf_headers_b = create_guest_session(guest_b)

    doc_id = f"gdoc-{uuid.uuid4().hex[:12]}"
    # Reserved demo ID must be rejected
    bad = guest_a.post(
        f"/api/v1/guest/documents/upload?guest_session_id={gid_a}&client_document_id=demo-ragvion-overview",
        headers=csrf_headers_a,
        files={"file": ("demo.txt", b"Hello guest document world.", "text/plain")},
    )
    assert bad.status_code == 400

    res = guest_a.post(
        f"/api/v1/guest/documents/upload?guest_session_id={gid_a}&client_document_id={doc_id}",
        headers=csrf_headers_a,
        files={
            "file": (
                "notes.txt",
                b"Ragvion tracks real upload and ingestion progress across every stage.",
                "text/plain",
            )
        },
    )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["document_id"] == doc_id
    assert body["status"] == "completed"

    # Guest A sees completed snapshot via status endpoint
    st_a = guest_a.get(f"/api/v1/guest/documents/{doc_id}/status?guest_session_id={gid_a}")
    assert st_a.status_code == 200
    snap = st_a.json()
    assert snap["document_id"] == doc_id
    assert snap["status"] == "completed"
    assert snap["progress"] == 100
    assert snap["total_chunks"] == body["total_chunks"]

    # Guest B cannot inspect Guest A's document status
    st_b = guest_b.get(f"/api/v1/guest/documents/{doc_id}/status?guest_session_id={gid_b}")
    assert st_b.status_code == 404


def test_google_drive_download_file_invokes_progress_callback() -> None:
    drive = GoogleDriveClient(mock_mode=False)
    progress_calls: list[tuple[int, int | None, str]] = []

    fake_service = MagicMock()
    meta_exec = MagicMock()
    meta_exec.execute.return_value = {
        "id": "drive-file-1",
        "name": "report.pdf",
        "mimeType": "application/pdf",
        "size": "1024",
    }
    fake_service.files.return_value.get.return_value = meta_exec
    fake_service.files.return_value.get_media.return_value = MagicMock()

    class _FakeDownloader:
        def __init__(self, fh, _req, chunksize=None):
            self._fh = fh
            self._step = 0

        def next_chunk(self):
            self._step += 1
            self._fh.write(b"x" * 512)
            status = MagicMock()
            status.total_size = 1024
            return status, self._step >= 2

    with patch.object(drive, "_build_service", return_value=(fake_service, None)), patch(
        "googleapiclient.http.MediaIoBaseDownload", _FakeDownloader
    ):
        filename, content = drive.download_file(
            "drive-file-1",
            credentials=MagicMock(),
            progress_callback=lambda loaded, total, name: progress_calls.append(
                (loaded, total, name)
            ),
        )

    assert filename == "report.pdf"
    assert len(content) == 1024
    assert progress_calls == [
        (0, 1024, "report.pdf"),
        (512, 1024, "report.pdf"),
        (1024, 1024, "report.pdf"),
    ]


def test_google_drive_download_file_reports_none_when_size_unknown() -> None:
    drive = GoogleDriveClient(mock_mode=False)
    progress_calls: list[tuple[int, int | None, str]] = []

    fake_service = MagicMock()
    meta_exec = MagicMock()
    meta_exec.execute.return_value = {
        "id": "drive-gdoc-1",
        "name": "Notes",
        "mimeType": "application/vnd.google-apps.document",
    }
    fake_service.files.return_value.get.return_value = meta_exec
    fake_service.files.return_value.export_media.return_value = MagicMock()

    class _FakeUnknownDownloader:
        def __init__(self, fh, _req, chunksize=None):
            self._fh = fh

        def next_chunk(self):
            self._fh.write(b"hello")
            status = MagicMock()
            status.total_size = None
            return status, True

    with patch.object(drive, "_build_service", return_value=(fake_service, None)), patch(
        "googleapiclient.http.MediaIoBaseDownload", _FakeUnknownDownloader
    ):
        filename, content = drive.download_file(
            "drive-gdoc-1",
            credentials=MagicMock(),
            progress_callback=lambda loaded, total, name: progress_calls.append(
                (loaded, total, name)
            ),
        )

    assert filename == "Notes.docx"
    assert content == b"hello"
    assert progress_calls == [
        (0, None, "Notes.docx"),
        (5, None, "Notes.docx"),
    ]
