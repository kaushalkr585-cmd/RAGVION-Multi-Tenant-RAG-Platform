"""Persistence & Full Lifecycle Verification Tests (Workspaces, Docs, Chats, Eval)."""

import io
import asyncio
from fastapi.testclient import TestClient

from app.api.deps import get_rag_evaluator
from app.api.v1.evaluation import _execute_evaluation_run
from app.worker import claim_next_run


def test_workspace_document_lifecycle_retry_and_delete(client: TestClient) -> None:
    # 1. Create workspace
    ws_res = client.post("/api/v1/workspaces", json={"name": "Research KB", "description": "Persistence test"})
    assert ws_res.status_code == 201
    ws_id = ws_res.json()["id"]

    # 2. Upload document into workspace
    text = b"LangGraph coordinates stateful RAG workflows across retrieval, guardrails, and synthesis nodes."
    up_res = client.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        files={"file": ("langgraph_notes.txt", io.BytesIO(text), "text/plain")},
    )
    assert up_res.status_code == 201
    doc_id = up_res.json()["document_id"]
    initial_chunks = up_res.json()["total_chunks"]

    # 3. Inspect persisted list & status endpoint
    list_res = client.get(f"/api/v1/documents?workspace_id={ws_id}")
    assert list_res.status_code == 200
    assert any(d["document_id"] == doc_id and d["status"] == "completed" for d in list_res.json())

    status_res = client.get(f"/api/v1/documents/{doc_id}/status")
    assert status_res.status_code == 200
    assert status_res.json()["progress_pct"] == 100
    assert status_res.json()["chunk_count"] == initial_chunks

    # 4. Safe retry must NOT duplicate chunks
    retry_res = client.post(f"/api/v1/documents/{doc_id}/retry")
    assert retry_res.status_code == 200
    assert retry_res.json()["total_chunks"] == initial_chunks

    # 5. Delete document cleans up DB record & BM25
    del_res = client.delete(f"/api/v1/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    after_list = client.get(f"/api/v1/documents?workspace_id={ws_id}").json()
    assert not any(d["document_id"] == doc_id for d in after_list)


def test_conversation_and_message_persistence(client: TestClient) -> None:
    # Seed a document
    doc = b"Qdrant Cloud stores high-dimensional dense vectors with payload filtering for multi-tenancy."
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("qdrant_guide.txt", io.BytesIO(doc), "text/plain")},
    )

    # Create conversation explicitly
    conv_res = client.post("/api/v1/chat/conversations", json={"title": "Qdrant Deep Dive"})
    assert conv_res.status_code == 201
    conv_id = conv_res.json()["id"]
    detail_res = client.get(f"/api/v1/chat/conversations/{conv_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["id"] == conv_id
    assert detail_res.json()["message_count"] == 0

    # Send message to conversation
    chat_res = client.post(
        "/api/v1/chat/completions",
        json={"conversation_id": conv_id, "message": "How does Qdrant support multi-tenancy?", "top_k": 3},
    )
    assert chat_res.status_code == 200
    assert chat_res.json()["conversation_id"] == conv_id

    # Follow-up turns continue using the same persistent conversation ID.
    for turn in range(5):
        follow_up = client.post(
            "/api/v1/chat/completions",
            json={
                "conversation_id": conv_id,
                "message": f"Follow-up {turn + 1}: summarize the key point.",
                "top_k": 3,
            },
        )
        assert follow_up.status_code == 200
        assert follow_up.json()["conversation_id"] == conv_id

    second_conv = client.post("/api/v1/chat/conversations", json={"title": "A separate thread"})
    assert second_conv.status_code == 201
    assert second_conv.json()["id"] != conv_id

    # Verify messages persisted in DB
    msgs_res = client.get(f"/api/v1/chat/conversations/{conv_id}/messages")
    assert msgs_res.status_code == 200
    msgs = msgs_res.json()
    assert len(msgs) == 12
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert len(msgs[1]["sources"]) >= 1
    assert client.get(f"/api/v1/chat/conversations/{conv_id}").json()["message_count"] == 12
    recent_page = client.get(f"/api/v1/chat/conversations/{conv_id}/messages?limit=4").json()
    older_page = client.get(f"/api/v1/chat/conversations/{conv_id}/messages?limit=4&offset=4").json()
    cursor_page = client.get(
        f"/api/v1/chat/conversations/{conv_id}/messages?limit=4&before_message_id={recent_page[0]['id']}"
    ).json()
    assert [row["id"] for row in recent_page] == [row["id"] for row in msgs[-4:]]
    assert [row["id"] for row in older_page] == [row["id"] for row in msgs[-8:-4]]
    assert [row["id"] for row in cursor_page] == [row["id"] for row in msgs[-8:-4]]

    # Rename & list conversations
    ren = client.patch(f"/api/v1/chat/conversations/{conv_id}", json={"title": "Renamed Qdrant Thread"})
    assert ren.status_code == 200
    assert ren.json()["title"] == "Renamed Qdrant Thread"

    listed = client.get("/api/v1/chat/conversations?search=Renamed").json()
    assert any(c["id"] == conv_id for c in listed)


def test_custom_evaluation_dataset_and_run_history_persistence(client: TestClient) -> None:
    ds_res = client.post(
        "/api/v1/evaluation/datasets",
        json={
            "name": "Astronomy Suite",
            "items": [
                {"question": "What is a pulsar?", "ground_truth": "A rapidly rotating neutron star.", "domain": "astro"}
            ],
        },
    )
    assert ds_res.status_code == 201
    ds_id = ds_res.json()["id"]

    # Run benchmark with persisted dataset
    bench_res = client.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["hybrid"], "top_k": 2},
    )
    assert bench_res.status_code == 202
    bench_id = bench_res.json()["benchmark_id"]
    claimed = claim_next_run("persistence-test-worker")
    assert claimed is not None and claimed[0] == bench_id
    test_evaluator = client.app.dependency_overrides[get_rag_evaluator]()
    asyncio.run(_execute_evaluation_run(*claimed, test_evaluator, "persistence-test-worker"))
    final_run = client.get(f"/api/v1/evaluation/runs/{bench_id}").json()
    assert final_run["status"] == "completed"

    # Verify run history persisted
    runs = client.get("/api/v1/evaluation/runs").json()
    assert any(r["id"] == bench_id and r["dataset_id"] == ds_id for r in runs)
