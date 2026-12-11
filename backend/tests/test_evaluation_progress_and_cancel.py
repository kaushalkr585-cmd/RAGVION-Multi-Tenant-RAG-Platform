"""Comprehensive Tests for Evaluation Real-Time Progress, SSE Streaming, and Cooperative Cancellation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_rag_evaluator
from app.api.v1.evaluation import _execute_evaluation_run
from app.db.database import SessionLocal
from app.db.models import EvaluationRunRecord, User
import app.evaluation.evaluator as evaluator_module
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.progress import compute_progress_snapshot, run_control
from app.schemas.evaluation import BenchmarkRunRequest, GoldenSample, MetricScore
from app.worker import claim_next_run, recover_stale_runs
from tests.helpers import register_and_login


class _StubMetrics:
    async def evaluate_faithfulness_async(self, **_):
        return MetricScore(metric_name="faithfulness", score=0.9, passed=True)

    def evaluate_answer_relevance(self, **_):
        return MetricScore(metric_name="answer_relevance", score=0.88, passed=True)

    def evaluate_context_precision(self, **_):
        return MetricScore(metric_name="context_precision", score=0.85, passed=True)

    def evaluate_context_recall(self, **_):
        return MetricScore(metric_name="context_recall", score=0.87, passed=True)

    def evaluate_semantic_similarity(self, **_):
        return MetricScore(metric_name="semantic_similarity", score=0.86, passed=True)

    def evaluate_citation_accuracy(self, **_):
        return MetricScore(metric_name="citation_accuracy", score=1.0, passed=True)

    def evaluate_abstention_accuracy(self, **_):
        return MetricScore(metric_name="abstention_accuracy", score=1.0, passed=True)

    def evaluate_numerical_accuracy(self, **_):
        return MetricScore(metric_name="numerical_accuracy", score=1.0, passed=True)


def test_progress_calculation_rules_and_no_retry_double_counting() -> None:
    """Verify progress counts terminal cases only, supports retries cleanly, and tracks strategy status."""
    strategies = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    sample_ids = ["s1", "s2"]

    # 1. Initial queued -> 0%
    p0 = compute_progress_snapshot(
        run_id="run-1",
        run_status="queued",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses={},
    )
    assert p0["total_cases"] == 8
    assert p0["progress_percentage"] == 0.0
    assert p0["terminal_cases"] == 0
    assert all(p0["strategy_progress"][s]["status"] == "queued" for s in strategies)

    # 2. Running cases must NOT count toward progress_percentage
    statuses = {
        "dense:s1": {"status": "running", "stage": "Retrieving", "attempt_count": 1},
        "bm25:s1": {"status": "running", "stage": "Retrieving", "attempt_count": 2},
    }
    p_running = compute_progress_snapshot(
        run_id="run-1",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses,
        started_at=datetime.now(timezone.utc) - timedelta(seconds=10),
    )
    assert p_running["running_cases"] == 2
    assert p_running["completed_cases"] == 0
    assert p_running["progress_percentage"] == 0.0
    assert p_running["strategy_progress"]["dense"]["status"] == "running"

    # 3. Completed + Failed count as terminal without double-counting retries
    statuses["dense:s1"] = {"status": "completed", "attempt_count": 2}
    statuses["dense:s2"] = {"status": "failed", "attempt_count": 1}
    statuses["bm25:s1"] = {"status": "completed", "attempt_count": 1}
    statuses["bm25:s2"] = {"status": "skipped", "attempt_count": 1}
    p_mid = compute_progress_snapshot(
        run_id="run-1",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses,
        started_at=datetime.now(timezone.utc) - timedelta(seconds=20),
    )
    assert p_mid["completed_cases"] == 2
    assert p_mid["failed_cases"] == 1
    assert p_mid["skipped_cases"] == 1
    assert p_mid["terminal_cases"] == 4
    assert p_mid["pending_cases"] == 4
    assert p_mid["progress_percentage"] == 25.0
    assert p_mid["estimated_remaining_seconds"] is not None
    assert p_mid["strategy_progress"]["dense"]["status"] == "completed"
    assert p_mid["strategy_progress"]["hybrid"]["status"] == "queued"


def test_cancel_queued_run_and_authorization_and_duplicate_checks(client: TestClient) -> None:
    """Test cancelling a queued run, idempotent duplicate cancels, terminal 409 rejection, and tenant/workspace isolation."""
    base = TestClient(client.app)
    _, headers_a = register_and_login(base, name="Eval Owner A")
    _, headers_b = register_and_login(base, name="Eval Intruder B")

    ws_a = base.post("/api/v1/workspaces", json={"name": "Eval WS A"}, headers=headers_a).json()["id"]
    ws_b = base.post("/api/v1/workspaces", json={"name": "Eval WS B"}, headers=headers_b).json()["id"]

    payload = {
        "strategies": ["dense", "bm25"],
        "top_k": 2,
        "sample_ids": ["eval-rag-001", "eval-rag-002"],
    }
    queued_resp = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_a}",
        json=payload,
        headers=headers_a,
    )
    assert queued_resp.status_code == 202
    run_id = queued_resp.json()["benchmark_id"]
    assert queued_resp.json()["status"] == "queued"
    assert queued_resp.json()["progress"]["progress_percentage"] == 0.0

    # Unauthorized tenant B or wrong workspace cannot cancel Tenant A's run
    assert base.post(f"/api/v1/evaluation/runs/{run_id}/cancel", headers=headers_b).status_code == 404
    assert (
        base.post(
            f"/api/v1/evaluation/runs/{run_id}/cancel?workspace_id={ws_b}",
            headers=headers_a,
        ).status_code
        == 404
    )

    # Cancel while queued transitions cleanly to cancelled immediately
    cancel1 = base.post(
        f"/api/v1/evaluation/runs/{run_id}/cancel?workspace_id={ws_a}",
        headers=headers_a,
    )
    assert cancel1.status_code == 200
    body1 = cancel1.json()
    assert body1["status"] == "cancelled"
    assert body1["cancelled_at"] is not None
    assert body1["progress"]["cancelled_cases"] == 4
    assert body1["progress"]["progress_percentage"] == 0.0

    # Claiming worker cannot claim cancelled run
    claimed = claim_next_run("worker-should-not-claim")
    assert claimed is None or claimed[0] != run_id

    # Duplicate cancellation request is idempotent
    cancel2 = base.post(f"/api/v1/evaluation/runs/{run_id}/cancel", headers=headers_a)
    assert cancel2.status_code == 200
    assert cancel2.json()["status"] == "cancelled"

    # SSE stream on terminal cancelled run emits progress + cancelled events cleanly
    with base.stream("GET", f"/api/v1/evaluation/runs/{run_id}/stream", headers=headers_a) as sse_resp:
        assert sse_resp.status_code == 200
        sse_text = "".join(sse_resp.iter_text())
    assert "event: progress" in sse_text
    assert "event: cancelled" in sse_text

    # Cancelled evaluations MUST NOT be resumed (409 Conflict)
    resume_cancelled = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers_a)
    assert resume_cancelled.status_code == 409

    # Pause & Resume a fresh run, then complete and verify cancelling completed is rejected (409)
    run2_resp = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_a}",
        json=payload,
        headers=headers_a,
    )
    assert run2_resp.status_code == 202
    run2_id = run2_resp.json()["benchmark_id"]

    pause_queued = base.post(f"/api/v1/evaluation/runs/{run2_id}/pause", headers=headers_a)
    assert pause_queued.status_code == 200
    assert pause_queued.json()["status"] == "paused"

    class InstantOrchestrator:
        async def ainvoke(self, _state):
            return {"answer": "grounded answer", "retrieved_chunks": []}

    test_eval = RAGEvaluator(InstantOrchestrator(), retriever=None, metrics_evaluator=_StubMetrics())
    resumed = base.post(f"/api/v1/evaluation/runs/{run2_id}/resume", headers=headers_a)
    assert resumed.status_code == 202
    claimed_resume = claim_next_run("worker-resume")
    assert claimed_resume is not None and claimed_resume[0] == run2_id
    asyncio.run(_execute_evaluation_run(*claimed_resume, test_eval, "worker-resume"))

    completed_resp = base.get(f"/api/v1/evaluation/runs/{run2_id}", headers=headers_a).json()
    assert completed_resp["status"] == "completed"
    assert completed_resp["progress"]["progress_percentage"] == 100.0

    cancel_completed = base.post(f"/api/v1/evaluation/runs/{run2_id}/cancel", headers=headers_a)
    assert cancel_completed.status_code == 409


@pytest.mark.asyncio
async def test_active_execution_cooperative_cancellation_preserves_completed_and_prevents_overwrite(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /cancel aborts in-flight LLM/async worker tasks immediately, preserves partial metrics, and stops scheduling."""
    monkeypatch.setattr(
        evaluator_module,
        "get_settings",
        lambda: SimpleNamespace(
            EVALUATION_MAX_CONCURRENCY=2,
            EVALUATION_CASE_TIMEOUT_SECONDS=30.0,
            EVALUATION_PROVIDER_WAIT_TIMEOUT_SECONDS=0.0,
            EVALUATION_HEARTBEAT_INTERVAL_SECONDS=1.0,
        ),
    )

    first_done = asyncio.Event()
    in_flight_cancelled = asyncio.Event()
    started_queries: list[str] = []

    class SlowMidRunOrchestrator:
        async def ainvoke(self, state):
            q = state["query"]
            started_queries.append(q)
            if "rag-001" in state["conversation_id"] and state["strategy"] == "dense":
                first_done.set()
                return {"answer": "Dense 001 completed answer.", "retrieved_chunks": []}
            # Block subsequent tasks cleanly so cancellation interrupts them
            try:
                await asyncio.sleep(15.0)
            except asyncio.CancelledError:
                in_flight_cancelled.set()
                raise
            return {"answer": "Should never finish", "retrieved_chunks": []}

    evaluator = RAGEvaluator(SlowMidRunOrchestrator(), retriever=None, metrics_evaluator=_StubMetrics())
    resp = client.post(
        "/api/v1/evaluation/benchmark",
        json={
            "strategies": ["dense", "bm25"],
            "top_k": 2,
            "sample_ids": ["eval-rag-001", "eval-rag-002", "eval-rag-003"],
        },
    )
    assert resp.status_code == 202
    run_id = resp.json()["benchmark_id"]
    claimed = claim_next_run("cancel-worker")
    assert claimed is not None and claimed[0] == run_id

    exec_task = asyncio.create_task(_execute_evaluation_run(*claimed, evaluator, "cancel-worker"))
    await asyncio.wait_for(first_done.wait(), timeout=3.0)
    # Yield slightly so dense:eval-rag-001 finishes persisting its metrics before cancel triggers
    await asyncio.sleep(0.15)

    # Trigger cooperative cancel directly (mimicking POST /runs/{id}/cancel across worker)
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        row.status = "cancellation_requested"
        row.cancel_requested_at = datetime.now(timezone.utc)
        db.commit()
    run_control.request_cancel(run_id)

    await asyncio.wait_for(exec_task, timeout=3.0)
    assert in_flight_cancelled.is_set()

    # Verify terminal state persisted, completed result preserved as partial, remaining marked cancelled
    persisted = client.get(f"/api/v1/evaluation/runs/{run_id}").json()
    assert persisted["status"] == "cancelled"
    assert persisted["is_partial"] is True
    assert persisted["cancelled_at"] is not None
    assert len(persisted["detailed_results"]) >= 1
    assert persisted["strategy_summaries"][0]["is_partial"] is True
    assert persisted["progress"]["cancelled_cases"] >= 1
    # Never scheduled all 6 cases after cancellation
    assert len(started_queries) < 6

    # Stale lease recovery must NOT revert cancelled or overwrite cancellation_requested back to queued
    stale_id = f"bench-{uuid4().hex}"
    current_owner_id = client.get("/api/v1/account/profile").json()["user_id"]
    with SessionLocal() as db:
        db.add(
            EvaluationRunRecord(
                id=stale_id,
                owner_id=current_owner_id,
                configuration_json={"request": {"strategies": ["dense"], "top_k": 2}, "total_samples": 1},
                metrics_json={
                    "samples_snapshot": [{"id": "eval-rag-001", "question": "Q?", "ground_truth": "A."}],
                    "case_statuses": {"dense:eval-rag-001": {"status": "running"}},
                    "detailed_results": [],
                },
                status="cancellation_requested",
                worker_id="dead-worker",
                heartbeat_at=datetime.now(timezone.utc) - timedelta(minutes=5),
            )
        )
        db.commit()

    assert recover_stale_runs(datetime.now(timezone.utc)) == 1
    with SessionLocal() as db:
        stale_row = db.get(EvaluationRunRecord, stale_id)
        assert stale_row is not None
        assert stale_row.status == "cancelled"
        assert stale_row.metrics_json["case_statuses"]["dense:eval-rag-001"]["status"] == "cancelled"
