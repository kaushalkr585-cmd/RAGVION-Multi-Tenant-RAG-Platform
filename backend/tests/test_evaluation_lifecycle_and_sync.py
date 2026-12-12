"""Comprehensive Tests for Evaluation Lifecycle (Pause/Resume/Cancel), Progress Sync, and Timing."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.v1.evaluation import _execute_evaluation_run, claim_evaluation_case
from app.db.database import SessionLocal
from app.db.models import EvaluationCaseRecord, EvaluationRunRecord
import app.evaluation.evaluator as evaluator_module
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.progress import (
    VALID_RUN_TRANSITIONS,
    can_transition_case,
    can_transition_run,
    compute_progress_snapshot,
    compute_run_timings,
    run_control,
)
from app.schemas.evaluation import BenchmarkRunRequest, GoldenSample, MetricScore
from app.worker import claim_next_run, recover_stale_runs
from tests.helpers import register_and_login


class _StubMetrics:
    async def evaluate_faithfulness_async(self, **_):
        return MetricScore(metric_name="faithfulness", score=0.92, passed=True)

    def evaluate_answer_relevance(self, **_):
        return MetricScore(metric_name="answer_relevance", score=0.90, passed=True)

    def evaluate_context_precision(self, **_):
        return MetricScore(metric_name="context_precision", score=0.88, passed=True)

    def evaluate_context_recall(self, **_):
        return MetricScore(metric_name="context_recall", score=0.91, passed=True)

    def evaluate_semantic_similarity(self, **_):
        return MetricScore(metric_name="semantic_similarity", score=0.89, passed=True)

    def evaluate_citation_accuracy(self, **_):
        return MetricScore(metric_name="citation_accuracy", score=1.0, passed=True)

    def evaluate_abstention_accuracy(self, **_):
        return MetricScore(metric_name="abstention_accuracy", score=1.0, passed=True)

    def evaluate_numerical_accuracy(self, **_):
        return MetricScore(metric_name="numerical_accuracy", score=1.0, passed=True)


def test_progress_bar_desync_regression_61_of_80() -> None:
    """Authoritative progress must use completed_cases / total_cases and match persisted results."""
    strategies = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    sample_ids = [f"s-{i:02d}" for i in range(20)]  # 4 * 20 = 80 total cases

    case_statuses: dict[str, dict] = {}
    persisted_keys: set[str] = set()

    for idx, strat in enumerate(strategies):
        for s_idx, sid in enumerate(sample_ids):
            global_idx = idx * 20 + s_idx
            key = f"{strat}:{sid}"
            if global_idx < 61:
                case_statuses[key] = {"status": "completed", "attempt_count": 1}
                persisted_keys.add(key)
            else:
                case_statuses[key] = {"status": "failed", "attempt_count": 1, "error": "rate_limit"}

    snap = compute_progress_snapshot(
        run_id="run-61-80",
        run_status="partially_completed",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=case_statuses,
        persisted_result_keys=persisted_keys,
    )
    # 61 / 80 = 76.25 -> rounded 1 decimal is 76.2 (or 76.3); NEVER 100.0
    assert snap["total_cases"] == 80
    assert snap["completed_cases"] == 61
    assert snap["failed_cases"] == 19
    assert snap["running_cases"] == 0
    assert snap["pending_cases"] == 0
    assert snap["cancelled_cases"] == 0
    assert snap["progress_percentage"] == round((61 / 80) * 100.0, 1)
    assert snap["progress_percentage"] < 80.0
    assert (
        snap["completed_cases"]
        + snap["running_cases"]
        + snap["pending_cases"]
        + snap["failed_cases"]
        + snap["cancelled_cases"]
        == snap["total_cases"]
    )

    # Cross-verification: if 1 case claims completed in case_statuses without persisted detailed_results,
    # authoritative completed_cases drops by 1 and missing case is accounted cleanly.
    incomplete_persisted = set(persisted_keys) - {"dense:s-00"}
    snap_verified = compute_progress_snapshot(
        run_id="run-61-80-verify",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=case_statuses,
        persisted_result_keys=incomplete_persisted,
    )
    assert snap_verified["completed_cases"] == 60
    assert snap_verified["progress_percentage"] == 75.0
    assert (
        snap_verified["completed_cases"]
        + snap_verified["running_cases"]
        + snap_verified["pending_cases"]
        + snap_verified["failed_cases"]
        + snap_verified["cancelled_cases"]
        == snap_verified["total_cases"]
    )


def test_timing_system_active_paused_and_wall_clock() -> None:
    """Verify active time freezes while paused, paused time ticks separately, and wall-clock tracks total."""
    t0 = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Running for 30s
    running_timings = compute_run_timings(
        run_status="running",
        started_at=t0,
        active_started_at=t0,
        accumulated_active_ms=0,
        accumulated_paused_ms=0,
        now=t0 + timedelta(seconds=30),
    )
    assert running_timings["active_execution_seconds"] == pytest.approx(30.0, abs=0.05)
    assert running_timings["paused_duration_seconds"] == pytest.approx(0.0, abs=0.05)
    assert running_timings["wall_clock_seconds"] == pytest.approx(30.0, abs=0.05)

    # 2. Paused at t0+30s (so accumulated_active_ms = 30_000), checked 120s later at t0+150s
    paused_at = t0 + timedelta(seconds=30)
    paused_timings = compute_run_timings(
        run_status="paused",
        started_at=t0,
        paused_at=paused_at,
        active_started_at=None,
        accumulated_active_ms=30_000,
        accumulated_paused_ms=0,
        now=t0 + timedelta(seconds=150),
    )
    assert paused_timings["active_execution_seconds"] == pytest.approx(30.0, abs=0.05)
    assert paused_timings["paused_duration_seconds"] == pytest.approx(120.0, abs=0.05)
    assert paused_timings["wall_clock_seconds"] == pytest.approx(150.0, abs=0.05)

    # 3. Resumed at t0+150s (accumulated_paused_ms = 120_000), running another 15s to t0+165s -> Completed
    completed_timings = compute_run_timings(
        run_status="completed",
        started_at=t0,
        paused_at=None,
        active_started_at=None,
        accumulated_active_ms=45_000,
        accumulated_paused_ms=120_000,
        completed_at=t0 + timedelta(seconds=165),
        now=t0 + timedelta(seconds=200),
    )
    assert completed_timings["active_execution_seconds"] == pytest.approx(45.0, abs=0.05)
    assert completed_timings["paused_duration_seconds"] == pytest.approx(120.0, abs=0.05)
    assert completed_timings["wall_clock_seconds"] == pytest.approx(165.0, abs=0.05)


@pytest.mark.asyncio
async def test_pause_and_resume_lifecycle_checkpoint_without_duplicate_execution(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pause mid-run safely, freeze timer, resume from checkpoint with zero re-execution of completed cases."""
    monkeypatch.setattr(
        evaluator_module,
        "get_settings",
        lambda: SimpleNamespace(
            EVALUATION_MAX_CONCURRENCY=1,
            EVALUATION_CASE_TIMEOUT_SECONDS=30.0,
            EVALUATION_PROVIDER_WAIT_TIMEOUT_SECONDS=0.0,
            EVALUATION_HEARTBEAT_INTERVAL_SECONDS=1.0,
        ),
    )

    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Lifecycle Owner")
    ws_id = base.post("/api/v1/workspaces", json={"name": "Lifecycle WS"}, headers=headers).json()["id"]

    ds_resp = base.post(
        "/api/v1/evaluation/datasets",
        json={
            "name": "Lifecycle 4 Cases",
            "items": [
                {"id": "lc-1", "question": "Question 1?", "ground_truth": "Answer 1", "domain": "ops"},
                {"id": "lc-2", "question": "Question 2?", "ground_truth": "Answer 2", "domain": "ops"},
                {"id": "lc-3", "question": "Question 3?", "ground_truth": "Answer 3", "domain": "ops"},
                {"id": "lc-4", "question": "Question 4?", "ground_truth": "Answer 4", "domain": "ops"},
            ],
        },
        headers=headers,
    )
    assert ds_resp.status_code == 201
    dataset_id = ds_resp.json()["id"]

    exec_counts: dict[tuple[str, str], int] = {}
    second_case_started = asyncio.Event()
    allow_second_case_finish = asyncio.Event()

    class ControlledOrchestrator:
        async def ainvoke(self, state):
            key = (state["strategy"], state["query"])
            exec_counts[key] = exec_counts.get(key, 0) + 1
            if key == ("dense", "Question 2?"):
                second_case_started.set()
                await asyncio.wait_for(allow_second_case_finish.wait(), timeout=5.0)
            return {"answer": f"Grounded answer for {key}", "retrieved_chunks": []}

    evaluator = RAGEvaluator(ControlledOrchestrator(), retriever=None, metrics_evaluator=_StubMetrics())

    start_resp = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}&dataset_id={dataset_id}",
        json={"strategies": ["dense", "bm25"], "top_k": 2},
        headers=headers,
    )
    assert start_resp.status_code == 202
    run_id = start_resp.json()["benchmark_id"]

    claimed1 = claim_next_run("lifecycle-worker-1")
    assert claimed1 is not None and claimed1[0] == run_id

    exec_task1 = asyncio.create_task(_execute_evaluation_run(*claimed1, evaluator, "lifecycle-worker-1"))
    await asyncio.wait_for(second_case_started.wait(), timeout=5.0)

    # Request PAUSE while lc-2 is in-flight
    pause_resp = base.post(
        f"/api/v1/evaluation/runs/{run_id}/pause?workspace_id={ws_id}",
        headers=headers,
    )
    assert pause_resp.status_code == 200
    assert pause_resp.json()["status"] in {"pausing", "paused"}

    # Let the in-flight lc-2 finish cleanly; pending lc-3, lc-4 and all bm25 must NOT run
    allow_second_case_finish.set()
    await asyncio.wait_for(exec_task1, timeout=5.0)

    paused_run = base.get(f"/api/v1/evaluation/runs/{run_id}?workspace_id={ws_id}", headers=headers).json()
    assert paused_run["status"] == "paused"
    assert paused_run["paused_at"] is not None
    assert paused_run["progress"]["completed_cases"] == 2
    assert paused_run["progress"]["running_cases"] == 0
    assert paused_run["progress"]["pending_cases"] == 6
    assert paused_run["progress"]["cancelled_cases"] == 0
    assert paused_run["progress"]["progress_percentage"] == 25.0
    assert len(paused_run["detailed_results"]) == 2
    assert len(exec_counts) == 2

    # Claiming worker MUST NOT claim a paused run before resume
    assert claim_next_run("idle-worker") is None

    # Attempting to pause an already paused run is idempotent (200)
    pause_again = base.post(f"/api/v1/evaluation/runs/{run_id}/pause", headers=headers)
    assert pause_again.status_code == 200
    assert pause_again.json()["status"] == "paused"

    # SSE stream on paused run yields paused event immediately
    with base.stream("GET", f"/api/v1/evaluation/runs/{run_id}/stream", headers=headers) as sse_resp:
        assert sse_resp.status_code == 200
        sse_text = "".join(sse_resp.iter_text())
    assert "event: paused" in sse_text

    # Resume from checkpoint
    await asyncio.sleep(0.05)
    resume_resp = base.post(
        f"/api/v1/evaluation/runs/{run_id}/resume",
        json={"rerun_completed": False, "rerun_failed": True},
        headers=headers,
    )
    assert resume_resp.status_code == 202
    assert resume_resp.json()["status"] == "resuming"

    claimed2 = claim_next_run("lifecycle-worker-2")
    assert claimed2 is not None and claimed2[0] == run_id
    await asyncio.wait_for(
        _execute_evaluation_run(*claimed2, evaluator, "lifecycle-worker-2"),
        timeout=5.0,
    )

    done_run = base.get(f"/api/v1/evaluation/runs/{run_id}?workspace_id={ws_id}", headers=headers).json()
    assert done_run["status"] == "completed"
    assert done_run["progress"]["completed_cases"] == 8
    assert done_run["progress"]["pending_cases"] == 0
    assert done_run["progress"]["running_cases"] == 0
    assert done_run["progress"]["progress_percentage"] == 100.0
    assert len(done_run["detailed_results"]) == 8
    assert done_run["paused_duration_seconds"] is not None
    assert done_run["paused_duration_seconds"] > 0.0
    assert done_run["wall_clock_seconds"] >= done_run["active_execution_seconds"]
    # Strictly verify NO already completed case was re-executed
    assert len(exec_counts) == 8
    assert all(count == 1 for count in exec_counts.values()), exec_counts


def test_invalid_lifecycle_state_transitions_and_concurrent_run_guards(client: TestClient) -> None:
    """Enforce state transition rules: no pausing completed, no resuming cancelled, no duplicate active starts."""
    assert can_transition_run("completed", "paused") is False
    assert can_transition_run("cancelled", "resuming") is False
    assert can_transition_run("paused", "resuming") is True
    assert can_transition_run("paused", "cancelling") is True
    assert "paused" in VALID_RUN_TRANSITIONS

    base = TestClient(client.app)
    _, headers = register_and_login(base, name="State Guard Owner")
    ws_id = base.post("/api/v1/workspaces", json={"name": "Guard WS"}, headers=headers).json()["id"]

    # Create a run directly in queued state
    r1 = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}",
        json={"strategies": ["dense"], "top_k": 2, "sample_ids": ["eval-rag-001"]},
        headers=headers,
    )
    assert r1.status_code == 202
    run1_id = r1.json()["benchmark_id"]

    # Starting a second active run in the same workspace while queued -> 409 Conflict
    dup_start = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}",
        json={"strategies": ["dense"], "top_k": 2, "sample_ids": ["eval-rag-001"]},
        headers=headers,
    )
    assert dup_start.status_code == 409

    # Resuming a queued or running evaluation -> 409 Conflict
    assert base.post(f"/api/v1/evaluation/runs/{run1_id}/resume", headers=headers).status_code == 409

    # Pause -> Cancel while paused -> Cancelled cannot be paused or resumed
    assert base.post(f"/api/v1/evaluation/runs/{run1_id}/pause", headers=headers).status_code == 200
    cancel_paused = base.post(f"/api/v1/evaluation/runs/{run1_id}/cancel", headers=headers)
    assert cancel_paused.status_code == 200
    assert cancel_paused.json()["status"] == "cancelled"
    assert base.post(f"/api/v1/evaluation/runs/{run1_id}/resume", headers=headers).status_code == 409
    assert base.post(f"/api/v1/evaluation/runs/{run1_id}/pause", headers=headers).status_code == 409


def test_stale_worker_recovery_preserves_paused_and_settles_pausing(client: TestClient) -> None:
    """recover_stale_runs must never disturb paused runs, while settling abandoned pausing -> paused."""
    owner_id = client.get("/api/v1/account/profile").json()["user_id"]
    paused_id = f"bench-{uuid4().hex}"
    pausing_id = f"bench-{uuid4().hex}"
    now = datetime.now(timezone.utc)

    with SessionLocal() as db:
        db.add_all(
            [
                EvaluationRunRecord(
                    id=paused_id,
                    owner_id=owner_id,
                    configuration_json={"request": {"strategies": ["dense"], "top_k": 2}, "total_samples": 2},
                    metrics_json={
                        "samples_snapshot": [
                            {"id": "eval-rag-001", "question": "Q1", "ground_truth": "A1"},
                            {"id": "eval-rag-002", "question": "Q2", "ground_truth": "A2"},
                        ],
                        "case_statuses": {"dense:eval-rag-001": {"status": "completed"}},
                        "detailed_results": [],
                    },
                    status="paused",
                    paused_at=now - timedelta(hours=2),
                    heartbeat_at=now - timedelta(hours=2),
                ),
                EvaluationRunRecord(
                    id=pausing_id,
                    owner_id=owner_id,
                    configuration_json={"request": {"strategies": ["dense"], "top_k": 2}, "total_samples": 2},
                    metrics_json={
                        "samples_snapshot": [
                            {"id": "eval-rag-001", "question": "Q1", "ground_truth": "A1"},
                            {"id": "eval-rag-002", "question": "Q2", "ground_truth": "A2"},
                        ],
                        "case_statuses": {
                            "dense:eval-rag-001": {"status": "completed"},
                            "dense:eval-rag-002": {"status": "running"},
                        },
                        "detailed_results": [],
                    },
                    status="pausing",
                    worker_id="dead-worker",
                    heartbeat_at=now - timedelta(minutes=10),
                ),
            ]
        )
        db.commit()

    recovered = recover_stale_runs(now)
    assert recovered == 1

    with SessionLocal() as db:
        p_row = db.get(EvaluationRunRecord, paused_id)
        pg_row = db.get(EvaluationRunRecord, pausing_id)
        assert p_row is not None and p_row.status == "paused"
        assert pg_row is not None and pg_row.status == "paused"
        assert pg_row.metrics_json["case_statuses"]["dense:eval-rag-002"]["status"] == "pending"


def test_2_of_80_displays_2_5_percent_and_rolling_eta_and_stall_detection() -> None:
    """Verify 2/80 == 2.5%, insufficient ETA at 1/80, rolling ETA at >=2/80, and stall detection."""
    strategies = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    sample_ids = [f"s-{i:02d}" for i in range(20)]
    t0 = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)

    # 1. 1 completed + 2 running -> insufficient ETA, 1.2% (not counting running)
    statuses_1 = {
        "dense:s-00": {
            "status": "completed",
            "completed_at": (t0 + timedelta(seconds=10)).isoformat(),
            "completed_active_ms": 10_000.0,
            "execution_duration_ms": 10_000.0,
        },
        "dense:s-01": {"status": "running", "stage": "Generating"},
        "dense:s-02": {"status": "running", "stage": "Generating"},
    }
    snap_1 = compute_progress_snapshot(
        run_id="run-eta-1",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses_1,
        persisted_result_keys={"dense:s-00"},
        started_at=t0,
        active_started_at=t0,
        now=t0 + timedelta(seconds=15),
    )
    assert snap_1["completed_cases"] == 1
    assert snap_1["running_cases"] == 2
    assert snap_1["progress_percentage"] == 1.2
    assert snap_1["eta_status"] == "insufficient_data"
    assert snap_1["estimated_remaining_seconds"] is None

    # 2. 2 completed + 2 running + 76 pending -> exact 2.5%, rolling ETA computed
    statuses_2 = {
        "dense:s-00": {
            "status": "completed",
            "completed_at": (t0 + timedelta(seconds=20)).isoformat(),
            "completed_active_ms": 20_000.0,
            "execution_duration_ms": 20_000.0,
        },
        "dense:s-01": {
            "status": "completed",
            "completed_at": (t0 + timedelta(seconds=54)).isoformat(),
            "completed_active_ms": 54_000.0,
            "execution_duration_ms": 34_000.0,
        },
        "dense:s-02": {"status": "running", "stage": "Generating"},
        "dense:s-03": {"status": "running", "stage": "Generating"},
    }
    snap_2 = compute_progress_snapshot(
        run_id="run-eta-2",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses_2,
        persisted_result_keys={"dense:s-00", "dense:s-01"},
        started_at=t0,
        active_started_at=t0,
        now=t0 + timedelta(seconds=54),
    )
    assert snap_2["completed_cases"] == 2
    assert snap_2["running_cases"] == 2
    assert snap_2["pending_cases"] == 76
    assert snap_2["progress_percentage"] == 2.5
    assert snap_2["strategy_progress"]["dense"]["progress_percentage"] == 10.0
    assert snap_2["strategy_progress"]["dense"]["running"] == 2
    assert snap_2["eta_status"] == "ready"
    assert snap_2["estimated_remaining_seconds"] is not None
    assert snap_2["estimated_remaining_seconds"] > 0

    # 3. Stalled execution (no completion past stall_threshold) -> ETA unavailable
    snap_stalled = compute_progress_snapshot(
        run_id="run-eta-stalled",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=statuses_2,
        persisted_result_keys={"dense:s-00", "dense:s-01"},
        started_at=t0,
        active_started_at=t0,
        stall_threshold_seconds=120.0,
        now=t0 + timedelta(seconds=300),
    )
    assert snap_stalled["is_stalled"] is True
    assert snap_stalled["eta_status"] == "stalled"
    assert snap_stalled["estimated_remaining_seconds"] is None


def test_atomic_case_claim_prevents_concurrent_duplicate_workers(client: TestClient) -> None:
    """Two concurrent workers attempting to claim the same case must allow strictly one winner."""
    assert can_transition_run("created", "queued") is True
    assert can_transition_case("pending", "running") is True
    assert can_transition_case("completed", "running") is False
    assert can_transition_case("cancelled", "pending") is False

    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Atomic Claim Owner")
    ws_id = base.post("/api/v1/workspaces", json={"name": "Atomic Claim WS"}, headers=headers).json()["id"]

    start_resp = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}",
        json={"strategies": ["dense"], "top_k": 2, "sample_ids": ["eval-rag-001", "eval-rag-002"]},
        headers=headers,
    )
    assert start_resp.status_code == 202
    run_id = start_resp.json()["benchmark_id"]

    # Relational EvaluationCaseRecord rows were created cleanly at run creation
    with SessionLocal() as db:
        rows = (
            db.query(EvaluationCaseRecord)
            .filter(EvaluationCaseRecord.evaluation_run_id == run_id)
            .all()
        )
        assert len(rows) == 2
        assert all(r.status == "pending" for r in rows)

    claimed = claim_next_run("worker-a")
    assert claimed is not None and claimed[0] == run_id

    # Mark run running then race two workers claiming the same case concurrently
    with SessionLocal() as db:
        run_row = db.get(EvaluationRunRecord, run_id)
        assert run_row is not None and run_row.status == "running"

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(claim_evaluation_case, run_id, "dense", "eval-rag-001", "worker-a")
        fut2 = pool.submit(claim_evaluation_case, run_id, "dense", "eval-rag-001", "worker-b")
        results = [fut1.result(), fut2.result()]

    assert results.count(True) == 1
    assert results.count(False) == 1

    with SessionLocal() as db:
        case_row = db.get(EvaluationCaseRecord, f"{run_id}:dense:eval-rag-001")
        assert case_row is not None
        assert case_row.status == "running"
        assert case_row.attempt_count == 1


@pytest.mark.asyncio
async def test_bounded_retries_and_exception_never_leave_case_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exceptions retry up to max_retries then settle cleanly as FAILED (never left RUNNING)."""
    monkeypatch.setattr(
        evaluator_module,
        "get_settings",
        lambda: SimpleNamespace(
            EVALUATION_MAX_CONCURRENCY=1,
            EVALUATION_CASE_TIMEOUT_SECONDS=10.0,
            EVALUATION_HEARTBEAT_INTERVAL_SECONDS=1.0,
            EVALUATION_CASE_MAX_RETRIES=0,
            EVALUATION_STALL_THRESHOLD_SECONDS=120.0,
        ),
    )

    attempts = {"s1": 0, "s2": 0}

    class RetryOrchestrator:
        async def ainvoke(self, state):
            sid = "s1" if state["query"] == "Flaky Q?" else "s2"
            attempts[sid] += 1
            if sid == "s1" and attempts[sid] < 3:
                raise RuntimeError("Transient network blip")
            if sid == "s2":
                raise RuntimeError("Permanent failure")
            return {"answer": "Recovered answer", "retrieved_chunks": []}

    evaluator = RAGEvaluator(RetryOrchestrator(), retriever=None, metrics_evaluator=_StubMetrics())
    samples = [
        GoldenSample(id="s1", question="Flaky Q?", ground_truth="A1"),
        GoldenSample(id="s2", question="Broken Q?", ground_truth="A2"),
    ]
    events: list[tuple[str, str]] = []

    async def capture(ck: str, st: str, _res, _err, _stage):
        events.append((ck, st))

    report = await evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense"], top_k=1, max_retries=2),
        custom_samples=samples,
        on_case_update=capture,
    )
    assert attempts["s1"] == 3
    assert attempts["s2"] == 3
    assert report.status == "partially_completed"
    assert report.progress["completed_cases"] == 1
    assert report.progress["failed_cases"] == 1
    assert report.progress["running_cases"] == 0
    assert ("dense:s2", "failed") in events
    assert ("dense:s1", "completed") in events


def test_mixed_checkpoint_eta_remains_available_across_pause_and_resume() -> None:
    """Mixing legacy completed_at entries and completed_active_ms across a long pause must never yield Unavailable ETA."""
    strategies = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    sample_ids = [f"s-{i:02d}" for i in range(20)]  # 80 total cases
    t0 = datetime(2026, 12, 11, 18, 53, 0, tzinfo=timezone.utc)
    resumed_at = t0 + timedelta(minutes=56)
    now_dt = resumed_at + timedelta(seconds=72)

    case_statuses: dict[str, dict] = {}
    persisted: set[str] = set()
    # 12 legacy completions (completed_at only, before completed_active_ms was added)
    for i in range(12):
        key = f"dense:s-{i:02d}"
        case_statuses[key] = {
            "status": "completed",
            "completed_at": (t0 + timedelta(seconds=45 * (i + 1))).isoformat(),
            "execution_duration_ms": 45_000.0,
        }
        persisted.add(key)

    # 3 post-resume completions with completed_active_ms (~10:12 total active)
    for idx, i in enumerate(range(12, 15)):
        key = f"dense:s-{i:02d}"
        case_statuses[key] = {
            "status": "completed",
            "completed_at": (resumed_at + timedelta(seconds=24 * (idx + 1))).isoformat(),
            "completed_active_ms": float(540_000 + 24_000 * (idx + 1)),
            "execution_duration_ms": 38_000.0,
        }
        persisted.add(key)

    for i in range(15, 18):
        case_statuses[f"dense:s-{i:02d}"] = {"status": "running", "stage": "Evaluating faithfulness"}

    snap = compute_progress_snapshot(
        run_id="run-15-80-resumed",
        run_status="running",
        strategies=strategies,
        sample_ids=sample_ids,
        case_statuses=case_statuses,
        persisted_result_keys=persisted,
        started_at=t0,
        resumed_at=resumed_at,
        active_started_at=resumed_at,
        accumulated_active_ms=540_000.0,
        accumulated_paused_ms=47 * 60 * 1000.0,
        now=now_dt,
    )
    assert snap["completed_cases"] == 15
    assert snap["running_cases"] == 3
    assert snap["pending_cases"] == 62
    assert snap["progress_percentage"] == 18.8
    assert snap["is_stalled"] is False
    assert snap["eta_status"] == "ready"
    assert snap["estimated_remaining_seconds"] is not None
    assert 0 < snap["estimated_remaining_seconds"] < 10_000
