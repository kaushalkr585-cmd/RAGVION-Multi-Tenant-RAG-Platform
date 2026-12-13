"""Regression tests covering Pause/Resume execution reliability and Auto-Pause prevention (Tests A-N)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.v1.evaluation import _execute_evaluation_run
from app.db.database import SessionLocal
from app.db.models import (
    DocumentChunkRecord,
    DocumentRecord,
    EvaluationCaseRecord,
    EvaluationRunRecord,
    EvaluationTransitionRecord,
    Workspace,
)
import app.evaluation.evaluator as evaluator_module
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.progress import run_control
from app.retrieval.sparse_bm25 import BM25Index, sync_bm25_index_from_db
from app.schemas.chat import RetrievedChunk
from app.schemas.evaluation import MetricScore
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


@pytest.fixture(autouse=True)
def _isolate_evaluation_queue():
    """Ensure leftover active/running runs from prior tests do not pollute claim_next_run/recover_stale_runs assertions."""
    from app.evaluation.progress import ACTIVE_RUN_STATUSES

    def _clear_active() -> None:
        with SessionLocal() as db:
            rows = (
                db.query(EvaluationRunRecord)
                .filter(EvaluationRunRecord.status.in_(list(ACTIVE_RUN_STATUSES)))
                .all()
            )
            if rows:
                now_dt = datetime.now(timezone.utc)
                for r in rows:
                    r.status = "cancelled"
                    r.worker_id = None
                    r.cancelled_at = r.cancelled_at or now_dt
                    r.completed_at = r.completed_at or now_dt
                db.commit()

    _clear_active()
    yield
    _clear_active()


def _create_dataset(client: TestClient, headers: dict, count: int, name_prefix: str = "Rel") -> str:
    resp = client.post(
        "/api/v1/evaluation/datasets",
        json={
            "name": f"{name_prefix}-{uuid4().hex[:6]}",
            "items": [
                {
                    "id": f"case-{i:02d}",
                    "question": f"Question {i:02d}?",
                    "ground_truth": f"Ground truth {i:02d}",
                    "domain": "ops",
                }
                for i in range(count)
            ],
        },
        headers=headers,
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def _patch_eval_settings(monkeypatch: pytest.MonkeyPatch, **overrides) -> None:
    defaults = dict(
        EVALUATION_MAX_CONCURRENCY=1,
        EVALUATION_CASE_TIMEOUT_SECONDS=30.0,
        EVALUATION_PROVIDER_WAIT_TIMEOUT_SECONDS=0.0,
        EVALUATION_HEARTBEAT_INTERVAL_SECONDS=0.5,
        EVALUATION_CASE_MAX_RETRIES=0,
        EVALUATION_STALL_THRESHOLD_SECONDS=120.0,
        EVALUATION_WORKER_LEASE_SECONDS=90,
        EVALUATION_QUEUE_POLL_SECONDS=0.5,
        EVALUATION_EMBEDDED_WORKER=False,
        APP_ENV="testing",
    )
    defaults.update(overrides)
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: SimpleNamespace(**defaults))


@pytest.mark.asyncio
async def test_a_and_c_80_cases_pause_at_60_refresh_and_resume_to_80(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST A & TEST C: Start 80 cases -> complete 60 -> Pause -> page refresh -> Resume -> complete remaining 20 cleanly."""
    _patch_eval_settings(monkeypatch, EVALUATION_MAX_CONCURRENCY=1)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner A")
    ws_id = base.post("/api/v1/workspaces", json={"name": "WS A"}, headers=headers).json()["id"]
    ds_id = _create_dataset(base, headers, 20, "Test80")  # 4 strategies * 20 = 80 total cases

    exec_counts: dict[tuple[str, str], int] = {}
    hit_60 = asyncio.Event()
    allow_60_finish = asyncio.Event()

    class StepOrchestrator:
        async def ainvoke(self, state):
            key = (state["strategy"], state["query"])
            exec_counts[key] = exec_counts.get(key, 0) + 1
            if len(exec_counts) == 60:
                hit_60.set()
                await asyncio.wait_for(allow_60_finish.wait(), timeout=5.0)
            return {"answer": f"Answer for {key}", "retrieved_chunks": []}

    evaluator = RAGEvaluator(StepOrchestrator(), retriever=None, metrics_evaluator=_StubMetrics())
    start = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}&dataset_id={ds_id}",
        json={"strategies": ["dense", "bm25", "hybrid", "hybrid_rerank"], "top_k": 2},
        headers=headers,
    )
    assert start.status_code == 202
    run_id = start.json()["benchmark_id"]

    claimed1 = claim_next_run("worker-a1")
    assert claimed1 is not None and claimed1[0] == run_id
    t1 = asyncio.create_task(_execute_evaluation_run(*claimed1, evaluator, "worker-a1"))
    await asyncio.wait_for(hit_60.wait(), timeout=15.0)

    pause_resp = base.post(f"/api/v1/evaluation/runs/{run_id}/pause?workspace_id={ws_id}", headers=headers)
    assert pause_resp.status_code == 200
    allow_60_finish.set()
    await asyncio.wait_for(t1, timeout=10.0)

    # Simulate page refresh: fetch persisted run list & detail from API
    runs_after_refresh = base.get("/api/v1/evaluation/runs", headers=headers).json()
    assert runs_after_refresh[0]["id"] == run_id
    assert runs_after_refresh[0]["status"] == "paused"
    refreshed = base.get(f"/api/v1/evaluation/runs/{run_id}?workspace_id={ws_id}", headers=headers).json()
    assert refreshed["progress"]["completed_cases"] == 60
    assert refreshed["progress"]["pending_cases"] == 20
    assert refreshed["progress"]["progress_percentage"] == 75.0
    assert refreshed["lifecycle_epoch"] == 1

    # Resume and verify remaining 20 execute without repeating any of the 60
    resume_resp = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    assert resume_resp.status_code == 202
    resumed_body = resume_resp.json()
    assert resumed_body["status"] == "resuming"
    assert resumed_body["lifecycle_epoch"] == 2

    claimed2 = claim_next_run("worker-a2")
    assert claimed2 is not None and claimed2[0] == run_id
    await asyncio.wait_for(_execute_evaluation_run(*claimed2, evaluator, "worker-a2"), timeout=15.0)

    done = base.get(f"/api/v1/evaluation/runs/{run_id}?workspace_id={ws_id}", headers=headers).json()
    assert done["status"] == "completed"
    assert done["progress"]["completed_cases"] == 80
    assert done["progress"]["pending_cases"] == 0
    assert done["progress"]["running_cases"] == 0
    assert done["progress"]["progress_percentage"] == 100.0
    assert len(done["detailed_results"]) == 80
    assert len(exec_counts) == 80
    assert all(v == 1 for v in exec_counts.values())


@pytest.mark.asyncio
async def test_b_and_d_immediate_pause_resume_and_duplicate_resume_prevention(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST B & TEST D: Pause immediately while queued -> double Resume -> exactly one coordinator, all cases run."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner BD")
    ws_id = base.post("/api/v1/workspaces", json={"name": "WS BD"}, headers=headers).json()["id"]
    ds_id = _create_dataset(base, headers, 2, "Immediate")

    exec_counts: dict[str, int] = {}

    class SimpleOrch:
        async def ainvoke(self, state):
            k = f"{state['strategy']}:{state['query']}"
            exec_counts[k] = exec_counts.get(k, 0) + 1
            return {"answer": "ok", "retrieved_chunks": []}

    evaluator = RAGEvaluator(SimpleOrch(), retriever=None, metrics_evaluator=_StubMetrics())
    start = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}&dataset_id={ds_id}",
        json={"strategies": ["dense", "bm25"], "top_k": 2},
        headers=headers,
    )
    assert start.status_code == 202
    run_id = start.json()["benchmark_id"]

    # TEST B: Pause immediately while queued (0 cases run)
    paused = base.post(f"/api/v1/evaluation/runs/{run_id}/pause", headers=headers)
    assert paused.status_code == 200
    assert paused.json()["status"] == "paused"
    assert claim_next_run("w-none") is None

    # TEST D: Send Resume twice back-to-back -> first 202, second 409 Conflict
    r1 = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    r2 = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    assert r1.status_code == 202
    assert r2.status_code == 409

    c1 = claim_next_run("worker-single")
    c2 = claim_next_run("worker-duplicate")
    assert c1 is not None and c1[0] == run_id
    assert c2 is None

    await asyncio.wait_for(_execute_evaluation_run(*c1, evaluator, "worker-single"), timeout=10.0)
    done = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert done["status"] == "completed"
    assert done["progress"]["completed_cases"] == 4
    assert len(exec_counts) == 4 and all(v == 1 for v in exec_counts.values())


@pytest.mark.asyncio
async def test_e_and_f_multi_strategy_interrupted_cases_recover_on_resume(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST E & TEST F: Multi-strategy partial checkpoint (bm25 0/3) + interrupted running cases recover cleanly on Resume."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner EF")
    ws_id = base.post("/api/v1/workspaces", json={"name": "WS EF"}, headers=headers).json()["id"]
    ds_id = _create_dataset(base, headers, 3, "MultiStrat")

    start = base.post(
        f"/api/v1/evaluation/benchmark?workspace_id={ws_id}&dataset_id={ds_id}",
        json={"strategies": ["dense", "bm25", "hybrid", "hybrid_rerank"], "top_k": 2},
        headers=headers,
    )
    run_id = start.json()["benchmark_id"]

    # Seed durable checkpoint: dense, hybrid, hybrid_rerank finished (9/12), bm25 still has running/cancelled interrupted cases (0/3)
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        now_dt = datetime.now(timezone.utc)
        detailed = []
        case_statuses = {}
        for strat in ("dense", "hybrid", "hybrid_rerank"):
            for i in range(3):
                sid = f"case-{i:02d}"
                key = f"{strat}:{sid}"
                detailed.append(
                    {
                        "sample_id": sid,
                        "question": f"Question {i:02d}?",
                        "ground_truth": f"Ground truth {i:02d}",
                        "generated_answer": "saved",
                        "retrieved_contexts": [],
                        "retrieval_strategy": strat,
                        "latency_ms": 10.0,
                        "faithfulness": 0.9,
                        "answer_relevance": 0.9,
                        "context_precision": 0.9,
                        "context_recall": 0.9,
                        "semantic_similarity": 0.9,
                        "metric_details": [],
                    }
                )
                case_statuses[key] = {"status": "completed", "completed_at": now_dt.isoformat()}
                c_row = db.get(EvaluationCaseRecord, f"{run_id}:{key}")
                assert c_row is not None
                c_row.status = "completed"
        # Leave bm25 in dirty interrupted state ("running", "cancelled", and stale "completed" with no result)
        dirty_states = ("running", "cancelled", "completed")
        for i, dirty in enumerate(dirty_states):
            key = f"bm25:case-{i:02d}"
            case_statuses[key] = {"status": dirty}
            c_row = db.get(EvaluationCaseRecord, f"{run_id}:{key}")
            assert c_row is not None
            c_row.status = dirty
        metrics = dict(row.metrics_json or {})
        metrics["detailed_results"] = detailed
        metrics["case_statuses"] = case_statuses
        row.metrics_json = metrics
        row.status = "paused"
        row.paused_at = now_dt
        db.commit()

    seen: list[str] = []

    class Bm25Orch:
        async def ainvoke(self, state):
            seen.append(f"{state['strategy']}:{state['query']}")
            return {"answer": "recovered bm25", "retrieved_chunks": []}

    evaluator = RAGEvaluator(Bm25Orch(), retriever=None, metrics_evaluator=_StubMetrics())
    resumed = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    assert resumed.status_code == 202

    claimed = claim_next_run("worker-ef")
    assert claimed is not None and claimed[0] == run_id
    await asyncio.wait_for(_execute_evaluation_run(*claimed, evaluator, "worker-ef"), timeout=10.0)

    done = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert done["status"] == "completed"
    assert done["progress"]["completed_cases"] == 12
    assert len(done["detailed_results"]) == 12
    # Strictly only the 3 bm25 cases ran; already completed 9 cases across dense/hybrid/hybrid_rerank did not re-run
    assert len(seen) == 3
    assert all(item.startswith("bm25:") for item in seen)
    assert all(s["completed_cases"] == 3 and s["status"] == "completed" for s in done["strategy_summaries"])


def test_g_resume_with_zero_pending_cases_completes_without_worker(
    client: TestClient,
) -> None:
    """TEST G: Resume when 0 pending cases remain transitions directly to COMPLETED without spawning/queuing workers."""
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner G")
    ds_id = _create_dataset(base, headers, 2, "DoneAlready")

    start = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    )
    run_id = start.json()["benchmark_id"]

    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        now_dt = datetime.now(timezone.utc)
        metrics = dict(row.metrics_json or {})
        metrics["detailed_results"] = [
            {
                "sample_id": f"case-{i:02d}",
                "question": f"Question {i:02d}?",
                "ground_truth": f"Ground truth {i:02d}",
                "generated_answer": "complete",
                "retrieved_contexts": [],
                "retrieval_strategy": "dense",
                "latency_ms": 12.0,
                "faithfulness": 0.95,
                "answer_relevance": 0.94,
                "context_precision": 0.93,
                "context_recall": 0.92,
                "semantic_similarity": 0.91,
                "metric_details": [],
            }
            for i in range(2)
        ]
        metrics["case_statuses"] = {
            f"dense:case-{i:02d}": {"status": "completed", "completed_at": now_dt.isoformat()}
            for i in range(2)
        }
        row.metrics_json = metrics
        row.status = "paused"
        row.paused_at = now_dt
        db.commit()

    resumed = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    assert resumed.status_code == 202
    body = resumed.json()
    assert body["status"] == "completed"
    assert body["progress"]["completed_cases"] == 2
    assert body["last_transition_source"] == "COMPLETION"
    assert claim_next_run("unneeded-worker") is None


@pytest.mark.asyncio
async def test_h_forced_case_failure_does_not_hang_and_retries_on_resume(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST H: Forced case failure is recorded, remaining cases finish cleanly, and Resume retries the failed case."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner H")
    ds_id = _create_dataset(base, headers, 3, "ForcedFail")

    fail_first = {"active": True}

    class FlakyOrch:
        async def ainvoke(self, state):
            if fail_first["active"] and state["query"] == "Question 01?":
                raise RuntimeError("Simulated hard error on case-01")
            return {"answer": "ok", "retrieved_chunks": []}

    evaluator = RAGEvaluator(FlakyOrch(), retriever=None, metrics_evaluator=_StubMetrics())
    start = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    )
    run_id = start.json()["benchmark_id"]

    c1 = claim_next_run("worker-h1")
    assert c1 is not None
    await asyncio.wait_for(_execute_evaluation_run(*c1, evaluator, "worker-h1"), timeout=10.0)

    partial = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert partial["status"] == "partially_completed"
    assert partial["progress"]["completed_cases"] == 2
    assert partial["progress"]["failed_cases"] == 1
    assert partial["progress"]["running_cases"] == 0

    # Fix failure and Resume -> retries ONLY case-01 and finishes 3/3 completed
    fail_first["active"] = False
    resumed = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    assert resumed.status_code == 202
    c2 = claim_next_run("worker-h2")
    assert c2 is not None
    await asyncio.wait_for(_execute_evaluation_run(*c2, evaluator, "worker-h2"), timeout=10.0)

    done = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert done["status"] == "completed"
    assert done["progress"]["completed_cases"] == 3
    assert done["progress"]["failed_cases"] == 0


@pytest.mark.asyncio
async def test_i_resume_beats_stale_pause_event_race_and_runs_to_completion(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST I: Resuming even with stale in-memory pause state completes without automatically pausing again."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner I")
    ds_id = _create_dataset(base, headers, 4, "NoAutoPause")

    first_done = asyncio.Event()
    proceed_second = asyncio.Event()

    class PausedOrch:
        async def ainvoke(self, state):
            if state["query"] == "Question 01?":
                first_done.set()
                await asyncio.wait_for(proceed_second.wait(), timeout=5.0)
            return {"answer": "done", "retrieved_chunks": []}

    evaluator = RAGEvaluator(PausedOrch(), retriever=None, metrics_evaluator=_StubMetrics())
    start = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    )
    run_id = start.json()["benchmark_id"]

    c1 = claim_next_run("worker-i1")
    assert c1 is not None
    t1 = asyncio.create_task(_execute_evaluation_run(*c1, evaluator, "worker-i1"))
    await asyncio.wait_for(first_done.wait(), timeout=5.0)
    base.post(f"/api/v1/evaluation/runs/{run_id}/pause", headers=headers)
    proceed_second.set()
    await asyncio.wait_for(t1, timeout=5.0)

    # Simulate stale pause_requested & stale subscriber left over in run_control before Resume
    q = run_control.subscribe(run_id)
    run_control.request_pause(run_id, epoch=1)
    try:
        resumed = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
        assert resumed.status_code == 202
        new_epoch = resumed.json()["lifecycle_epoch"]
        assert new_epoch == 2

        # Late stale-epoch pause request MUST be ignored
        assert run_control.request_pause(run_id, epoch=1) is False

        c2 = claim_next_run("worker-i2")
        assert c2 is not None
        await asyncio.wait_for(_execute_evaluation_run(*c2, evaluator, "worker-i2"), timeout=10.0)
    finally:
        run_control.unsubscribe(run_id, q)

    done = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert done["status"] == "completed"
    assert done["progress"]["completed_cases"] == 4

    with SessionLocal() as db:
        sources = [
            t.trigger_source
            for t in db.query(EvaluationTransitionRecord)
            .filter(EvaluationTransitionRecord.evaluation_run_id == run_id)
            .order_by(EvaluationTransitionRecord.created_at.asc())
            .all()
        ]
    assert "USER_PAUSE" in sources
    assert "USER_RESUME" in sources
    assert sources[-1] == "COMPLETION"


@pytest.mark.asyncio
async def test_j_and_n_worker_interruption_requeues_instead_of_faking_user_pause(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST J & TEST N: Unexpected task cancellation / worker restart requeues to 'queued' via SYSTEM_RECOVERY (never PAUSED) and resumes to completion."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner JN")
    ds_id = _create_dataset(base, headers, 3, "Restart")

    case2_started = asyncio.Event()
    hang_case2 = asyncio.Event()

    class InterruptibleOrch:
        def __init__(self) -> None:
            self.fail_once = True

        async def ainvoke(self, state):
            if self.fail_once and state["query"] == "Question 01?":
                case2_started.set()
                await hang_case2.wait()
            return {"answer": "ok", "retrieved_chunks": []}

    orch = InterruptibleOrch()
    evaluator = RAGEvaluator(orch, retriever=None, metrics_evaluator=_StubMetrics())
    start = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    )
    run_id = start.json()["benchmark_id"]

    c1 = claim_next_run("worker-restart-1")
    assert c1 is not None
    task = asyncio.create_task(_execute_evaluation_run(*c1, evaluator, "worker-restart-1"))
    await asyncio.wait_for(case2_started.wait(), timeout=5.0)

    # Simulate container/process restart cancelling the worker task WITHOUT user pause/cancel
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    mid = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert mid["status"] == "queued"
    assert mid["last_transition_source"] == "SYSTEM_RECOVERY"
    assert mid["progress"]["completed_cases"] == 1
    assert mid["progress"]["pending_cases"] == 2
    assert mid["progress"]["cancelled_cases"] == 0

    # Next worker starts after restart and finishes remaining 2 cases cleanly
    orch.fail_once = False
    c2 = claim_next_run("worker-restart-2")
    assert c2 is not None and c2[0] == run_id
    await asyncio.wait_for(_execute_evaluation_run(*c2, evaluator, "worker-restart-2"), timeout=10.0)

    done = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert done["status"] == "completed"
    assert done["progress"]["completed_cases"] == 3


def test_k_stale_reaper_never_corrupts_healthy_worker_or_marks_paused(
    client: TestClient,
) -> None:
    """TEST K: Healthy worker with fresh heartbeat is untouched by recover_stale_runs; expired worker becomes WORKER_LOST queued (not USER_PAUSE)."""
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner K")
    ds_id = _create_dataset(base, headers, 2, "Heartbeat")
    run_id = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    ).json()["benchmark_id"]

    claimed = claim_next_run("healthy-worker")
    assert claimed is not None

    now = datetime.now(timezone.utc)
    # 1. Fresh heartbeat (5s ago) -> recover_stale_runs must leave healthy worker completely untouched
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        row.heartbeat_at = now - timedelta(seconds=5)
        db.commit()

    assert recover_stale_runs(now) == 0
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None and row.status == "running" and row.worker_id == "healthy-worker"

    # 2. Simulate dead worker (heartbeat 3 minutes ago) -> WORKER_LOST requeues to queued, never fake PAUSED
    assert recover_stale_runs(now + timedelta(minutes=3)) == 1
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        assert row.status == "queued"
        assert row.worker_id is None
        assert row.last_transition_source == "WORKER_LOST"

    # Cancel test run so it does not leave a queued job in shared test DB for subsequent tests
    assert base.post(f"/api/v1/evaluation/runs/{run_id}/cancel", headers=headers).status_code == 200


def test_l_pause_on_unclaimed_resuming_run_is_atomic_and_does_not_hang_in_pausing(
    client: TestClient,
) -> None:
    """TEST L: Clicking Pause while run is 'resuming' (unclaimed) settles atomically to 'paused' without hanging in 'pausing'."""
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner L")
    ds_id = _create_dataset(base, headers, 2, "PauseResuming")
    run_id = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    ).json()["benchmark_id"]

    assert base.post(f"/api/v1/evaluation/runs/{run_id}/pause", headers=headers).json()["status"] == "paused"
    assert base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers).json()["status"] == "resuming"

    # User changes mind and pauses before worker claims -> settles cleanly to 'paused'
    p2 = base.post(f"/api/v1/evaluation/runs/{run_id}/pause", headers=headers)
    assert p2.status_code == 200
    assert p2.json()["status"] == "paused"
    assert claim_next_run("should-not-claim") is None


@pytest.mark.asyncio
async def test_m_worker_exception_logs_worker_failure_without_user_pause(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST M: Unhandled worker crash logs WORKER_FAILURE with exception_details, preserves completed cases, and never silently marks PAUSED."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner M")
    ds_id = _create_dataset(base, headers, 2, "WorkerCrash")

    start = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": ["dense"], "top_k": 2},
        headers=headers,
    )
    run_id = start.json()["benchmark_id"]

    class CrashingEvaluator:
        async def run_benchmark(self, *_args, **_kwargs):
            raise RuntimeError("Fatal worker dependency failure")

    c1 = claim_next_run("worker-crash")
    assert c1 is not None
    await asyncio.wait_for(
        _execute_evaluation_run(*c1, CrashingEvaluator(), "worker-crash"),  # type: ignore[arg-type]
        timeout=5.0,
    )

    failed_view = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert failed_view["status"] == "failed"
    assert failed_view["last_transition_source"] == "WORKER_FAILURE"

    with SessionLocal() as db:
        tr = (
            db.query(EvaluationTransitionRecord)
            .filter(
                EvaluationTransitionRecord.evaluation_run_id == run_id,
                EvaluationTransitionRecord.new_status == "failed",
            )
            .first()
        )
        assert tr is not None
        assert tr.trigger_source == "WORKER_FAILURE"
        assert tr.exception_details and "Fatal worker dependency failure" in tr.exception_details


@pytest.mark.asyncio
async def test_n_worker_syncs_bm25_and_resumes_unfinished_bm25_strategy_to_completion(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST N: Multi-process worker with empty BM25Index hydrates workspace DB chunks and completes paused/resumed BM25 cases."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    uid, headers = register_and_login(base, name="Owner BM25 Sync")

    with SessionLocal() as db:
        ws = db.query(Workspace).filter(Workspace.owner_id == uid).first()
        ws_id = ws.id if ws else f"ws-bm25-{uuid4().hex[:8]}"
        if not ws:
            db.add(Workspace(id=ws_id, owner_id=uid, name="BM25 Sync Workspace"))
            db.flush()
        doc_id = f"doc-bm25-{uuid4().hex[:8]}"
        deleted_doc_id = f"doc-bm25-del-{uuid4().hex[:8]}"
        chunk_id = f"chunk-bm25-{uuid4().hex[:8]}"
        doc = DocumentRecord(
            id=doc_id,
            owner_id=uid,
            workspace_id=ws_id,
            filename="bm25_handbook.pdf",
            file_type="pdf",
            sha256_hash="abc123",
            status="completed",
            chunk_count=1,
            embedding_status="completed",
            is_deleted=False,
        )
        deleted_doc = DocumentRecord(
            id=deleted_doc_id,
            owner_id=uid,
            workspace_id=ws_id,
            filename="old.pdf",
            file_type="pdf",
            sha256_hash="def456",
            status="completed",
            chunk_count=1,
            embedding_status="completed",
            is_deleted=True,
        )
        db.add_all([doc, deleted_doc])
        db.flush()
        db.add(
            DocumentChunkRecord(
                id=chunk_id,
                document_id=doc_id,
                owner_id=uid,
                workspace_id=ws_id,
                chunk_index=0,
                page_number=1,
                text="Question handbook: Ragvion benchmark case retention window is 180 days.",
                char_count=71,
                metadata_json={"filename": "bm25_handbook.pdf"},
            )
        )
        db.commit()

    ds_id = _create_dataset(base, headers, 3, "BM25SyncDataset")
    run_id = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}&workspace_id={ws_id}",
        json={"strategies": ["dense", "bm25"], "top_k": 2},
        headers=headers,
    ).json()["benchmark_id"]

    # Seed dense: 3/3 completed and bm25: 0/3 failed (simulating pre-fix 60/80 stuck on BM25)
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        state = dict(row.metrics_json or {})
        statuses = dict(state.get("case_statuses") or {})
        dense_results = []
        failed_list = []
        for idx, sample in enumerate(state.get("samples_snapshot") or []):
            sid = sample["id"]
            dense_key = f"dense:{sid}"
            bm25_key = f"bm25:{sid}"
            statuses[dense_key] = {**(statuses.get(dense_key) or {}), "status": "completed", "stage": "Completed"}
            statuses[bm25_key] = {**(statuses.get(bm25_key) or {}), "status": "failed", "error": "TypeError", "stage": "Failed"}
            failed_list.append({"case_id": sid, "strategy": "bm25", "error": "TypeError"})
            dense_results.append(
                {
                    "sample_id": sid,
                    "question": sample["question"],
                    "ground_truth": sample["ground_truth"],
                    "generated_answer": "Dense answer [Source 1]",
                    "retrieved_contexts": ["Dense context"],
                    "retrieval_strategy": "dense",
                    "latency_ms": 100.0 + idx,
                    "faithfulness": 0.9,
                    "answer_relevance": 0.9,
                    "context_precision": 0.9,
                    "context_recall": 0.9,
                    "semantic_similarity": 0.9,
                    "passed": True,
                }
            )
        state["detailed_results"] = dense_results
        state["failed_cases"] = failed_list
        state["case_statuses"] = statuses
        row.metrics_json = state
        db.commit()

    # Pause then resume -> must recover unfinished/failed BM25 cases using DB-hydrated BM25Index
    pause_res = base.post(f"/api/v1/evaluation/runs/{run_id}/pause", headers=headers)
    assert pause_res.status_code == 200

    empty_bm25 = BM25Index()
    seen_bm25_counts: list[int] = []
    seen_strategies: list[str] = []

    class _SyncRetriever:
        def __init__(self, bm25_index: BM25Index) -> None:
            self.bm25_index = bm25_index

    class _SyncOrchestrator:
        def __init__(self, bm25_index: BM25Index) -> None:
            self.bm25_index = bm25_index

        async def ainvoke(self, graph_input):
            seen_strategies.append(graph_input["strategy"])
            hits = self.bm25_index.search(
                query=graph_input["query"],
                top_k=graph_input.get("top_k", 2),
                user_id=graph_input["user_id"],
                workspace_id=graph_input.get("workspace_id"),
            )
            seen_bm25_counts.append(len(hits))
            return {
                "answer": "Answer [Source 1]",
                "retrieved_chunks": hits
                or [
                    RetrievedChunk(
                        chunk_id="fallback",
                        document_id=doc_id,
                        text="fallback",
                        score=0.5,
                        filename="bm25_handbook.pdf",
                        chunk_index=0,
                        retrieval_method="bm25",
                    )
                ],
                "guardrail_report": SimpleNamespace(response_mode="document_grounded"),
            }

    assert base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers).status_code == 202
    claimed = claim_next_run("worker-bm25-hydrate")
    assert claimed is not None

    evaluator = RAGEvaluator(
        orchestrator=_SyncOrchestrator(empty_bm25),  # type: ignore[arg-type]
        retriever=_SyncRetriever(empty_bm25),  # type: ignore[arg-type]
        metrics_evaluator=_StubMetrics(),  # type: ignore[arg-type]
    )
    assert empty_bm25.count() == 0
    await asyncio.wait_for(_execute_evaluation_run(*claimed, evaluator, "worker-bm25-hydrate"), timeout=15.0)

    final_view = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert final_view["status"] == "completed"
    assert final_view["progress"]["completed_cases"] == 6
    assert final_view["progress"]["strategy_progress"]["bm25"]["completed"] == 3
    assert set(seen_strategies) == {"bm25"}
    assert len(seen_bm25_counts) == 3
    assert empty_bm25.count() >= 1
    assert all(c >= 1 for c in seen_bm25_counts)

    # Purging soft-deleted doc chunks leaves live chunks intact
    with SessionLocal() as db:
        db.query(DocumentRecord).filter(DocumentRecord.id == doc_id).update({"is_deleted": True})
        db.commit()
        remaining = sync_bm25_index_from_db(db, empty_bm25, owner_id=uid, workspace_id=ws_id)
        assert remaining == 0


@pytest.mark.asyncio
async def test_o_44_of_80_checkpoint_with_failed_and_running_cases_resumes_cleanly_to_80(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST O: 80-case run stopped at 44 completed + 3 failed + 3 stale running + 30 pending resumes to 80/80 without re-running completed cases."""
    _patch_eval_settings(monkeypatch)
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Owner 44 Checkpoint")
    ds_id = _create_dataset(base, headers, 20, "FortyFourCheckpoint")
    strategies = ["dense", "bm25", "hybrid", "hybrid_rerank"]

    run_id = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_id}",
        json={"strategies": strategies, "top_k": 2},
        headers=headers,
    ).json()["benchmark_id"]

    # Seed 44 completed, 3 failed, 3 stale running (in BOTH JSON & EvaluationCaseRecord), 30 pending
    with SessionLocal() as db:
        row = db.get(EvaluationRunRecord, run_id)
        assert row is not None
        state = dict(row.metrics_json or {})
        statuses = dict(state.get("case_statuses") or {})
        detailed = []
        failed_list = []
        existing_cases = {
            f"{c.strategy_id}:{c.sample_id}": c
            for c in db.query(EvaluationCaseRecord).filter(EvaluationCaseRecord.evaluation_run_id == run_id).all()
        }
        idx = 0
        for strat in strategies:
            for sample in state.get("samples_snapshot") or []:
                sid = sample["id"]
                ck = f"{strat}:{sid}"
                case_rec = existing_cases.get(ck)
                if idx < 44:
                    statuses[ck] = {"status": "completed", "stage": "Completed"}
                    detailed.append(
                        {
                            "sample_id": sid,
                            "question": sample["question"],
                            "ground_truth": sample["ground_truth"],
                            "generated_answer": "Checkpoint answer [Source 1]",
                            "retrieved_contexts": ["Ctx"],
                            "retrieval_strategy": strat,
                            "latency_ms": 50.0,
                            "faithfulness": 0.9,
                            "answer_relevance": 0.9,
                            "context_precision": 0.9,
                            "context_recall": 0.9,
                            "semantic_similarity": 0.9,
                            "passed": True,
                        }
                    )
                    if case_rec is not None:
                        case_rec.status = "completed"
                    else:
                        db.add(
                            EvaluationCaseRecord(
                                id=f"{run_id}:{ck}",
                                evaluation_run_id=run_id,
                                strategy_id=strat,
                                sample_id=sid,
                                status="completed",
                            )
                        )
                elif idx < 47:
                    statuses[ck] = {"status": "failed", "error": "Transient error", "stage": "Failed"}
                    failed_list.append({"case_id": sid, "strategy": strat, "error": "Transient error"})
                    if case_rec is not None:
                        case_rec.status = "failed"
                        case_rec.error_details = "Transient error"
                    else:
                        db.add(
                            EvaluationCaseRecord(
                                id=f"{run_id}:{ck}",
                                evaluation_run_id=run_id,
                                strategy_id=strat,
                                sample_id=sid,
                                status="failed",
                                error_details="Transient error",
                            )
                        )
                elif idx < 50:
                    statuses[ck] = {"status": "running", "stage": "Orphaned worker"}
                    if case_rec is not None:
                        case_rec.status = "running"
                        case_rec.worker_id = "dead-worker"
                    else:
                        db.add(
                            EvaluationCaseRecord(
                                id=f"{run_id}:{ck}",
                                evaluation_run_id=run_id,
                                strategy_id=strat,
                                sample_id=sid,
                                status="running",
                                worker_id="dead-worker",
                            )
                        )
                idx += 1

        state["detailed_results"] = detailed
        state["failed_cases"] = failed_list
        state["case_statuses"] = statuses
        row.metrics_json = state
        row.status = "paused"
        row.paused_at = datetime.now(timezone.utc)
        db.commit()

    # Check exact initial checkpoint: 44/80 -> 55.0%
    pre_view = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert pre_view["progress"]["completed_cases"] == 44
    assert pre_view["progress"]["failed_cases"] == 3
    assert pre_view["progress"]["progress_percentage"] == 55.0
    assert pre_view["lifecycle_state"] == "PAUSED"

    executed_keys: list[str] = []

    class _Resume44Orchestrator:
        async def ainvoke(self, graph_input):
            sid = graph_input["conversation_id"].split("-")[-1]
            strat = graph_input["strategy"]
            executed_keys.append(f"{strat}:{sid}")
            return {"answer": "Resumed answer [Source 1]", "retrieved_chunks": []}

    resume_res = base.post(f"/api/v1/evaluation/runs/{run_id}/resume", headers=headers)
    assert resume_res.status_code == 202
    assert resume_res.json()["status"] == "resuming"
    assert resume_res.json()["lifecycle_state"] == "RESUME_REQUESTED"

    claimed = claim_next_run("worker-resume-44")
    assert claimed is not None

    evaluator = RAGEvaluator(_Resume44Orchestrator(), retriever=None, metrics_evaluator=_StubMetrics())
    await asyncio.wait_for(_execute_evaluation_run(*claimed, evaluator, "worker-resume-44"), timeout=25.0)

    post_view = base.get(f"/api/v1/evaluation/runs/{run_id}", headers=headers).json()
    assert post_view["status"] == "completed"
    assert post_view["lifecycle_state"] == "COMPLETED"
    assert post_view["progress"]["completed_cases"] == 80
    assert post_view["progress"]["failed_cases"] == 0
    assert post_view["progress"]["pending_cases"] == 0
    assert post_view["progress"]["progress_percentage"] == 100.0
    # Only the 36 non-completed cases should have executed (3 failed + 3 stale running + 30 pending)
    assert len(executed_keys) == 36


@pytest.mark.asyncio
async def test_p_rate_limit_never_auto_pauses_and_multi_tenant_workspace_isolation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TEST P: Temporary rate limits never auto-pause to PAUSED, and multi-tenant workspaces remain strictly isolated."""
    _patch_eval_settings(monkeypatch, EVALUATION_RATE_LIMIT_RETRIES=1)
    base = TestClient(client.app)

    uid_a, headers_a = register_and_login(base, name="Tenant Alpha")
    ws_a1 = base.post("/api/v1/workspaces", json={"name": "Alpha WS1"}, headers=headers_a).json()["id"]
    ws_a2 = base.post("/api/v1/workspaces", json={"name": "Alpha WS2"}, headers=headers_a).json()["id"]

    uid_b, headers_b = register_and_login(base, name="Tenant Beta")
    ws_b1 = base.post("/api/v1/workspaces", json={"name": "Beta WS1"}, headers=headers_b).json()["id"]

    ds_a = _create_dataset(base, headers_a, 3, "AlphaDS")
    ds_b = _create_dataset(base, headers_b, 2, "BetaDS")

    run_a = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_a}&workspace_id={ws_a1}",
        json={"strategies": ["dense"], "top_k": 1},
        headers=headers_a,
    ).json()["benchmark_id"]

    # Cross-tenant & cross-workspace access checks
    assert base.get(f"/api/v1/evaluation/runs/{run_a}", headers=headers_b).status_code == 404
    assert base.post(f"/api/v1/evaluation/runs/{run_a}/pause", headers=headers_b).status_code == 404
    assert base.post(f"/api/v1/evaluation/runs/{run_a}/resume", headers=headers_b).status_code == 404
    assert base.post(f"/api/v1/evaluation/runs/{run_a}/cancel", headers=headers_b).status_code == 404
    assert base.get(f"/api/v1/evaluation/runs/{run_a}?workspace_id={ws_a2}", headers=headers_a).status_code == 404

    # list_evaluation_runs?workspace_id filters cleanly
    assert any(r["id"] == run_a for r in base.get(f"/api/v1/evaluation/runs?workspace_id={ws_a1}", headers=headers_a).json())
    assert not any(r["id"] == run_a for r in base.get(f"/api/v1/evaluation/runs?workspace_id={ws_a2}", headers=headers_a).json())
    assert not any(r["id"] == run_a for r in base.get("/api/v1/evaluation/runs", headers=headers_b).json())

    # Rate limit failure on case-00 in Tenant A must NOT pause remaining cases or set status=paused
    seen_tenants: list[tuple[str, str | None]] = []

    class _TenantOrchestrator:
        async def ainvoke(self, graph_input):
            seen_tenants.append((graph_input["user_id"], graph_input.get("workspace_id")))
            if graph_input["user_id"] == uid_a and graph_input["query"] == "Question 00?":
                raise RuntimeError("429 Too Many Requests rate limit")
            return {"answer": "Grounded answer", "retrieved_chunks": []}

    c_a = claim_next_run("worker-alpha")
    assert c_a is not None and c_a[0] == run_a and c_a[1] == uid_a and c_a[2] == ws_a1
    ev_a = RAGEvaluator(_TenantOrchestrator(), retriever=None, metrics_evaluator=_StubMetrics())
    await asyncio.wait_for(_execute_evaluation_run(*c_a, ev_a, "worker-alpha"), timeout=15.0)

    view_a = base.get(f"/api/v1/evaluation/runs/{run_a}?workspace_id={ws_a1}", headers=headers_a).json()
    assert view_a["status"] == "partially_completed"
    assert view_a["status"] != "paused"
    assert view_a["last_transition_source"] != "AUTOMATIC_PAUSE"
    assert view_a["progress"]["completed_cases"] == 2
    assert view_a["progress"]["failed_cases"] == 1
    assert view_a["progress"]["pending_cases"] == 0

    # Tenant B runs independently in parallel workspace
    run_b = base.post(
        f"/api/v1/evaluation/benchmark?dataset_id={ds_b}&workspace_id={ws_b1}",
        json={"strategies": ["dense"], "top_k": 1},
        headers=headers_b,
    ).json()["benchmark_id"]
    c_b = claim_next_run("worker-beta")
    assert c_b is not None and c_b[0] == run_b and c_b[1] == uid_b and c_b[2] == ws_b1
    await asyncio.wait_for(_execute_evaluation_run(*c_b, ev_a, "worker-beta"), timeout=15.0)

    view_b = base.get(f"/api/v1/evaluation/runs/{run_b}?workspace_id={ws_b1}", headers=headers_b).json()
    assert view_b["status"] == "completed"
    assert view_b["progress"]["completed_cases"] == 2
    assert any(u == uid_a and w == ws_a1 for u, w in seen_tenants)
    assert any(u == uid_b and w == ws_b1 for u, w in seen_tenants)
    assert not any(u == uid_a and w == ws_b1 for u, w in seen_tenants)
