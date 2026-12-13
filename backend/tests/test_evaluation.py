"""Unit and Integration Tests for RAGAS Evaluation and Benchmarking (Milestone 6).

Verifies:
1. Golden dataset loading, filtering, and schema integrity.
2. Individual RAGAS metric scorers (Faithfulness, Answer Relevance, Context Precision,
   Context Recall, Semantic Similarity).
3. Metric behavior on grounded vs. hallucinated vs. off-topic answers.
4. API endpoint `GET /api/v1/evaluation/dataset`.
5. API endpoint `POST /api/v1/evaluation/score`.
6. End-to-end automated benchmark execution `POST /api/v1/evaluation/benchmark` across strategies.
"""

import pytest
import asyncio
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4
from fastapi.testclient import TestClient

from app.core.errors import LLMInferenceError
from app.evaluation.dataset import get_golden_samples
from app.evaluation.metrics import RAGMetricsEvaluator
from app.evaluation.evaluator import RAGEvaluator
from app.api.v1.evaluation import _execute_evaluation_run
from app.worker import claim_next_run, recover_stale_runs
from app.db.database import SessionLocal
from app.db.models import EvaluationRunRecord, User
import app.evaluation.evaluator as evaluator_module
from app.retrieval.hybrid import HybridRetriever
from app.api.deps import get_rag_evaluator
from app.api.deps import get_metrics_evaluator
from app.main import create_app
from app.schemas.evaluation import BenchmarkRunRequest, GoldenSample, MetricScore


@pytest.fixture
def test_client() -> TestClient:
    from tests.helpers import register_and_login

    app = create_app()
    @asynccontextmanager
    async def no_model_startup(_app):
        yield

    app.router.lifespan_context = no_model_startup

    class TestMetrics:
        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    app.dependency_overrides[get_metrics_evaluator] = TestMetrics
    with TestClient(app) as client:
        _, headers = register_and_login(client)
        client.headers.update(headers)
        yield client


@pytest.fixture
def metrics_evaluator() -> RAGMetricsEvaluator:
    return RAGMetricsEvaluator()


def test_golden_dataset_structure() -> None:
    """Verify golden dataset contains curated test cases."""
    samples = get_golden_samples()
    assert len(samples) >= 5

    sample_ids = [s.id for s in samples]
    assert "eval-rag-001" in sample_ids
    assert "eval-astro-001" in sample_ids

    # Verify domain filter
    astro_samples = get_golden_samples(["eval-astro-001", "eval-astro-002"])
    assert len(astro_samples) == 2
    assert all(s.domain == "astronomy" for s in astro_samples)


@pytest.mark.asyncio
async def test_benchmark_runs_independent_samples_concurrently_without_zero_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: SimpleNamespace(
        EVALUATION_MAX_CONCURRENCY=2,
        EVALUATION_CASE_TIMEOUT_SECONDS=180,
        EVALUATION_HEARTBEAT_INTERVAL_SECONDS=10,
    ))
    class FakeOrchestrator:
        active = 0
        max_active = 0
        states = []

        async def ainvoke(self, state):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.states.append(state)
            await asyncio.sleep(0.01)
            self.active -= 1
            return {"answer": "reference answer", "retrieved_chunks": []}

    class FakeMetrics:
        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    orchestrator = FakeOrchestrator()
    evaluator = RAGEvaluator(orchestrator, retriever=None, metrics_evaluator=FakeMetrics())
    samples = [
        GoldenSample(id=f"sample-{i}", question=f"Question {i}?", ground_truth="reference answer")
        for i in range(3)
    ]

    report = await evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense", "bm25"], top_k=1),
        custom_samples=samples,
    )

    assert orchestrator.max_active > 1
    assert all(state["force_rag"] for state in orchestrator.states)
    assert all(state["skip_follow_up_generation"] for state in orchestrator.states)
    assert len(report.detailed_results) == 6
    assert all(result.faithfulness == 0.8 for result in report.detailed_results)

    class FailingOrchestrator:
        async def ainvoke(self, _state):
            raise RuntimeError("pipeline failed")

    failing_evaluator = RAGEvaluator(FailingOrchestrator(), retriever=None, metrics_evaluator=FakeMetrics())
    failed_report = await failing_evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense"], top_k=1),
        custom_samples=samples[:1],
    )
    assert failed_report.status == "failed"
    assert failed_report.failed_cases[0]["case_id"] == "sample-0"


@pytest.mark.asyncio
async def test_nemotron_benchmark_uses_provider_specific_concurrency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: SimpleNamespace(
        EVALUATION_MAX_CONCURRENCY=1,
        NVIDIA_EVALUATION_MAX_CONCURRENCY=2,
        EVALUATION_CASE_TIMEOUT_SECONDS=180,
        EVALUATION_HEARTBEAT_INTERVAL_SECONDS=10,
    ))

    class NemotronClient:
        provider_name = "nvidia"

    class FakeOrchestrator:
        active = 0
        max_active = 0
        states = []

        async def ainvoke(self, state):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.states.append(state)
            await asyncio.sleep(0.01)
            self.active -= 1
            return {"answer": "reference answer", "retrieved_chunks": []}

    class FakeMetrics:
        llm = NemotronClient()

        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    orchestrator = FakeOrchestrator()
    evaluator = RAGEvaluator(orchestrator, retriever=None, metrics_evaluator=FakeMetrics())
    samples = [
        GoldenSample(id=f"sample-{i}", question=f"Question {i}?", ground_truth="reference answer")
        for i in range(3)
    ]

    report = await evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense"], top_k=1),
        custom_samples=samples,
    )

    assert report.status == "completed"
    assert orchestrator.max_active == 2
    assert all(state["generation_llm"] is evaluator.generation_llm for state in orchestrator.states)


@pytest.mark.asyncio
async def test_benchmark_resume_retries_only_failed_cases() -> None:
    class FlakyOrchestrator:
        calls = {"sample-0": 0, "sample-1": 0}

        async def ainvoke(self, state):
            sample_id = "sample-0" if state["query"] == "Question 0?" else "sample-1"
            self.calls[sample_id] += 1
            if sample_id == "sample-0" and self.calls[sample_id] == 1:
                raise RuntimeError("temporary failure")
            return {"answer": "reference answer", "retrieved_chunks": []}

    class FakeMetrics:
        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    orchestrator = FlakyOrchestrator()
    evaluator = RAGEvaluator(orchestrator, retriever=None, metrics_evaluator=FakeMetrics())
    samples = [
        GoldenSample(id=f"sample-{i}", question=f"Question {i}?", ground_truth="reference answer")
        for i in range(2)
    ]
    request = BenchmarkRunRequest(strategies=["dense"], top_k=1, max_retries=0)
    first = await evaluator.run_benchmark(request, custom_samples=samples)
    assert first.status == "partially_completed"
    assert len(first.detailed_results) == 1
    assert first.failed_cases[0]["case_id"] == "sample-0"

    completed = {f"{result.retrieval_strategy}:{result.sample_id}": result for result in first.detailed_results}
    resumed = await evaluator.run_benchmark(request, custom_samples=samples, completed_results=completed)
    assert resumed.status == "completed"
    assert len(resumed.detailed_results) == 2
    assert orchestrator.calls == {"sample-0": 2, "sample-1": 1}


@pytest.mark.asyncio
async def test_benchmark_retries_rate_limited_cases_without_auto_pausing_remaining_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: SimpleNamespace(
        EVALUATION_MAX_CONCURRENCY=1,
        EVALUATION_CASE_TIMEOUT_SECONDS=180,
        EVALUATION_HEARTBEAT_INTERVAL_SECONDS=10,
        EVALUATION_CASE_MAX_RETRIES=0,
        EVALUATION_RATE_LIMIT_RETRIES=1,
        APP_ENV="testing",
    ))

    class RateLimitedOrchestrator:
        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        async def ainvoke(self, state):
            q = state["query"]
            self.calls[q] = self.calls.get(q, 0) + 1
            if q == "Question 0?" and self.calls[q] == 1:
                raise LLMInferenceError("Groq API rate limit reached temporarily.")
            if q == "Question 1?":
                raise LLMInferenceError("Groq API rate limit reached temporarily.")
            return {"answer": "Recovered grounded answer", "retrieved_chunks": []}

    class FakeMetrics:
        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.9, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.9, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.9, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.9, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.9, passed=True)

    orchestrator = RateLimitedOrchestrator()
    evaluator = RAGEvaluator(orchestrator, retriever=None, metrics_evaluator=FakeMetrics())
    samples = [
        GoldenSample(id=f"sample-{i}", question=f"Question {i}?", ground_truth="reference answer")
        for i in range(3)
    ]

    report = await evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense"], top_k=1),
        custom_samples=samples,
    )

    assert orchestrator.calls == {"Question 0?": 2, "Question 1?": 2, "Question 2?": 1}
    assert report.status == "partially_completed"
    assert report.lifecycle_state == "FAILED"
    assert report.progress["pending"] == 0
    assert report.progress["completed"] == 2
    assert report.progress["failed"] == 1
    assert len(report.failed_cases) == 1
    assert "paused" not in report.failed_cases[0]["error"].lower()


@pytest.mark.asyncio
async def test_benchmark_routes_generation_and_judging_to_nemotron(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: SimpleNamespace(
        EVALUATION_MAX_CONCURRENCY=1,
        EVALUATION_CASE_TIMEOUT_SECONDS=180,
        EVALUATION_HEARTBEAT_INTERVAL_SECONDS=10,
    ))

    class FakeNemotron:
        provider_name = "nvidia"
        model = "nvidia/nemotron-3-ultra-550b-a55b"

    class FakeOrchestrator:
        input_state = None

        async def ainvoke(self, state):
            self.input_state = state
            return {"answer": "Nemotron generated answer", "retrieved_chunks": []}

    class FakeMetrics:
        llm = FakeNemotron()

        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    orchestrator = FakeOrchestrator()
    evaluator = RAGEvaluator(orchestrator, retriever=None, metrics_evaluator=FakeMetrics())
    stages = []

    async def on_case_update(_key, _status, _result, _error, stage):
        stages.append(stage)

    report = await evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense"], top_k=1),
        custom_samples=[GoldenSample(id="sample-0", question="Question?", ground_truth="Answer")],
        on_case_update=on_case_update,
    )

    assert orchestrator.input_state["generation_llm"] is evaluator.metrics.llm
    assert report.detailed_results[0].generated_answer == "Nemotron generated answer"
    assert any("with Nemotron" in stage for stage in stages)


def test_retriever_reuses_identical_query_embeddings_across_strategies() -> None:
    class CountingEmbedder:
        _model_name = "test-model-v1"
        calls = 0

        def embed_query(self, _query):
            self.calls += 1
            return [1.0, 0.0]

    embedder = CountingEmbedder()
    retriever = HybridRetriever(vector_store=None, embedder=embedder, bm25_index=None)
    assert retriever._embed_query_cached("same benchmark question") == [1.0, 0.0]
    assert retriever._embed_query_cached("same benchmark question") == [1.0, 0.0]
    assert embedder.calls == 1


@pytest.mark.asyncio
async def test_benchmark_case_timeout_does_not_block_other_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evaluator_module, "get_settings", lambda: SimpleNamespace(
        EVALUATION_MAX_CONCURRENCY=2,
        EVALUATION_CASE_TIMEOUT_SECONDS=0.1,
        EVALUATION_HEARTBEAT_INTERVAL_SECONDS=2,
    ))

    class MixedLatencyOrchestrator:
        async def ainvoke(self, state):
            if state["query"] == "Question 0?":
                    await asyncio.sleep(0.5)
            return {"answer": "reference answer", "retrieved_chunks": []}

    class FakeMetrics:
        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    samples = [
        GoldenSample(id=f"sample-{i}", question=f"Question {i}?", ground_truth="reference answer")
        for i in range(2)
    ]
    evaluator = RAGEvaluator(MixedLatencyOrchestrator(), retriever=None, metrics_evaluator=FakeMetrics())
    report = await evaluator.run_benchmark(
        BenchmarkRunRequest(strategies=["dense"], top_k=1), custom_samples=samples
    )
    assert report.status == "partially_completed"
    assert [item.sample_id for item in report.detailed_results] == ["sample-1"]
    assert report.failed_cases[0]["error"].startswith("Case exceeded")


def test_metric_embeddings_are_reused_across_retrieval_strategies() -> None:
    class CountingEmbedder:
        calls = 0

        def embed_query(self, _text):
            self.calls += 1
            return [1.0, 0.0]

    embedder = CountingEmbedder()
    metrics = RAGMetricsEvaluator(embedder=embedder)
    for _ in range(2):
        metrics.evaluate_answer_relevance("same question", "same answer")
        metrics.evaluate_semantic_similarity("same answer", "reference")

    assert embedder.calls == 3


def test_faithfulness_scorer(metrics_evaluator: RAGMetricsEvaluator) -> None:
    """Verify faithfulness gives high score for grounded answer and low for hallucination."""
    context = [
        "Jupiter is the largest planet in our solar system, famous for its centuries-old storm known as the Great Red Spot."
    ]
    grounded_answer = "Jupiter is the biggest planet and features a massive storm called the Great Red Spot."
    hallucinated_answer = "Jupiter is composed entirely of solid titanium and orbits Alpha Centauri."

    score_grounded = metrics_evaluator.evaluate_faithfulness(
        question="Tell me about Jupiter",
        answer=grounded_answer,
        contexts=context,
    )
    assert score_grounded.score >= 0.7
    assert score_grounded.passed is True

    score_hallucinated = metrics_evaluator.evaluate_faithfulness(
        question="Tell me about Jupiter",
        answer=hallucinated_answer,
        contexts=context,
    )
    assert score_hallucinated.score < 0.4
    assert score_hallucinated.passed is False


def test_answer_relevance_scorer(metrics_evaluator: RAGMetricsEvaluator) -> None:
    """Verify answer relevance captures query alignment."""
    question = "How do astronomers detect exoplanets?"
    relevant_answer = "Astronomers primarily use the transit method and the radial velocity method to detect exoplanets."
    irrelevant_answer = "Baking chocolate chip cookies requires flour, butter, brown sugar, and chocolate morsels."

    score_rel = metrics_evaluator.evaluate_answer_relevance(question=question, answer=relevant_answer)
    assert score_rel.score >= 0.65

    score_irrel = metrics_evaluator.evaluate_answer_relevance(question=question, answer=irrelevant_answer)
    assert score_irrel.score < score_rel.score


def test_context_precision_and_recall_scorers(metrics_evaluator: RAGMetricsEvaluator) -> None:
    """Verify rank-weighted context precision and sentence-level context recall."""
    question = "What is an event horizon?"
    ground_truth = "An event horizon is the outer boundary of a black hole where escape velocity exceeds light speed."
    
    contexts = [
        "An event horizon marks the boundary of a black hole where escape velocity exceeds the speed of light.",
        "Saturn has prominent rings consisting of billions of ice particles.",
    ]

    precision = metrics_evaluator.evaluate_context_precision(
        question=question,
        ground_truth=ground_truth,
        contexts=contexts,
    )
    assert precision.score >= 0.5

    recall = metrics_evaluator.evaluate_context_recall(
        ground_truth=ground_truth,
        contexts=contexts,
    )
    assert recall.score >= 0.6


def test_evaluation_dataset_endpoint(test_client: TestClient) -> None:
    """Test GET /api/v1/evaluation/dataset."""
    resp = test_client.get("/api/v1/evaluation/dataset")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) >= 5
    assert any(s["id"] == "eval-rag-001" for s in data)


def test_custom_dataset_crud_duplicate_and_sample_validation(test_client: TestClient) -> None:
    created = test_client.post(
        "/api/v1/evaluation/datasets",
        json={
            "name": "Evaluation CRUD",
            "description": "Dataset lifecycle coverage",
            "items": [
                {"id": "sample-a", "question": "First evaluation question?", "ground_truth": "First answer.", "domain": "qa"},
                {"id": "sample-b", "question": "Second evaluation question?", "ground_truth": "Second answer.", "domain": "qa"},
            ],
        },
    )
    assert created.status_code == 201
    dataset = created.json()

    updated = test_client.put(
        f"/api/v1/evaluation/datasets/{dataset['id']}",
        json={
            "name": "Evaluation CRUD updated",
            "items": [
                {"id": "sample-a", "question": "Edited evaluation question?", "ground_truth": "Edited answer.", "domain": "edited"},
            ],
        },
    )
    assert updated.status_code == 200
    assert updated.json()["id"] == dataset["id"]
    assert updated.json()["items"][0]["id"] == "sample-a"
    assert len(updated.json()["items"]) == 1

    duplicate = test_client.post(f"/api/v1/evaluation/datasets/{dataset['id']}/duplicate")
    assert duplicate.status_code == 201
    assert duplicate.json()["id"] != dataset["id"]
    assert duplicate.json()["items"][0]["id"] != "sample-a"

    invalid = test_client.post(
        "/api/v1/evaluation/datasets",
        json={
            "name": "Duplicate sample IDs",
            "items": [
                {"id": "same", "question": "First question?", "ground_truth": "Answer."},
                {"id": "same", "question": "Another question?", "ground_truth": "Another answer."},
            ],
        },
    )
    assert invalid.status_code == 422

    assert test_client.delete(f"/api/v1/evaluation/datasets/{dataset['id']}").status_code == 200
    assert test_client.delete(f"/api/v1/evaluation/datasets/{duplicate.json()['id']}").status_code == 200


def test_single_sample_scoring_endpoint(test_client: TestClient) -> None:
    """Test POST /api/v1/evaluation/score."""
    params = {
        "question": "What is an event horizon?",
        "answer": "The boundary of a black hole where light cannot escape.",
        "ground_truth": "An event horizon is the boundary around a black hole where escape velocity exceeds light.",
        "contexts": ["An event horizon is the outer boundary of a black hole where light cannot escape."],
    }
    resp = test_client.post("/api/v1/evaluation/score", params=params)
    assert resp.status_code == 200
    scores = resp.json()
    assert "faithfulness" in scores
    assert "answer_relevance" in scores
    assert "context_precision" in scores
    assert "context_recall" in scores
    assert "semantic_similarity" in scores
    assert scores["faithfulness"]["score"] >= 0.7


def test_automated_benchmark_endpoint(test_client: TestClient) -> None:
    """Test POST /api/v1/evaluation/benchmark comparing retrieval strategies."""
    class FakeOrchestrator:
        async def ainvoke(self, _state):
            return {"answer": "reference answer", "retrieved_chunks": []}

    class FakeMetrics:
        async def evaluate_faithfulness_async(self, **_):
            return MetricScore(metric_name="faithfulness", score=0.8, passed=True)

        def evaluate_answer_relevance(self, **_):
            return MetricScore(metric_name="answer_relevance", score=0.8, passed=True)

        def evaluate_context_precision(self, **_):
            return MetricScore(metric_name="context_precision", score=0.8, passed=True)

        def evaluate_context_recall(self, **_):
            return MetricScore(metric_name="context_recall", score=0.8, passed=True)

        def evaluate_semantic_similarity(self, **_):
            return MetricScore(metric_name="semantic_similarity", score=0.8, passed=True)

    test_evaluator = RAGEvaluator(FakeOrchestrator(), retriever=None, metrics_evaluator=FakeMetrics())
    test_client.app.dependency_overrides[get_rag_evaluator] = lambda: test_evaluator

    benchmark_payload = {
        "strategies": ["dense", "bm25", "hybrid"],
        "top_k": 2,
        "sample_ids": ["eval-rag-001"],
        "faithfulness_threshold": 0.5,
        "relevance_threshold": 0.5,
        "precision_threshold": 0.5,
        "recall_threshold": 0.5,
    }
    resp = test_client.post("/api/v1/evaluation/benchmark", json=benchmark_payload)
    assert resp.status_code == 202
    queued = resp.json()
    run_id = queued["benchmark_id"]
    assert run_id.startswith("bench-")
    assert queued["status"] == "queued"
    duplicate = test_client.post("/api/v1/evaluation/benchmark", json=benchmark_payload)
    assert duplicate.status_code == 409
    claimed = claim_next_run("test-worker")
    assert claimed is not None and claimed[0] == run_id
    asyncio.run(_execute_evaluation_run(*claimed, test_evaluator, "test-worker"))
    report = test_client.get(f"/api/v1/evaluation/runs/{run_id}").json()
    assert report["status"] == "completed"
    assert len(report["strategy_summaries"]) == 3
    assert "summary_markdown_table" in report
    assert report["recommended_strategy"] in ["dense", "bm25", "hybrid"]
    assert len(report["detailed_results"]) == 3


def test_worker_recovers_stale_run_and_preserves_completed_cases(test_client: TestClient) -> None:
    now = datetime.now(timezone.utc)
    run_id = f"bench-{uuid4().hex}"
    with SessionLocal() as db:
        owner = db.query(User).first()
        assert owner is not None
        db.add(EvaluationRunRecord(
            id=run_id,
            owner_id=owner.id,
            configuration_json={"workspace_id": None, "total_samples": 2},
            metrics_json={
                "detailed_results": [{"sample_id": "saved-case"}],
                "case_statuses": {"dense:unfinished": {"status": "running"}},
                "progress": {"total": 2, "completed": 1, "running": 1, "pending": 0},
            },
            status="running",
            worker_id="crashed-worker",
            heartbeat_at=now - timedelta(minutes=2),
        ))
        db.commit()

    assert recover_stale_runs(now) == 1
    with SessionLocal() as db:
        recovered = db.get(EvaluationRunRecord, run_id)
        assert recovered is not None
        assert recovered.status == "queued"
        assert recovered.metrics_json["detailed_results"] == [{"sample_id": "saved-case"}]
        assert recovered.metrics_json["case_statuses"]["dense:unfinished"]["status"] == "pending"

    first_claim = claim_next_run("recovery-worker")
    assert first_claim is not None and first_claim[0] == run_id
    second_claim = claim_next_run("duplicate-worker")
    assert second_claim is None or second_claim[0] != run_id
