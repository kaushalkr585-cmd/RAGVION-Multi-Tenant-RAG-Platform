"""Unit and Integration Tests for A/B Testing & Optimization (Milestone 8).

Verifies:
1. Deterministic consistent hashing (same user/session receives same variant consistently).
2. Traffic splitting proportions across multiple synthetic user IDs.
3. Explicit variant override handling.
4. Auto-assignment during `/api/v1/chat/completions` and telemetry logging.
5. Experiment creation via `POST /api/v1/experiments`.
6. Previewing assignments via `GET /api/v1/experiments/{id}/assignment`.
7. Statistical comparison report generation via `GET /api/v1/experiments/{id}/report`.
"""

import pytest
from fastapi.testclient import TestClient

from app.experiments.manager import ExperimentManager
from app.main import create_app
from app.schemas.experiments import Experiment, PipelineVariant


@pytest.fixture
def test_client() -> TestClient:
    from tests.helpers import register_and_login

    app = create_app()
    client = TestClient(app)
    _, headers = register_and_login(client)
    client.headers.update(headers)
    return client


@pytest.fixture
def exp_manager() -> ExperimentManager:
    return ExperimentManager()


def test_consistent_hashing_stability(exp_manager: ExperimentManager) -> None:
    """Verify that a given user always hashes to the exact same variant across calls."""
    assignment1 = exp_manager.assign_variant(user_id="user_charlie_123")
    assignment2 = exp_manager.assign_variant(user_id="user_charlie_123")
    assignment3 = exp_manager.assign_variant(user_id="user_charlie_123")

    assert assignment1.variant_name == assignment2.variant_name
    assert assignment2.variant_name == assignment3.variant_name
    assert assignment1.assigned_via == "consistent_hash"


def test_traffic_split_proportions(exp_manager: ExperimentManager) -> None:
    """Verify hash distribution across 100 simulated users distributes traffic to both variants."""
    counts = {"control_hybrid": 0, "challenger_rerank": 0}

    for i in range(100):
        uid = f"synthetic_user_{i}"
        assignment = exp_manager.assign_variant(user_id=uid)
        var_name = assignment.variant_name
        if var_name in counts:
            counts[var_name] += 1

    # Both variants should receive substantial traffic on a 50/50 split
    assert counts["control_hybrid"] > 30
    assert counts["challenger_rerank"] > 30


def test_manual_variant_override(exp_manager: ExperimentManager) -> None:
    """Verify explicit override forces selection regardless of hash."""
    forced = exp_manager.assign_variant(
        user_id="user_charlie_123",
        override_variant="challenger_rerank",
    )
    assert forced.variant_name == "challenger_rerank"
    assert forced.assigned_via == "explicit_override"


def test_impressions_without_ratings_do_not_create_a_winner(exp_manager: ExperimentManager) -> None:
    experiment = Experiment(
        experiment_id="unrated_report_test",
        name="Unrated report test",
        description="Impressions alone are not satisfaction evidence.",
        variants=[
            PipelineVariant(name="control", description="Control", is_control=True),
            PipelineVariant(name="challenger", description="Challenger"),
        ],
    )
    exp_manager.register_experiment(experiment)
    for variant in ("control", "challenger"):
        exp_manager.record_impression(
            experiment_id=experiment.experiment_id,
            variant_name=variant,
            user_id="no-persist-test-user",
            trace_id=f"{variant}-unrated-test",
            latency_ms=100,
        )

    report = exp_manager.generate_report(experiment.experiment_id)

    assert report is not None
    assert report.winning_variant is None
    assert all(summary.satisfaction_rate is None for summary in report.variant_summaries)
    assert all(summary.unsupported_rate is not None for summary in report.variant_summaries)


def test_chat_completions_ab_routing(test_client: TestClient) -> None:
    """Verify /chat/completions assigns experiment and variant in response."""
    test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("ab_test_doc.txt", b"RAG optimization improves response quality.", "text/plain")},
    )

    resp = test_client.post(
        "/api/v1/chat/completions",
        json={"message": "What does RAG optimization do?", "user_id": "eval_user_88"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "experiment_id" in data
    assert "variant_name" in data
    assert data["experiment_id"] == "rag_retrieval_v1"
    assert data["variant_name"] in ["control_hybrid", "challenger_rerank"]


def test_experiment_endpoints_crud_and_report(test_client: TestClient) -> None:
    """Verify listing experiments, previewing assignment, and generating reports."""
    # 1. List experiments
    list_resp = test_client.get("/api/v1/experiments")
    assert list_resp.status_code == 200
    exps = list_resp.json()
    assert len(exps) >= 1
    assert any(e["experiment_id"] == "rag_retrieval_v1" for e in exps)

    # 2. Preview assignment
    assign_resp = test_client.get(
        "/api/v1/experiments/rag_retrieval_v1/assignment?user_id=bob_analytics"
    )
    assert assign_resp.status_code == 200
    assign_data = assign_resp.json()
    assert assign_data["experiment_id"] == "rag_retrieval_v1"
    assert "config" in assign_data

    # 3. Get statistical report
    report_resp = test_client.get("/api/v1/experiments/rag_retrieval_v1/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    assert report["experiment_id"] == "rag_retrieval_v1"
    assert len(report["variant_summaries"]) == 2
    assert "summary_markdown_table" in report


def test_create_custom_experiment(test_client: TestClient) -> None:
    """Verify registering a new custom experiment."""
    new_exp = {
        "experiment_id": "chunk_size_experiment",
        "name": "Chunk Size 200 vs 800",
        "description": "Evaluate small chunk size vs large context window",
        "status": "active",
        "variants": [
            {
                "name": "small_chunks_200",
                "description": "Target 200 character chunks",
                "retrieval_strategy": "hybrid",
                "top_k": 6,
                "traffic_weight": 0.5,
                "is_control": True,
            },
            {
                "name": "large_chunks_800",
                "description": "Target 800 character chunks",
                "retrieval_strategy": "hybrid",
                "top_k": 2,
                "traffic_weight": 0.5,
                "is_control": False,
            },
        ],
    }
    create_resp = test_client.post("/api/v1/experiments", json=new_exp)
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["experiment_id"] == "chunk_size_experiment"

    # Verify it shows up in list
    check_resp = test_client.get("/api/v1/experiments/chunk_size_experiment")
    assert check_resp.status_code == 200
    assert check_resp.json()["name"] == "Chunk Size 200 vs 800"
