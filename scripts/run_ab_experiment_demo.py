"""Interactive demonstration script for A/B Testing & Pipeline Optimization (Milestone 8).

Demonstrates:
1. Registering an active A/B experiment with Control and Challenger variants.
2. Simulating traffic across multiple users and demonstrating consistent hashing.
3. Executing live RAG completions routed through assigned experimental arms.
4. Simulating user feedback to measure variant satisfaction.
5. Generating an executive A/B performance comparison report with statistical hypothesis testing.
"""

import os
import sys
from pathlib import Path

# Setup paths and environment
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))
os.environ["APP_ENV"] = "testing"
os.environ["GROQ_API_KEY"] = ""  # Trigger offline mock mode

from fastapi.testclient import TestClient
from app.main import create_app


def print_banner(text: str) -> None:
    print(f"\n{'=' * 85}\n  {text}\n{'=' * 85}")


def main() -> None:
    print_banner("Milestone 8: A/B Testing & Pipeline Optimization Demonstration")
    app = create_app()
    client = TestClient(app)

    # Step 1: Pre-index document
    print("\n[Step 1] Ingesting Document into Knowledge Base...")
    corpus = (
        "# High-Performance RAG Optimization\n\n"
        "Advanced RAG systems optimize the trade-off between retrieval latency and generation accuracy. "
        "Reciprocal Rank Fusion combines sparse BM25 and dense embeddings without manual tuning. "
        "Cross-Encoder reranking introduces full cross-attention for high precision at modest latency costs."
    )
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("rag_opt_guide.txt", corpus.encode("utf-8"), "text/plain")},
        params={"strategy": "recursive", "chunk_size": 250},
    )

    # Step 2: Inspect active experiment configuration
    print("\n[Step 2] Querying Active A/B Experiment Specifications...")
    exp_resp = client.get("/api/v1/experiments/rag_retrieval_v1")
    exp = exp_resp.json()
    print(f"Experiment ID: {exp['experiment_id']}")
    print(f"Title:         {exp['name']}")
    print(f"Description:   {exp['description']}")
    print("Variants:")
    for v in exp["variants"]:
        role = "CONTROL" if v["is_control"] else "CHALLENGER"
        print(f"  • [{v['name']}] ({role}) - Strategy: {v['retrieval_strategy']}, Top-K: {v['top_k']}, Weight: {v['traffic_weight']}")

    # Step 3: Demonstrate Consistent Hashing Traffic Allocation
    print("\n[Step 3] Demonstrating Consistent Hashing Across 5 Simulated Users...")
    test_users = ["alice_lead", "bob_dev", "charlie_researcher", "diana_qa", "evan_product"]
    user_assignments = {}

    for u in test_users:
        assign_resp = client.get(f"/api/v1/experiments/rag_retrieval_v1/assignment?user_id={u}")
        var_name = assign_resp.json()["variant_name"]
        user_assignments[u] = var_name
        print(f"  User '{u}' -> Assigned Variant: **{var_name}**")

    # Verify hashing consistency for one user
    second_check = client.get(f"/api/v1/experiments/rag_retrieval_v1/assignment?user_id={test_users[0]}").json()["variant_name"]
    print(f"\nConsistency Check: User '{test_users[0]}' reassigned to: **{second_check}** (Identical: {second_check == user_assignments[test_users[0]]})")

    # Step 4: Execute Live Chat Requests across assigned variants
    print("\n[Step 4] Executing Live Chat Completions Routed by A/B Manager...")
    impressions = []
    for u in test_users:
        chat_resp = client.post(
            "/api/v1/chat/completions",
            json={
                "message": "How does Reciprocal Rank Fusion improve hybrid retrieval?",
                "user_id": u,
            },
        )
        data = chat_resp.json()
        impressions.append(data)
        print(f"  • User '{u}' | Variant: {data['variant_name']} | Latency: {data['execution_time_ms']} ms | Trace: {data['trace_id']}")

    # Step 5: Simulate User Feedback Submissions
    print("\n[Step 5] Simulating User Feedback to Assess Real-World Satisfaction...")
    for idx, imp in enumerate(impressions):
        trace_id = imp["trace_id"]
        # Challenger gets higher rating in this simulation
        score = 1.0 if imp["variant_name"] == "challenger_rerank" else (1.0 if idx % 2 == 0 else 0.0)
        client.post(
            "/api/v1/observability/feedback",
            json={
                "trace_id": trace_id,
                "score": score,
                "comment": f"Simulated user rating for {imp['variant_name']}",
            },
        )

    # Step 6: Generate A/B Experiment Performance Report
    print("\n[Step 6] Generating Comparative A/B Performance Report...")
    report_resp = client.get("/api/v1/experiments/rag_retrieval_v1/report")
    report = report_resp.json()

    print(f"\nTotal Logged Traffic: {report['total_traffic']}")
    print(f"Winning Variant:      {report['winning_variant']} 🏆")
    print(f"Significance Note:    {report['statistical_significance_note']}\n")

    print_banner("Executive A/B Test Summary Matrix")
    print(report["summary_markdown_table"])

    print_banner("Milestone 8 Demonstration Completed Successfully!")


if __name__ == "__main__":
    main()
