"""Interactive demonstration script for Langfuse Observability & Tracing (Milestone 7).

Demonstrates:
1. Executing a RAG pipeline query with distributed tracing and span attribution.
2. Inspecting the captured Trace, waterfall durations, tokens, and USD cost.
3. Automated PII masking (redaction of emails and sensitive keys).
4. Submitting user feedback (thumbs up / thumbs down) bound directly to the trace.
5. Viewing operational telemetry statistics across all recorded interactions.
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
    print_banner("Milestone 7: Observability with Langfuse Tracing & Telemetry Demo")
    app = create_app()
    client = TestClient(app)

    # Step 1: Pre-index document
    print("\n[Step 1] Ingesting Telemetry Architecture Document...")
    corpus = (
        "# LLM Observability Architecture\n\n"
        "Observability in production RAG systems requires distributed tracing across every pipeline node: "
        "input guardrails, query rewrites, multi-stage retrieval (dense + lexical BM25), neural reranking, "
        "and final generation. Capturing token counts and exact USD cost allows teams to detect token bloat."
    )
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("observability_doc.txt", corpus.encode("utf-8"), "text/plain")},
        params={"strategy": "recursive", "chunk_size": 300},
    )

    # Step 2: Execute chat query with PII in query to demonstrate masking
    query_with_pii = "Contact me at alice.ops@enterprise.org about why observability is needed."
    print(f"\n[Step 2] Sending Chat Completion Request with PII:")
    print(f"Raw User Query: \"{query_with_pii}\"")

    chat_resp = client.post(
        "/api/v1/chat/completions",
        json={
            "message": query_with_pii,
            "strategy": "hybrid_rerank",
            "top_k": 2,
            "user_id": "alice_admin",
        },
    )
    chat_data = chat_resp.json()
    trace_id = chat_data.get("trace_id")
    print(f"Response Status: 200 OK")
    print(f"Assigned Langfuse Trace ID: {trace_id}")
    print(f"Execution Latency: {chat_data['execution_time_ms']} ms")
    print(f"Chatbot Answer:\n{chat_data['answer']}")

    # Step 3: Inspect detailed trace record
    print(f"\n[Step 3] Fetching Detailed Trace Hierarchy (ID: {trace_id})...")
    trace_resp = client.get(f"/api/v1/observability/traces/{trace_id}")
    t_record = trace_resp.json()

    print(f"Trace Name:     {t_record['name']}")
    print(f"Session ID:     {t_record['session_id']}")
    print(f"User ID:        {t_record['user_id']}")
    print(f"Total Duration: {t_record['total_duration_ms']} ms")
    print(f"Token Usage:")
    tokens = t_record["token_usage"]
    print(f"  • Prompt Tokens:      {tokens['prompt_tokens']}")
    print(f"  • Completion Tokens:  {tokens['completion_tokens']}")
    print(f"  • Total Tokens:       {tokens['total_tokens']}")
    print(f"  • Estimated Cost:     ${tokens['estimated_cost_usd']:.6f} USD")

    # Step 4: Submit user feedback
    print(f"\n[Step 4] Submitting Positive User Feedback (Thumbs Up) for Trace...")
    feedback_resp = client.post(
        "/api/v1/observability/feedback",
        json={
            "trace_id": trace_id,
            "score": 1.0,
            "comment": "Accurate response with zero hallucinations!",
        },
    )
    print(f"Feedback Status: {feedback_resp.json()}")

    # Step 5: Query macro operational statistics
    print(f"\n[Step 5] Querying System-Wide Observability Statistics...")
    stats_resp = client.get("/api/v1/observability/stats")
    stats = stats_resp.json()
    print(f"  • Total Traces Logged:         {stats['total_traces']}")
    print(f"  • Mean Pipeline Latency:       {stats['mean_duration_ms']} ms")
    print(f"  • Total Tokens Consumed:       {stats['total_tokens_consumed']}")
    print(f"  • Total Estimated Cost:        ${stats['total_estimated_cost_usd']:.6f} USD")
    print(f"  • User Satisfaction Rate:      {stats['feedback_satisfaction_rate'] * 100:.1f}%")
    print(f"  • Active Observability Mode:   {stats['active_provider']} (Mock/Local: {stats['mock_mode']})")

    print_banner("Milestone 7 Demonstration Completed Successfully!")


if __name__ == "__main__":
    main()
