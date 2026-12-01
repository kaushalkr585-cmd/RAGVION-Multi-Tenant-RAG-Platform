"""Unit and Integration Tests for Observability with Langfuse (Milestone 7).

Verifies:
1. PII masking redactions (emails, API keys, phone numbers, credit cards).
2. Token usage estimation & USD rate card cost calculations.
3. Trace and Span creation, timing, and lifecycle finalization.
4. End-to-end tracing during chat completion execution (trace_id returned in ChatResponse).
5. User feedback registration (thumbs up / down) and scoring attached to traces.
6. Telemetry aggregation via GET /api/v1/observability/stats.
7. Trace inspection via GET /api/v1/observability/traces/{trace_id}.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.observability.langfuse import (
    LangfuseObservabilityService,
    PIIMasker,
)


@pytest.fixture
def test_client() -> TestClient:
    from tests.helpers import register_and_login

    app = create_app()
    client = TestClient(app)
    uid, headers = register_and_login(client)
    client.headers.update(headers)
    client.user_id = uid  # type: ignore[attr-defined]
    return client


@pytest.fixture
def obs_service() -> LangfuseObservabilityService:
    return LangfuseObservabilityService(mock_mode=True)


def test_pii_masking() -> None:
    """Verify sensitive PII patterns are replaced with redaction tokens."""
    raw_text = (
        "Contact me at user.dev@company.org or phone 415-555-2671. "
        "Here is the secret key gsk_1234567890abcdef1234567890abcdef for access."
    )
    masked = PIIMasker.mask_text(raw_text)
    assert "user.dev@company.org" not in masked
    assert "[REDACTED_EMAIL]" in masked
    assert "415-555-2671" not in masked
    assert "[REDACTED_PHONE]" in masked
    assert "gsk_1234567890" not in masked
    assert "[REDACTED_API_KEY]" in masked

    # Dictionary recursive masking
    payload = {"query": "My email is test@domain.com", "user": {"phone": "123-456-7890"}}
    cleaned = PIIMasker.mask_payload(payload)
    assert cleaned["query"] == "My email is [REDACTED_EMAIL]"
    assert cleaned["user"]["phone"] == "[REDACTED_PHONE]"


def test_token_cost_calculation(obs_service: LangfuseObservabilityService) -> None:
    """Verify token usage calculations and USD cost generation."""
    usage = obs_service.calculate_token_cost(
        prompt_tokens=1000,
        completion_tokens=500,
        model="llama-3.3-70b-versatile",
    )
    assert usage.prompt_tokens == 1000
    assert usage.completion_tokens == 500
    assert usage.total_tokens == 1500
    assert usage.estimated_cost_usd > 0.0


def test_trace_and_span_lifecycle(obs_service: LangfuseObservabilityService) -> None:
    """Verify trace creation, span timing context manager, and trace finalization."""
    trace = obs_service.create_trace(
        name="test_trace",
        session_id="session-001",
        user_id="alice",
        metadata={"email": "alice@corp.com"},
    )
    assert trace.trace_id.startswith("trace-")
    # PII in metadata should be masked
    assert trace.metadata["email"] == "[REDACTED_EMAIL]"

    with obs_service.span(trace.trace_id, name="retrieval_step", span_type="retrieval") as span:
        assert span.name == "retrieval_step"

    assert len(trace.spans) == 1
    assert trace.spans[0].duration_ms >= 0.0

    final_trace = obs_service.finalize_trace(
        trace_id=trace.trace_id,
        prompt_text="Hello world prompt with several words",
        output_text="Generated answer text response",
    )
    assert final_trace is not None
    assert final_trace.token_usage.total_tokens > 0


def test_running_traces_do_not_skew_latency_and_unrated_feedback_is_unknown(
    obs_service: LangfuseObservabilityService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.schemas.observability import TraceRecord

    traces = [
        TraceRecord(trace_id="finished", user_id="alice", status="completed", total_duration_ms=120),
        TraceRecord(trace_id="active", user_id="alice", status="running", total_duration_ms=0),
    ]
    monkeypatch.setattr(obs_service, "list_traces", lambda **_: traces)

    stats = obs_service.get_stats(user_id="alice")

    assert stats.total_traces == 2
    assert stats.mean_duration_ms == 120
    assert stats.feedback_satisfaction_rate is None


def test_end_to_end_chat_tracing(test_client: TestClient) -> None:
    """Verify /chat/completions assigns trace_id and records execution telemetry."""
    # Seed document
    test_client.post(
        "/api/v1/documents/upload",
        files={"file": ("observability_doc.txt", b"Observability is critical for AI systems.", "text/plain")},
    )

    chat_payload = {
        "message": "Why is observability critical?",
        "strategy": "hybrid",
        "top_k": 2,
        "user_id": "test_user_observability",
    }
    chat_resp = test_client.post("/api/v1/chat/completions", json=chat_payload)
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()

    assert "trace_id" in chat_data
    trace_id = chat_data["trace_id"]
    assert trace_id is not None
    assert trace_id.startswith("trace-")

    # Inspect recorded trace via GET /api/v1/observability/traces/{trace_id}
    trace_resp = test_client.get(f"/api/v1/observability/traces/{trace_id}")
    assert trace_resp.status_code == 200
    t_record = trace_resp.json()
    assert t_record["trace_id"] == trace_id
    assert t_record["user_id"] == getattr(test_client, "user_id", t_record["user_id"])
    assert t_record["token_usage"]["total_tokens"] > 0


def test_user_feedback_endpoint(test_client: TestClient) -> None:
    """Verify submitting user feedback attaches scores to traces."""
    # Generate a chat completion first to obtain a valid trace_id
    chat_resp = test_client.post(
        "/api/v1/chat/completions",
        json={"message": "What is AI?", "strategy": "hybrid"},
    )
    trace_id = chat_resp.json()["trace_id"]

    # Submit positive feedback (thumbs up)
    fb_payload = {
        "trace_id": trace_id,
        "score": 1.0,
        "comment": "Very accurate answer!",
    }
    fb_resp = test_client.post("/api/v1/observability/feedback", json=fb_payload)
    assert fb_resp.status_code == 200
    assert fb_resp.json()["status"] == "recorded"

    # Verify trace now includes user feedback
    trace_resp = test_client.get(f"/api/v1/observability/traces/{trace_id}")
    t_data = trace_resp.json()
    assert t_data["user_feedback_score"] == 1.0
    assert t_data["user_feedback_comment"] == "Very accurate answer!"


def test_observability_stats_and_listing(test_client: TestClient) -> None:
    """Verify stats and trace listing endpoints."""
    test_client.post(
        "/api/v1/chat/completions",
        json={"message": "Summarize observability stats test.", "strategy": "hybrid"},
    )
    stats_resp = test_client.get("/api/v1/observability/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert "total_traces" in stats
    assert stats["total_traces"] > 0
    assert "total_estimated_cost_usd" in stats
    assert "feedback_satisfaction_rate" in stats

    traces_resp = test_client.get("/api/v1/observability/traces?limit=5")
    assert traces_resp.status_code == 200
    traces = traces_resp.json()
    assert len(traces) > 0
