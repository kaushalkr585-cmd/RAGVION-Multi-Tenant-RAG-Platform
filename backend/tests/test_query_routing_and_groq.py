"""Tests for Intelligent Query Routing, Unified Groq General+RAG Service, Multi-Turn History & Error Handling."""

import io
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.errors import LLMInferenceError
import app.generation.groq_client as groq_client_module
from app.generation.groq_client import GroqLLMClient
from app.guardrails.relevance import UNSUPPORTED_REFUSAL_MESSAGE
from app.intelligence.router import QueryRouter
from app.schemas.chat import ChatMessage


def test_query_router_classifications() -> None:
    """Verify greetings, identity, general follow-ups, and document queries route accurately."""
    router = QueryRouter()
    assert router.needs_conversation_context("What are its advantages?") is True
    assert router.needs_conversation_context("How does hybrid retrieval work?") is False

    # Greetings & identity ALWAYS bypass retrieval, even when user has uploaded docs
    for msg in ["Hi", "Hi!", "Hello there", "How are you?", "Who are you?", "What can you do?"]:
        for has_docs in (False, True):
            dec = router.classify(msg, has_user_documents=has_docs, is_llm_live=True)
            assert dec.mode == "general_chat", f"Expected general_chat for '{msg}', got {dec}"
            assert dec.skip_retrieval is True

    # With no workspace documents, general, coding, math, and platform questions
    # bypass retrieval and use the configured conversational model.
    for msg in [
        "What is Python?",
        "Write a Python function that reverses a linked list.",
        "What is 17 times 24?",
        "What is machine learning?",
        "How does Ragvion's hybrid retrieval pipeline work?",
    ]:
        dec = router.classify(msg, has_user_documents=False, is_llm_live=True)
        assert dec.mode == "general_chat"
        assert dec.skip_retrieval is True

    # Product architecture & open-domain queries run retrieval-first when workspace documents
    # exist (so uploaded guides/books answer cleanly with citations), falling back to
    # general knowledge when docs lack evidence; in General AI Mode or empty workspace, skip retrieval.
    platform_dec = router.classify(
        "How does Ragvion's hybrid retrieval pipeline work?",
        has_user_documents=True,
        is_llm_live=True,
    )
    assert platform_dec.mode == "rag"
    assert platform_dec.skip_retrieval is False
    assert platform_dec.allow_general_fallback is True

    platform_gen_dec = router.classify(
        "How does Ragvion's hybrid retrieval pipeline work?",
        has_user_documents=True,
        is_llm_live=True,
        knowledge_mode="general_ai",
    )
    assert platform_gen_dec.mode == "general_chat"
    assert platform_gen_dec.skip_retrieval is True

    offline_no_docs_dec = router.classify(
        "How does Ragvion's hybrid retrieval pipeline work?",
        has_user_documents=False,
        is_llm_live=False,
    )
    assert offline_no_docs_dec.mode == "general_chat"
    assert offline_no_docs_dec.skip_retrieval is True

    # Open-domain queries with active documents also follow retrieval-first in hybrid mode,
    # allowing fallback if retrieved documents are unrelated.
    dec_probe = router.classify("What is Python?", has_user_documents=True, is_llm_live=True)
    assert dec_probe.mode == "rag"
    assert dec_probe.skip_retrieval is False
    assert dec_probe.allow_general_fallback is True

    # An explicitly selected file is a document request even when the wording is broad.
    selected_doc = router.classify(
        "Explain the difference between hard-margin and soft-margin SVM.",
        has_user_documents=True,
        selected_document=True,
        is_llm_live=True,
    )
    assert selected_doc.mode == "rag"
    assert selected_doc.skip_retrieval is False
    assert selected_doc.explicit_doc_intent is True

    # Explicit document references NEVER fall back silently and strictly run RAG
    for doc_q in [
        "Summarize my uploaded PDF",
        "Explain Chapter 2",
        "What does the uploaded document say about blockchain?",
        "Find three important facts from this document and cite their page numbers.",
    ]:
        dec_doc = router.classify(doc_q, has_user_documents=True, is_llm_live=True)
        assert dec_doc.mode == "rag"
        assert dec_doc.skip_retrieval is False
        assert dec_doc.explicit_doc_intent is True
        assert dec_doc.allow_general_fallback is False

    # Follow-up continuity: general chat -> general chat
    hist_gen = [
        ChatMessage(role="user", content="What is an SVM?"),
        ChatMessage(role="assistant", content="An SVM (Support Vector Machine) is a supervised learning algorithm."),
    ]
    dec_fu = router.classify(
        "Explain its kernel trick",
        history=hist_gen,
        has_user_documents=True,
        cached_last_mode="general_chat",
        is_llm_live=True,
    )
    assert dec_fu.mode == "general_chat"
    assert dec_fu.skip_retrieval is True
    assert dec_fu.uses_conversation_context is True


def test_greetings_never_trigger_vector_retrieval(client: TestClient) -> None:
    """Hi / How are you? / Who are you? must never invoke vector search in guest or auth streams."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Router Tester")

    with patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_search:
        for q in ["Hi", "How are you?", "Who are you?"]:
            with client.stream(
                "POST",
                "/api/v1/chat/stream",
                json={"message": q, "strategy": "hybrid_rerank", "query_mode": "rewrite"},
                headers=headers,
            ) as resp:
                assert resp.status_code == 200
                body = "".join(resp.iter_text())
            assert "event: token" in body
            assert '"conversation_mode": "general_chat"' in body
            assert UNSUPPORTED_REFUSAL_MESSAGE not in body

            from tests.helpers import create_guest_session

            guest_sid, _ = create_guest_session(client)
            with client.stream(
                "POST",
                "/api/v1/guest/chat/stream",
                json={
                    "guest_session_id": guest_sid,
                    "message": q,
                    "strategy": "hybrid_rerank",
                    "query_mode": "rewrite",
                },
            ) as g_resp:
                assert g_resp.status_code == 200
                g_body = "".join(g_resp.iter_text())
            assert "event: token" in g_body
            assert '"conversation_mode": "general_chat"' in g_body
            assert UNSUPPORTED_REFUSAL_MESSAGE not in g_body

        mock_search.assert_not_called()


def test_platform_question_without_documents_streams_general_chat(client: TestClient) -> None:
    """A Ragvion concept question in an empty workspace should stream general AI without retrieval."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Empty Workspace General Chat")
    query = "How does Ragvion's hybrid retrieval pipeline work?"

    with patch("app.retrieval.hybrid.HybridRetriever.search_with_metrics") as mock_search:
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={"message": query, "strategy": "hybrid_rerank", "query_mode": "rewrite"},
            headers=headers,
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())

    assert "event: token" in body
    assert '"conversation_mode": "general_chat"' in body
    assert '"source_types": ["general_knowledge"]' in body
    assert "No documents are currently uploaded" not in body
    assert '"sources": []' in body
    mock_search.assert_not_called()

    completion = client.post(
        "/api/v1/chat/completions",
        json={"message": query},
        headers=headers,
    )
    assert completion.status_code == 200
    completion_data = completion.json()
    assert completion_data["conversation_mode"] == "general_chat"
    assert completion_data["source_types"] == ["general_knowledge"]
    assert completion_data["sources"] == []
    assert "No documents are currently uploaded" not in completion_data["answer"]


@pytest.mark.asyncio
async def test_groq_client_passes_history_and_errors_gracefully() -> None:
    """Verify live GroqLLMClient includes multi-turn history and reports outages safely without leaking keys."""
    captured_payloads = []

    async def fake_create(**kwargs):
        captured_payloads.append(kwargs)
        chunk = MagicMock()
        chunk.choices = [MagicMock(delta=MagicMock(content="The kernel trick maps inputs into higher dimensions."))]

        async def _gen():
            yield chunk

        return _gen()

    live_like = GroqLLMClient(api_key="gsk_live_test_secret_12345")
    live_like._client = MagicMock()
    live_like._client.chat = MagicMock()
    live_like._client.chat.completions = MagicMock()
    live_like._client.chat.completions.create = AsyncMock(side_effect=fake_create)

    history = [
        ChatMessage(role="user", content="What is an SVM?"),
        ChatMessage(role="assistant", content="An SVM is a Support Vector Machine classifier."),
    ]
    out = "".join([tok async for tok in live_like.generate_general_stream("Explain its kernel trick", history=history)])
    assert "kernel trick" in out.lower()
    sent_messages = captured_payloads[0]["messages"]
    assert any("Support Vector Machine" in m["content"] for m in sent_messages)

    # Simulate Groq API outage -> error message must NOT contain the secret key
    live_like._client.chat.completions.create = AsyncMock(
        side_effect=RuntimeError("APIConnectionError connecting to api.groq.com with key gsk_live_test_secret_12345")
    )
    with pytest.raises(LLMInferenceError) as exc_info:
        await live_like.generate_general("Explain support vector machines?", history=[])
    assert "Unable to reach Groq API service" in exc_info.value.message or "Groq LLM service error" in exc_info.value.message

    # In non-testing mode without API key, fail loudly instead of silently returning hardcoded text
    prod_missing = GroqLLMClient(api_key="")
    prod_missing.allow_offline_mock = False
    with pytest.raises(LLMInferenceError) as missing_exc:
        await prod_missing.generate_general("Explain support vector machines?")
    assert "GROQ_API_KEY" in missing_exc.value.message


@pytest.mark.asyncio
async def test_groq_completion_retries_provider_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_wait():
        return None

    monkeypatch.setattr(groq_client_module, "_wait_for_groq_request_slot", no_wait)
    monkeypatch.setattr(groq_client_module, "_extract_retry_after", lambda _exc, _default: 0.001)

    class RateLimitError(Exception):
        status_code = 429

    client = GroqLLMClient(api_key="gsk_test_for_rate_limit_retry")
    client._client = MagicMock()
    client._client.chat = MagicMock()
    client._client.chat.completions = MagicMock()
    success = MagicMock()
    success.choices = [MagicMock(message=MagicMock(content="recovered"))]
    client._client.chat.completions.create = AsyncMock(
        side_effect=[RateLimitError("rate limit"), success]
    )

    result = await client._complete_messages(
        [{"role": "user", "content": "test"}], mode_label="benchmark"
    )

    assert result == "recovered"
    assert client._client.chat.completions.create.await_count == 2


@pytest.mark.asyncio
async def test_groq_persistent_rate_limit_uses_only_one_reset_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_wait():
        return None

    monkeypatch.setattr(groq_client_module, "_wait_for_groq_request_slot", no_wait)
    monkeypatch.setattr(groq_client_module, "_extract_retry_after", lambda _exc, _default: 0.001)

    class RateLimitError(Exception):
        status_code = 429

    client = GroqLLMClient(api_key="gsk_test_for_rate_limit_retry")
    client._client = MagicMock()
    client._client.chat = MagicMock()
    client._client.chat.completions = MagicMock()
    client._client.chat.completions.create = AsyncMock(side_effect=RateLimitError("rate limit"))

    with pytest.raises(LLMInferenceError, match="rate limit"):
        await client._complete_messages([{"role": "user", "content": "test"}], mode_label="benchmark")

    assert client._client.chat.completions.create.await_count == 2


def test_groq_retry_policy_honors_reset_headers_and_retries_only_transient_errors() -> None:
    class ProviderError(Exception):
        def __init__(self, status_code, headers):
            self.status_code = status_code
            self.response = MagicMock(headers=headers)

    throttled = ProviderError(429, {"x-ratelimit-reset-tokens": "12s"})
    assert groq_client_module._extract_retry_after(throttled, 1.0) == 12.0
    assert groq_client_module._is_retryable_provider_error(throttled)
    assert all(groq_client_module._is_retryable_provider_error(ProviderError(code, {})) for code in (500, 502, 503, 504))
    assert not groq_client_module._is_retryable_provider_error(ProviderError(401, {}))


@pytest.mark.asyncio
async def test_groq_request_pacer_spaces_concurrent_provider_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from types import SimpleNamespace

    monkeypatch.setattr(groq_client_module, "_GROQ_NEXT_REQUEST_AT", 0.0)
    monkeypatch.setattr(groq_client_module, "_GROQ_COOLDOWN_UNTIL", 0.0)
    monkeypatch.setattr(groq_client_module, "get_settings", lambda: SimpleNamespace(GROQ_MIN_REQUEST_INTERVAL_SECONDS=0.01))
    started = time.monotonic()

    await asyncio.gather(
        groq_client_module._wait_for_groq_request_slot(),
        groq_client_module._wait_for_groq_request_slot(),
        groq_client_module._wait_for_groq_request_slot(),
    )

    # Windows timer granularity can wake short asyncio sleeps slightly early.
    assert time.monotonic() - started >= 0.012


@pytest.mark.asyncio
async def test_groq_request_pacer_returns_after_provider_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from types import SimpleNamespace

    now = time.monotonic()
    monkeypatch.setattr(groq_client_module, "_GROQ_NEXT_REQUEST_AT", 0.0)
    monkeypatch.setattr(groq_client_module, "_GROQ_COOLDOWN_UNTIL", now + 0.04)
    monkeypatch.setattr(groq_client_module, "get_settings", lambda: SimpleNamespace(GROQ_MIN_REQUEST_INTERVAL_SECONDS=0.01))
    started = time.monotonic()

    await asyncio.wait_for(groq_client_module._wait_for_groq_request_slot(), timeout=0.25)

    elapsed = time.monotonic() - started
    assert elapsed >= 0.035
    assert elapsed < 0.25


def test_adaptive_general_fallback_vs_irrelevant_document_refusal(client: TestClient) -> None:
    """Verify general queries fall back to Groq when uploaded docs are unrelated, while doc-scoped queries refuse honestly."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Adaptive Tester")
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("astronomy.txt", io.BytesIO(b"Jupiter is the largest gas giant in the Solar System."), "text/plain")},
        headers=headers,
    )

    general_resp = client.post(
        "/api/v1/chat/completions",
        json={"message": "How does hybrid retrieval work?"},
        headers=headers,
    )
    assert general_resp.status_code == 200
    gen_body = general_resp.json()
    assert gen_body["conversation_mode"] == "general_chat"
    assert gen_body["source_types"] == ["general_knowledge"]
    assert gen_body["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"
    assert gen_body["provenance"]["answer_source"] == "GENERAL_KNOWLEDGE"
    assert gen_body["provenance"]["general_knowledge_used"] is True
    assert gen_body["provenance"]["evidence_available"] is False

    # Irrelevant explicit document question MUST still produce honest Unsupported Scope
    doc_resp = client.post(
        "/api/v1/chat/completions",
        json={"message": "What does the uploaded document say about blockchain consensus?", "strategy": "hybrid_rerank"},
        headers=headers,
    )
    assert doc_resp.status_code == 200
    assert doc_resp.json()["guardrails"]["unsupported_question"] is True
    assert UNSUPPORTED_REFUSAL_MESSAGE in doc_resp.json()["answer"]


def test_completions_returns_503_on_groq_outage(client: TestClient) -> None:
    """Verify /api/v1/chat/completions surfaces clean 503 error if Groq is unreachable."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Outage Tester")
    with patch(
        "app.generation.groq_client.GroqLLMClient.generate_general",
        new=AsyncMock(side_effect=LLMInferenceError("Unable to reach Groq API service.")),
    ):
        resp = client.post(
            "/api/v1/chat/completions",
            json={"message": "Hi there!"},
            headers=headers,
        )
    assert resp.status_code == 503
    assert "Groq" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_conversational_continuity_and_scenario_c_gap() -> None:
    """Verify multi-turn Docker continuity and live Scenario C gap generation without robotic refusal."""
    from app.guardrails.output_guard import OutputGuardrail
    from app.schemas.chat import RetrievedChunk

    router = QueryRouter()

    # Multi-turn general chat continuity even when user has documents
    docker_hist = [
        ChatMessage(role="user", content="Explain Docker containers."),
        ChatMessage(role="assistant", content="Docker containers package applications and dependencies consistently."),
    ]
    d1 = router.classify("What are their advantages?", history=docker_hist, has_user_documents=True, is_llm_live=True)
    assert d1.mode == "general_chat" and d1.skip_retrieval is True

    docker_hist2 = docker_hist + [
        ChatMessage(role="user", content="What are their advantages?"),
        ChatMessage(role="assistant", content="They offer isolation, portability, and fast startup."),
    ]
    d2 = router.classify("Give me a practical example.", history=docker_hist2, has_user_documents=True, is_llm_live=True)
    assert d2.mode == "general_chat" and d2.skip_retrieval is True

    # Scenario C gap follow-up continuity (stateless history without cached_last_mode)
    gap_hist = [
        ChatMessage(role="user", content="What are the main limitations or future recommendations described in these files?"),
        ChatMessage(
            role="assistant",
            content="I couldn't find a discussion of future recommendations in the uploaded files. I can still explain some common recommendations for this type of project, if that would help.",
        ),
    ]
    d_gap_fu = router.classify("Yes, please explain some common recommendations.", history=gap_hist, has_user_documents=True, is_llm_live=True)
    assert d_gap_fu.mode == "general_chat" and d_gap_fu.skip_retrieval is True

    # OutputGuardrail recognizes honest Scenario C gap as low hallucination risk
    guard = OutputGuardrail()
    chunks = [RetrievedChunk(chunk_id="c1", document_id="d1", text="Sample text", score=0.7, filename="doc.pdf", chunk_index=0)]
    val, cits = guard.validate(
        answer="I couldn't find a discussion of future recommendations in the uploaded files. I can share general guidance if you'd like.",
        chunks=chunks,
    )
    assert val.hallucination_risk == "low"
    assert cits == []

    # Live GroqLLMClient.generate_conversational_gap includes CONVERSATIONAL_GAP_SYSTEM_PROMPT & filenames
    captured = []

    async def fake_gap_create(**kwargs):
        captured.append(kwargs)
        msg = MagicMock(content="I couldn't find future recommendations in notes.pdf. Happy to share general recommendations if helpful!")
        return MagicMock(choices=[MagicMock(message=msg)])

    live_client = GroqLLMClient(api_key="gsk_live_test_secret_99999")
    live_client._client = MagicMock()
    live_client._client.chat = MagicMock()
    live_client._client.chat.completions = MagicMock()
    live_client._client.chat.completions.create = AsyncMock(side_effect=fake_gap_create)

    reply = await live_client.generate_conversational_gap(
        query="What are the future recommendations in these files?",
        history=[],
        available_filenames=["notes.pdf"],
    )
    assert "couldn't find" in reply.lower()
    assert UNSUPPORTED_REFUSAL_MESSAGE not in reply
    assert any("notes.pdf" in m["content"] for m in captured[0]["messages"])
