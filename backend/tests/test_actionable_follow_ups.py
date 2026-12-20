"""Regression tests for actionable, non-conversational follow-up suggestions."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from app.intelligence.memory import (
    ConversationMemoryManager,
    is_conversational_suggestion,
)
from app.schemas.chat import ChatMessage, RetrievedChunk


def _fake_llm(output: str):
    llm = MagicMock()
    llm.is_live = True
    llm._client = object()
    llm.fast_model = "llama-3.1-8b-instant"
    llm.generate_prompt = AsyncMock(return_value=output)
    return llm


def _chunk(doc_id: str, filename: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}-0",
        document_id=doc_id,
        chunk_index=0,
        filename=filename,
        page_number=1,
        text=text,
        score=0.9,
    )


def test_is_conversational_suggestion_rejects_generic_loops():
    bad_samples = [
        "What can I help you with today?",
        "What topic would you like to explore first?",
        "Do you need help with a specific code snippet?",
        "Is there a particular task you'd like to start?",
        "Do you need assistance with any specific files?",
        "Is there a concept you're struggling to understand?",
        "Let me know if you need anything else",
        "Can I help clarify this concept",
        "Would you like to summarize the file?",
    ]
    for sample in bad_samples:
        assert is_conversational_suggestion(sample), f"Expected rejected: {sample}"

    good_samples = [
        "Upload a document",
        "Connect Google Drive",
        "Explore workspace",
        "Summarize document",
        "Extract key insights",
        "Find supporting evidence",
        "Compare documents",
        "Generate a structured report",
        "Generate code example",
        "Show implementation steps",
        "Create a practical example",
    ]
    for sample in good_samples:
        assert not is_conversational_suggestion(sample), f"Expected accepted: {sample}"


def test_greeting_returns_workspace_actions_without_llm_call():
    mem = ConversationMemoryManager()
    llm = _fake_llm("What can I help you with today?")

    # Authenticated, 0 documents
    res_empty = asyncio.run(
        mem.suggest_follow_ups(
            query="Hii ragvion",
            answer="Hey there! Happy to help with your documents and workspace.",
            context_chunks=[],
            llm_client=llm,
            document_count=0,
            is_casual=True,
            is_guest=False,
        )
    )
    assert res_empty == ["Upload a document", "Connect Google Drive", "Explore workspace"]
    llm.generate_prompt.assert_not_called()

    # Guest, 0 documents (no Google Drive connect)
    res_guest = asyncio.run(
        mem.suggest_follow_ups(
            query="Hello",
            answer="Hi! Ready when you are to inspect uploaded files.",
            context_chunks=[],
            llm_client=llm,
            document_count=0,
            is_casual=True,
            is_guest=True,
        )
    )
    assert res_guest == ["Upload a document", "Explore workspace"]
    llm.generate_prompt.assert_not_called()

    # 1 document uploaded
    res_one = asyncio.run(
        mem.suggest_follow_ups(
            query="Hi",
            answer="Hello! You have a document ready in your workspace.",
            context_chunks=[],
            llm_client=llm,
            document_count=1,
            is_casual=True,
        )
    )
    assert res_one == ["Summarize document", "Extract key insights", "Generate FAQs"]

    # 2+ documents uploaded
    res_multi = asyncio.run(
        mem.suggest_follow_ups(
            query="Hey there",
            answer="Hey! Multiple documents are ready to analyze.",
            context_chunks=[],
            llm_client=llm,
            document_count=3,
            is_casual=True,
        )
    )
    assert res_multi == ["Compare documents", "Summarize documents", "Extract key insights"]


def test_legacy_meta_question_breaks_loop_without_llm_call():
    mem = ConversationMemoryManager()
    llm = _fake_llm("What topic would you like to explore first?")

    res = asyncio.run(
        mem.suggest_follow_ups(
            query="What can I help you with today?",
            answer="I can help with answering questions, code snippets, or exploring documents.",
            context_chunks=[],
            llm_client=llm,
            document_count=0,
            is_casual=False,
        )
    )
    assert res == ["Upload a document", "Connect Google Drive", "Explore workspace"]
    llm.generate_prompt.assert_not_called()


def test_closings_and_refusals_return_zero_suggestions():
    mem = ConversationMemoryManager()
    llm = _fake_llm("Generate a structured report")

    for msg in ["Thanks!", "Thank you ragvion", "Got it", "Bye", "ok"]:
        res = asyncio.run(
            mem.suggest_follow_ups(
                query=msg,
                answer="Glad I could help with your question and documentation!",
                context_chunks=[],
                llm_client=llm,
                document_count=2,
            )
        )
        assert res == [], f"Expected empty suggestions for {msg!r}, got {res}"

    refusal = asyncio.run(
        mem.suggest_follow_ups(
            query="What is the secret password in the PDF?",
            answer="I do not have enough relevant information in the provided documents.",
            context_chunks=[],
            llm_client=llm,
            document_count=1,
        )
    )
    assert refusal == []
    llm.generate_prompt.assert_not_called()


def test_llm_suggestions_filter_questions_duplicates_and_respect_max_3():
    mem = ConversationMemoryManager()
    llm = _fake_llm(
        "\n".join([
            "What topic would you like to explore first?",
            "Do you need help with a specific code snippet?",
            "1. Extract key insights from XGBoost",
            "2. Find supporting evidence for regularization",
            "3. Generate a structured report",
            "4. Show implementation steps",
        ])
    )
    history = [
        ChatMessage(role="user", content="Extract key insights from XGBoost"),
    ]
    res = asyncio.run(
        mem.suggest_follow_ups(
            query="Explain how XGBoost handles overfitting in the guide",
            answer="XGBoost applies L1 and L2 regularization alongside shrinkage and column subsampling to reduce variance.",
            context_chunks=[_chunk("d1", "xgboost.pdf", "Regularization terms penalize complex trees.")],
            llm_client=llm,
            history=history,
            document_count=1,
        )
    )
    # Filtered out: both questions + duplicate of history user prompt.
    assert res == [
        "Find supporting evidence for regularization",
        "Generate a structured report",
        "Show implementation steps",
    ]
    assert len(res) <= 3


def test_llm_none_response_returns_zero_suggestions():
    mem = ConversationMemoryManager()
    llm = _fake_llm("NONE")
    res = asyncio.run(
        mem.suggest_follow_ups(
            query="Explain HTTP 204",
            answer="HTTP 204 No Content indicates that the server successfully processed the request and returned no body.",
            context_chunks=[],
            llm_client=llm,
            document_count=0,
        )
    )
    assert res == []
