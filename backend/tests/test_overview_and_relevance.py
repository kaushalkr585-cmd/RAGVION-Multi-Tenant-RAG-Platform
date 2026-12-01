"""Regression tests verifying RelevanceGate handles document summary/overview queries and negative CrossEncoder logits."""

from fastapi.testclient import TestClient

from app.guardrails.relevance import RelevanceGate
from app.schemas.chat import RetrievedChunk


def test_relevance_gate_allows_document_overview_with_negative_cross_encoder_logits() -> None:
    """Overview/summary queries must succeed when dense_score clears floor even if MS-MARCO logit is negative."""
    gate = RelevanceGate()
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="doc-space",
            text="Space and Astronomy: The Solar System contains the Sun and eight planets orbiting in ellipses.",
            score=-9.2876,
            dense_score=0.4895,
            filename="space_and_astronomy.pdf",
            page_number=1,
            chunk_index=0,
            retrieval_method="cross_encoder",
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="doc-space",
            text="Black holes are regions of spacetime where gravity prevents light from escaping past the event horizon.",
            score=-10.6912,
            dense_score=0.4745,
            filename="space_and_astronomy.pdf",
            page_number=1,
            chunk_index=1,
            retrieval_method="cross_encoder",
        ),
    ]

    overview_queries = [
        "Summarize this document and identify its five most important topics.",
        "What are the main concepts discussed in this document? Explain each briefly.",
        "Find three important facts from this document and provide their page numbers.",
        "Explain the most important topic in this document in detail.",
        "What does this document say about its main subject?",
    ]
    for q in overview_queries:
        surviving, supported, reason = gate.filter_and_assess(q, chunks)
        assert supported is True, f"Expected supported=True for '{q}', got reason={reason}"
        assert len(surviving) == 2

    # Unrelated off-topic factual query with weak dense score & zero term overlap MUST still be rejected
    off_topic_chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="doc-space",
            text="Space and Astronomy: The Solar System contains the Sun and eight planets.",
            score=-11.0702,
            dense_score=0.3840,
            filename="space_and_astronomy.pdf",
            page_number=1,
            chunk_index=0,
            retrieval_method="cross_encoder",
        )
    ]
    surv_bad, sup_bad, reason_bad = gate.filter_and_assess(
        "What is the capital of France and who won the 2022 World Cup?",
        off_topic_chunks,
    )
    assert sup_bad is False
    assert surv_bad == []
    assert reason_bad is not None


def test_empty_workspace_diagnostic_distinguishes_no_docs_from_unsupported_scope(client: TestClient) -> None:
    """When user has uploaded 0 documents, stream reports missing documents instead of unsupported scope."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Empty Workspace User")
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={
            "message": "Summarize this document and identify its five most important topics.",
            "strategy": "hybrid_rerank",
            "query_mode": "rewrite",
            "top_k": 4,
        },
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "no_documents_uploaded" in body
    assert "No documents are currently uploaded" in body
