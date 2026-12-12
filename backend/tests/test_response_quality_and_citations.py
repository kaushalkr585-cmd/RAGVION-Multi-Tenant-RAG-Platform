"""Tests for Evidence-First Response Modes, Citation Verification, Retrieval Filtering & Quality Metrics."""

from __future__ import annotations

import io
from fastapi.testclient import TestClient

from app.evaluation.dataset import get_response_quality_samples
from app.evaluation.metrics import RAGMetricsEvaluator
from app.generation.prompt_templates import (
    CONVERSATIONAL_GAP_SYSTEM_PROMPT,
    SYSTEM_GROUNDING_PROMPT,
    format_context_passages,
)
from app.guardrails.citations import CitationExtractor
from app.guardrails.output_guard import OutputGuardrail
from app.guardrails.relevance import RelevanceGate, UNSUPPORTED_REFUSAL_MESSAGE
from app.intelligence.router import QueryRouter
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.hybrid import _deduplicate_chunks
from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.chat import RetrievedChunk
from app.schemas.document import TextChunk
from tests.helpers import register_and_login


def test_specific_policy_and_retention_queries_do_not_silently_fallback_to_general() -> None:
    """Policy/retention/SLA queries stay strict in strict_document mode and retrieve-first in hybrid mode."""
    router = QueryRouter()

    for q in [
        "What is the maximum retention period for support attachments?",
        "What SLA uptime guarantee applies to Enterprise accounts?",
        "What is the maximum attachment storage quota in our policy?",
    ]:
        strict_dec = router.classify(
            q,
            has_user_documents=True,
            is_llm_live=True,
            knowledge_mode="strict_document",
        )
        assert strict_dec.mode == "rag"
        assert strict_dec.skip_retrieval is False
        assert strict_dec.explicit_doc_intent is True
        assert strict_dec.allow_general_fallback is False

        hybrid_dec = router.classify(
            q,
            has_user_documents=True,
            is_llm_live=True,
            knowledge_mode="hybrid_knowledge",
        )
        assert hybrid_dec.mode == "rag"
        assert hybrid_dec.skip_retrieval is False
        assert hybrid_dec.allow_general_fallback is True

    # Empty workspace conceptual question routes to general_chat cleanly; active workspace retrieves first
    gen_empty = router.classify("How does an AI agent differ from a traditional chatbot?", has_user_documents=False, is_llm_live=True)
    assert gen_empty.mode == "general_chat"
    assert gen_empty.skip_retrieval is True

    gen_active = router.classify("How does an AI agent differ from a traditional chatbot?", has_user_documents=True, is_llm_live=True)
    assert gen_active.mode == "rag"
    assert gen_active.skip_retrieval is False
    assert gen_active.allow_general_fallback is True


def test_prompts_forbid_invented_retention_ranges_and_enforce_mode_separation() -> None:
    """Verify grounding and gap prompts explicitly ban speculative ranges, fake companies, and unattributed claims."""
    assert "30 days to several years" in SYSTEM_GROUNDING_PROMPT or "generic industry ranges" in SYSTEM_GROUNDING_PROMPT
    assert "General AI knowledge:" in SYSTEM_GROUNDING_PROMPT
    assert "INSUFFICIENT_EVIDENCE" in CONVERSATIONAL_GAP_SYSTEM_PROMPT
    assert "Do NOT invent generic industry ranges" in CONVERSATIONAL_GAP_SYSTEM_PROMPT
    assert "unrelated company names" in CONVERSATIONAL_GAP_SYSTEM_PROMPT


def test_bm25_ignores_stopword_only_matches_and_rrf_preserves_dense_score() -> None:
    """Stopword-only hits must not inflate BM25; multi-stage RRF must preserve dense_score."""
    bm25 = BM25Index()
    bm25.index_chunks(
        [
            TextChunk(
                chunk_id="c-space",
                document_id="d-space",
                text="Saturn has prominent icy rings in the outer solar system.",
                chunk_index=0,
                char_count=56,
                metadata={"filename": "astro.txt", "user_id": "u1"},
            )
        ]
    )
    # Query sharing only stopwords ("what", "is", "the", "for", "in") should match 0 chunks
    hits = bm25.search("What is the retention period for attachments in SaaS?", top_k=4, user_id="u1")
    assert hits == []

    dense_list = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Support attachments are retained for 90 days.",
            score=0.72,
            dense_score=0.72,
            filename="policy.pdf",
            page_number=12,
            chunk_index=0,
            retrieval_method="dense",
        )
    ]
    bm25_list = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Support attachments are retained for 90 days.",
            score=2.4,
            filename="policy.pdf",
            page_number=12,
            chunk_index=0,
            retrieval_method="bm25",
        )
    ]
    fused = reciprocal_rank_fusion([dense_list, bm25_list])
    assert len(fused) == 1
    assert fused[0].dense_score == 0.72


def test_dedup_and_context_budget_preserve_distinct_evidence() -> None:
    """Near-duplicate overlapping chunks are deduplicated while context budget protects top evidence."""
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Enterprise retention period for support attachments is strictly 180 calendar days under compliance policy.",
            score=0.9,
            filename="policy.pdf",
            page_number=4,
            chunk_index=0,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="d1",
            text="Enterprise retention period for support attachments is strictly 180 calendar days under compliance policy.",
            score=0.88,
            filename="policy.pdf",
            page_number=4,
            chunk_index=1,
        ),
        RetrievedChunk(
            chunk_id="c3",
            document_id="d2",
            text="X" * 3000,
            score=0.4,
            filename="appendix.pdf",
            page_number=9,
            chunk_index=0,
        ),
    ]
    deduped = _deduplicate_chunks(chunks)
    assert [c.chunk_id for c in deduped] == ["c1", "c3"]

    bounded = format_context_passages(deduped, max_context_chars=1200)
    assert "180 calendar days" in bounded
    assert len(bounded) <= 1350


def test_citation_extraction_grouped_refs_year_guard_and_page_mismatch() -> None:
    """Verify grouped citations parse cleanly, years like [2026] are ignored, and page mismatches flag."""
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Attachments expire after 90 days in archival vaults.",
            score=0.85,
            filename="retention.pdf",
            page_number=12,
            chunk_index=0,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="d1",
            text="Billing invoices are kept for 7 years for tax audits.",
            score=0.8,
            filename="retention.pdf",
            page_number=15,
            chunk_index=1,
        ),
    ]
    answer = (
        "In [2026], attachments expire after 90 days [Source 1, Page 99] "
        "while billing records remain archived for 7 years [Source 1, 2]."
    )
    citations, valid, invalid, page_mismatches = CitationExtractor.extract_citations_detailed(answer, chunks)
    assert valid == [1, 2]
    assert invalid == []  # [2026] was NOT falsely flagged as a phantom citation!
    assert page_mismatches == [1]  # Page 99 vs authoritative Page 12
    assert citations[0].page_number == 12


def test_output_guardrail_verifies_claim_attribution_and_unverified_numbers() -> None:
    """OutputGuardrail detects misattributed chunk claims, unverified numbers, and General AI knowledge citations."""
    guard = OutputGuardrail()
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Support tickets are triaged within 4 hours for Enterprise customers.",
            score=0.9,
            filename="sla.pdf",
            page_number=2,
            chunk_index=0,
        ),
        RetrievedChunk(
            chunk_id="c2",
            document_id="d1",
            text="Standard tier workspaces support up to 25 team members.",
            score=0.82,
            filename="sla.pdf",
            page_number=5,
            chunk_index=1,
        ),
    ]

    # Wrong chunk cited + unverified number (999 days)
    bad_answer = (
        "Support attachments are deleted after 999 days and Standard workspaces allow 25 team members [Source 1]."
    )
    val, _ = guard.validate(bad_answer, chunks)
    assert val.claim_attribution_warnings
    assert "999" in val.unverified_numbers

    # Properly attributed + isolated General AI knowledge block passes cleanly
    good_answer = (
        "Support tickets are triaged within 4 hours for Enterprise customers [Source 1, Page 2], "
        "and Standard tier supports 25 team members [Source 2, Page 5].\n\n"
        "General AI knowledge: Tiered SLAs typically separate initial triage response from final resolution targets."
    )
    val_good, cits = guard.validate(good_answer, chunks)
    assert val_good.is_grounded is True
    assert val_good.hallucination_risk == "low"
    assert len(cits) == 2


def test_response_modes_in_chat_pipeline_grounded_vs_insufficient(client: TestClient) -> None:
    """End-to-end verification of DOCUMENT_GROUNDED and INSUFFICIENT_EVIDENCE response modes."""
    base = TestClient(client.app)
    _, headers = register_and_login(base, name="Quality Mode Tester")

    ws_id = base.post("/api/v1/workspaces", json={"name": "Policy Vault"}, headers=headers).json()["id"]
    up = base.post(
        f"/api/v1/documents/upload?workspace_id={ws_id}",
        headers=headers,
        files={
            "file": (
                "retention_policy.txt",
                io.BytesIO(
                    b"Asterloop Enterprise Policy: Billing audit logs are preserved for 7 years. "
                    b"Critical P1 outages have a 15 minute initial triage SLA."
                ),
                "text/plain",
            )
        },
    )
    assert up.status_code == 201

    # 1. Missing fact (maximum retention period for support attachments) MUST trigger INSUFFICIENT_EVIDENCE
    insufficient = base.post(
        "/api/v1/chat/completions",
        headers=headers,
        json={
            "workspace_id": ws_id,
            "message": "What is the maximum retention period for support attachments?",
            "strategy": "hybrid_rerank",
        },
    )
    assert insufficient.status_code == 200
    ins_data = insufficient.json()
    assert ins_data["guardrails"]["unsupported_question"] is True
    assert ins_data["guardrails"]["response_mode"] == "INSUFFICIENT_EVIDENCE"
    assert ins_data["citations"] == []
    assert UNSUPPORTED_REFUSAL_MESSAGE in ins_data["answer"]

    # 2. General knowledge question triggers GENERAL_KNOWLEDGE
    general = base.post(
        "/api/v1/chat/completions",
        headers=headers,
        json={
            "workspace_id": ws_id,
            "message": "How does an AI agent differ from a traditional chatbot?",
        },
    )
    assert general.status_code == 200
    assert general.json()["guardrails"]["response_mode"] == "GENERAL_KNOWLEDGE"


def test_response_quality_metrics_and_suite() -> None:
    """Verify citation_accuracy, abstention_accuracy, numerical_accuracy scorers and evaluation suite."""
    suite = get_response_quality_samples()
    categories = {s.category for s in suite}
    assert {
        "direct",
        "numerical",
        "missing_info",
        "multi_doc",
        "conflicting",
        "general_knowledge",
        "hallucination_trap",
        "citation",
    }.issubset(categories)

    metrics = RAGMetricsEvaluator()
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            document_id="d1",
            text="Default chunk size is 500 characters with 50 characters overlap.",
            score=0.9,
            filename="guide.md",
            page_number=3,
            chunk_index=0,
        )
    ]

    cit_ok = metrics.evaluate_citation_accuracy(
        answer="Default chunk size is 500 characters with 50 overlap [Source 1, Page 3].",
        retrieved_chunks=chunks,
        response_mode="DOCUMENT_GROUNDED",
    )
    assert cit_ok.score >= 0.9

    cit_missing = metrics.evaluate_citation_accuracy(
        answer="Default chunk size is 500 characters.",
        retrieved_chunks=chunks,
        response_mode="DOCUMENT_GROUNDED",
    )
    assert cit_missing.score == 0.0

    abs_clean = metrics.evaluate_abstention_accuracy(
        answer="The uploaded documents do not specify the maximum retention period for support attachments.",
        response_mode="INSUFFICIENT_EVIDENCE",
        expect_abstention=True,
    )
    assert abs_clean.score == 1.0

    abs_filler = metrics.evaluate_abstention_accuracy(
        answer="The uploaded documents do not specify this. However, many SaaS companies retain files for 30 days [Source 1].",
        response_mode="INSUFFICIENT_EVIDENCE",
        expect_abstention=True,
    )
    assert abs_filler.score < 0.8

    num_ok = metrics.evaluate_numerical_accuracy(
        answer="Chunk size is 500 characters with 50 overlap.",
        ground_truth="Default chunk size is 500 with 50 overlap.",
        contexts=["Default chunk size is 500 characters with 50 characters overlap."],
    )
    assert num_ok.score == 1.0

    num_hallucinated = metrics.evaluate_numerical_accuracy(
        answer="Chunk size is 500 characters with 9999 overlap.",
        ground_truth="Default chunk size is 500 with 50 overlap.",
        contexts=["Default chunk size is 500 characters with 50 characters overlap."],
    )
    assert num_hallucinated.score < num_ok.score
