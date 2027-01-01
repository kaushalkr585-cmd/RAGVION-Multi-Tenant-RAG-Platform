"""Regression tests for grounding verifier negation handling, uncited multi-chunk
synthesis checks, pointer meta-sentences, and partial-support status mapping.
"""

from app.guardrails.output_guard import OutputGuardrail
from app.intelligence.provenance import resolve_response_classification
from app.schemas.chat import RetrievedChunk


POLICY_CHUNKS = [
    RetrievedChunk(
        chunk_id="p-1",
        document_id="doc-sec",
        text=(
            "Vendor Access Policy: External vendors may receive customer data only after "
            "documented business approval from the business owner."
        ),
        score=0.92,
        filename="03_security_policy.pdf",
        page_number=2,
        chunk_index=0,
    ),
    RetrievedChunk(
        chunk_id="p-2",
        document_id="doc-cust",
        text=(
            "Vendor Security Review: Before any data transfer, every vendor must pass the "
            "organization's security review process."
        ),
        score=0.89,
        filename="04_customer_handling.pdf",
        page_number=1,
        chunk_index=0,
    ),
    RetrievedChunk(
        chunk_id="p-3",
        document_id="doc-sec",
        text=(
            "Restricted Data Rule: No external sharing of restricted data is permitted. "
            "Unapproved personal cloud storage tools are prohibited."
        ),
        score=0.87,
        filename="03_security_policy.pdf",
        page_number=3,
        chunk_index=1,
    ),
]


def test_no_negation_matches_never_without_false_contradiction():
    guard = OutputGuardrail()
    answer = (
        "1. Documented business approval is required from the business owner [Source 1].\n"
        "2. The vendor must pass the organization's security review process before data transfer [Source 2].\n"
        "Restricted data must never be shared with external vendors, and unapproved cloud storage tools cannot be used [Source 3]."
    )
    val, cits = guard.validate(answer=answer, chunks=POLICY_CHUNKS)
    assert val.unsupported_claims == [], f"Unexpected unsupported claims: {val.unsupported_claims}"
    assert val.support_classification == "fully_supported"
    assert len(cits) == 3
    assert val.is_grounded is True


def test_no_abbreviation_does_not_mask_real_negation_flip():
    guard = OutputGuardrail()
    chunks = [
        RetrievedChunk(
            chunk_id="n-1",
            document_id="doc-1",
            text="No. 1 priority is allowing external vendors access to customer data after approval.",
            score=0.9,
            filename="policy.pdf",
            page_number=1,
            chunk_index=0,
        )
    ]
    flipped = "External vendors must never access customer data after approval [Source 1]."
    val, _ = guard.validate(answer=flipped, chunks=chunks)
    assert val.is_grounded is False
    assert val.unsupported_claims


def test_uncited_multi_chunk_synthesis_and_pointer_meta_sentence():
    guard = OutputGuardrail()
    answer = (
        "A vendor may receive customer data only after documented business approval from the "
        "business owner and passing the vendor security review process before data transfer.\n\n"
        "These requirements are outlined in the security policy document."
    )
    val, _ = guard.validate(answer=answer, chunks=POLICY_CHUNKS)
    assert val.unsupported_claims == [], f"Expected multi-chunk synthesis to pass: {val.claim_verdicts}"
    assert val.support_classification == "fully_supported"


def test_uncited_unsupported_number_still_rejected():
    guard = OutputGuardrail()
    answer = (
        "Documented business approval is required from the business owner.\n"
        "All vendor security reviews must finish within 999 business days."
    )
    val, _ = guard.validate(answer=answer, chunks=POLICY_CHUNKS)
    assert val.is_grounded is False
    assert "999" in val.unverified_numbers
    assert val.unsupported_claims


def test_partial_claim_support_maps_to_partially_grounded_not_insufficient():
    # With partial_claim_support=True and zero citations -> PARTIALLY_GROUNDED (never DOCUMENT_GROUNDED)
    rt, gs, mode = resolve_response_classification(
        knowledge_mode="hybrid_knowledge",
        conversation_mode="rag",
        unsupported_question=False,
        source_types=[],
        verified_document_citations=[],
        answer="Documented business approval and security review are required.",
        evidence_available=True,
        partial_claim_support=True,
    )
    assert (rt, gs, mode) == ("partially_grounded", "partial", "PARTIALLY_GROUNDED")

    # Without partial_claim_support and zero citations -> still strictly INSUFFICIENT_EVIDENCE
    rt2, gs2, mode2 = resolve_response_classification(
        knowledge_mode="strict_document",
        conversation_mode="rag",
        unsupported_question=False,
        source_types=[],
        verified_document_citations=[],
        answer="An uncited claim.",
        evidence_available=True,
        partial_claim_support=False,
    )
    assert (rt2, gs2, mode2) == ("insufficient_evidence", "insufficient", "INSUFFICIENT_EVIDENCE")
