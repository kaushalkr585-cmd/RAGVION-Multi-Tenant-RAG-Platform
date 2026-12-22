"""Automated tests for Adaptive Writing Intelligence, recipient-aware style,
role-based content selection, adaptive word counts, follow-up refinement,
unsupported-claim protection, internal citation separation, and formatting hygiene.
"""

from app.intelligence.response_intelligence import analyze_response_intent
from app.intelligence.response_normalizer import normalize_response
from app.intelligence.writing_intelligence import (
    build_writing_plan,
    build_writing_plan_directive,
    clean_external_writing_artifact,
    evaluate_writing_quality,
    verify_external_writing_grounding,
)
from app.intelligence.provenance import resolve_response_classification, resolve_source_types
from app.schemas.chat import CitationItem, RetrievedChunk

RESUME_CHUNKS = [
    RetrievedChunk(
        chunk_id="r-contact",
        document_id="resume-doc",
        text="Kaushal Kumar\nRanchi, Jharkhand | +91-6203077667 | kaushalkr.585@gmail.com",
        score=0.95,
        filename="Kaushal_Kumar_Resume.pdf",
        page_number=1,
        chunk_index=0,
        section="Contact Information",
    ),
    RetrievedChunk(
        chunk_id="r-proj-1",
        document_id="resume-doc",
        text=(
            "Projects\n"
            "Ragvion – Multi-Tenant RAG Platform\n"
            "Python, FastAPI, LangGraph, Qdrant, BM25, Groq, PostgreSQL, Docker\n"
            "• Combined dense retrieval, BM25, RRF, and cross-encoder reranking (81.7% to 95.0% context recall).\n"
            "• Reached 90.0% RAGAS evaluation pass rate (0.952 score) with 175 passing Pytest checks."
        ),
        score=0.95,
        filename="Kaushal_Kumar_Resume.pdf",
        page_number=1,
        chunk_index=1,
        section="Projects",
    ),
    RetrievedChunk(
        chunk_id="r-proj-2",
        document_id="resume-doc",
        text=(
            "Nexarion – Multi-Agent Code Review Platform\n"
            "Python, FastAPI, React, TypeScript, NVIDIA Nemotron, PostgreSQL\n"
            "• Coordinated seven specialized agents; three 1.1K-line PR reviews averaged 19 findings in 150 seconds."
        ),
        score=0.94,
        filename="Kaushal_Kumar_Resume.pdf",
        page_number=1,
        chunk_index=2,
        section="Projects",
    ),
    RetrievedChunk(
        chunk_id="r-exp-1",
        document_id="resume-doc",
        text=(
            "Experience\n"
            "Rashtriya Ispat Nigam Limited (RINL) – Vizag Steel Plant\n"
            "Data Analyst Intern (May 2025 – June 2025)\n"
            "• Analyzed industrial plant datasets using SQL joins, filters, and aggregations for operational throughput reports."
        ),
        score=0.93,
        filename="Kaushal_Kumar_Resume.pdf",
        page_number=1,
        chunk_index=3,
        section="Internships",
    ),
    RetrievedChunk(
        chunk_id="r-exp-2",
        document_id="resume-doc",
        text=(
            "NIST University\n"
            "Computer Vision and Machine Learning Intern (July 2024 – August 2024)\n"
            "• Processed 5,000 images with Python and OpenCV; trained a CNN achieving 87% validation accuracy."
        ),
        score=0.92,
        filename="Kaushal_Kumar_Resume.pdf",
        page_number=1,
        chunk_index=4,
        section="Internships",
    ),
    RetrievedChunk(
        chunk_id="hr-ibm",
        document_id="hr-doc",
        text="Row 3 | COMPANY NAME: IBM | HR EMAIL ID: swati.sharma11@ibm.com",
        score=0.96,
        filename="DOC-20260616-WA0003.pdf",
        page_number=1,
        chunk_index=0,
        section="Contact Directory",
    ),
]


def test_a_hr_outreach_plan_and_quality():
    query = "Write an application email for an entry-level AI Engineer position at IBM using my resume."
    plan = build_writing_plan(query, RESUME_CHUNKS)
    assert plan.artifact_type == "email_draft"
    assert plan.recipient_category == "hr_recruiter"
    assert plan.technical_depth == "low"
    assert (plan.target_min_words, plan.target_max_words) == (120, 180)
    assert plan.extracted_recipient_email == "swati.sharma11@ibm.com"
    assert plan.should_omit_inline_citations is True
    # Prioritizes AI projects for an AI Engineer role.
    joined_labels = " | ".join(plan.selected_item_labels)
    assert "Ragvion" in joined_labels and "Nexarion" in joined_labels

    directive = build_writing_plan_directive(plan)
    assert "ZERO INTERNAL CITATIONS" in directive
    assert "swati.sharma11@ibm.com" in directive

    # Validate a concise, clean HR email passes automated QA.
    good_email = (
        "To: swati.sharma11@ibm.com\n"
        "Subject: Application for Entry-Level AI Engineer Position\n\n"
        "Dear Hiring Team,\n\n"
        "I am writing to apply for the entry-level AI Engineer position at IBM. "
        "As a Computer Science graduate focused on applied AI systems, I have built two projects "
        "aligned with production AI engineering.\n\n"
        "In Ragvion, I built a multi-tenant RAG platform using Python, FastAPI, and Qdrant that "
        "improved retrieval context recall from 81.7% to 95.0% across evaluation tests. "
        "In Nexarion, I developed a multi-agent code review system coordinating seven specialized "
        "agents to deliver structured, actionable pull-request feedback.\n\n"
        "I have also gained industry exposure as a Data Analyst Intern at RINL, working with SQL "
        "on operational datasets, and as a Computer Vision and Machine Learning Intern at NIST University. "
        "I would welcome the opportunity to discuss how my background can contribute to IBM's team. "
        "My resume is attached for your review.\n\n"
        "Best regards,\n"
        "Kaushal Kumar\n"
        "+91-6203077667\n"
        "kaushalkr.585@gmail.com"
    )
    report = evaluate_writing_quality(
        good_email, plan, source_text=" ".join(c.text for c in RESUME_CHUNKS)
    )
    assert report.passed, f"Expected pass, got: {report}"
    assert report.source_contamination_count == 0
    assert report.formatting_issues == []
    assert report.recipient_included is True


def test_b_technical_hiring_manager_uses_high_depth():
    query = "Write an email to a technical hiring manager at IBM explaining my engineering experience."
    plan = build_writing_plan(query, RESUME_CHUNKS)
    assert plan.recipient_category == "technical_hiring_manager"
    assert plan.technical_depth == "high"
    assert (plan.target_min_words, plan.target_max_words) == (150, 220)
    directive = build_writing_plan_directive(plan)
    assert "architecture" in directive.lower()
    assert "HIGH" in directive


def test_c_data_analyst_prioritizes_rinl_experience():
    query = "Write an application email for a Data Analyst position using my resume."
    plan = build_writing_plan(query, RESUME_CHUNKS)
    assert plan.target_role.lower() == "data analyst"
    assert plan.selected_item_labels, "Expected prioritized entries"
    assert "Data Analyst Intern" in plan.selected_item_labels[0]


def test_d_follow_up_refinement_preserves_prior_artifact():
    prior_email = (
        "To: swati.sharma11@ibm.com\n"
        "Subject: Application for Entry-Level AI Engineer Position\n\n"
        "Dear Hiring Team,\n\n"
        "I am applying for the AI Engineer role at IBM. I built Ragvion and Nexarion.\n\n"
        "Sincerely,\nKaushal Kumar"
    )
    history = [
        {"role": "user", "content": "Write an application email to IBM HR using my resume."},
        {"role": "assistant", "content": prior_email},
    ]
    query = "Make the previous IBM email shorter and more natural."
    plan = build_writing_plan(query, RESUME_CHUNKS, history=history)
    assert plan.is_follow_up_refinement is True
    assert plan.extracted_recipient_email == "swati.sharma11@ibm.com"
    assert plan.target_max_words < 180
    assert "natural" in plan.tone.lower()
    directive = build_writing_plan_directive(plan)
    assert "<previous_draft>" in directive
    assert "swati.sharma11@ibm.com" in directive


def test_e_unsupported_experience_years_claim_is_flagged():
    query = "Add three years of professional AI engineering experience to my email."
    prior_email = (
        "To: swati.sharma11@ibm.com\n"
        "Subject: Application for Entry-Level AI Engineer Position\n\n"
        "Dear Hiring Team,\n\nI am applying for IBM.\n\nBest regards,\nKaushal Kumar"
    )
    history = [{"role": "assistant", "content": prior_email}]
    plan = build_writing_plan(query, RESUME_CHUNKS, history=history)
    assert plan.unsupported_claims_to_avoid, "Should detect unsupported 3-year claim"
    directive = build_writing_plan_directive(plan)
    assert "UNSUPPORTED CLAIM GUARDRAIL" in directive

    # Quality gate must reject an email that falsely inserted "three years of experience".
    bad_email = prior_email.replace(
        "I am applying for IBM.",
        "I have three years of professional AI engineering experience and am applying for IBM.",
    )
    report = evaluate_writing_quality(
        bad_email, plan, source_text=" ".join(c.text for c in RESUME_CHUNKS)
    )
    assert not report.passed
    assert report.unsupported_claims_flagged


def test_f_formatting_strips_internal_citations_and_preserves_provenance():
    malformed = (
        "Subject: ** Application for Entry-Level AI Engineer Position\n"
        "**To:** [swati.sharma11@ibm.com](mailto:swati.sharma11@ibm.com)\n\n"
        "Dear Hiring Team,\n\n"
        "I built Ragvion boosting recall from 81.7% to 95.0% [Source 5]. "
        "In Nexarion, reviews averaged 19 findings in 150 seconds [Source 8, Page 1].\n\n"
        "Sincerely,\n"
        "Kaushal Kumar\n"
        "Email: kaushalkr.585@gmail.com [Source 1]"
    )
    cleaned = clean_external_writing_artifact(malformed, strip_citations=True)
    assert "Subject: Application for Entry-Level AI Engineer Position" in cleaned
    assert "Subject: **" not in cleaned
    assert "To: swati.sharma11@ibm.com" in cleaned
    assert "mailto:" not in cleaned
    assert "[Source" not in cleaned

    # End-to-end via normalize_response: external content is clean while internal citations remain intact!
    spec = analyze_response_intent("Write an application email to IBM HR using my resume.")
    cits = [
        CitationItem(
            citation_index=1,
            chunk_id="r-proj-1",
            document_id="resume-doc",
            filename="Kaushal_Kumar_Resume.pdf",
            page_number=1,
            quote_snippet="Ragvion...",
            score=0.95,
        )
    ]
    resp = normalize_response(
        malformed,
        spec,
        query="Write an application email to IBM HR using my resume.",
        sources=RESUME_CHUNKS,
        citations=cits,
    )
    assert "[Source" not in resp.content
    assert "Subject: **" not in resp.content
    assert "mailto:" not in resp.content
    assert len(resp.citations) == 1  # Internal provenance preserved!
    assert resp.metadata["content_type"] == "email_draft"


def test_recipient_variants_founder_professor_referral():
    founder_plan = build_writing_plan(
        "Write a cold email to a startup founder about my Ragvion project.", RESUME_CHUNKS
    )
    assert founder_plan.recipient_category == "startup_founder"
    assert founder_plan.technical_depth == "medium"

    prof_plan = build_writing_plan(
        "Write an outreach email to a professor about my computer vision research internship.",
        RESUME_CHUNKS,
    )
    assert prof_plan.recipient_category == "professor_researcher"
    assert prof_plan.technical_depth == "high"

    ref_plan = build_writing_plan(
        "Write a short referral request email to an alumni at IBM using my resume.",
        RESUME_CHUNKS,
    )
    assert ref_plan.recipient_category == "referral_contact"
    assert (ref_plan.target_min_words, ref_plan.target_max_words) == (80, 130)


def test_grounded_email_status_inferred_name_signature_and_cliches():
    source_text = "\n".join(c.text for c in RESUME_CHUNKS)
    raw_llm_email = (
        "To: swati.sharma11@ibm.com\n"
        "Subject: Application for Entry-Level AI Engineer Position\n\n"
        "Dear Swati Sharma,\n\n"
        "I am writing to express my interest in the entry-level AI Engineer role at IBM. "
        "I built Ragvion – Multi-Tenant RAG Platform (improving recall from 81.7% to 95.0%) "
        "and Nexarion – Multi-Agent Code Review Platform (19 findings in 150 seconds). "
        "I also completed a Data Analyst Intern role at RINL.\n\n"
        "These experiences have equipped me well. I would welcome the opportunity to discuss further.\n\n"
        "Sincerely, Kaushal Kumar +91-6203077667 kaushalkr.585@gmail.com"
    )
    plan = build_writing_plan(
        "Write an application email for an entry-level AI Engineer position at IBM using my resume.",
        RESUME_CHUNKS,
    )
    # 1. Anti-fabrication & signature cleaner repairs inferred name AND collapsed signature!
    cleaned = clean_external_writing_artifact(
        raw_llm_email,
        strip_citations=True,
        recipient_email=plan.extracted_recipient_email,
        source_text=source_text,
    )
    assert "Dear Swati Sharma," not in cleaned
    assert "Dear Hiring Team," in cleaned
    assert "Sincerely,\nKaushal Kumar\nPhone: +91-6203077667\nEmail: kaushalkr.585@gmail.com" in cleaned

    # 2. Genuine grounding verifier marks cleaned, fact-backed email as DOCUMENT_GROUNDED!
    verif = verify_external_writing_grounding(cleaned, RESUME_CHUNKS, plan)
    assert verif.status == "grounded", f"Expected grounded, got: {verif}"
    assert len(verif.verified_citations) >= 2
    source_types = resolve_source_types(
        conversation_mode="rag",
        answer=cleaned,
        verified_document_citations=verif.verified_citations,
        conversation_context_used=False,
    )
    resp_type, ground_status, resp_mode = resolve_response_classification(
        conversation_mode="rag",
        unsupported_question=False,
        source_types=source_types,
        verified_document_citations=verif.verified_citations,
        answer=cleaned,
        evidence_available=True,
    )
    assert resp_mode == "DOCUMENT_GROUNDED"
    assert ground_status == "grounded"
    assert resp_type == "document_grounded"

    # 3. Raw uncleaned draft with inferred name is honestly downgraded to PARTIAL (never falsely grounded!).
    uncleaned_verif = verify_external_writing_grounding(raw_llm_email, RESUME_CHUNKS, plan)
    assert uncleaned_verif.status == "partial"
    assert uncleaned_verif.inferred_recipient_name == "Swati Sharma"

    # 4. Completely ungrounded email is honestly marked INSUFFICIENT.
    fake_email = "To: nobody@fake.example\nSubject: Hi\n\nDear Team,\n\nI led quantum Mars rovers.\n\nBest,\nX"
    fake_verif = verify_external_writing_grounding(fake_email, RESUME_CHUNKS, plan)
    assert fake_verif.status == "insufficient"

    # 5. Clichés are caught by automated QA.
    report = evaluate_writing_quality(cleaned, plan, source_text=source_text)
    assert len(report.cliches_found) >= 3


def test_backend_engineer_prioritizes_both_projects():
    plan = build_writing_plan(
        "Write a Backend Engineer application email using my resume.", RESUME_CHUNKS
    )
    joined = " | ".join(plan.selected_item_labels)
    assert "Ragvion" in joined and "Nexarion" in joined
    directive = build_writing_plan_directive(plan)
    assert "MUST highlight" in directive
