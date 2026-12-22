"""Mandatory end-to-end regression tests for Ragvion resume intelligence,
multi-document retrieval, factual accuracy, email quality, evidence classification,
conflict/missing-info handling, and non-destructive email editing (Scenarios A-G).
"""

from __future__ import annotations

import io
import json
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.api.deps import get_llm_client
from app.chunking.recursive import RecursiveChunker
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import GroqLLMClient
from app.guardrails.relevance import RelevanceGate
from app.ingestion.parsers import PDFParser
from app.intelligence.evidence_organizer import (
    build_semantic_evidence_brief,
    classify_document_intent,
    classify_document_type,
    detect_evidence_conflicts,
    expand_section_evidence,
)
from app.intelligence.provenance import resolve_response_classification, resolve_source_types
from app.intelligence.writing_intelligence import (
    build_writing_plan,
    build_writing_plan_directive,
    clean_external_writing_artifact,
    evaluate_writing_quality,
    verify_external_writing_grounding,
)
from app.main import app
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import ChatMessage, RetrievedChunk
from app.schemas.document import Document, DocumentMetadata
from tests.helpers import create_guest_session, register_and_login
from tests.test_exhaustive_retrieval import _build_full_88_row_pdf_bytes


REALISTIC_RESUME_TEXT = """Kaushal Kumar
Ranchi, Jharkhand | +91-6203077667 | kaushalkr.585@gmail.com

Professional Summary
AI & Backend Engineer (Computer Science graduate) with hands-on experience developing RAG applications and multi-agent code review systems. Skilled in Python, FastAPI, retrieval pipelines, LLM integration, and backend engineering.

Technical Skills
Languages: Python, TypeScript, SQL
AI / ML: Machine Learning, RAG, LangGraph, Multi-Agent Systems, RAGAS, OpenCV
Retrieval: Qdrant, FastEmbed, BM25, Hybrid Search, Reciprocal Rank Fusion, Cross-Encoder Reranking
Backend: FastAPI, REST APIs, SSE, SQLAlchemy, Pydantic, PostgreSQL
Frontend & Tools: Next.js, React.js, Tailwind CSS, Docker, Pytest, Git

Projects
Ragvion – Multi-Tenant RAG Platform Live Demo | GitHub
Python, FastAPI, LangGraph, Qdrant, BM25, Groq, PostgreSQL, Docker
• Developed a multi-tenant RAG platform with JWT/Google OAuth2 authentication, workspace isolation, Google Drive sync, and document ingestion across 6 formats and 4 chunking strategies.
• Combined dense retrieval, BM25, reciprocal rank fusion, and cross-encoder reranking, increasing context recall from 81.7% to 95.0% on a 30-sample evaluation.
• Implemented a 10-node LangGraph workflow with SSE streaming, query transformation, relevance gating, grounded generation, inline citations, and prompt-injection defenses.
• Added asynchronous RAGAS evaluation and trace-based observability across 4 retrieval strategies and 5 metrics; reached a 90.0% evaluation pass rate (0.952 score) with 175 passing Pytest checks.

Nexarion – Multi-Agent Code Review Platform Live Demo | GitHub
Python, FastAPI, React, TypeScript, NVIDIA Nemotron, PostgreSQL
• Designed a centralized orchestration engine coordinating seven specialized agents for security, code quality, performance, documentation, and test analysis.
• Tested the GitHub-integrated pipeline on 7 PRs; three 1.1K-line PR reviews averaged 19 findings in 150 seconds.
• Introduced diff-aware analysis with changed-line mapping, AST-based semantic caching, duplicate suppression, and severity prioritization to focus reviews on actionable findings.
• Built parallel dispatch with FastAPI APIs and PostgreSQL persistence so independent agent analyses run concurrently and findings remain available for follow-up.

Experience
Rashtriya Ispat Nigam Limited (RINL) – Vizag Steel Plant
Data Analyst Intern (May 2025 – June 2025)
• Analyzed industrial plant datasets using SQL joins, filters, and aggregations to validate and deliver operational throughput reports.

NIST University
Computer Vision and Machine Learning Intern (July 2024 – August 2024)
• Processed 5,000 images using Python and OpenCV for image preprocessing and computer vision workflows.
• Trained and evaluated a CNN-based image classification model, achieving 87% validation accuracy.

Education
NIST University – B.Tech in Computer Science and Engineering | CGPA: 7.8/10 (Nov 2022 – Apr 2026)

Certifications
• Apna College Prime – AI/ML Program (March 2026 – October 2026)
• Claude Academy – Claude Code 101 (Completed: 23 September 2026)
• Kaggle – Intro to Deep Learning (September 2026)
"""

BACKEND_JD_TEXT = """Job Description: Entry-Level Backend Engineer
About the Role
We are looking for a Backend Engineer to build scalable REST APIs and multi-tenant data services.

Responsibilities
- Design and maintain FastAPI microservices and Python backend architecture.
- Implement authentication, authorization, and tenant isolation backed by PostgreSQL.
- Optimize database schemas, SQL queries, and asynchronous API workflows.

Required Qualifications
- Strong proficiency in Python, FastAPI, REST APIs, and PostgreSQL.
- Experience with backend authentication, multi-tenancy, and automated API testing.
- Familiarity with Docker and distributed or parallel processing is a plus.
- 3+ years of production Kubernetes experience preferred.
"""

DATA_ANALYST_JD_TEXT = """Job Description: Junior Data Analyst
Role Overview
Seeking a Data Analyst to support operational reporting, data validation, and business intelligence.

Key Responsibilities
- Write SQL joins, filters, and aggregations across operational datasets.
- Validate industrial or business metrics and prepare recurring throughput reports.

Requirements
- Hands-on experience with SQL, data validation, and operational reporting.
"""

CV_ENGINEER_JD_TEXT = """Job Description: Computer Vision & Machine Learning Engineer
What You Will Do
- Build image preprocessing pipelines using Python and OpenCV.
- Train, evaluate, and improve CNN image classification models on visual datasets.

Required Skills
- Practical experience with OpenCV, CNNs, deep learning, and image classification evaluation.
"""


def _make_doc_chunks(
    doc_id: str,
    filename: str,
    text: str,
    user_id: str = "u1",
    workspace_id: str = "ws1",
):
    doc = Document(
        document_id=doc_id,
        text=text,
        metadata=DocumentMetadata(
            filename=filename,
            file_type=".pdf",
            file_size_bytes=len(text),
            page_count=1,
            sha256_hash=f"sha-{doc_id}",
        ),
    )
    chunks = RecursiveChunker(500, 50).chunk_document(doc, {1: text})
    for c in chunks:
        c.metadata.update({"user_id": user_id, "workspace_id": workspace_id})
    return chunks


def _build_harness(extra_docs: Optional[List[tuple[str, str, str]]] = None):
    embedder = FastEmbedBGEProvider()
    vs = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="test_ragvion_reg")
    bm25 = BM25Index(enable_db_sync=False)
    reranker = CrossEncoderReranker(force_fallback=True, offline_fallback=True)
    retriever = HybridRetriever(vector_store=vs, embedder=embedder, bm25_index=bm25, reranker=reranker)
    gate = RelevanceGate()

    all_chunks = _make_doc_chunks("resume-doc", "Kaushal_Kumar_Resume.pdf", REALISTIC_RESUME_TEXT)

    hr_bytes = _build_full_88_row_pdf_bytes()
    hr_txt, hr_pages, hr_pmap = PDFParser().parse(hr_bytes, "DOC-20260616-WA0003.pdf")
    hr_doc = Document(
        document_id="hr-doc",
        text=hr_txt,
        metadata=DocumentMetadata(
            filename="DOC-20260616-WA0003.pdf",
            file_type=".pdf",
            file_size_bytes=len(hr_bytes),
            page_count=hr_pages,
            sha256_hash="sha-hr",
        ),
    )
    hr_chunks = RecursiveChunker(500, 50).chunk_document(hr_doc, hr_pmap)
    for c in hr_chunks:
        c.metadata.update({"user_id": "u1", "workspace_id": "ws1"})
    all_chunks.extend(hr_chunks)

    for doc_id, fname, text in (extra_docs or []):
        all_chunks.extend(_make_doc_chunks(doc_id, fname, text))

    vectors = embedder.embed_documents([c.text for c in all_chunks])
    vs.upsert_chunks(all_chunks, vectors)
    bm25.index_chunks(all_chunks)
    return retriever, bm25, gate


def _parse_sse(raw: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev = "message"
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_raw = line.split(":", 1)[1].strip()
        if data_raw:
            events.append({"event": ev, "data": json.loads(data_raw)})
    return events


def test_a_ai_engineer_resume_plus_hr_pdf():
    """Test A: AI Engineer email retrieves IBM HR + Resume, selects Ragvion, Nexarion & CVML intern, and verifies DOCUMENT_GROUNDED."""
    retriever, bm25, gate = _build_harness()
    query = "Write an application email for an entry-level AI Engineer position at IBM using my resume."

    ret = retriever.search_with_metrics(
        query=query,
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "hr-doc"],
        user_id="u1",
        workspace_id="ws1",
    )
    sec_chunks, sec_plan, applied = expand_section_evidence(
        bm25,
        query=query,
        retrieved_chunks=ret.results,
        user_id="u1",
        workspace_id="ws1",
        document_ids=["resume-doc", "hr-doc"],
    )
    assert applied is True
    assert any("swati.sharma11@ibm.com" in c.text for c in sec_chunks)
    assert any("Ragvion" in c.text for c in sec_chunks)
    assert any("Nexarion" in c.text for c in sec_chunks)

    assessment = gate.assess_evidence(query=query, chunks=sec_chunks)
    assert assessment.is_supported is True
    assert assessment.evidence_level == "sufficient"

    plan = build_writing_plan(query, sec_chunks)
    assert plan.extracted_recipient_email == "swati.sharma11@ibm.com"
    assert (plan.target_min_words, plan.target_max_words) == (150, 220)
    joined_labels = " | ".join(plan.selected_item_labels)
    assert "Ragvion" in joined_labels
    assert "Nexarion" in joined_labels
    assert "Computer Vision and Machine Learning Intern" in joined_labels

    # Grounded 165-word body email (excluding signature) with accurate Ragvion & Nexarion identities
    ai_email = (
        "To: swati.sharma11@ibm.com\n"
        "Subject: Application for Entry-Level AI Engineer Position\n\n"
        "Dear Hiring Team,\n\n"
        "I am applying for an entry-level AI Engineer opportunity at IBM. As a Computer Science graduate "
        "focused on applied AI systems, I have independently built production-oriented RAG and multi-agent "
        "platforms using Python, FastAPI, and LangGraph.\n\n"
        "In Ragvion, a multi-tenant RAG platform, I combined dense retrieval, BM25, reciprocal rank fusion, "
        "and cross-encoder reranking inside a 10-node LangGraph workflow with evaluation and observability, "
        "increasing context recall from 81.7% to 95.0% and reaching a 90.0% RAGAS evaluation pass rate. "
        "In Nexarion, a multi-agent AI code review and repository intelligence platform, I designed an "
        "orchestration engine coordinating seven specialized agents with diff-aware analysis, semantic caching, "
        "and severity prioritization, averaging 19 findings in 150 seconds across 1.1K-line pull requests.\n\n"
        "Previously, as a Computer Vision and Machine Learning Intern at NIST University (July 2024 – August 2024), "
        "I processed 5,000 images with OpenCV and trained a CNN reaching 87% validation accuracy. My resume is "
        "attached, and I welcome discussing how I can contribute to IBM.\n\n"
        "Best regards,\n"
        "Kaushal Kumar\n"
        "Ranchi, Jharkhand\n"
        "Phone: +91-6203077667\n"
        "Email: kaushalkr.585@gmail.com"
    )
    qa = evaluate_writing_quality(ai_email, plan, source_text="\n".join(c.text for c in sec_chunks))
    assert qa.passed, f"Expected QA pass, got {qa}"
    assert 150 <= qa.word_count <= 220, f"Word count out of 150-220 range: {qa.word_count}"

    verif = verify_external_writing_grounding(ai_email, sec_chunks, plan)
    assert verif.status == "grounded", f"Expected grounded, got {verif}"
    source_types = resolve_source_types(
        conversation_mode="rag",
        answer=ai_email,
        verified_document_citations=verif.verified_citations,
        conversation_context_used=False,
    )
    resp_type, ground_status, resp_mode = resolve_response_classification(
        conversation_mode="rag",
        unsupported_question=False,
        source_types=source_types,
        verified_document_citations=verif.verified_citations,
        answer=ai_email,
        evidence_available=True,
        partially_grounded=(verif.status == "partial"),
    )
    assert resp_mode == "DOCUMENT_GROUNDED"
    assert resp_type == "document_grounded"
    assert ground_status == "grounded"

    # Cross-project misattribution (attributing Nexarion's seven agents to Ragvion) MUST NOT be DOCUMENT_GROUNDED
    misattributed_email = ai_email.replace(
        "combining dense retrieval", ""
    ).replace(
        "In Ragvion, a multi-tenant RAG platform, I combined dense retrieval, BM25, reciprocal rank fusion, and cross-encoder reranking inside a 10-node LangGraph workflow with evaluation and observability, increasing context recall from 81.7% to 95.0% and reaching a 90.0% RAGAS evaluation pass rate.",
        "In Ragvion, I coordinated seven specialized agents achieving 19 findings in 150 seconds.",
    )
    bad_verif = verify_external_writing_grounding(misattributed_email, sec_chunks, plan)
    assert bad_verif.status == "partial"
    assert any(u.startswith("project_misattribution:ragvion") for u in bad_verif.unverified_claims)


def test_b_backend_engineer_resume_plus_jd():
    """Test B: Backend Engineer email preserves Resume + Job Description separately and highlights backend architecture/APIs/DB."""
    retriever, bm25, gate = _build_harness([
        ("jd-backend", "Backend_Engineer_JD.pdf", BACKEND_JD_TEXT),
    ])
    query = "Write an application email for the Backend Engineer position using my resume and the job description."
    ret = retriever.search_with_metrics(
        query=query,
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "jd-backend"],
        user_id="u1",
        workspace_id="ws1",
    )
    sec_chunks, sec_plan, applied = expand_section_evidence(
        bm25,
        query=query,
        retrieved_chunks=ret.results,
        user_id="u1",
        workspace_id="ws1",
        document_ids=["resume-doc", "jd-backend"],
    )
    assert applied is True
    assert any(c.document_id == "jd-backend" and c.section == "Job Description" for c in sec_chunks)
    assert any(c.document_id == "resume-doc" and "Projects" in (c.section or "") for c in sec_chunks)
    assert gate.assess_evidence(query=query, chunks=sec_chunks).is_supported is True

    brief = build_semantic_evidence_brief(sec_chunks, sec_plan, query=query)
    assert "SOURCE SEPARATION (JOB DESCRIPTION vs RESUME)" in brief

    plan = build_writing_plan(query, sec_chunks)
    assert plan.role_profile == "backend_engineer"
    joined_labels = " | ".join(plan.selected_item_labels)
    assert "Ragvion" in joined_labels and "Nexarion" in joined_labels


def test_c_data_analyst_resume_plus_jd():
    """Test C: Data Analyst prioritizes RINL SQL/reporting internship and does not force irrelevant AI projects."""
    retriever, bm25, gate = _build_harness([
        ("jd-analyst", "Data_Analyst_JD.pdf", DATA_ANALYST_JD_TEXT),
    ])
    query = "Write an application email for the Data Analyst role using my resume and job description."
    ret = retriever.search_with_metrics(
        query=query,
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "jd-analyst"],
        user_id="u1",
        workspace_id="ws1",
    )
    sec_chunks, _, applied = expand_section_evidence(
        bm25,
        query=query,
        retrieved_chunks=ret.results,
        user_id="u1",
        workspace_id="ws1",
        document_ids=["resume-doc", "jd-analyst"],
    )
    assert applied is True
    assert any(c.document_id == "jd-analyst" for c in sec_chunks)
    assert any("RINL" in c.text and "SQL joins" in c.text for c in sec_chunks)
    assert gate.assess_evidence(query=query, chunks=sec_chunks).is_supported is True

    plan = build_writing_plan(query, sec_chunks)
    assert plan.role_profile == "data_analyst"
    assert plan.selected_item_labels, "Expected RINL internship to be selected"
    assert "Data Analyst Intern" in plan.selected_item_labels[0]
    assert not any("Nexarion" in lbl for lbl in plan.selected_item_labels)


def test_d_computer_vision_engineer_resume_plus_jd():
    """Test D: Computer Vision Engineer prioritizes CVML internship, OpenCV, CNN, and verified 87% accuracy."""
    retriever, bm25, gate = _build_harness([
        ("jd-cv", "CV_Engineer_JD.pdf", CV_ENGINEER_JD_TEXT),
    ])
    query = "Write an application email for a Computer Vision Engineer role using my resume and the job description."
    ret = retriever.search_with_metrics(
        query=query,
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "jd-cv"],
        user_id="u1",
        workspace_id="ws1",
    )
    sec_chunks, _, applied = expand_section_evidence(
        bm25,
        query=query,
        retrieved_chunks=ret.results,
        user_id="u1",
        workspace_id="ws1",
        document_ids=["resume-doc", "jd-cv"],
    )
    assert applied is True
    assert any("5,000 images" in c.text and "87%" in c.text for c in sec_chunks)
    assert gate.assess_evidence(query=query, chunks=sec_chunks).is_supported is True

    plan = build_writing_plan(query, sec_chunks)
    assert plan.role_profile == "ml_engineer"
    assert plan.selected_item_labels
    assert "Computer Vision and Machine Learning Intern" in plan.selected_item_labels[0]


def test_e_conflicting_information_detected_and_flagged():
    """Test E: Conflicting details across uploaded documents are detected and prevent silent DOCUMENT_GROUNDED."""
    outdated_resume = REALISTIC_RESUME_TEXT.replace(
        "CGPA: 7.8/10", "CGPA: 8.6/10"
    ).replace(
        "May 2025 – June 2025", "May 2024 – July 2024"
    ).replace(
        "87% validation accuracy", "93% validation accuracy"
    )
    chunks_current = _make_doc_chunks("res-1", "Resume_2026.pdf", REALISTIC_RESUME_TEXT)
    chunks_old = _make_doc_chunks("res-2", "Resume_2025_Old.pdf", outdated_resume)
    retrieved = [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            text=c.text,
            score=0.92,
            filename=str(c.metadata.get("filename")),
            page_number=1,
            chunk_index=c.chunk_index,
            section="Experience / Education",
        )
        for c in (chunks_current + chunks_old)
    ]

    conflicts = detect_evidence_conflicts(retrieved, query="Write an application email using my resume")
    assert len(conflicts) >= 3
    assert any("CGPA" in c for c in conflicts)
    assert any("data analyst intern" in c.lower() for c in conflicts)
    assert any("CNN validation accuracy" in c for c in conflicts)

    plan = build_writing_plan("Write an AI Engineer application email using my resume.", retrieved)
    assert plan.conflicting_information
    directive = build_writing_plan_directive(plan)
    assert "CONFLICTING INFORMATION GUARDRAIL" in directive

    # Email that silently picks 93% without noting the conflict is downgraded to PARTIALLY_GROUNDED (status='partial')
    silent_email = (
        "Subject: Application for AI Engineer\n\n"
        "Dear Hiring Team,\n\n"
        "I built Ragvion and Nexarion and achieved 93% validation accuracy on my CNN internship project.\n\n"
        "Best regards,\nKaushal Kumar"
    )
    verif = verify_external_writing_grounding(silent_email, retrieved, plan)
    assert verif.status == "partial"
    assert "unresolved_source_conflict" in verif.unverified_claims


def test_f_missing_information_and_unsupported_claim_handling():
    """Test F: Missing details are surfaced honestly without inventing facts or returning DOCUMENT_GROUNDED."""
    _, bm25, _ = _build_harness()
    chunks = [
        RetrievedChunk(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            text=c.text,
            score=0.9,
            filename="Kaushal_Kumar_Resume.pdf",
            page_number=1,
            chunk_index=c.chunk_index,
            section="Projects",
        )
        for c in bm25.get_chunks_for_user("u1", allowed_doc_ids={"resume-doc"})
    ]

    # 1. Missing recipient email for target company not in HR PDF
    plan_missing_hr = build_writing_plan(
        "Write an application email for an AI Engineer position at Anthropic using my resume.",
        chunks,
    )
    assert plan_missing_hr.extracted_recipient_email is None
    assert any("Anthropic" in m for m in plan_missing_hr.missing_information)

    # 2. Explicitly requesting 3 years of experience absent from resume is flagged
    plan_unsupported = build_writing_plan(
        "Write an AI Engineer email highlighting my 3 years of professional AI engineering experience.",
        chunks,
    )
    assert plan_unsupported.unsupported_claims_to_avoid

    # If an email includes unsupported claims, verification MUST NOT return DOCUMENT_GROUNDED
    email_with_unsupported_claim = (
        "Subject: AI Engineer Application\n\n"
        "Dear Hiring Team,\n\n"
        "I have 3 years of professional AI engineering experience and built Ragvion and Nexarion.\n\n"
        "Best regards,\nKaushal Kumar"
    )
    verif = verify_external_writing_grounding(email_with_unsupported_claim, chunks, plan_unsupported)
    assert verif.status == "partial"
    resp_type, ground_status, resp_mode = resolve_response_classification(
        conversation_mode="rag",
        unsupported_question=False,
        source_types=["document"],
        verified_document_citations=verif.verified_citations,
        answer=email_with_unsupported_claim,
        evidence_available=True,
        partially_grounded=(verif.status == "partial"),
    )
    assert resp_mode == "PARTIALLY_GROUNDED"
    assert resp_type == "partially_grounded"
    assert ground_status == "partial"

    # 3. Document type classifier accurately separates Resume, JD, HR Contact, Certificate
    assert classify_document_type(_make_doc_chunks("d1", "r.pdf", REALISTIC_RESUME_TEXT), "r.pdf") == "resume"
    assert classify_document_type(_make_doc_chunks("d2", "jd.pdf", BACKEND_JD_TEXT), "jd.pdf") == "job_description"
    assert (
        classify_document_type(
            _make_doc_chunks(
                "d3",
                "cert.pdf",
                "Certificate of Completion\nThis is to certify that Kaushal Kumar has successfully completed the AI/ML Program.",
            ),
            "cert.pdf",
        )
        == "certificate"
    )


def test_g_end_to_end_stream_and_non_destructive_email_editing():
    """Test G: End-to-end streaming generates DOCUMENT_GROUNDED email and Open Editor edit preserves content without mutating sources."""
    class _EmailMockLLM(GroqLLMClient):
        def __init__(self) -> None:
            super().__init__(api_key="test-key")
            self.allow_offline_mock = False

        @property
        def is_live(self) -> bool:
            return True

        async def generate_stream(self, query: str, context_chunks: List[RetrievedChunk], history=None, **kwargs):
            yield (
                "To: swati.sharma11@ibm.com\n"
                "Subject: Application for Entry-Level AI Engineer Position\n\n"
                "Dear Swati Sharma,\n\n"
                "I am applying for an entry-level AI Engineer role at IBM. "
                "I built Ragvion – Multi-Tenant RAG Platform with hybrid retrieval, reranking, and LangGraph, "
                "increasing context recall from 81.7% to 95.0%, and Nexarion – Multi-Agent Code Review Platform "
                "coordinating seven specialized agents averaging 19 findings in 150 seconds. "
                "I also completed a Computer Vision and Machine Learning Intern role at NIST University, "
                "processing 5,000 images with OpenCV and achieving 87% validation accuracy.\n\n"
                "Best regards,\n"
                "Kaushal Kumar\n"
                "Phone: +91-6203077667\n"
                "Email: kaushalkr.585@gmail.com"
            )

        async def generate_prompt(self, prompt: str, **kwargs) -> str:
            return (
                "To: swati.sharma11@ibm.com\n"
                "Subject: Application for AI Engineer Role at IBM\n\n"
                "Dear Hiring Team,\n\n"
                "Edited body focusing on Ragvion (95.0% recall) and Nexarion (seven specialized agents).\n\n"
                "Best regards,\n"
                "Kaushal Kumar\n"
                "Phone: +91-6203077667\n"
                "Email: kaushalkr.585@gmail.com"
            )

    app.dependency_overrides[get_llm_client] = lambda: _EmailMockLLM()
    try:
        with TestClient(app) as client:
            _, headers = register_and_login(client)
            ws_id = client.get("/api/v1/workspaces", headers=headers).json()[0]["id"]

            r1 = client.post(
                f"/api/v1/documents/upload?workspace_id={ws_id}&async_process=false",
                headers=headers,
                files={"file": ("Kaushal_Kumar_Resume.txt", io.BytesIO(REALISTIC_RESUME_TEXT.encode()), "text/plain")},
            )
            assert r1.status_code in (200, 201), r1.text
            res_doc_id = r1.json()["document_id"]

            hr_bytes = _build_full_88_row_pdf_bytes()
            r2 = client.post(
                f"/api/v1/documents/upload?workspace_id={ws_id}&async_process=false",
                headers=headers,
                files={"file": ("DOC-20260616-WA0003.pdf", io.BytesIO(hr_bytes), "application/pdf")},
            )
            assert r2.status_code in (200, 201), r2.text
            hr_doc_id = r2.json()["document_id"]

            stream_res = client.post(
                "/api/v1/chat/stream",
                headers=headers,
                json={
                    "message": "Write an application email for an entry-level AI Engineer position at IBM using my resume.",
                    "workspace_id": ws_id,
                    "document_ids": [res_doc_id, hr_doc_id],
                    "knowledge_mode": "strict_document",
                    "strategy": "hybrid_rerank",
                    "query_mode": "direct",
                    "top_k": 4,
                },
            )
            assert stream_res.status_code == 200
            events = _parse_sse(stream_res.text)
            meta = next(e["data"] for e in events if e["event"] == "metadata")
            final_text = meta.get("normalized_content") or "".join(
                e["data"]["delta"] for e in events if e["event"] == "token"
            )

            # Inferred "Dear Swati Sharma," was automatically sanitized to "Dear Hiring Team,"
            assert "Dear Swati Sharma," not in final_text
            assert "Dear Hiring Team," in final_text
            assert "swati.sharma11@ibm.com" in final_text
            assert "Ragvion" in final_text and "Nexarion" in final_text
            assert meta["response_type"] == "document_grounded"
            assert meta["grounding_status"] == "grounded"
            assert meta["guardrails"]["response_mode"] == "DOCUMENT_GROUNDED"

            # Open Editor edit modifies email cleanly without altering original uploaded documents
            doc_before = client.get(f"/api/v1/documents/{res_doc_id}/content", headers=headers).text
            edit_res = client.post(
                "/api/v1/chat/edit-document",
                headers=headers,
                json={
                    "content": final_text,
                    "action": "make_shorter",
                    "title": "Application for Entry-Level AI Engineer Position",
                },
            )
            assert edit_res.status_code == 200
            edited_content = edit_res.json()["content"]
            assert "Edited body focusing on Ragvion" in edited_content
            assert "Kaushal Kumar" in edited_content

            doc_after = client.get(f"/api/v1/documents/{res_doc_id}/content", headers=headers).text
            assert doc_after == doc_before

            # Guest mode parity check:
            # 1) Resume only (without HR PDF): emitting unverified HR email is caught as PARTIALLY_GROUNDED
            gid, _ = create_guest_session(client)
            up_guest = client.post(
                "/api/v1/guest/documents/upload",
                data={"guest_session_id": gid},
                files={"file": ("Kaushal_Kumar_Resume.txt", io.BytesIO(REALISTIC_RESUME_TEXT.encode()), "text/plain")},
            )
            assert up_guest.status_code in (200, 201), up_guest.text
            g_doc_id = up_guest.json()["document_id"]
            guest_partial = client.post(
                "/api/v1/guest/chat/stream",
                json={
                    "message": "Write an application email for an entry-level AI Engineer position at IBM using my resume.",
                    "guest_session_id": gid,
                    "document_ids": [g_doc_id],
                    "knowledge_mode": "hybrid_knowledge",
                    "strategy": "hybrid_rerank",
                    "query_mode": "direct",
                    "top_k": 4,
                    "include_demo_knowledge": False,
                },
            )
            assert guest_partial.status_code == 200
            gp_meta = next(e["data"] for e in _parse_sse(guest_partial.text) if e["event"] == "metadata")
            assert gp_meta["response_type"] == "partially_grounded"
            assert gp_meta["grounding_status"] == "partial"

            # 2) Resume + HR PDF in guest mode: verified recipient email -> DOCUMENT_GROUNDED
            up_guest_hr = client.post(
                "/api/v1/guest/documents/upload",
                data={"guest_session_id": gid},
                files={"file": ("DOC-20260616-WA0003.pdf", io.BytesIO(hr_bytes), "application/pdf")},
            )
            assert up_guest_hr.status_code in (200, 201), up_guest_hr.text
            g_hr_id = up_guest_hr.json()["document_id"]
            guest_stream = client.post(
                "/api/v1/guest/chat/stream",
                json={
                    "message": "Write an application email for an entry-level AI Engineer position at IBM using my resume.",
                    "guest_session_id": gid,
                    "document_ids": [g_doc_id, g_hr_id],
                    "knowledge_mode": "hybrid_knowledge",
                    "strategy": "hybrid_rerank",
                    "query_mode": "direct",
                    "top_k": 4,
                    "include_demo_knowledge": False,
                },
            )
            assert guest_stream.status_code == 200
            g_meta = next(e["data"] for e in _parse_sse(guest_stream.text) if e["event"] == "metadata")
            assert g_meta["response_type"] == "document_grounded"
            assert g_meta["grounding_status"] == "grounded"
    finally:
        app.dependency_overrides.clear()
