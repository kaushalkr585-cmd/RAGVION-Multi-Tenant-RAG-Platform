"""Regression tests for semantic intent understanding, plain-text PDF section tracking,
evidence organization, project-vs-internship separation, presentation directives,
source attribution, and multi-tenant isolation.
"""

from app.chunking.base import BaseChunker
from app.chunking.recursive import RecursiveChunker
from app.generation.prompt_templates import format_context_passages
from app.intelligence.evidence_organizer import (
    build_semantic_evidence_brief,
    classify_document_intent,
    expand_section_evidence,
)
from app.intelligence.response_intelligence import (
    analyze_response_intent,
    build_format_directive,
)
from app.retrieval.sparse_bm25 import BM25Index
from app.schemas.chat import RetrievedChunk
from app.schemas.document import Document, DocumentMetadata

RESUME_TEXT = """Kaushal Kumar
Ranchi, Jharkhand | +91-6203077667 | kaushalkr.585@gmail.com
LinkedIn | GitHub
Professional Summary
Computer Science graduate with experience building backend applications using Python and FastAPI.
Technical Skills
Languages: Python, TypeScript, SQL
AI / ML: Machine Learning, RAG, LangGraph, Multi-Agent Systems, RAGAS, OpenCV
Retrieval: Qdrant, FastEmbed, BM25, Hybrid Search, Reciprocal Rank Fusion, Cross-Encoder Reranking
Backend: FastAPI, REST APIs, SSE, SQLAlchemy, Pydantic, PostgreSQL
Frontend & Tools: Next.js, React.js, Tailwind CSS, Docker, Pytest, Git
Projects
Ragvion – Multi-Tenant RAG Platform
Python, FastAPI, LangGraph, Qdrant, BM25, Groq, PostgreSQL, Docker
• Developed a multi-tenant RAG platform with JWT/Google OAuth2 authentication, workspace isolation, and Google Drive sync.
• Combined dense retrieval, BM25, reciprocal rank fusion, and cross-encoder reranking, increasing context recall from 81.7% to 95.0% on a 30-sample evaluation.
• Implemented a 10-node LangGraph workflow with SSE streaming, query transformation, relevance gating, grounded generation, and inline citations.
• Added asynchronous RAGAS evaluation across 4 retrieval strategies and 5 metrics; reached a 90.0% evaluation pass rate (0.952 score) with 175 passing Pytest checks.
Nexarion – Multi-Agent Code Review Platform
Python, FastAPI, React, TypeScript, NVIDIA Nemotron, PostgreSQL
• Designed a centralized orchestration engine coordinating seven specialized agents for security, code quality, performance, documentation, and test analysis.
• Tested the GitHub-integrated pipeline on 7 PRs; three 1.1K-line PR reviews averaged 19 findings in 150 seconds.
• Introduced diff-aware analysis with changed-line mapping, AST-based semantic caching, duplicate suppression, and severity prioritization.
• Built parallel dispatch with FastAPI APIs and PostgreSQL persistence so independent agent analyses run concurrently.
Experience
Rashtriya Ispat Nigam Limited (RINL) – Vizag Steel Plant
Data Analyst Intern
May 2025 – June 2025
• Analyzed industrial plant datasets using SQL joins, filters, and aggregations to validate and deliver operational throughput reports.
NIST University
Computer Vision and Machine Learning Intern
July 2024 – August 2024
• Processed 5,000 images using Python and OpenCV for image preprocessing and computer vision workflows.
• Trained and evaluated a CNN-based image classification model, achieving 87% validation accuracy.
Education
NIST University
B.Tech in Computer Science and Engineering | CGPA: 7.8/10
Certifications
• Apna College Prime – AI/ML Program (March 2026 – October 2026)
• Claude Academy – Claude Code 101 (Completed: 23 September 2026)
"""

HR_TABLE_TEXT = """COMPANY NAME | HR EMAIL ID
--- | ---
Row 1 | COMPANY NAME: Cognizant | HR EMAIL ID: hr@cognizant.example
Row 3 | COMPANY NAME: IBM | HR EMAIL ID: swati.sharma11@ibm.com
"""


def _build_bm25_with_resume_and_hr() -> BM25Index:
    bm25 = BM25Index(enable_db_sync=False)
    r_doc = Document(
        document_id="resume-doc",
        text=RESUME_TEXT,
        metadata=DocumentMetadata(
            filename="Kaushal_Kumar_Resume.pdf",
            file_type=".pdf",
            file_size_bytes=len(RESUME_TEXT),
            page_count=1,
            sha256_hash="r-sha",
        ),
    )
    h_doc = Document(
        document_id="hr-doc",
        text=HR_TABLE_TEXT,
        metadata=DocumentMetadata(
            filename="DOC-20260616-WA0003.pdf",
            file_type=".pdf",
            file_size_bytes=len(HR_TABLE_TEXT),
            page_count=1,
            sha256_hash="h-sha",
        ),
    )
    r_chunks = RecursiveChunker(500, 50).chunk_document(r_doc, {1: RESUME_TEXT})
    h_chunks = RecursiveChunker(500, 50).chunk_document(h_doc, {1: HR_TABLE_TEXT})
    for c in r_chunks + h_chunks:
        c.metadata.update({"user_id": "user_a", "workspace_id": "ws_a"})
    bm25.index_chunks(r_chunks + h_chunks)
    return bm25


def test_plain_text_section_headings_extracted_for_breadcrumbs():
    headings = BaseChunker.extract_headings(RESUME_TEXT)
    titles = [h["title"] for h in headings]
    assert "Projects" in titles
    assert "Experience" in titles
    assert "Education" in titles
    assert "Technical Skills" in titles
    assert "Certifications" in titles


def test_all_seven_required_intents_and_evidence_separation():
    bm25 = _build_bm25_with_resume_and_hr()
    hr_seed = [
        RetrievedChunk(
            chunk_id="hr-0",
            document_id="hr-doc",
            text=HR_TABLE_TEXT,
            score=0.95,
            dense_score=0.66,
            filename="DOC-20260616-WA0003.pdf",
            page_number=1,
            chunk_index=0,
        )
    ]

    # 1. What projects are mentioned in my resume?
    q1 = "What projects are mentioned in my resume?"
    c1, p1, ok1 = expand_section_evidence(
        bm25, query=q1, retrieved_chunks=hr_seed,
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc", "hr-doc"],
    )
    assert ok1 and p1.intent == "project_list" and p1.preferred_format == "numbered_sections"
    joined1 = "\n".join(c.text for c in c1)
    assert "Ragvion" in joined1 and "Nexarion" in joined1
    assert "Data Analyst Intern" not in joined1
    assert "Computer Vision and Machine Learning Intern" not in joined1
    assert "swati.sharma11@ibm.com" not in joined1
    brief1 = build_semantic_evidence_brief(c1, p1)
    assert "numbered sections" in brief1.lower()
    assert "Do NOT output a rigid Markdown table" in brief1
    assert "Do NOT classify internships" in brief1

    # 2. Describe each project.
    q2 = "Describe each project."
    c2, p2, ok2 = expand_section_evidence(
        bm25, query=q2, retrieved_chunks=[],
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc"],
    )
    assert ok2 and p2.intent == "project_detail"
    joined2 = "\n".join(c.text for c in c2)
    assert "Ragvion" in joined2 and "Nexarion" in joined2
    assert "95.0%" in joined2 and "150 seconds" in joined2
    assert "Data Analyst Intern" not in joined2

    # 3. Which internships have I completed?
    q3 = "Which internships have I completed?"
    c3, p3, ok3 = expand_section_evidence(
        bm25, query=q3, retrieved_chunks=[],
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc", "hr-doc"],
    )
    assert ok3 and p3.intent == "internship_list" and p3.preferred_format == "bullets"
    joined3 = "\n".join(c.text for c in c3)
    assert "RINL" in joined3 and "Computer Vision and Machine Learning Intern" in joined3
    assert "Ragvion – Multi-Tenant RAG Platform" not in joined3
    assert "Nexarion – Multi-Agent Code Review Platform" not in joined3

    # 4. What technologies did I use in each project?
    q4 = "What technologies did I use in each project?"
    c4, p4, ok4 = expand_section_evidence(
        bm25, query=q4, retrieved_chunks=[],
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc"],
    )
    assert ok4 and p4.intent == "technology_by_project"
    joined4 = "\n".join(c.text for c in c4)
    assert "Technical Skills" in joined4
    assert "LangGraph" in joined4 and "NVIDIA Nemotron" in joined4

    # 5. What achievements and metrics are mentioned?
    q5 = "What achievements and metrics are mentioned?"
    c5, p5, ok5 = expand_section_evidence(
        bm25, query=q5, retrieved_chunks=[],
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc"],
    )
    assert ok5 and p5.intent == "achievements"
    joined5 = "\n".join(c.text for c in c5)
    assert "95.0%" in joined5 and "87%" in joined5 and "19 findings" in joined5

    # 6. Compare the projects in my resume.
    q6 = "Compare the projects in my resume."
    c6, p6, ok6 = expand_section_evidence(
        bm25, query=q6, retrieved_chunks=[],
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc"],
    )
    assert ok6 and p6.intent == "project_comparison" and p6.preferred_format == "comparison_table"
    brief6 = build_semantic_evidence_brief(c6, p6)
    assert "Markdown comparison table" in brief6
    assert "Data Analyst Intern" not in "\n".join(c.text for c in c6)

    # 7. Write a professional application email using my resume.
    q7 = "Write a professional application email using my resume."
    c7, p7, ok7 = expand_section_evidence(
        bm25, query=q7, retrieved_chunks=hr_seed,
        user_id="user_a", workspace_id="ws_a", document_ids=["resume-doc", "hr-doc"],
    )
    assert ok7 and p7.intent == "application_email" and p7.preferred_format == "email_draft"
    joined7 = "\n".join(c.text for c in c7)
    assert "Ragvion" in joined7 and "Nexarion" in joined7
    assert "RINL" in joined7 and "swati.sharma11@ibm.com" in joined7
    brief7 = build_semantic_evidence_brief(c7, p7)
    assert "NEVER wrap the email inside code fences" in brief7


def test_context_xml_includes_section_attribute_and_no_forced_table_directive():
    bm25 = _build_bm25_with_resume_and_hr()
    chunks, plan, applied = expand_section_evidence(
        bm25,
        query="What projects are mentioned in my resume?",
        retrieved_chunks=[],
        user_id="user_a",
        workspace_id="ws_a",
        document_ids=["resume-doc"],
    )
    assert applied and plan.intent == "project_list"
    ctx_xml = format_context_passages(chunks)
    assert 'section="Projects"' in ctx_xml
    assert 'file="Kaushal_Kumar_Resume.pdf"' in ctx_xml
    assert 'page="1"' in ctx_xml

    spec = analyze_response_intent("What projects are mentioned in my resume?")
    directive = build_format_directive(spec, knowledge_mode="hybrid_knowledge")
    assert "Do NOT default to a Markdown table" in directive


def test_section_expansion_preserves_tenant_isolation():
    bm25 = _build_bm25_with_resume_and_hr()
    chunks, _, applied = expand_section_evidence(
        bm25,
        query="What projects are mentioned in my resume?",
        retrieved_chunks=[],
        user_id="user_b",
        workspace_id="ws_b",
        document_ids=["resume-doc"],
    )
    assert not applied
    assert chunks == []
