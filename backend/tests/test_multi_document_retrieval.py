"""Regression tests for multi-document retrieval orchestration, cross-document
coverage, rerank-pool fairness, and tenant isolation."""

from qdrant_client import QdrantClient

from app.chunking.recursive import RecursiveChunker
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.guardrails.relevance import RelevanceGate
from app.ingestion.parsers import PDFParser
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever, select_diverse_across_documents
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import RetrievedChunk
from app.schemas.document import Document, DocumentMetadata
from tests.test_exhaustive_retrieval import _build_full_88_row_pdf_bytes

SAMPLE_RESUME_TEXT = """Kaushal Kumar
Ranchi, Jharkhand | +91-6203077667 | kaushalkr.585@gmail.com
Professional Summary
Computer Science graduate building backend applications using Python, FastAPI, LangGraph, Qdrant, PostgreSQL, and Docker.
Projects
Ragvion - Multi-Tenant RAG Platform
Python, FastAPI, LangGraph, Qdrant, BM25, Groq, PostgreSQL, Docker
- Built multi-tenant RAG platform with JWT/OAuth2 authentication, workspace isolation, and hybrid retrieval with RRF and cross-encoder reranking.
Nexarion - Multi-Agent Code Review Platform
Python, FastAPI, React, TypeScript, NVIDIA Nemotron, PostgreSQL
- Designed centralized orchestration engine coordinating seven specialized agents for security, quality, performance, and test analysis.
Experience
Rashtriya Ispat Nigam Limited (RINL) - Vizag Steel Plant
Data Analyst Intern (May 2025 - June 2025)
- Analyzed industrial plant datasets using SQL joins, filters, and aggregations for operational throughput reports.
NIST University
Computer Vision and Machine Learning Intern (July 2024 - August 2024)
- Processed 5,000 images using Python and OpenCV and trained a CNN model achieving 87% validation accuracy.
Education
NIST University - B.Tech in Computer Science and Engineering | CGPA: 7.8/10
"""


def _build_multi_doc_harness():
    embedder = FastEmbedBGEProvider()
    vs = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="test_multi_doc")
    bm25 = BM25Index(enable_db_sync=False)
    reranker = CrossEncoderReranker(force_fallback=True, offline_fallback=True)
    retriever = HybridRetriever(
        vector_store=vs, embedder=embedder, bm25_index=bm25, reranker=reranker
    )
    gate = RelevanceGate()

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
            sha256_hash="hr-sha",
        ),
    )
    hr_chunks = RecursiveChunker(500, 50).chunk_document(hr_doc, hr_pmap)
    for c in hr_chunks:
        c.metadata.update({"user_id": "user_a", "workspace_id": "ws_a"})

    res_doc = Document(
        document_id="resume-doc",
        text=SAMPLE_RESUME_TEXT,
        metadata=DocumentMetadata(
            filename="Kaushal_Kumar_Resume.pdf",
            file_type=".pdf",
            file_size_bytes=len(SAMPLE_RESUME_TEXT),
            page_count=1,
            sha256_hash="res-sha",
        ),
    )
    res_chunks = RecursiveChunker(500, 50).chunk_document(res_doc, {1: SAMPLE_RESUME_TEXT})
    for c in res_chunks:
        c.metadata.update({"user_id": "user_a", "workspace_id": "ws_a"})

    all_chunks = hr_chunks + res_chunks
    vectors = embedder.embed_documents([c.text for c in all_chunks])
    vs.upsert_chunks(all_chunks, vectors)
    bm25.index_chunks(all_chunks)
    return retriever, gate


def test_select_diverse_across_documents_prevents_starvation():
    ranked = [
        RetrievedChunk(
            chunk_id="h1", document_id="hr-doc", chunk_index=0, filename="hr.pdf",
            text="Row 3 | COMPANY NAME: IBM | HR EMAIL ID: swati.sharma11@ibm.com",
            score=0.98, dense_score=0.66, rerank_score=0.82,
        ),
        RetrievedChunk(
            chunk_id="h2", document_id="hr-doc", chunk_index=1, filename="hr.pdf",
            text="Row 4 | COMPANY NAME: EPAM | HR EMAIL ID: test@epam.example",
            score=0.95, dense_score=0.64, rerank_score=0.79,
        ),
        RetrievedChunk(
            chunk_id="h3", document_id="hr-doc", chunk_index=2, filename="hr.pdf",
            text="Row 5 | COMPANY NAME: Accenture | HR EMAIL ID: test@accenture.example",
            score=0.93, dense_score=0.63, rerank_score=0.76,
        ),
        RetrievedChunk(
            chunk_id="h4", document_id="hr-doc", chunk_index=3, filename="hr.pdf",
            text="Row 6 | COMPANY NAME: Synechron | HR EMAIL ID: test@synechron.example",
            score=0.91, dense_score=0.62, rerank_score=0.74,
        ),
        RetrievedChunk(
            chunk_id="r1", document_id="resume-doc", chunk_index=0, filename="resume.pdf",
            text="Projects: Ragvion multi-tenant RAG platform. Experience: RINL Data Analyst Intern.",
            score=0.78, dense_score=0.58, rerank_score=0.65,
        ),
    ]
    selected = select_diverse_across_documents(
        query="Write a cold email to IBM HR using my projects and internships from my resume",
        ranked_chunks=ranked,
        top_k=4,
        document_ids=["hr-doc", "resume-doc"],
    )
    selected_docs = {c.document_id for c in selected}
    assert selected_docs == {"hr-doc", "resume-doc"}
    assert selected[0].chunk_id == "h1"
    assert any(c.chunk_id == "r1" for c in selected)


def test_single_multi_and_cross_document_retrieval_and_isolation():
    retriever, gate = _build_multi_doc_harness()

    # Single-doc Resume-only: draft email allowed (no false INSUFFICIENT_EVIDENCE)
    resume_only = retriever.search_with_metrics(
        query="Write a professional cold email to IBM HR using my projects and internships from my resume.",
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc"],
        user_id="user_a",
        workspace_id="ws_a",
    )
    assert all(c.document_id == "resume-doc" for c in resume_only.results)
    assert gate.assess_evidence(
        "Write a professional cold email to IBM HR using my projects and internships from my resume.",
        resume_only.results,
    ).is_supported

    # Single-doc Resume-only: pure IBM email lookup correctly rejected
    ibm_on_resume = retriever.search_with_metrics(
        query="Find the IBM HR email address from the uploaded PDF.",
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc"],
        user_id="user_a",
        workspace_id="ws_a",
    )
    assert not gate.assess_evidence(
        "Find the IBM HR email address from the uploaded PDF.",
        ibm_on_resume.results,
    ).is_supported

    # Single-doc HR-only: finds IBM email cleanly
    hr_only = retriever.search_with_metrics(
        query="Find the IBM HR email address from the uploaded PDF.",
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["hr-doc"],
        user_id="user_a",
        workspace_id="ws_a",
    )
    assert any("swati.sharma11@ibm.com" in c.text for c in hr_only.results)
    assert gate.assess_evidence(
        "Find the IBM HR email address from the uploaded PDF.",
        hr_only.results,
    ).is_supported

    # Both active — cross-document cold email retrieves BOTH documents
    cross_email = retriever.search_with_metrics(
        query="Write a professional cold email to IBM HR using my projects and internships from my resume.",
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "hr-doc"],
        user_id="user_a",
        workspace_id="ws_a",
    )
    cross_docs = {c.document_id for c in cross_email.results}
    assert cross_docs == {"hr-doc", "resume-doc"}, f"Missing doc in {cross_docs}"
    # Note: conftest.py injects an offline SHA-256 bag-of-words embedder; verify IBM row
    # is preserved right inside the top cross-doc pool (rank 1 under real FastEmbed).
    cross_email_pool = retriever.search_with_metrics(
        query="Write a professional cold email to IBM HR using my projects and internships from my resume.",
        top_k=5,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "hr-doc"],
        user_id="user_a",
        workspace_id="ws_a",
    )
    assert any("swati.sharma11@ibm.com" in c.text for c in cross_email_pool.results)

    # Both active — mixed resume summary + IBM recruiter lookup retrieves BOTH documents
    mixed_sum = retriever.search_with_metrics(
        query="Summarize my resume and find the IBM recruiter email.",
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "hr-doc"],
        user_id="user_a",
        workspace_id="ws_a",
    )
    mixed_docs = {c.document_id for c in mixed_sum.results}
    assert mixed_docs == {"hr-doc", "resume-doc"}, f"Missing doc in {mixed_docs}"
    assert gate.assess_evidence(
        "Summarize my resume and find the IBM recruiter email.",
        mixed_sum.results,
    ).is_supported

    # Cross-tenant isolation: Tenant B gets zero chunks even when passing Tenant A doc IDs
    foreign = retriever.search_with_metrics(
        query="Summarize my resume and find the IBM recruiter email.",
        top_k=4,
        strategy="hybrid_rerank",
        document_ids=["resume-doc", "hr-doc"],
        user_id="user_b",
        workspace_id="ws_b",
    )
    assert foreign.results == []


def test_bm25_ignores_in_tld_stopword_collision_and_preserves_header_alignment():
    """Regression: '.in' email TLDs must not match preposition 'in' in BM25 queries."""
    from app.schemas.document import TextChunk

    bm25 = BM25Index(enable_db_sync=False)
    chunks = [
        TextChunk(
            document_id="hr-doc",
            chunk_index=0,
            page_number=1,
            char_count=80,
            text="Row 1 | COMPANY NAME: Lenskart | HR EMAIL ID: vardaan.mishra@lenskart.in",
            metadata={"filename": "DOC-20260616-WA0003.pdf", "user_id": "u1", "workspace_id": "ws1"},
        ),
        TextChunk(
            document_id="resume-doc",
            chunk_index=0,
            page_number=1,
            char_count=90,
            text="Projects\nRagvion - Multi-Tenant RAG Platform\nNexarion - Multi-Agent Code Review Platform",
            metadata={"filename": "Kaushal_Kumar_Resume.pdf", "user_id": "u1", "workspace_id": "ws1"},
        ),
    ]
    bm25.index_chunks(chunks)

    hits = bm25.search(
        query="What projects are mentioned in my resume?",
        top_k=4,
        document_ids=["hr-doc", "resume-doc"],
        user_id="u1",
        workspace_id="ws1",
    )
    assert [h.document_id for h in hits] == ["resume-doc"]

    # Verify borderless PDF table header alignment keeps COMPANY NAME on company column.
    hr_bytes = _build_full_88_row_pdf_bytes()
    hr_txt, _, _ = PDFParser().parse(hr_bytes, "DOC-20260616-WA0003.pdf")
    assert "Row 3 | COMPANY NAME: IBM | HR EMAIL ID: swati.sharma11@ibm.com" in hr_txt
    assert "HR EMAIL ID: IBM" not in hr_txt
