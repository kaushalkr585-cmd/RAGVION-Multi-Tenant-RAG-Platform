"""Regression tests for PDF table extraction, entity/email retrieval accuracy,
email draft unwrapping, content classification, and AI document editing."""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock

from app.chunking.recursive import RecursiveChunker
from app.guardrails.relevance import RelevanceGate
from app.ingestion.parsers import PDFParser
from app.intelligence.response_normalizer import (
    classify_content_type,
    normalize_response,
    unwrap_accidental_prose_code_fences,
)
from app.retrieval.hybrid import HybridRetriever, build_targeted_entity_query
from app.retrieval.sparse_bm25 import BM25Index, tokenize
from app.schemas.document import Document, DocumentMetadata


def _build_3page_hr_pdf_bytes() -> bytes:
    """Create a real 3-page PDF containing a columnar HR contact table (no external deps)."""
    def _esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def _page_stream(lines: list[tuple[int, int, str]]) -> bytes:
        ops = ["BT", "/F1 10 Tf"]
        for x, y, txt in lines:
            ops.append(f"1 0 0 1 {x} {y} Tm ({_esc(txt)}) Tj")
        ops.append("ET")
        return "\n".join(ops).encode("latin-1")

    page1 = _page_stream([
        (40, 760, "Company HR Directory - Page 1"),
        (40, 730, "Company"), (180, 730, "HR Contact"), (340, 730, "Email"),
        (40, 710, "Acme Corp"), (180, 710, "Rohan Mehta"), (340, 710, "rohan.mehta@acme.example"),
        (40, 690, "Infosys"), (180, 690, "Priya Nair"), (340, 690, "priya.nair@infosys.example"),
        (40, 670, "IBM"), (180, 670, "Swati Sharma"), (340, 670, "swati.sharma11@ibm.com"),
        (40, 650, "Wipro"), (180, 650, "Amit Verma"), (340, 650, "amit.verma@wipro.example"),
    ])
    page2 = _page_stream([
        (40, 760, "Company HR Directory - Page 2"),
        (40, 730, "Company"), (180, 730, "HR Contact"), (340, 730, "Email"),
        (40, 710, "TCS"), (180, 710, "Neha Gupta"), (340, 710, "neha.gupta@tcs.example"),
        (40, 690, "Oracle"), (180, 690, "Karan Singh"), (340, 690, "karan.singh@oracle.example"),
    ])
    page3 = _page_stream([
        (40, 760, "Company HR Directory - Page 3"),
        (40, 730, "Company"), (180, 730, "HR Contact"), (340, 730, "Email"),
        (40, 710, "Microsoft"), (180, 710, "Anjali Rao"), (340, 710, "anjali.rao@microsoft.example"),
    ])

    objs: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    objs.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n")
    objs.append(b"2 0 obj << /Type /Pages /Kids [4 0 R 6 0 R 8 0 R] /Count 3 >> endobj\n")
    objs.append(b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n")
    for idx, stream in enumerate([page1, page2, page3]):
        page_num = 4 + idx * 2
        content_num = page_num + 1
        objs.append(
            f"{page_num} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >> endobj\n".encode("latin-1")
        )
        objs.append(
            f"{content_num} 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        )

    out = BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(out.tell())
        out.write(obj)
    xref_pos = out.tell()
    out.write(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.write(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return out.getvalue()


def _index_hr_pdf(bm25: BM25Index, owner: str = "user_a", ws: str = "ws_a"):
    pdf_bytes = _build_3page_hr_pdf_bytes()
    parser = PDFParser()
    full_text, total_pages, page_texts = parser.parse(pdf_bytes, "DOC-20260616-WA0003.pdf")
    assert total_pages == 3
    assert "IBM" in page_texts[1]
    assert "swati.sharma11@ibm.com" in page_texts[1]

    # Verify IBM and its email stay bound on the same row line
    ibm_lines = [ln for ln in page_texts[1].splitlines() if "IBM" in ln]
    assert ibm_lines and "swati.sharma11@ibm.com" in ibm_lines[0], f"Row disconnected: {page_texts[1]}"
    assert "Row 3" in ibm_lines[0], f"Expected Row 3 label, got: {ibm_lines[0]}"

    doc = Document(
        document_id="doc-hr-1",
        text=full_text,
        metadata=DocumentMetadata(
            filename="DOC-20260616-WA0003.pdf",
            file_type=".pdf",
            file_size_bytes=len(pdf_bytes),
            page_count=total_pages,
            sha256_hash="testhash",
        ),
    )
    chunks = RecursiveChunker(chunk_size=300, chunk_overlap=40).chunk_document(doc, page_texts)
    for c in chunks:
        c.metadata["user_id"] = owner
        c.metadata["workspace_id"] = ws
    bm25.index_chunks(chunks)
    return chunks, page_texts


def test_tokenize_preserves_exact_email_and_domain():
    toks = tokenize("Find swati.sharma11@ibm.com from ibm.com")
    assert "swati.sharma11@ibm.com" in toks
    assert "ibm.com" in toks
    assert "ibm" in toks


def test_ibm_hr_email_retrieved_across_paraphrases_and_isolated():
    bm25 = BM25Index(enable_db_sync=False)
    _index_hr_pdf(bm25, owner="user_a", ws="ws_a")

    retriever = HybridRetriever(
        vector_store=MagicMock(),
        embedder=MagicMock(),
        bm25_index=bm25,
        reranker=None,
    )
    gate = RelevanceGate()

    paraphrases = [
        "Find the IBM HR email address from the uploaded PDF.",
        "What is the email address of IBM?",
        "Extract the IBM recruiter contact.",
        "Give me the HR contact for IBM.",
    ]
    for q in paraphrases:
        hits = retriever.search_secondary_targeted(
            query=q,
            top_k=4,
            user_id="user_a",
            workspace_id="ws_a",
        )
        assert hits, f"Expected hits for: {q}"
        assert any("swati.sharma11@ibm.com" in h.text for h in hits), f"Email missing for {q}: {hits}"
        top_ibm = next(h for h in hits if "swati.sharma11@ibm.com" in h.text)
        assert top_ibm.page_number == 1
        assert "Row 3" in top_ibm.text
        assessment = gate.assess_evidence(query=q, chunks=hits)
        assert assessment.is_supported, f"RelevanceGate falsely rejected {q}: {assessment.reason}"

    # Absent company must NOT be accepted as supported
    absent_q = "Find the SpaceX HR email address from the uploaded PDF."
    absent_hits = bm25.search(query=absent_q, top_k=4, user_id="user_a", workspace_id="ws_a")
    absent_assessment = gate.assess_evidence(query=absent_q, chunks=absent_hits)
    assert not absent_assessment.is_supported

    # Cross-tenant isolation: Tenant B gets zero hits
    other_tenant_hits = retriever.search_secondary_targeted(
        query="Find the IBM HR email address from the uploaded PDF.",
        top_k=4,
        user_id="user_b",
        workspace_id="ws_b",
    )
    assert other_tenant_hits == []


def test_build_targeted_entity_query_strips_noise():
    tq = build_targeted_entity_query("Find the IBM HR email address from the uploaded PDF.")
    assert tq is not None
    assert "IBM" in tq
    assert "email" in tq.lower()
    assert "uploaded" not in tq.lower()
    assert "pdf" not in tq.lower()


def test_email_draft_unwrapped_while_python_code_stays_code():
    fenced_email = (
        "Here is a draft you can send:\n\n"
        "```text\n"
        "Subject: Application for Entry-Level AI Engineer Position\n\n"
        "Dear Hiring Manager,\n\n"
        "I am writing to express my interest in AI engineering roles at IBM.\n\n"
        "Warm regards,\n"
        "Kaushal Kumar\n"
        "```"
    )
    resp = normalize_response(fenced_email, query="Write a professional outreach email to IBM")
    assert "```" not in resp.content
    assert "Subject: Application for Entry-Level AI Engineer Position" in resp.content
    assert resp.metadata.get("content_type") == "email_draft"

    python_code = (
        "Here is the Python helper:\n\n"
        "```python\n"
        "def send_email(addr: str) -> bool:\n"
        "    return '@' in addr\n"
        "```"
    )
    unwrapped_py, changed = unwrap_accidental_prose_code_fences(python_code)
    assert not changed
    assert "```python" in unwrapped_py
    assert classify_content_type("```python\nprint(1)\n```", query="Write python code") == "code"


def test_edit_document_endpoint_requires_auth_and_edits_without_new_conversation(client):
    from fastapi.testclient import TestClient
    from app.api.deps import get_llm_client
    from app.main import app

    unauth_client = TestClient(app)
    unauth = unauth_client.post(
        "/api/v1/chat/edit-document",
        json={"content": "Dear Team,\n\nHello.\n\nRegards,\nAlex", "action": "make_more_professional"},
    )
    assert unauth.status_code == 401

    fake_llm = MagicMock()
    fake_llm.is_live = True
    fake_llm._client = object()
    fake_llm.model = "mock-model"
    fake_llm.generate_prompt = AsyncMock(
        return_value=(
            "**Subject: Follow-Up**\n\n"
            "Dear Hiring Manager,\n\n"
            "Thank you for your time and consideration.\n\n"
            "Warm regards,\nAlex"
        )
    )
    app.dependency_overrides[get_llm_client] = lambda: fake_llm
    try:
        convs_before = client.get("/api/v1/chat/conversations").json()
        res = client.post(
            "/api/v1/chat/edit-document",
            json={
                "content": "Subject: Follow-Up\n\nHi,\n\nThanks.\n\nAlex",
                "action": "make_more_professional",
                "title": "Follow-Up",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert "Dear Hiring Manager" in data["content"]
        assert "```" not in data["content"]
        convs_after = client.get("/api/v1/chat/conversations").json()
        assert len(convs_after) == len(convs_before)
    finally:
        app.dependency_overrides.pop(get_llm_client, None)
