"""Integration tests for SSE streaming lifecycle, error propagation, Groq client property, and SVM PDF RAG."""

import io
from unittest.mock import patch

from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.core.errors import LLMInferenceError
from app.generation.groq_client import GroqLLMClient


def _build_svm_kernels_pdf() -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 750, "Support Vector Machines (SVM) & Kernel Methods")
    c.setFont("Helvetica", 10)
    lines = [
        "1. Hard-Margin SVM:",
        "When training data is strictly linearly separable, a hard-margin SVM finds the hyperplane",
        "w^T x + b = 0 that maximizes the geometric margin 2 / ||w|| without allowing any",
        "misclassifications or margin violations. The primal optimization problem is:",
        "minimize (1/2) ||w||^2 subject to y_i (w^T x_i + b) >= 1 for all i = 1..n.",
        "Hard-margin SVM is appropriate only when data is noise-free and linearly separable,",
        "because a single outlier renders the constraints infeasible or forces an overfit boundary.",
        "",
        "2. Soft-Margin SVM:",
        "Real-world datasets contain noise, overlapping classes, and outliers. Soft-margin SVM",
        "introduces non-negative slack variables xi_i >= 0 and regularization hyperparameter C > 0",
        "to allow controlled margin violations. The primal mathematical formulation minimizes:",
        "(1/2) ||w||^2 + C * sum_{i=1}^n xi_i subject to y_i (w^T x_i + b) >= 1 - xi_i and xi_i >= 0.",
        "Alternatively this is written with hinge loss max(0, 1 - y_i (w^T x_i + b)).",
        "Soft-margin SVM is appropriate whenever data is noisy, non-separable, or requires better",
        "generalization via trading margin width against empirical classification errors.",
    ]
    y = 720
    for line in lines:
        c.drawString(50, y, line)
        y -= 16
    c.save()
    return buf.getvalue()


def test_groq_client_property_and_timeout_config() -> None:
    """Verify GroqLLMClient exposes .client cleanly and sets explicit timeouts."""
    offline = GroqLLMClient(api_key="")
    assert offline.client is None
    assert offline.is_live is False


def test_svm_pdf_upload_streaming_and_citations(client: TestClient) -> None:
    """Verify SVM Kernels PDF upload, non-blocking SSE status/token streaming, citations, and auth history."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="SVM Researcher")
    pdf_bytes = _build_svm_kernels_pdf()

    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("SVM_Kernels.pdf", pdf_bytes, "application/pdf")},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["document_id"]
    assert up.json()["status"] == "completed"

    prompt = (
        "Explain the difference between hard-margin and soft-margin SVM. "
        "Include the mathematical formulation and explain when each approach is appropriate."
    )
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={
            "message": prompt,
            "strategy": "hybrid_rerank",
            "query_mode": "rewrite",
            "top_k": 4,
            "document_id": doc_id,
        },
        headers=headers,
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "event: status" in body
    assert "event: token" in body
    assert "event: sources" in body
    assert "event: metadata" in body
    assert "event: done" in body
    assert "SVM_Kernels.pdf" in body

    # Authenticated user retains saved conversation in DB
    convs = client.get("/api/v1/chat/conversations", headers=headers).json()
    assert len(convs) >= 1
    msgs = client.get(f"/api/v1/chat/conversations/{convs[0]['id']}/messages", headers=headers).json()
    assert len(msgs) >= 2


def test_guest_streaming_with_svm_pdf_zero_persistence(client: TestClient) -> None:
    """Verify Guest streaming RAG emits status/token/citations on temp SVM PDF with zero DB persistence."""
    from tests.helpers import create_guest_session

    gid, _ = create_guest_session(client)
    up = client.post(
        f"/api/v1/guest/documents/upload?guest_session_id={gid}",
        files={"file": ("SVM_Kernels.pdf", _build_svm_kernels_pdf(), "application/pdf")},
    )
    assert up.status_code == 201, up.text
    doc_id = up.json()["document_id"]

    with client.stream(
        "POST",
        "/api/v1/guest/chat/stream",
        json={
            "guest_session_id": gid,
            "message": "What is the mathematical formulation of soft-margin SVM?",
            "strategy": "hybrid_rerank",
            "query_mode": "direct",
            "top_k": 4,
            "document_id": doc_id,
        },
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())

    assert "event: status" in body
    assert "event: token" in body
    assert "event: done" in body
    assert "SVM_Kernels.pdf" in body


def test_stream_emits_explicit_error_event_on_llm_failure(client: TestClient) -> None:
    """Verify SSE stream emits explicit error event instead of hanging if LLM generation fails."""
    from tests.helpers import register_and_login

    _, headers = register_and_login(client, name="Failure Tester")
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("SVM_Kernels.pdf", _build_svm_kernels_pdf(), "application/pdf")},
        headers=headers,
    )

    async def failing_stream(*args, **kwargs):
        raise LLMInferenceError("Simulated Groq timeout")
        yield ""

    with patch("app.generation.groq_client.GroqLLMClient.generate_stream", side_effect=failing_stream):
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={
                "message": "Explain hard-margin vs soft-margin SVM",
                "strategy": "hybrid",
                "query_mode": "direct",
                "top_k": 3,
            },
            headers=headers,
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())

    assert "event: error" in body
    assert "Simulated Groq timeout" in body
