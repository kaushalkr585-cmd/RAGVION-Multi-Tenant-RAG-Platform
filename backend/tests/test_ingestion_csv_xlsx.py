"""CSV & XLSX Ingestion, Content Validation & Spreadsheet QA Tests."""

import io
import openpyxl
from fastapi.testclient import TestClient


def test_csv_upload_and_retrieval(client: TestClient) -> None:
    csv_bytes = (
        "service,owner,sla_uptime,region\n"
        "rag-gateway,Kushal,99.95%,us-east-1\n"
        "vector-worker,Priya,99.99%,eu-west-1\n"
    ).encode("utf-8")

    res = client.post(
        "/api/v1/documents/upload",
        files={"file": ("services_sla.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res.status_code == 201
    assert res.json()["total_chunks"] >= 1
    assert res.json()["status"] == "completed"

    chat = client.post(
        "/api/v1/chat/completions",
        json={"message": "Who owns vector-worker and what is its sla_uptime?", "strategy": "hybrid"},
    )
    assert chat.status_code == 200
    assert any(s["filename"] == "services_sla.csv" for s in chat.json()["sources"])


def test_xlsx_upload_and_validation(client: TestClient) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "QuarterlyRevenue"
    ws.append(["Quarter", "RevenueUSD", "Notes"])
    ws.append(["Q3-2026", "1450000", "Enterprise SaaS expansion"])
    buf = io.BytesIO()
    wb.save(buf)
    xlsx_bytes = buf.getvalue()

    res = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "financials.xlsx",
                io.BytesIO(xlsx_bytes),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert res.status_code == 201
    assert res.json()["total_chunks"] >= 1

    # Forged PDF magic header rejected
    bad_pdf = client.post(
        "/api/v1/documents/upload",
        files={"file": ("forged.pdf", io.BytesIO(b"NOT_A_PDF_HEADER"), "application/pdf")},
    )
    assert bad_pdf.status_code == 400
