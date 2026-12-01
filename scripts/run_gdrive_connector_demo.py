"""Interactive demonstration script for Google Drive Manual Import Connector (Milestone 5B).

Demonstrates:
1. Inspecting Google Drive connector status and available remote files.
2. Manually importing astronomy.pdf from Google Drive into the RAG pipeline.
3. Segmenting, embedding with FastEmbed, and dual-indexing into Qdrant & BM25 with multi-tenancy.
4. Asking complex astronomy questions and receiving verified answers with page citations.
5. Verifying cross-tenant security isolation.
"""

import os
import sys
from pathlib import Path

# Add backend directory to sys.path and enforce testing/offline mock settings
backend_dir = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(backend_dir))
os.environ["APP_ENV"] = "testing"
os.environ["GROQ_API_KEY"] = ""  # Enforce offline mock mode for instant deterministic run

from fastapi.testclient import TestClient
from app.main import create_app


def print_banner(text: str) -> None:
    print(f"\n{'=' * 80}\n  {text}\n{'=' * 80}")


def main() -> None:
    print_banner("Milestone 5B Demo: Google Drive Connector with Manual Import")
    app = create_app()
    client = TestClient(app)

    # Step 1: Check Connector Status
    print("\n[Step 1] Inspecting Google Drive Connector Status...")
    status_resp = client.get("/api/v1/connectors/gdrive/status")
    print(f"Status Code: {status_resp.status_code}")
    print(f"Status Details: {status_resp.json()}")

    # Step 2: List Remote Drive Files
    print("\n[Step 2] Listing Remote Files in Google Drive...")
    files_resp = client.get("/api/v1/connectors/gdrive/files")
    files_data = files_resp.json()
    print(f"Total Discovered Files: {files_data['total_files']} (Mode: {files_data['mode']})")
    for f in files_data["files"]:
        support_str = "SUPPORTED" if f["is_supported"] else "UNSUPPORTED"
        print(f"  • [{f['id']}] {f['name']} ({f['mime_type']}) - {support_str}")

    # Step 3: Manually Import astronomy.pdf
    user_id = "astro_researcher_42"
    print(f"\n[Step 3] Manually Importing 'astronomy.pdf' for user '{user_id}'...")
    import_resp = client.post(
        "/api/v1/connectors/gdrive/import",
        json={
            "file_id": "gdrive-astronomy-101",
            "strategy": "recursive",
            "chunk_size": 350,
            "chunk_overlap": 40,
            "user_id": user_id,
        },
        headers={"X-User-Id": user_id},
    )
    import_result = import_resp.json()
    print(f"Import Status: {import_result['status']}")
    print(f"Filename: {import_result['filename']}")
    ingest_meta = import_result["ingestion"]
    print(f"Total Chunks Created: {ingest_meta['total_chunks']}")
    print(f"Total Characters: {ingest_meta['total_characters']}")
    print(f"Ingestion Latency: {ingest_meta['duration_ms']} ms")

    # Step 4: Ask an Astronomy Question to the RAG Chatbot
    query = "What happens when a massive star collapses, and what is an event horizon?"
    print(f"\n[Step 4] Querying Chatbot with Astronomy Question:")
    print(f"Question: '{query}'")

    chat_resp = client.post(
        "/api/v1/chat/completions",
        json={
            "message": query,
            "strategy": "hybrid_rerank",
            "top_k": 3,
            "user_id": user_id,
        },
        headers={"X-User-Id": user_id},
    )
    chat_data = chat_resp.json()
    print(f"\nUnsupported Question Flag: {chat_data['guardrails']['unsupported_question']}")
    print(f"Hallucination Risk: {chat_data['guardrails']['hallucination_risk']}")
    print(f"\nChatbot Response:\n{chat_data['answer']}")

    print("\nInline Citations Generated:")
    for cit in chat_data["citations"]:
        print(f"  • [Source {cit['citation_index']}] -> {cit['filename']} (Page {cit['page_number']}): \"{cit['quote_snippet'][:70]}...\"")

    # Step 5: Multi-Tenant Security Verification
    print(f"\n[Step 5] Verifying Strict Multi-Tenant Isolation with 'unauthorized_user'...")
    unauth_resp = client.post(
        "/api/v1/chat/completions",
        json={
            "message": query,
            "strategy": "hybrid",
            "top_k": 3,
            "user_id": "unauthorized_user",
        },
        headers={"X-User-Id": "unauthorized_user"},
    )
    unauth_data = unauth_resp.json()
    print(f"Sources retrieved for unauthorized user: {len(unauth_data['sources'])}")
    print(f"Unsupported Question Flag: {unauth_data['guardrails']['unsupported_question']}")
    print(f"Response to unauthorized user:\n{unauth_data['answer'][:150]}...")

    print_banner("Milestone 5B Demonstration Completed Successfully!")


if __name__ == "__main__":
    main()
