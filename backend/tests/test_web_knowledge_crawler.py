"""Comprehensive unit, security, integration, and multi-tenant tests for Web Knowledge Crawler.

All network requests are strictly mocked via `httpx.MockTransport` and fake DNS resolvers —
zero real external network calls are made.
"""

from __future__ import annotations

import asyncio
import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_ingestion_pipeline,
    get_vector_store,
)
from app.crawler.extractor import (
    extract_page_markdown,
    parse_sitemap_xml,
)
from app.crawler.security import (
    CrawlFetchError,
    SSRFBlockedError,
    is_prohibited_ip,
    normalize_url,
    resolve_and_validate_ips,
    safe_fetch,
    validate_url_syntax_and_host,
)
from app.crawler.service import execute_crawl_job
from app.db.database import SessionLocal
from app.db.models import CrawlCollectionRecord, CrawlJobRecord, CrawlPageRecord, DocumentRecord
from app.guardrails.citations import CitationExtractor
from tests.helpers import register_and_login


def _fake_public_resolver(host: str, port: int):
    return ["93.184.216.34"]


# -------------------- 1. Security / SSRF Unit Tests --------------------

@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "javascript:alert(1)",
        "data:text/html,<h1>hi</h1>",
        "http://localhost/admin",
        "http://localhost.localdomain/",
        "http://127.0.0.1/secret",
        "http://10.0.0.1/",
        "http://172.16.0.5/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[fe80::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:169.254.169.254]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://internal-service/",
        "http://user:pass@example.com/",
        "https://example.com:8080/api",
        "https://example.com:22/",
        "not-a-url",
        "",
    ],
)
def test_ssrf_blocks_prohibited_urls(bad_url: str):
    with pytest.raises(SSRFBlockedError):
        validate_url_syntax_and_host(bad_url)


@pytest.mark.parametrize(
    "ip_addr,expected_blocked",
    [
        ("127.0.0.1", True),
        ("169.254.169.254", True),
        ("10.1.2.3", True),
        ("172.16.5.5", True),
        ("192.168.0.10", True),
        ("100.64.0.1", True),
        ("::1", True),
        ("fc00::1", True),
        ("fd12::1", True),
        ("fe80::1", True),
        ("::ffff:127.0.0.1", True),
        ("93.184.216.34", False),
        ("1.1.1.1", False),
    ],
)
def test_ip_classification(ip_addr: str, expected_blocked: bool):
    blocked, _ = is_prohibited_ip(ip_addr)
    assert blocked is expected_blocked


def test_dns_rebinding_mixed_public_and_private_ips_rejected():
    def _rebind_resolver(host: str, port: int):
        return ["93.184.216.34", "127.0.0.1"]

    with pytest.raises(SSRFBlockedError):
        resolve_and_validate_ips("evil.example.com", 443, resolver=_rebind_resolver)


def test_redirect_to_metadata_ip_is_blocked():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "docs.example.com":
            return httpx.Response(
                302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            )
        return httpx.Response(200, text="should never fetch")

    transport = httpx.MockTransport(handler)
    with pytest.raises(SSRFBlockedError):
        asyncio.run(
            safe_fetch(
                "https://docs.example.com/start",
                resolver=_fake_public_resolver,
                transport=transport,
            )
        )


def test_oversized_response_is_rejected():
    big_body = b"A" * 2048

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            content=big_body,
        )

    transport = httpx.MockTransport(handler)
    with pytest.raises(CrawlFetchError) as exc_info:
        asyncio.run(
            safe_fetch(
                "https://docs.example.com/huge",
                max_bytes=512,
                resolver=_fake_public_resolver,
                transport=transport,
            )
        )
    assert exc_info.value.code == "response_too_large"


def test_url_normalization_removes_fragments_tracking_and_default_ports():
    u1 = normalize_url("https://docs.example.com:443/guide/?utm_source=x&b=2&a=1#section")
    u2 = normalize_url("https://docs.example.com/guide?a=1&b=2")
    assert u1 == u2 == "https://docs.example.com/guide?a=1&b=2"


# -------------------- 2. Extraction & Sitemap Unit Tests --------------------

def test_sitemap_urlset_and_index_and_xxe_safety():
    index_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <sitemap><loc>https://docs.example.com/sitemap-pages.xml</loc></sitemap>
    </sitemapindex>"""
    parsed_idx = parse_sitemap_xml(index_xml, source_url="https://docs.example.com/sitemap.xml")
    assert parsed_idx.is_index is True
    assert parsed_idx.child_sitemaps == ["https://docs.example.com/sitemap-pages.xml"]

    urlset_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://docs.example.com/intro/</loc></url>
      <url><loc>https://docs.example.com/intro#dup</loc></url>
      <url><loc>file:///etc/passwd</loc></url>
    </urlset>"""
    parsed_urls = parse_sitemap_xml(urlset_xml, source_url="https://docs.example.com/sitemap-pages.xml")
    assert parsed_urls.page_urls == ["https://docs.example.com/intro"]

    xxe_xml = b"""<?xml version="1.0"?>
    <!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
    <urlset><url><loc>&xxe;</loc></url></urlset>"""
    with pytest.raises(ValueError):
        parse_sitemap_xml(xxe_xml, source_url="https://docs.example.com/evil.xml")


def test_html_to_markdown_preserves_structure_and_strips_noise():
    html = b"""<!doctype html>
    <html>
      <head><title>Getting Started - Example Docs</title></head>
      <body>
        <nav class="navbar"><a href="/home">Home</a><a href="/login">Login</a></nav>
        <div class="cookie-banner">Accept cookies!</div>
        <main>
          <article>
            <h1>Getting Started</h1>
            <p>Install the SDK and configure your client for production retrieval workflows.</p>
            <h2>Example</h2>
            <pre><code class="language-python">from example import Client\nclient = Client()</code></pre>
            <table>
              <tr><th>Parameter</th><th>Description</th></tr>
              <tr><td>timeout</td><td>Request timeout in seconds</td></tr>
            </table>
            <ul><li>Supports hybrid search</li><li>Supports citations</li></ul>
            <a href="/guide/retrievers">Retrievers</a>
            <a href="https://external.example.org/out">External</a>
          </article>
        </main>
        <footer>Copyright Example Inc.</footer>
      </body>
    </html>"""
    page = extract_page_markdown(
        body=html,
        charset="utf-8",
        content_type="text/html",
        page_url="https://docs.example.com/getting-started",
        root_origin="https://docs.example.com",
    )
    assert page.extraction_status == "ok"
    assert page.title == "Getting Started"
    assert "# Getting Started" in page.markdown
    assert "## Example" in page.markdown
    assert "```python" in page.markdown
    assert "| Parameter | Description |" in page.markdown
    assert "- Supports hybrid search" in page.markdown
    assert "Accept cookies" not in page.markdown
    assert "Copyright Example" not in page.markdown
    assert "https://docs.example.com/guide/retrievers" in page.discovered_links
    assert all("external.example.org" not in u for u in page.discovered_links)
    assert all("/login" not in u for u in page.discovered_links)


def test_empty_page_is_skipped():
    html = b"<html><body><nav><a href='/a'>A</a></nav><footer>Foot</footer></body></html>"
    page = extract_page_markdown(
        body=html,
        charset="utf-8",
        content_type="text/html",
        page_url="https://docs.example.com/empty",
        root_origin="https://docs.example.com",
    )
    assert page.extraction_status in ("skipped_empty", "skipped_insufficient")
    assert page.markdown == ""


# -------------------- 3. End-to-End Integration & Multi-Tenant Tests --------------------

def test_crawler_single_sitemap_crawl_recrawl_cancel_and_isolation(client: TestClient):
    user_a_id, headers_a = register_and_login(client, email="crawler-a@example.com")
    _, headers_b = register_and_login(client, email="crawler-b@example.com")

    # API rejects SSRF URLs immediately with 400
    for bad in ("http://127.0.0.1/secret", "http://169.254.169.254/latest/meta-data/", "file:///etc/passwd"):
        r = client.post("/api/v1/crawler/crawl", json={"url": bad, "mode": "single"}, headers=headers_a)
        assert r.status_code == 400

    site_pages = {
        "https://docs.example.com/robots.txt": (200, "text/plain", "User-agent: *\nDisallow: /private\n"),
        "https://docs.example.com/sitemap.xml": (
            200,
            "application/xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <sitemap><loc>https://docs.example.com/sitemap-docs.xml</loc></sitemap>
            </sitemapindex>""",
        ),
        "https://docs.example.com/sitemap-docs.xml": (
            200,
            "application/xml",
            """<?xml version="1.0" encoding="UTF-8"?>
            <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
              <url><loc>https://docs.example.com/intro</loc></url>
              <url><loc>https://docs.example.com/retrievers</loc></url>
              <url><loc>https://docs.example.com/private/secret</loc></url>
            </urlset>""",
        ),
        "https://docs.example.com/intro": (
            200,
            "text/html",
            """<html><body><article><h1>Ragvion Intro</h1>
            <p>Ragvion combines dense vector embeddings with sparse BM25 lexical search using Reciprocal Rank Fusion for accurate enterprise knowledge retrieval.</p>
            <a href="/retrievers">Retrievers Guide</a>
            <a href="https://other.org/ignore">External</a>
            </article></body></html>""",
        ),
        "https://docs.example.com/retrievers": (
            200,
            "text/html",
            """<html><body><article><h1>Hybrid Retrievers</h1>
            <p>Hybrid retrievers combine Qdrant cosine similarity with BM25 keyword scores and cross-encoder reranking with alpha weighting.</p>
            </article></body></html>""",
        ),
        "https://docs.example.com/private/secret": (
            200,
            "text/html",
            """<html><body><article><h1>Private</h1><p>Should be skipped because robots.txt disallows /private paths completely.</p></article></body></html>""",
        ),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        key = str(request.url).rstrip("/") if request.url.path not in ("", "/") else str(request.url)
        if key in site_pages:
            code, ctype, body = site_pages[key]
            return httpx.Response(code, headers={"Content-Type": ctype}, text=body)
        return httpx.Response(404, text="Not found")

    transport = httpx.MockTransport(handler)
    overrides = client.app.dependency_overrides
    pipeline = overrides[get_ingestion_pipeline]() if get_ingestion_pipeline in overrides else get_ingestion_pipeline()
    vector_store = overrides[get_vector_store]() if get_vector_store in overrides else get_vector_store()
    embedder = overrides[get_embedding_provider]() if get_embedding_provider in overrides else get_embedding_provider()
    bm25_index = overrides[get_bm25_index]() if get_bm25_index in overrides else get_bm25_index()

    ws_id = client.get("/api/v1/workspaces", headers=headers_a).json()[0]["id"]

    # Create collection & job directly (avoids real network inside TestClient background task)
    with SessionLocal() as db:
        col = CrawlCollectionRecord(
            owner_id=user_a_id,
            workspace_id=ws_id,
            name="Example Docs",
            root_url="https://docs.example.com/sitemap.xml",
            origin="https://docs.example.com",
            mode="sitemap",
            max_pages=10,
            max_depth=2,
            respect_robots=True,
            chunking_strategy="recursive",
            status="queued",
        )
        db.add(col)
        db.commit()
        db.refresh(col)
        job = CrawlJobRecord(
            collection_id=col.id,
            owner_id=user_a_id,
            workspace_id=ws_id,
            job_type="initial",
            status="queued",
            stage="queued",
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        col_id, job_id = col.id, job.id

    asyncio.run(
        execute_crawl_job(
            job_id=job_id,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
            resolver=_fake_public_resolver,
            transport=transport,
        )
    )

    # Verify job completed with 2 indexed pages + 1 skipped by robots.txt
    j_res = client.get(f"/api/v1/crawler/jobs/{job_id}", headers=headers_a)
    assert j_res.status_code == 200
    j_body = j_res.json()
    assert j_body["status"] == "completed"
    assert j_body["indexed_count"] == 2
    assert j_body["skipped_count"] == 1
    assert j_body["failed_count"] == 0
    assert j_body["total_chunks_created"] >= 2

    # Verify pages & source_url metadata
    pages = client.get(f"/api/v1/crawler/collections/{col_id}/pages", headers=headers_a).json()
    by_url = {p["normalized_url"]: p for p in pages}
    assert by_url["https://docs.example.com/intro"]["status"] == "indexed"
    assert by_url["https://docs.example.com/private/secret"]["skip_reason"] == "disallowed_by_robots_txt"
    intro_doc_id = by_url["https://docs.example.com/intro"]["document_id"]
    assert intro_doc_id is not None

    # Verify hybrid retrieval returns crawled chunk WITH source_url & page_title
    q_vec = embedder.embed_query("Reciprocal Rank Fusion")
    dense_hits = vector_store.search(query_vector=q_vec, top_k=4, user_id=user_a_id, workspace_id=ws_id)
    assert any(h.source_url == "https://docs.example.com/intro" for h in dense_hits)
    bm25_hits = bm25_index.search(query="Reciprocal Rank Fusion", top_k=4, user_id=user_a_id, workspace_id=ws_id)
    assert any(h.source_url == "https://docs.example.com/intro" for h in bm25_hits)

    # Verify citation extractor attaches clickable source_url
    cits, _, _ = CitationExtractor.extract_citations("Ragvion uses RRF [Source 1].", dense_hits)
    assert len(cits) == 1
    assert cits[0].source_url == "https://docs.example.com/intro"

    # Incremental re-crawl with UNCHANGED content -> unchanged_count == 2, doc ID unchanged!
    with SessionLocal() as db:
        job2 = CrawlJobRecord(
            collection_id=col_id, owner_id=user_a_id, workspace_id=ws_id, job_type="recrawl", status="queued", stage="queued"
        )
        db.add(job2)
        db.commit()
        db.refresh(job2)
        job2_id = job2.id

    asyncio.run(
        execute_crawl_job(
            job_id=job2_id,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
            resolver=_fake_public_resolver,
            transport=transport,
        )
    )
    j2 = client.get(f"/api/v1/crawler/jobs/{job2_id}", headers=headers_a).json()
    assert j2["unchanged_count"] == 2
    assert j2["indexed_count"] == 0

    # Incremental re-crawl with CHANGED content -> replaces document non-destructively!
    site_pages["https://docs.example.com/intro"] = (
        200,
        "text/html",
        """<html><body><article><h1>Ragvion Intro v2</h1>
        <p>Ragvion v2 adds quantum-ready hybrid semantic caching, Reciprocal Rank Fusion, and Web Knowledge Import for enterprise teams.</p>
        </article></body></html>""",
    )
    with SessionLocal() as db:
        job3 = CrawlJobRecord(
            collection_id=col_id, owner_id=user_a_id, workspace_id=ws_id, job_type="recrawl", status="queued", stage="queued"
        )
        db.add(job3)
        db.commit()
        db.refresh(job3)
        job3_id = job3.id

    asyncio.run(
        execute_crawl_job(
            job_id=job3_id,
            pipeline=pipeline,
            vector_store=vector_store,
            embedder=embedder,
            bm25_index=bm25_index,
            resolver=_fake_public_resolver,
            transport=transport,
        )
    )
    j3 = client.get(f"/api/v1/crawler/jobs/{job3_id}", headers=headers_a).json()
    assert j3["indexed_count"] == 1
    assert j3["unchanged_count"] == 1
    pages_after = client.get(f"/api/v1/crawler/collections/{col_id}/pages", headers=headers_a).json()
    new_intro_doc_id = next(p["document_id"] for p in pages_after if p["normalized_url"] == "https://docs.example.com/intro")
    assert new_intro_doc_id != intro_doc_id
    with SessionLocal() as db:
        old_doc = db.query(DocumentRecord).filter(DocumentRecord.id == intro_doc_id).first()
        assert old_doc is not None and old_doc.is_deleted is True

    # Multi-tenant security: User B cannot view, recrawl, cancel, or delete User A's resources!
    assert client.get(f"/api/v1/crawler/collections/{col_id}", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/crawler/collections/{col_id}/pages", headers=headers_b).status_code == 404
    assert client.get(f"/api/v1/crawler/jobs/{job_id}", headers=headers_b).status_code == 404
    assert client.post(f"/api/v1/crawler/jobs/{job_id}/cancel", headers=headers_b).status_code == 404
    assert client.post(f"/api/v1/crawler/collections/{col_id}/recrawl", json={}, headers=headers_b).status_code == 404
    assert client.delete(f"/api/v1/crawler/collections/{col_id}", headers=headers_b).status_code == 404

    # Collection deletion purges documents, vectors, and BM25 entries
    del_res = client.delete(f"/api/v1/crawler/collections/{col_id}", headers=headers_a)
    assert del_res.status_code == 200
    assert del_res.json()["deleted_documents"] == 2
    assert client.get(f"/api/v1/crawler/collections/{col_id}", headers=headers_a).status_code == 404
    bm25_after = bm25_index.search(query="quantum-ready", top_k=4, user_id=user_a_id, workspace_id=ws_id)
    assert bm25_after == []
