# Web Knowledge Import (Crawler)

RAGvion includes a workspace-scoped, SSRF-hardened **Web Knowledge Import** capability for ingesting public documentation sites, XML sitemaps, and individual webpages directly through the existing RAG ingestion pipeline.

## Supported Modes
- **Single URL (`single`):** Fetches one webpage, extracts clean Markdown, and indexes it into the selected workspace.
- **Sitemap (`sitemap`):** Parses XML `<urlset>` and recursive `<sitemapindex>` documents using `defusedxml`, deduplicates URLs, respects `robots.txt` and same-origin rules, and indexes eligible pages up to `max_pages`.
- **Website Crawl (`crawl`):** Performs bounded same-origin BFS link discovery respecting `max_depth`, `max_pages`, `robots.txt`, polite crawl delay, and path/asset filters.

## Architecture & Pipeline Integration
Extracted HTML is cleaned (`nav`, `footer`, `aside`, scripts, styles, cookie banners, ads stripped) and converted to structured Markdown (preserving headings, lists, tables, and fenced code blocks) before passing into:
`create_pending_document_record()` -> `process_document_lifecycle()` (existing chunkers, `FastEmbedBGEProvider`, `QdrantVectorStore`, `BM25Index`, SQL chunk records, and suggestion cache invalidation).

Web documents carry `source="web"`, `source_url`, `canonical_url`, `page_title`, `crawl_collection_id`, `fetched_at`, `last_modified`, and `extraction_status`. Chunks indexed in Qdrant and BM25 preserve `source_url` and `page_title`, allowing assistant source chips to link directly to the original webpage.

## Security / SSRF Protection
Implemented in `backend/app/crawler/security.py`:
- Scheme allowlist: `http`, `https` only (rejects `file://`, `ftp://`, `data:`, `javascript:`, embedded credentials).
- Port allowlist: `80`, `443` only.
- Blocks `localhost`, `localhost.localdomain`, `*.local`, `*.internal`, cloud metadata (`169.254.169.254`, `metadata.google.internal`), IPv4 private/loopback/link-local/CGNAT/reserved/multicast/unspecified, IPv6 `::1`, `fc00::/7`, `fe80::/10`, and IPv4-mapped IPv6 (`::ffff:127.0.0.1`), plus decimal/hex/octal obfuscated IPv4 literals.
- **DNS rebinding defense:** Resolves all A/AAAA records before connecting, rejects if *any* IP is prohibited, and pins the validated IP on the outbound connection while preserving original `Host` header and TLS `sni_hostname`.
- **Redirect defense:** Disables automatic redirects (`follow_redirects=False`); re-validates every redirect hop (max 5).
- **Resource limits:** Streaming response byte cap (`WEB_CRAWL_MAX_RESPONSE_BYTES`), connect/read/total deadlines, `trust_env=False`, content-type allowlist, and `defusedxml` against XXE/entity-expansion attacks.
- `robots.txt` is respected by default (`respect_robots=true`) and is never treated as an SSRF boundary.

## Database Migration
Revision: `20261223_web_knowledge_crawler` (revises `20261222_github_connector`).
- Adds tables: `crawl_collections`, `crawl_jobs`, `crawl_pages`.
- Adds nullable metadata columns & indexes on `documents`: `source_url`, `canonical_url`, `page_title`, `crawl_collection_id`, `fetched_at`, `last_modified`, `extraction_status`.

```bash
cd backend
alembic upgrade head
# Rollback:
alembic downgrade 20261222_github_connector
```

## Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `WEB_CRAWL_DEFAULT_MAX_PAGES` | `100` | Default page limit per crawl |
| `WEB_CRAWL_MAX_PAGES_LIMIT` | `500` | Hard server-side ceiling on pages |
| `WEB_CRAWL_DEFAULT_MAX_DEPTH` | `3` | Default BFS crawl depth |
| `WEB_CRAWL_MAX_DEPTH_LIMIT` | `5` | Hard server-side ceiling on depth |
| `WEB_CRAWL_MAX_CONCURRENCY` | `5` | Bounded concurrent fetches (clamped <= 10) |
| `WEB_CRAWL_MAX_REDIRECTS` | `5` | Max validated HTTP redirects |
| `WEB_CRAWL_REQUEST_TIMEOUT_SEC` | `15.0` | Per-request read timeout |
| `WEB_CRAWL_MAX_RESPONSE_BYTES` | `5242880` | Max response size per URL (5 MB) |
| `WEB_CRAWL_DELAY_SEC` | `0.25` | Polite delay between requests |
| `WEB_CRAWL_MAX_DURATION_SEC` | `600` | Max wall-clock crawl duration |
| `WEB_CRAWL_MIN_CONTENT_CHARS` | `80` | Minimum extracted text threshold |

## API Endpoints (`/api/v1/crawler`)
- `POST /crawl` — Validate URL and start background crawl (`202 Accepted`)
- `GET /jobs/{job_id}` — Poll real-time job progress and counters
- `POST /jobs/{job_id}/cancel` — Cancel active crawl (preserves already indexed pages)
- `GET /collections` — List workspace crawl collections
- `GET /collections/{collection_id}` — Get collection summary
- `GET /collections/{collection_id}/pages` — List discovered/indexed/skipped/failed pages
- `POST /collections/{collection_id}/recrawl` — Incremental hash-based re-crawl or retry failed pages (`retry_failed_only=true`)
- `DELETE /collections/{collection_id}/pages/{page_id}` — Delete one page and purge its vectors/BM25 entries
- `DELETE /collections/{collection_id}` — Delete collection and purge all linked documents, vectors, and BM25 entries

## Running Tests
```bash
cd backend
pytest -v tests/test_web_knowledge_crawler.py
```

## Known Limitations
- JavaScript-rendered SPAs that require a headless browser are not executed; static HTML, server-rendered docs, XML sitemaps, and plain Markdown/text are supported.
- Background crawl tasks execute inside the FastAPI process via `asyncio.create_task()`; a process restart mid-crawl marks unfinished jobs incomplete until retried via Re-crawl.
