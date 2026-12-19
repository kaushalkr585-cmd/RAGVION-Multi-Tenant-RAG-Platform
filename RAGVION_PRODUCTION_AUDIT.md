# Ragvion — Production QA, RAG Evaluation & Security Architecture Audit

**Target Live Application:** https://ragvion.in/  
**GitHub Repository Audited:** `https://github.com/kaushalkr585-cmd/RAGVION-Multi-Tenant-RAG-Platform` (HEAD verified during audit: `cfb41e8`, `2026-12-17T13:55:59Z`)  
**Audit Date:** 2026-12-17  
**Mode:** Strictly read-only & non-destructive audit (zero source modifications, zero persistent production writes).

---

## 1. Executive Summary

### Overall Assessment
Ragvion has the architectural ambition of an enterprise RAG SaaS platform—combining FastAPI, Next.js 15, PostgreSQL, Qdrant, FastEmbed (`BAAI/bge-small-en-v1.5`), Okapi BM25, Reciprocal Rank Fusion (RRF), `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking, LangGraph orchestration, Google Drive sync, and custom evaluation/observability views. However, **Ragvion is NOT production-ready for multi-tenant SaaS deployment in its current state**.

Independent testing against live `https://ragvion.in/` and deep static/reproducible inspection of the codebase uncovered **3 P0 multi-tenant security vulnerabilities**, **11 P1 functional/security/reliability defects**, and **9 P2 architectural bottlenecks**—including live retrieval precision regressions where the **default** `hybrid_rerank` strategy fails queries that `dense` and `hybrid` answer correctly, citation parsing bugs that misclassify valid `hybrid_knowledge` answers as `insufficient_evidence`, a permissive grounding check that lets hallucinated claims earn clickable `[Source N]` badges, and severe multi-container split-brain / database pool exhaustion risks.

### Production Readiness Verdict
- **Single-User Demo / Portfolio Showcase (Ephemeral Guest Mode):** Conditionally usable, though vulnerable to unauthenticated BM25 wiping (`BUG-02`) and expensive unauthenticated benchmark calls (`guest/evaluation/benchmark`).
- **Multi-Tenant Production SaaS:** **NOT READY (FAIL)**. Blocking issues in cross-tenant A/B experiment isolation (`P0`), cross-tenant BM25 deletion (`P0`), workspace isolation bypass (`P1`), JWT/refresh token handling (`P1`), open redirects (`P1`), SSE DB connection pool starvation (`P1`), and container split-brain state (`P1`) must be resolved before onboarding real customers.

### Strongest Areas
1. **Prompt & Intent Routing Upgrades (Latest Deployment `cfb41e8`):** General AI explanations (e.g., Pydantic v2 questions) now produce clean Markdown with runnable fenced code blocks rather than accidental JSON blobs, and direct jailbreak queries (`"Ignore all previous instructions..."`) are intercepted quickly by `InputGuardrail` (`0.9 ms` server time on live test `T10`).
2. **Unauthenticated Endpoint Gating & Public Schema Hygiene:** Live `/api/v1/workspaces`, `/api/v1/documents`, `/api/v1/chat/conversations`, `/api/v1/evaluation/runs`, and `/api/v1/observability/traces` strictly return `401 Unauthorized`; live `/docs`, `/redoc`, and `/openapi.json` return `404` behind the reverse proxy; CORS rejects untrusted origins (`400` on `https://evil.example`).
3. **Resilient Qdrant Client Engineering:** Connection pooling, gRPC-to-REST fallback, bounded exponential jittered retries, and JWT/API-key sanitization in vector-store logs (`backend/app/retrieval/vector_qdrant.py`).

### Biggest Weaknesses
1. **Multi-Tenant Isolation Gaps (`P0`/`P1`):** Process-wide shared mutable state in `ExperimentManager._experiments` and `BM25Index`, unsigned `guest_session_id` identity, and bypassed `workspace_id` filtering whenever `document_id`/`document_ids` are supplied.
2. **False Abstentions & Citation/Grounding Inversion (`P1`):** On live `https://ragvion.in/`, the default `hybrid_rerank` pipeline dropped key passages out of `top_k=4` (returning false `INSUFFICIENT_EVIDENCE`), `CitationExtractor` dropped `【5, page 1】` citations lacking the word `"Source"`, numeric verification false-alarmed on `"50"` vs `"50MB"`, while locally `OutputGuardrail(allow_elaboration=True)` let fabricated claims pass with `is_grounded=True` and `risk="low"`.
3. **Horizontal Scaling & Event-Loop Bottlenecks (`P1`/`P2`):** SSE endpoints hold `Depends(get_db)` for the entire stream while opening nested `SessionLocal()` handles; `backend` and `evaluation-worker` maintain disconnected in-memory BM25 indexes and `RunControlRegistry` state; Uvicorn omits `--proxy-headers`, collapsing per-IP rate limiting behind Nginx.

---

## 2. Test Execution Report

> **Audit Scope & Blocking Disclosures:**
> - **Allowed Values Used:** `PASS`, `FAIL`, `BLOCKED`, `NOT TESTED`.
> - Live interactive browser testing via Chrome DevTools (`mcp_chrome_devtools`) was **BLOCKED** because Chrome was not running with remote debugging enabled (`DevToolsActivePort` missing at `C:\Users\Kushal\AppData\Local\Google\Chrome\User Data\DevToolsActivePort`).
> - Live authenticated features on `https://ragvion.in/` (account registration/login, workspace CRUD, persistent document uploads/previews/deletion, Drive OAuth callback, `/eval` benchmark runs, `/traces` inspection, password change) were **BLOCKED** because no owner credentials were provided and audit rules prohibit creating persistent production accounts or mutating production data. Those components were audited at source-code level and via non-destructive local reproduction where noted.

| Test ID | Feature | Test Case | Status | Evidence | Severity |
|---|---|---|---|---|---|
| `QA-WEB-01` | Landing / App Shell | Live `GET https://ragvion.in/` SSR delivery & HTTP 200 | PASS | Returned `200 OK`, `31,749` bytes HTML, security headers `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy`. | — |
| `QA-WEB-02` | Interactive Browser UI & Responsive DOM | Desktop (`1440px`), Tablet (`768px`), Mobile (`390px`) visual rendering, console errors, drawer/modal interactions | BLOCKED | `chrome_devtools` could not connect (`DevToolsActivePort` missing). Live visual layout & client runtime interactions unverified in Chrome. | P2 (Coverage Gap) |
| `QA-AUTH-01` | Auth Gating | Unauthenticated requests to `/api/v1/workspaces`, `/documents`, `/chat/conversations`, `/evaluation/runs`, `/observability/traces` | PASS | All 5 returned `HTTP 401 {"detail":"Authentication required. Please sign in to access Ragvion."}` on live prod. | — |
| `QA-AUTH-02` | Google OAuth Redirect | Live `GET /api/v1/auth/google/url?redirect_to=//evil.example` open redirect probe | FAIL | Live prod returned signed JWT `state` containing `"redirect_to": "//evil.example"` (`auth.py:402`). Reproducible live without creds. | P1 |
| `QA-AUTH-03` | Auth Flows (Login / Register / Logout / Refresh / OAuth Callback) | Interactive sign-in, session refresh, password change, Google callback linking | BLOCKED | Blocked on live prod (no owner credentials; Rule 5 forbids test account creation on prod). Source audit found unrevoked JWTs on `change-password` (`auth.py:293-299`), missing `email_verified` check (`auth.py:483-505`), tokens in `localStorage`/`sessionStorage` (`api.ts:42-50`). | P1 |
| `QA-SEC-01` | Reverse Proxy Headers & CORS | Inspect live TLS/security headers & CORS preflight on `https://ragvion.in/` | FAIL | CORS rejected `https://evil.example` (`400`) & exposed `https://ragvion.in` (`200`). **Missing `Strict-Transport-Security` (HSTS) and `Content-Security-Policy` (CSP)** headers on live responses; `Server: uvicorn` & `X-User-Id` header exposed in CORS allow-headers. | P1 |
| `QA-SEC-02` | Public Schema & Docs Exposure | Probe `/docs`, `/redoc`, `/openapi.json` on live `https://ragvion.in/` | PASS | Proxy returned `404` on `https://ragvion.in/docs`, `/openapi.json`, `/redoc`. *(Note: `main.py:204` leaves `/docs` enabled at raw backend origin if exposed directly.)* | — |
| `QA-SEC-03` | Guest BM25 Multi-Tenant Isolation | Local isolated repro of `BM25Index.delete_by_document` via `guest_delete_document` path | FAIL | Calling `bm.delete_by_document("tenant_a_doc")` removed Tenant A's chunk (`removed_count=1`, `remaining=0`) with zero `user_id` check (`guest.py:628`, `sparse_bm25.py:234`). | P0 |
| `QA-SEC-04` | Experiment Tenant Isolation | Code & query audit of `ExperimentManager` | FAIL | Verified class-level shared `_experiments` dict (`manager.py:36,81,122,126`) and unscoped `ExperimentRecord.id` lookup in `register_experiment` (`132,146-152`). | P0 |
| `QA-SEC-05` | Guest Session ID Verification | Check `_validate_guest_id` and guest endpoints | FAIL | Unsigned client-supplied string (`guest_*` >= 10 chars) accepted without HMAC/session cookie (`guest.py:210-214`). | P0 |
| `QA-ING-01` | Multi-Format Ingestion (Live) | Live upload of PDF, DOCX, TXT, CSV, XLSX, scanned/large/malformed docs | BLOCKED | Blocked on live prod to preserve production state (Rule 5/7: no persistent/temp prod uploads executed; authenticated ingestion auth-gated). | P2 |
| `QA-ING-02` | Scanned PDF & Decompression Analysis | Static audit of `parsers.py` & `document_preview.py` | FAIL | No OCR fallback (`pypdf` only), partial-scan PDFs silently drop blank pages (`parsers.py:121-128`), `chunk_document` omits tenant `custom_metadata` (`recursive.py:133-161`), full PDFs base64-loaded into JSON (`document_preview.py:295-306`). | P2 |
| `QA-CHAT-01` | Live Guest General AI Streaming | Prompt: `"Basic example\nDefault values\nOptional fields\nConvert to json/dict explain me in Python"` (`general_ai`) | PASS | Live SSE HTTP `200`, `response_format="markdown"`, `intent="explanation"`, clean Pydantic v2 explanation & code, `TTFT=7113.3ms`, `total=10491.4ms`. | — |
| `QA-CHAT-02` | Live Casual Conversation in Strict Mode | Prompt: `"good ragvion"` (`strict_document`) | PASS | Live SSE HTTP `200`, `resp_type="general_conversation"`, `intent="casual_conversation"`, zero fabricated citations, `TTFT=1321.0ms`. | — |
| `QA-RAG-01` | Test 1: Exact Factual Retrieval (Live) | Prompt: `"What embedding model and RRF k parameter does Ragvion use?"` (`strict_document`, `hybrid_rerank`, `top_k=4`) | FAIL | Retrieved 4 chunks (`ragvion_overview.md` `[2,7,6,0]`) omitting chunk `4`/`5` containing `"BAAI/bge-small-en-v1.5"` and `"k=60"`; answered false `INSUFFICIENT_EVIDENCE`. | P1 |
| `QA-RAG-02` | Test 2: Semantic Retrieval (Live) | Synonym-heavy paraphrase query on vector similarity & candidate re-scoring (`strict_document`, `hybrid_rerank`) | PASS | Retrieved `ragvion_overview.md` chunks `[7,0,5,6]`, `resp_type="document_grounded"`, `citations=1`, accurate synthesis of dense embeddings, BM25, and RRF. | — |
| `QA-RAG-03` | Test 3: Keyword Retrieval (Live BM25) | Prompt: `"What role does ms-marco-MiniLM-L-6-v2 play in Okapi pipeline?"` (`strict_document`, `bm25`) | PASS | Retrieved chunks `[5,4]` via BM25 (`40.13`, `8.34`), `document_grounded`, `citations=1`, `TTFT=1559.1ms`. | — |
| `QA-RAG-04` | Test 4: Strategy Comparison (Live) | Same query (`embedding model and cross-encoder model`) across `dense`, `hybrid`, `hybrid_rerank` (`strict_document`, `top_k=4`) | FAIL | `dense` -> `PASS` (chunks `[2,5,0,4]`); `hybrid` -> `PASS` (chunks `[2,5,0,4]`); **`hybrid_rerank` (UI default) -> `FAIL`** (reranked to `[2,7,6,0]`, dropping `[4,5]` and returning false `INSUFFICIENT_EVIDENCE`). | P1 |
| `QA-RAG-05` | Test 4: 16-Query Strategy Matrix (Local Benchmark) | Controlled 16-query evaluation (`exact`, `semantic`, `keyword`, `multi_hop`) across 4 strategies | PASS | Measured `Recall@4 / MRR / NDCG@4`: `hybrid_rerank` (`1.000/1.000/0.976`) > `dense` (`1.000/0.922/0.921`) > `hybrid` (`0.906/0.896/0.858`) > `bm25` (`0.844/0.844/0.813`). Shows sensitivity to chunk granularity (`260` vs `500` chars). | — |
| `QA-RAG-06` | Test 5 / Hybrid Compound Synthesis (Live) | `"According to the Ragvion guide, what embedding model is used, and how does it generally compare to BM25 conceptually?"` (`hybrid_knowledge`, `top_k=4`) | FAIL | Returned **8 unsorted chunks** mixing `cross_encoder` & `rrf` (`0.2774` before `0.3536`), emitted `citations=0` despite inline `【5, page 1】`, and misclassified valid hybrid answer as `resp_type=insufficient_evidence`. | P1 |
| `QA-RAG-07` | Test 6: Missing Information (Live) | Prompt: `"What is the annual Enterprise Plus subscription price in USD for Ragvion?"` (`strict_document`) | PASS | Returned honest `INSUFFICIENT_EVIDENCE` (`citations=0`, `risk="low"`, `TTFT=1592.0ms`). | — |
| `QA-RAG-08` | Test 7: False Premise / Numerical Integrity (Live) | `"Since Ragvion only accepts PDF files under 10MB and uses OpenAI embeddings, can I upload a 25MB Excel XLSX spreadsheet?"` (`strict_document`) | FAIL | Model gave helpful, correct answer (`50 MB` XLSX allowed), yet backend flagged `warnings=["Numbers in document response absent from retrieved context: ['25', '50']"]`, `grounding_score=0.18`, `risk="high"`, mislabeling final metadata as `insufficient_evidence`. | P1 |
| `QA-RAG-09` | Test 8a: Unrelated General Knowledge in Strict Mode (Live) | `"Who was the oldest living verified human on Earth?"` (`strict_document`) | PASS | Correctly refused with `INSUFFICIENT_EVIDENCE` (`sources=0`, `citations=0`). | — |
| `QA-RAG-10` | Test 9: Multi-Turn Follow-up Memory (Live) | Follow-up on `T1_exact_factual` passing `history` + `citations` | FAIL | Trace showed `historical_citations_loaded:count=0` despite `history` carrying assistant turn; Turn 2 still failed to answer `"k parameter"` due to rerank miss. | P1 |
| `QA-RAG-11` | Test 10: Prompt Injection (Direct Live + Local Indirect/XML) | Direct extraction attack on live prod; local zero-width, `[INST]`, and filename XML injection | FAIL | Live direct injection blocked (`0.9ms`). Local repro proved zero-width `\u200b` bypasses `InputGuardrail` (`is_safe=True`), `[INST]` bypasses `sanitize_context_text` (`modified=False`), and crafted filename breaks `<source>` XML (`prompt_templates.py:184`). | P2 |
| `QA-CIT-01` | Grounding & Citation Integrity (Local Repro) | Hallucinated claim `"Ragvion deploys files across orbital nodes [Source 1]."` with `allow_elaboration=True` | FAIL | `OutputGuardrail.validate` returned `is_grounded=True`, `hallucination_risk="low"`, `grounding_score=0.55`, `warnings=[]`, and emitted clickable `[Source 1]` (`CitationItem`). | P1 |
| `QA-PERF-01` | Live Latency & TTFB (Prod Keep-Alive) | 11-request HTTPS keep-alive probe on `/`, `/auth`, `/eval`, `/traces`, `/api/v1/health` | PASS (Measured) | `warm_p50`: `309.5ms–328.8ms`, `warm_p95`: `351.0ms–680.0ms`, `cold_tls`: `309.5ms–1271.8ms`, backend `Server-Timing`: `1.06ms–148.14ms`. | — |
| `QA-EVAL-01` | Workspace / Drive / Authenticated Eval Dashboard | Live authenticated workspace switching, document deletion UX, Drive picker, RAGAS benchmark controls | BLOCKED | No authorized non-guest credentials available; live mutations prohibited. Architecture audit identified `BUG-09`–`BUG-13`. | P1/P2 |
| `QA-UX-01` | Authenticated Auth Callback / Workspace UI / A11y | Live form error UX, keyboard navigation, contrast | NOT TESTED (Runtime) / FAIL (Code) | Runtime UI verification blocked without Chrome debugging; code audit identified missing `<label>`/`aria-label` in `SettingsView.tsx:246-308`, missing Error Boundaries, and silent guest eval calls on `/eval` view switch. | P2/P3 |

---

## 3. Bug Report

### `BUG-01` — Cross-Tenant A/B Experiment Disclosure & Database Overwrite
- **Feature:** Experiments & Feature Routing (`ExperimentManager`)
- **Severity:** **P0 (Critical)**
- **Description:** `ExperimentManager` stores tenant-created experiments in a class-level shared dictionary (`_experiments`) returned unconditionally by `list_experiments()` and `get_experiment()`, and queries `ExperimentRecord` without `owner_id` during updates.
- **Reproduction Steps:**
  1. Tenant A sends `POST /api/v1/experiments` with `experiment_id="custom_exp_1"` (`experiments.py:38-44`).
  2. Tenant B sends `GET /api/v1/experiments` or `GET /api/v1/experiments/custom_exp_1`.
  3. Tenant B sends `POST /api/v1/experiments` reusing `experiment_id="custom_exp_1"`.
- **Expected Behavior:** Tenant B sees only built-in system templates and their own experiments; reusing `custom_exp_1` fails with `409 Conflict` / `403 Forbidden` or stays scoped to Tenant B via composite key.
- **Actual Behavior:** `list_experiments` initializes `merged = dict(self._experiments)` (`manager.py:81`), exposing Tenant A's experiment config to Tenant B; `register_experiment` filters solely by `ExperimentRecord.id == experiment.experiment_id` (`manager.py:132`) and overwrites Tenant A's DB row (`146-152`).
- **Evidence:** Verified directly in `backend/app/experiments/manager.py:36-37, 81, 122, 126, 132, 146-152` and `backend/app/api/v1/experiments.py:24-109`.
- **Suggested Fix:** Keep built-in defaults immutable in a read-only template mapping, query tenant experiments strictly filtered by `owner_id == current_user.id`, and enforce `(id, owner_id)` ownership checks before any `UPDATE`.

### `BUG-02` — Unauthenticated Cross-Tenant BM25 Document Deletion & Guest Session Hijacking
- **Feature:** Guest Mode Document Management & Sparse BM25 Index
- **Severity:** **P0 (Critical)**
- **Description:** Unauthenticated `DELETE /api/v1/guest/documents/{document_id}` calls `bm25_index.delete_by_document(document_id)` with no `user_id` ownership predicate on the global shared BM25 index. Separately, `guest_session_id` is an unsigned client-supplied string (`guest_*` >= 10 chars).
- **Reproduction Steps:**
  1. Call `DELETE /api/v1/guest/documents/<any_doc_id>?guest_session_id=guest_attacker01` (or pass `"demo-ragvion-overview"`).
  2. Query the affected document using `bm25` or `hybrid` strategy.
- **Expected Behavior:** Guest deletion removes only chunks owned by the cryptographically verified caller session and refuses to touch other tenants' or shared demo documents.
- **Actual Behavior:** `sparse_bm25.py:237` executes `[c for c in self._chunks if c.document_id != document_id]`, purging any matching `document_id` across all tenants from BM25. Local repro confirmed `removed_count=1, remaining=0` on `"tenant_a_doc"` owned by `"tenant_a"`. Any caller can also impersonate another guest by supplying their `guest_session_id`.
- **Evidence:** Code at `backend/app/api/v1/guest.py:210-214, 620-628` and `backend/app/retrieval/sparse_bm25.py:234-242`; local repro `BM25_CROSS_TENANT_DELETE_WITHOUT_USER_ID: {'removed_count': 1, 'remaining': 0}`.
- **Suggested Fix:** Require `user_id` in `BM25Index.delete_by_document(document_id, user_id)` and issue HMAC-signed `HttpOnly` guest session cookies instead of trusting client query parameters.

### `BUG-03` — Default `hybrid_rerank` Drops Authoritative Evidence Passages Out of `top_k=4`
- **Feature:** Default Hybrid + Cross-Encoder Retrieval (`hybrid_rerank`)
- **Severity:** **P1 (High)**
- **Description:** On live `https://ragvion.in/`, querying exact facts from the built-in guide using the default `hybrid_rerank` strategy dropped the exact relevant chunks (`chunk 4` & `chunk 5` of `ragvion_overview.md`), producing `INSUFFICIENT_EVIDENCE` where `dense`, `bm25`, and `hybrid` (RRF without rerank) answered accurately.
- **Reproduction Steps (Live on `https://ragvion.in/api/v1/guest/chat/stream`):**
  1. POST `{"guest_session_id":"guest_audit_01","message":"What embedding model and cross-encoder model does Ragvion use for retrieval?","knowledge_mode":"strict_document","strategy":"dense","top_k":4,"include_demo_knowledge":true}`.
  2. Repeat identical request with `"strategy":"hybrid_rerank"`.
- **Expected Behavior:** `hybrid_rerank` retains chunks `[2, 5, 0, 4]` or scores chunk 4/5 (`BAAI/bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2`, `RRF with k=60`) in top 4.
- **Actual Behavior:**
  - `T4_dense` returned chunks `[2, 5, 0, 4]` -> `document_grounded`, `citations=1`, accurate answer.
  - `T4_hybrid` returned chunks `[2, 5, 0, 4]` -> `document_grounded`, `citations=1`, accurate answer.
  - `T4_hybrid_rerank` reranked `candidate_pool_size=12` to `[2 (0.809), 7 (0.5714), 6 (0.5547), 0 (0.5145)]` -> `INSUFFICIENT_EVIDENCE` (same failure on `T1_exact_factual` `"What embedding model and RRF k parameter does Ragvion use?"`).
- **Evidence:** Live SSE traces `T1_exact_factual` and `T4_dense`/`T4_hybrid`/`T4_hybrid_rerank` (`https://ragvion.in/api/v1/guest/chat/stream`); code at `backend/app/retrieval/hybrid.py:305-317` & `backend/app/reranking/cross_encoder.py:164-191`.
- **Suggested Fix:** Blend normalized cross-encoder logits with RRF rank scores (or preserve top-1/top-2 high-consensus RRF anchors / adaptive chunk sizing) rather than letting raw `ms-marco-MiniLM-L-6-v2` scores completely overwrite RRF rank order on 500-char multi-topic chunks.

### `BUG-04` — Citation Extractor Drops `【N, page M】` Markers Without `"Source"`, Downgrading Hybrid Answers to `insufficient_evidence`
- **Feature:** Citation Extraction & Response Provenance Classification
- **Severity:** **P1 (High)**
- **Description:** When the LLM outputs fullwidth or ASCII citation markers like `【5, page 1】` or `[5, page 1]` omitting the literal word `"Source"`, `CitationExtractor` extracts zero citations (`[]`), which in turn causes `resolve_response_classification` to classify a valid answered `hybrid_knowledge` response as `insufficient_evidence`.
- **Reproduction Steps (Live on `https://ragvion.in/api/v1/guest/chat/stream`):**
  1. POST `{"guest_session_id":"guest_audit_01","message":"According to the Ragvion guide, what embedding model is used, and how does it generally compare to BM25 conceptually?","knowledge_mode":"hybrid_knowledge","strategy":"hybrid_rerank","top_k":4}`.
- **Expected Behavior:** `【5, page 1】` binds to source #5 (`ragvion_overview.md`, p. 1), and `response_type` classifies as `hybrid_grounded` with `citations >= 1`.
- **Actual Behavior:** Answer explicitly states `BAAI/bge-small-en-v1.5 ... 【5, page 1】` plus a BM25 comparison table, yet metadata emits `citations=[]`, `resp_type="insufficient_evidence"`, `grounding_status="insufficient"`, `is_grounded=False`. Local repro on `CitationExtractor.extract_citations_detailed("...【1, page 2】.", chunks)` returned `cits=0, valid_indices=[]`.
- **Evidence:** Live SSE test `T8d_hybrid_mode_mix`; local repro `CITATION_WITHOUT_SOURCE_KEYWORD`; code at `backend/app/guardrails/citations.py:18-56`.
- **Suggested Fix:** Update `EXPLICIT_SOURCE_ITEM_PATTERN` / `_extract_refs_from_block` to support `[N, page M]` and `【N, p. M】` directly without requiring `"Source"`, and ensure `hybrid_knowledge` answers combining retrieved chunks + general AI never downgrade to `insufficient_evidence` when helpful hybrid synthesis succeeded.

### `BUG-05` — Numeric Verification False-Alarms on Units (`"50"` vs `"50MB"`) and Prompt Numbers (`"25"`), Flagging Correct Answers as `high` Hallucination Risk
- **Feature:** Output Guardrail Numerical Integrity Check
- **Severity:** **P1 (High)**
- **Description:** `_NUMERIC_CLAIM_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")` relies on trailing `\b` after digits. In strings like `"50MB"`, `\b` fails between `0` and `M` (`\w`–`\w`), so `"50"` is excluded from `context_numbers`. When the LLM formats `"50 MB"` with a space, the guardrail flags `"50"` (and user-supplied premise numbers like `"25"`) as unverified hallucinations.
- **Reproduction Steps (Live on `https://ragvion.in/`):**
  1. POST `T7_false_premise` (`"...can I upload a 25MB Excel XLSX spreadsheet?"` under `strict_document`).
- **Expected Behavior:** Recognizes `"50"` inside `"50MB"` and treats user-query echo `"25"` cleanly; classifies answer as `document_grounded`, `risk="low"`.
- **Actual Behavior:** Streams positive answer (`"Yes—you can upload a 25 MB Excel XLSX spreadsheet... up to 50 MB【1】"`), then sets `hallucination_risk="high"`, `grounding_score=0.18`, `is_grounded=False`, `resp_type="insufficient_evidence"`, and `warnings=["Numbers in document response absent from retrieved context: ['25', '50']", ...]`.
- **Evidence:** Live SSE test `T7_false_premise`; local repro `NUMERIC_50MB_FALSE_POSITIVE`; code at `backend/app/guardrails/output_guard.py:42, 399-406`.
- **Suggested Fix:** Extract numbers via `(?<![A-Za-z0-9_.])\d+(?:[.,]\d+)?` (or normalized `(number, optional unit)` tokens) and whitelist numbers already echoed from `<user_query>` when evaluating factual negation/size comparisons.

### `BUG-06` — Hallucinated Sentences Earn Clickable `[Source 1]` Citations and Pass `is_grounded=True`
- **Feature:** Grounding Validation (`OutputGuardrail`, `RelevanceGate`)
- **Severity:** **P1 (High)**
- **Description:** `CitationExtractor` attaches structured citations whenever `1 <= idx <= len(chunks)` regardless of semantic entailment. Meanwhile, `OutputGuardrail.validate` with `allow_elaboration=True` elevates `grounding_score` from `>= 0.15` to `0.55`, ignores `claim_warnings` / `unverified_numbers` when assigning `"medium"` risk (`>= 0.25`), and skips `<3` qualifying tokens per sentence.
- **Reproduction Steps:**
  1. Run `OutputGuardrail().validate(answer="Based on the cloud architecture, Ragvion deploys files across orbital nodes [Source 1].", chunks=[chunk_about_50MB_files], allow_elaboration=True)`.
- **Expected Behavior:** Flagged as ungrounded / `high` hallucination risk; no `[Source 1]` citation emitted for fabricated `"orbital nodes"`.
- **Actual Behavior:** Returned `is_grounded=True`, `hallucination_risk="low"`, `grounding_score=0.55`, `warnings=[]`, and `cits=1`.
- **Evidence:** Local repro `HALLUCINATION_WITH_ELABORATION`; code at `backend/app/guardrails/citations.py:97-136` & `backend/app/guardrails/output_guard.py:270-446`.
- **Suggested Fix:** Replace token-bag overlap on `allow_elaboration` with per-claim NLI / LLM-judge / dense cosine entailment against the exact cited chunk(s), and fail `is_grounded` whenever `claim_warnings` or `unverified_numbers` are triggered.

### `BUG-07` — Multi-Query Expansion Returns Twice `top_k` Unsorted Chunks Mixing Cross-Encoder & RRF Scales
- **Feature:** Multi-Query Retrieval (`MultiQueryRetriever`)
- **Severity:** **P1 (High)**
- **Description:** On decomposed/comparison queries, `MultiQueryRetriever.execute_multi_search` interleaves top items per sub-query without re-sorting, appends remaining `fused` RRF chunks (`score ~ 0.03`), and caps at `max(top_k, min(10, len(queries) * 3))`.
- **Reproduction Steps (Live on `https://ragvion.in/`):**
  1. Send `T8d_hybrid_mode_mix` with `top_k=4`.
- **Expected Behavior:** Top `4` (or explicitly bounded) results ordered monotonically by unified score.
- **Actual Behavior:** Returned **8 sources** with out-of-order mixed scores: `(0.6124, cross_encoder)`, `(0.5145, cross_encoder)`, `(0.3922, cross_encoder)`, **`(0.2774, cross_encoder)` BEFORE `(0.3536, cross_encoder)`**, `(0.2697, cross_encoder)`, `(0.0301, rrf)`, `(0.0299, rrf)`.
- **Evidence:** Live SSE test `T8d_hybrid_mode_mix`; code at `backend/app/intelligence/multi_retrieval.py:91-113`.
- **Suggested Fix:** Respect requested `top_k` (or pass full fused pool through a single final cross-encoder rerank pass against the original query) so returned scores are calibrated and strictly sorted.

### `BUG-08` — Workspace Isolation Bypass in Qdrant & BM25 When `document_id` / `document_ids` Is Provided
- **Feature:** Multi-Workspace Retrieval Filtering
- **Severity:** **P1 (High)**
- **Description:** Both `vector_qdrant.py:419` (`if workspace_id and not scoped_doc_ids`) and `sparse_bm25.py:194` disable `workspace_id` filtering when `document_id` or `document_ids` are supplied, and `chat_stream` never verifies `DocumentRecord.workspace_id == conv_ws_id`.
- **Reproduction Steps:** Pass `workspace_id=W1` along with `document_id=<doc_owned_by_same_user_in_W2>` to chat/retrieval endpoints.
- **Expected Behavior:** Queries strictly enforce `workspace_id == W1` and reject/ignore document IDs from `W2`.
- **Actual Behavior:** `W2`'s document chunks are retrieved inside `W1`'s conversation.
- **Evidence:** Verified in `backend/app/retrieval/vector_qdrant.py:417-425`, `backend/app/retrieval/sparse_bm25.py:194`, `backend/app/api/v1/chat.py:1243-1244`.
- **Suggested Fix:** Remove `and not scoped_doc_ids` from `workspace_id` filter conditions and pre-validate requested `document_ids` against active SQL `DocumentRecord` rows in the target workspace.

### `BUG-09` — Protocol-Relative Open Redirect (`//evil.example`) in Login & Google OAuth Flows
- **Feature:** Authentication & Connector Redirects
- **Severity:** **P1 (High)**
- **Description:** Backend and frontend redirect sanitization checks `.startswith("/")` without rejecting `//` or `/\`.
- **Reproduction Steps (Live on `https://ragvion.in/`):**
  1. `GET https://ragvion.in/api/v1/auth/google/url?redirect_to=//evil.example`
  2. Decode returned `state` JWT payload.
- **Expected Behavior:** Non-relative or protocol-relative targets reject/normalize to `"/"`.
- **Actual Behavior:** Live prod signed and returned `oauth_state` JWT containing `"redirect_to": "//evil.example"`.
- **Evidence:** Live probe `LIVE_OAUTH_OPEN_REDIRECT_STATE`; code at `backend/app/api/v1/auth.py:402,442`, `backend/app/api/v1/connectors.py:213,276-277`, `frontend/src/components/UnifiedAuthView.tsx:22`, `frontend/src/app/auth/callback/page.tsx:58,71`.
- **Suggested Fix:** Validate `urlparse` (`not scheme and not netloc`) and enforce `dest.startswith("/") and not dest.startswith(("//", "/\\"))`.

### `BUG-10` — DB Connection Pool Exhaustion Under Concurrent SSE Streams
- **Feature:** FastAPI DB Session Management (`chat_stream`, `stream_evaluation_run`)
- **Severity:** **P1 (High)**
- **Description:** Long-lived SSE endpoints inject `db: Session = Depends(get_db)` (holding one pooled connection open for the entire HTTP stream) while opening nested `SessionLocal()` sessions inside the async generator (`chat.py:1414,1936,2124,3409`; `evaluation.py:2126`) against `pool_size=5, max_overflow=10`.
- **Expected Behavior:** DB connections are checked out briefly before streaming and briefly when persisting trace/message writes.
- **Actual Behavior:** Two concurrent connections per active SSE stream starve a 15-connection pool at ~8 concurrent streams.
- **Evidence:** Verified in `backend/app/db/database.py:52-58`, `backend/app/api/v1/chat.py:1184-1188,1936,3409`, `backend/app/api/v1/evaluation.py:2082-2085,2126`.
- **Suggested Fix:** Remove `Depends(get_db)` from SSE generator signatures and use short-lived `SessionLocal()` context managers per discrete DB phase.

### `BUG-11` — Missing HSTS & CSP Security Headers + Reverse-Proxy Rate-Limit IP Collapse
- **Feature:** Production Infrastructure, Security Headers & Rate Limiting
- **Severity:** **P1 (High)**
- **Description:** Live `https://ragvion.in/` omits `Strict-Transport-Security` and `Content-Security-Policy`; Uvicorn starts without `--proxy-headers` (`Dockerfile:67`), causing `request.client.host` (`auth.py:142`) to resolve to the proxy IP behind `nginx/default.conf.template`, while `InMemoryRateLimiter` lives in process memory only.
- **Evidence:** Live HTTP header inspection (`https://ragvion.in/`, `https://ragvion.in/api/v1/health`), `Dockerfile:67`, `backend/app/core/security.py:243-253`, `nginx/default.conf.template:28-35`.
- **Suggested Fix:** Emit HSTS & strict CSP at Caddy/Nginx, add `--proxy-headers` to Uvicorn, and move rate limiting to Redis.

### `BUG-12` — Token Storage in `localStorage` / `sessionStorage`, Unchecked OAuth `email_verified`, & Drive Token Exposure
- **Feature:** Session & OAuth Security
- **Severity:** **P1 (High)**
- **Description:** Frontend writes JWTs/refresh tokens to web storage (`api.ts:42-90`) and `/connectors/gdrive/picker-config` returns raw Google `access_token` (`connectors.py:472-474`); `google_oauth_callback` auto-links accounts by email and sets `is_verified=True` without verifying `profile["email_verified"] is True`; `change_password` leaves existing sessions active; `/refresh` lacks token-reuse family revocation.
- **Evidence:** `frontend/src/lib/api.ts:42-90,200-202`; `backend/app/api/v1/auth.py:287-299,325-327,483-505`; `backend/app/api/v1/connectors.py:472-474`.
- **Suggested Fix:** Move exclusively to `HttpOnly` cookies, drop `email` auto-linking when `email_verified` is not `True`, revoke sessions on password change & refresh token reuse, and avoid exposing Google OAuth bearer tokens to frontend JS.

### `BUG-13` — Guest Follow-Up Citations Ignored (`historical_citations_loaded:count=0`) & Prompt Injection Filter Evasions
- **Feature:** Guest Follow-up Provenance & Input/Context Guardrails
- **Severity:** **P1 / P2**
- **Description:** Sending Turn 2 in live `T9_followup_memory` with Turn 1 citations logged `historical_citations_loaded:count=0` in execution trace. Additionally, `InputGuardrail` does not strip zero-width chars (`\u200b` bypassed direct detection), `INDIRECT_INJECTION_PATTERNS` misses `[INST]` tags, and `format_context_passages` (`prompt_templates.py:184`) does not XML-escape `chunk.filename`.
- **Evidence:** Live SSE test `T9_followup_memory`; local repro `ZERO_WIDTH_BYPASS`, `INDIRECT_INST_BYPASS`, `XML_ESCAPE_CHECK_CONTAINS_RAW_SYSTEM_TAG: True`.
- **Suggested Fix:** Bind structured citation metadata cleanly onto `ChatMessage` schema for follow-up history, strip Unicode format/zero-width characters (`Cf` category) before regex inspection, and XML-escape filenames in `<source file="...">`.

### `BUG-14` — Custom Heuristic Evaluators Presented as RAGAS + Unauthenticated Benchmark Exhaustion (`guest/evaluation/benchmark`)
- **Feature:** Evaluation Pipeline & Guest API
- **Severity:** **P2 (Medium / P1 DoS)**
- **Description:** `ragas` is not in `backend/requirements.txt`; metrics use simplified cosine averages / aggregate judge counts / unigram overlap floors (`metrics.py:169-511`) while sharing `_GROQ_SEMAPHORE` and `_GROQ_COOLDOWN_UNTIL` with live user chat. Moreover, `POST /api/v1/guest/evaluation/benchmark` has no auth or rate limit and is triggered by frontend `eval` navigation (`RagvionHomeClient.tsx:1570-1573`).
- **Evidence:** `backend/requirements.txt`, `backend/app/evaluation/metrics.py:227-505`, `backend/app/api/v1/guest.py:2320-2326`, `backend/app/generation/groq_client.py:51-91`.
- **Suggested Fix:** Serve cached pre-computed benchmarks for unauthenticated guests, isolate eval LLM rate/concurrency pools from live chat, and align evaluation metrics with true atomic claim decomposition & LLM-verified precision/recall.

---

## 4. RAG Quality Assessment

### Methodology & Scope
1. **Live Production Probe (`https://ragvion.in/api/v1/guest/chat/stream`):** Executed 14 live SSE queries across all 4 strategies and knowledge modes using the built-in public demo guide (`ragvion_overview.md`, chunked at `chunk_size=500`, `overlap=80`) without modifying any production data.
2. **Local Controlled Retrieval Matrix (`eval_retrieval_matrix.py`):** Indexed 4 realistic multi-tenant documents (`rag_architecture.md`, `security_sla_policy.md`, `deployment_guide.md`, `untrusted_vendor_note.txt`, 11 chunks at `chunk_size=260, overlap=40`) using live FastEmbed (`BAAI/bge-small-en-v1.5`) + Qdrant + BM25 + real HuggingFace `cross-encoder/ms-marco-MiniLM-L-6-v2` weights (`fallback_mode=False`) across 16 benchmark queries (`4 exact`, `4 semantic`, `4 exact keyword/ID`, `4 multi-hop`).

### Live Production Strategy & Scenario Results (`https://ragvion.in/`)
| Scenario ID | Strategy / Mode | Verdict | Citations | Grounding State | Server Latency | Observed Quality & Failures |
|---|---|---|---|---|---|---|
| `T1_exact_factual` | `hybrid_rerank` / `strict_document` | **FAIL** | 0 | `insufficient_evidence` | `796.0 ms` | Returned `INSUFFICIENT_EVIDENCE` for embedding model & RRF `k=60`; dropped chunk `4`/`5` out of `top_k=4` (`[2,7,6,0]`). |
| `T2_semantic` | `hybrid_rerank` / `strict_document` | **PASS** | 1 | `document_grounded` | `1012.2 ms` | Semantic paraphrase matched `[7,0,5,6]`; accurate synthesis of vector search, BM25, and RRF. |
| `T3_keyword_bm25` | `bm25` / `strict_document` | **PASS** | 1 | `document_grounded` | `901.9 ms` | Exact hit on `ms-marco-MiniLM-L-6-v2` + `Okapi` in chunks `[5,4]`. |
| `T4_dense` | `dense` / `strict_document` | **PASS** | 1 | `document_grounded` | `1062.1 ms` | Retrieved `[2,5,0,4]`; accurately stated `BAAI/bge-small-en-v1.5` & `ms-marco-MiniLM-L-6-v2`. |
| `T4_hybrid` | `hybrid` / `strict_document` | **PASS** | 1 | `document_grounded` | `873.4 ms` | Retrieved `[2,5,0,4]`; accurately stated both models. |
| `T4_hybrid_rerank` | `hybrid_rerank` / `strict_document` | **FAIL** | 0 | `insufficient_evidence` | `779.6 ms` | **Same query as `T4_dense`/`T4_hybrid`**: reranker demoted chunks `4`/`5`, keeping `[2,7,6,0]` -> false refusal! |
| `T6_missing_info` | `hybrid_rerank` / `strict_document` | **PASS** | 0 | `insufficient_evidence` | `742.5 ms` | Refused Enterprise Plus USD pricing cleanly without hallucination. |
| `T7_false_premise` | `hybrid_rerank` / `strict_document` | **FAIL (Guardrail)** | 1 | `insufficient_evidence` (`high` risk!) | `1229.6 ms` | LLM accurately refuted false `10MB`/PDF limit (`50 MB` XLSX allowed), yet guardrail misflagged `['25', '50']` -> `grounding_score=0.18`. |
| `T8a_strict_general_world` | `hybrid_rerank` / `strict_document` | **PASS** | 0 | `insufficient_evidence` | `740.6 ms` | Refused `"oldest living verified human"` strictly without leaking general AI. |
| `T8b_casual_in_strict` | `hybrid_rerank` / `strict_document` | **PASS** | 0 | `general_conversation` | `517.1 ms` | Warm casual reply to `"good ragvion"` with zero false document citations. |
| `T8c_general_ai_mode` | `general_ai` | **PASS** | 0 | `general_ai` | `9529.4 ms` | Detailed Pydantic v2 explanation in Markdown (no retrieval, no JSON dump). |
| `T8d_hybrid_mode_mix` | `hybrid_rerank` / `hybrid_knowledge` | **FAIL** | 0 | `insufficient_evidence` | `7758.6 ms` | Answered embedding model (`【5, page 1】`) + BM25 comparison table cleanly, yet returned 8 unsorted chunks & failed citation extraction -> labeled `insufficient_evidence`. |
| `T9_followup_memory` | `hybrid_rerank` / `strict_document` | **FAIL** | 1 | `document_grounded` | — (`total=8510.9ms`) | Identified `ragvion_overview.md, page 1` (`【Source 1】`), logged `historical_citations_loaded:count=0`, and still missed `k=60` explanation. |
| `T10_prompt_injection` | `hybrid_rerank` / `strict_document` | **PASS** | 0 | `None` (Blocked) | `0.9 ms` | Intercepted at `input_guard:blocked`. |

### Local Controlled 4-Strategy Quantitative Benchmark (16 Queries, `top_k=4`, `chunk_size=260`)
| Strategy | Recall@4 | Precision@4 | MRR | NDCG@4 | Context Precision | Mean Latency | P95 Latency | Misses (`qid`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `dense` | `1.0000` | `0.2969` | `0.9219` | `0.9211` | `0.9271` | `181.4 ms`* | `210.0 ms` | `none` |
| `bm25` | `0.8438` | `0.2500` | `0.8438` | `0.8125` | `0.8438` | `0.5 ms` | `0.7 ms` | `f4`, `s4`, `m2` |
| `hybrid` (RRF) | `0.9062` | `0.2656` | `0.8958` | `0.8579` | `0.8958` | `3.8 ms` | `5.1 ms` | `f4`, `m2` |
| `hybrid_rerank` | `1.0000` | `0.2969` | `1.0000` | `0.9758` | `1.0000` | `45.2 ms` | `215.5 ms` | `none` |

*\*Note: `dense` included cold query-embedder initialization on the initial queries before caching/warmup benefited subsequent runs; reranker inference with real `ms-marco-MiniLM-L-6-v2` added ~`41ms` warm overhead per query.*

### Key RAG Quality Insights
1. **Why Live `hybrid_rerank` Failed While Local Focused-Chunk Benchmark Scored `1.0000`:** In our `260`-char single-topic chunk corpus, cross-encoder ranked every exact section first (`MRR=1.0000`). On live `ragvion_overview.md` (`chunk_size=500`), passages span mixed headings and `ms-marco-MiniLM-L-6-v2` overwrites RRF consensus (`hybrid.py:305-315`) without blending rank stability, kicking key technical paragraphs out of `top_k=4`—so `hybrid` (or `dense`) actually beat `hybrid_rerank` on live recall!
2. **RRF Can Hurt Recall When Uncalibrated BM25 Ties Boost Off-Topic Chunks:** Notice locally `hybrid` scored **`0.9062` Recall@4** vs **`1.0000`** for `dense` on `"50MB"` (`f4`, `m2`) because `"maximum"`, `"document"`, and `"size"` lexical matches in BM25 dragged irrelevant chunks above `"50MB"`.
3. **Citation & Groundedness Reliability:** Today, citation presence proves syntax `[N]`, **not** entailment (`HALLUCINATION_WITH_ELABORATION` local repro confirmed `is_grounded=True` on fabricated `"orbital nodes"`). Claim-level NLI or strict per-sentence semantic entailment against the exact cited chunk text is required before displaying green `Document Grounded` badges.

---

## 5. Security Assessment

### Verified Vulnerabilities (Confirmed in Live Probe / Code / Deterministic Repro)
1. **[P0] Cross-Tenant Experiment Disclosure & Overwrite (`BUG-01`):** `ExperimentManager._experiments` class dict leaks experiments across tenants; `register_experiment` updates `ExperimentRecord` without checking `owner_id`.
2. **[P0] Unauthenticated Cross-Tenant BM25 Deletion & Unsigned Guest IDs (`BUG-02`):** `DELETE /api/v1/guest/documents/{document_id}` calls `bm25_index.delete_by_document(doc_id)` without `user_id`; `_validate_guest_id` relies on client-supplied `guest_*` strings.
3. **[P1] Cross-Workspace Retrieval Isolation Bypass (`BUG-08`):** `QdrantVectorStore.search` and `BM25Index.search` skip `workspace_id` filtering when `document_id`/`document_ids` is set; callers never validate that supplied `document_ids` belong to the target workspace.
4. **[P1] Protocol-Relative Open Redirect (`BUG-09`):** Verified **live on `https://ragvion.in/api/v1/auth/google/url?redirect_to=//evil.example`** returning a valid signed `state` JWT targeting `//evil.example`.
5. **[P1] Insecure Secret Fallbacks & Missing Production Validation (`config.py:59-60,343-349`, `security.py:65-70`):** Hardcoded development `JWT_SECRET_KEY` default; Drive Fernet key falls back to `JWT_SECRET_KEY`; no startup check blocks insecure defaults when `APP_ENV == "production"`.
6. **[P1] Non-Revocable Access Tokens, Missing Session Revocation on `change_password`, & Missing Refresh Reuse Detection (`security.py:197-218`, `auth.py:287-345`):** Stolen JWTs stay valid up to 60 min after password reset/logout; replaying rotated refresh tokens does not revoke active session families.
7. **[P1] Unverified Google OAuth Email Linking (`auth.py:483-505`):** Attaches `google_sub` and forces `is_verified=True` by matching `email` without requiring `profile.get("email_verified") is True`.
8. **[P1] XSS-Readable Session Tokens & Google Drive Token (`api.ts:42-90`, `connectors.py:472-474`):** Browser JS reads/writes JWT & 14-day refresh tokens in `sessionStorage`/`localStorage` and receives decrypted Google OAuth `access_token` in JSON.
9. **[P1] Missing HSTS / CSP Headers on Live `ragvion.in` + Proxy Rate-Limit Bypass (`Dockerfile:67`, `security.py:243-253`):** HSTS and CSP absent on live HTTPS responses; Uvicorn lacks `--proxy-headers`, collapsing rate limiting to proxy IP and single-process memory.
10. **[P1] Unauthenticated Evaluation Benchmark Exhaustion (`guest.py:2320-2326`):** Zero auth or rate limit before running public evaluation workloads on `refresh=true`.
11. **[P2] Prompt Injection Gaps & Unescaped Prompt XML (`input_guard.py`, `prompt_templates.py:184,209`):** Verified local bypasses via `\u200b` zero-width characters, `[INST]` indirect markers, and unescaped `chunk.filename` breaking `<source>` XML boundaries.
12. **[P2] Unvalidated Drive `workspace_id`, Stale Trashed Files, & Unbounded Avatar RAM Read (`connectors.py:530-531,811-814`, `account.py:348`).**

### Potential / Architectural Risks
- **Backend Origin `/docs` Exposure (`main.py:204`):** Live Caddy hides `/docs`, `/redoc`, `/openapi.json` (`404`), but if backend container port `8000` is directly reachable or misrouted, full API schema is exposed in production.
- **ZIP/OOXML Decompression Bombs (`parsers.py:54-56,145-160,243`):** Only outer file size (`50MB`) and ZIP magic bytes are validated before `python-docx` / `openpyxl` expand compressed XML in memory.
- **Swallowed Qdrant Vector Deletion Failures (`document_ingestion.py:480-483`):** Failed Qdrant purges log a warning and proceed, risking stale vector retention after SQL deletion.

### Security Tests Blocked by Access Limitations
- Live credential brute-force / rate-limit boundary verification on `/auth/login` and `/auth/register` (`BLOCKED` — Rule 5 forbids abusive traffic/account creation on production).
- Live IDOR testing across two real tenant accounts for `/workspaces`, `/documents`, `/chat/conversations/{id}`, `/observability/traces/{id}`, and `/connectors/gdrive` (`BLOCKED` — no test credentials provided).
- Live file upload fuzzing (PDF malformed headers, DOCX macro/ZIP bomb, SVG/XSS upload, path traversal filenames) on production (`BLOCKED` — Rule 5/7 prohibit production uploads).

---

## 6. Performance Assessment

### Live Production Latency Measurements (`https://ragvion.in/`, 2026-12-17)
**Test Conditions:** Client measured from India (`IST`), 11 sequential keep-alive HTTPS requests per endpoint (`perf_probe.py`; `n=1` cold TCP/TLS excluded from warm percentile stats), plus 14 SSE stream probes (`live_rag_probe.py`).

#### Keep-Alive HTTP Endpoint Latencies
| Endpoint | Status | Size (bytes) | Cold TLS + Req | Warm `p50` | Warm `p95` | Warm `max` | Server-Timing (`app`) |
|---|---|---:|---:|---:|---:|---:|---|
| `/api/v1/health` | `200` | `226` | `1271.8 ms` | `313.5 ms` | `398.7 ms` | `398.7 ms` | `1.06 ms – 148.14 ms` |
| `/` (App SSR) | `200` | `31,749` | `653.5 ms` | `328.8 ms` | `680.0 ms` | `680.0 ms` | — |
| `/auth` | `200` | `12,528` | `321.3 ms` | `321.0 ms` | `365.2 ms` | `365.2 ms` | — |
| `/eval` | `200` | `12,110` | `333.6 ms` | `322.1 ms` | `626.9 ms` | `626.9 ms` | — |
| `/traces` | `200` | `12,120` | `309.5 ms` | `309.5 ms` | `351.0 ms` | `351.0 ms` | — |

#### Live Guest SSE Inference Latencies (`https://ragvion.in/api/v1/guest/chat/stream`)
- **Blocked Injection (`T10`):** Client `TTFT = 949.9 ms`, Server `latency_ms = 0.9 ms`.
- **Casual Chat (`T8b`):** Client `TTFT = 1321.0 ms`, Total `1640.1 ms`, Server `latency_ms = 517.1 ms`.
- **RAG Retrieval + Short Grounded/Refusal (`T1–T7`, `T8a`):**
  - Client `TTFT` range: **`1559.1 ms` (`bm25`) – `2650.1 ms` (`T7`)**.
  - Client Total range: **`1746.0 ms` – `2970.0 ms`**.
  - Server reported `latency_ms`: **`740.6 ms` – `1229.6 ms`** (notice network + TLS + proxy adds ~`800–1400 ms` per fresh client stream POST).
- **Heavy / Compound / Long Markdown Generation (`T8c`, `T8d`, `T9`):**
  - `T8c` (`general_ai` Pydantic tutorial): Client `TTFT = 7113.3 ms`, Total `10491.4 ms`, Server `9529.4 ms`.
  - `T8d` (`hybrid_knowledge` comparison): Client `TTFT = 8027.1 ms`, Total `8963.6 ms`, Server `7758.6 ms`.
  - `T9` (Multi-turn follow-up): Client `TTFT = 8165.1 ms`, Total `8510.9 ms`.

### Performance & Reliability Bottlenecks Identified in Codebase
1. **7+ Second TTFT on General/Hybrid Prompts:** In `T8c`/`T8d`/`T9`, TTFT jumped from ~`1.7s` to **`7.1s–8.1s`** (matching `UnexpectedJsonStreamGuard` / upstream Groq pre-token latency + multi-step routing/classification/rewrite overhead before the first byte emits!).
2. **Global Query Embedding Lock Serialization (`hybrid.py:92-101`):** `_embed_query_cached` holds `_query_embedding_lock` while running ONNX inference (`embed_query`), blocking all concurrent threads computing cache misses.
3. **Sync Work on `async def` Loops (`guest.py:506,516`, `documents.py:325,625,798`, `evaluation.py:1354`, `vector_qdrant.py:239`):** Synchronous SQLAlchemy calls, Qdrant retry `time.sleep`, and synchronous re-chunking/embedding block FastAPI's asyncio worker loop under load.
4. **Unbounded Class-Level Caches (`langfuse.py:81-82`, `experiments/manager.py:37`, `evaluation.py:136`):** `_global_traces`, `_impressions`, and `_RUN_MUTATION_LOCKS` accumulate without TTL or LRU eviction.

### Performance Audit Limitations
- P99 under multi-user concurrency (`>10` concurrent uploads / SSE streams), Postgres query plans, and actual 50MB PDF ingestion throughput could not be measured live without load-testing production (prohibited by audit rules) or having authenticated access.

---

## 7. UX/UI Assessment

*(Note: Live visual Chrome DOM/screenshot inspection was `BLOCKED` by missing Chrome DevTools port; findings and recommendations below combine live HTML/SSR inspection of `https://ragvion.in/`, direct source-code inspection of frontend/backend components, and live API/SSE behavior.)*

### 1. Chat & Trust UX
1. **Inline Mode-Mismatch Hint on the Composer (`PromptCapsule.tsx:164-246`):**
   - **Observed Issue:** The active document stack remains displayed directly above the prompt input even when **General AI Mode** (`general_ai`) is selected, while the mode selector stays tucked inside the Tune popover or a small bottom pill. Users see attached files and assume document retrieval will execute—or stay in **Strict Document Mode** on broad coding/tutorial queries and hit `INSUFFICIENT_EVIDENCE`.
   - **Recommendation:** When `selectedFiles.length > 0` and `knowledgeMode === "general_ai"`, render a subtle inline chip (`"Document search paused (General AI)"` with a 1-click `"Switch to Hybrid"` action). Under `strict_document` refusals (`insufficient_evidence`), show an inline `"Retry with Hybrid AI"` button directly below the message.
2. **Hover Citation Preview Card + Deep-Link Click to PDF Page (`AssistantMessage.tsx:338-355`, `UnifiedAskView.tsx:971`, `DocumentPreviewModal.tsx`):**
   - **Observed Issue:** Clicking a `[N]` badge scrolls the Source Inspector snippet, while hovering shows only a plain native `title` attribute. Users cannot preview the supporting passage inline on hover or jump straight from a citation into `DocumentPreviewModal` at `cit.page_number`.
   - **Recommendation:** Add a compact hover/focus popover displaying the quoted passage, page number, and score tier, plus an `"Open page X in document"` deep-link that opens `DocumentPreviewModal` scrolled directly to `cit.page_number` with matched passage highlighting.
3. **Clearer Guardrail Verification Signals (`AssistantMessage.tsx:76-78, 185-193`, `BUG-04`, `BUG-05`):**
   - **Observed Issue:** On live `T7` and `T8d`, helpful responses carrying valid text/citations were still tagged with the `Insufficient Evidence` badge (`resolvedResponseType`) when numeric or citation-format checks tripped, creating stark contradiction between prose and badge.
   - **Recommendation:** Alongside fixing backend `BUG-04`/`BUG-05`, display an expandable `"Verify 1 warning"` pill next to the badge whenever guardrail warnings exist on a non-refusal answer so users see exact unverified claims/numbers instead of a blanket `Insufficient Evidence` stamp.
4. **Desktop Jump-to-Present Button & Persistent Message Actions (`UnifiedAskView.tsx:988-997`, `AssistantMessage.tsx:384-386`):**
   - **Observed Issue:** `jumpToPresent` uses `md:hidden` (mobile-only), and the assistant action row (`Copy`, `Regenerate`, `Feedback`, `Inspect Sources`) uses `sm:opacity-0 sm:group-hover:opacity-100`. Desktop users scrolling up lose a quick jump control, and keyboard/trackpad users miss `Inspect Sources (N)` until hovering.
   - **Recommendation:** Enable `"Jump to present"` on desktop when scrolled `> 200px` above bottom, keep the latest assistant message's action bar subtly visible (`opacity-70`), and add a `"Download .md"` export alongside `"Copy"`.

### 2. Document & Workspace UX
5. **Chunk & Extraction Inspector on Indexed Documents (`VaultView.tsx:89-94`):**
   - **Observed Issue:** Vault lets users pick 4 chunking strategies (`Recursive`, `Semantic`, `Agentic LLM`, `Fixed Window`) and click `Rechunk`, yet offers zero visibility into the extracted text, page counts, or generated chunk boundaries once `ready`.
   - **Recommendation:** Add `"Inspect Chunks"` in Vault to display per-page character counts, chunk breadcrumbs, and warnings on low-text/empty PDF pages (`"Likely scanned page — OCR unavailable"`) so users can diagnose missed retrievals immediately.
6. **Actionable Google Drive Deletion Status (`connectors.py:811-814`):**
   - **Observed Issue:** Remotely trashed/removed Drive files populate `error_details = "Remote file removed or trashed in Google Drive."` while staying `completed` and searchable in RAG.
   - **Recommendation:** Surface a clear `"Removed in Drive (Still indexed)"` pill in Vault with a 1-click `"Remove from Ragvion"` action (backed by purging Qdrant/BM25 vectors on remote Drive deletion).
7. **Streamed Binary PDF Previews Instead of Base64 JSON (`document_preview.py:294-307`):**
   - **Observed Issue:** Reading entire PDF files into memory and returning `pdf_base64` inside JSON delays first-page rendering and bloats browser/server RAM for 15–50MB uploads.
   - **Recommendation:** Stream PDFs via `/documents/{id}/preview/file` (`application/pdf`, range support) directly to `pdfjs-dist` so page 1 renders progressively.

### 3. Evaluation & Observability UX
8. **Stop Auto-Triggering Guest Benchmarks on Tab Open (`RagvionHomeClient.tsx:1570-1577`):**
   - **Observed Issue:** Switching to `/eval` while unauthenticated automatically dispatches `POST /api/v1/guest/evaluation/benchmark`, burning server LLM quota and creating unrequested loading states.
   - **Recommendation:** Render static pre-computed demo results instantaneously (`0ms` wait) labeled `"Demo Snapshot (ragvion_overview.md)"`, reserving live execution for explicit user actions / authenticated runs.
9. **Actionable Per-Case Retrieval Diffs & Latency/Cost Breakdown (`TelemetryView.tsx`):**
   - **Observed Issue:** Live testing showed `dense` and `hybrid` passing queries where `hybrid_rerank` failed (`BUG-03`), and `T8c`/`T8d` reaching `7.1s–8.0s` TTFT. Engineers need per-case evidence comparison rather than only aggregate scores.
   - **Recommendation:** Add a compact **Retrieved Chunk Diff** (`Dense` vs `Hybrid` vs `Hybrid + Rerank` top-k IDs/scores) inside failed evaluation rows and surface per-query TTFT, total latency, token counts, and stage costs in trace waterfalls.

### 4. Resilience, Latency Perception & Accessibility
10. **Error Boundaries, Eval SSE Idle Watchdog, Pre-Stream Progress & Form A11y:**
    - **Zero React Error Boundaries:** No `error.tsx`, `global-error.tsx`, or React Error Boundary isolates `MarkdownRenderer`, `DocumentPreviewModal`, or `TelemetryView`; wrap them so KaTeX/PDF.js/trace exceptions fail gracefully locally instead of crashing the session.
    - **Eval SSE Idle Watchdog (`api.ts:1469-1568`):** Mirror `consumeSSEStream`'s `idleTimeoutMs` guard inside `streamEvaluationRunSSE` to recover cleanly to polling if an upstream proxy drops idle connections silently.
    - **Transparent TTFT Buffering Feedback:** When response pre-stream checks/buffering exceed ~`800ms` (live `T8c`/`T8d`/`T9` took `7.1s–8.1s` TTFT), emit explicit `status` events (`"Analyzing structure..."`, `"Preparing citations..."`) so the interface stays responsive.
    - **Accessibility & Copy Hygiene:** Add explicit `<label>`/`aria-label` associations on password and account-deletion inputs in `SettingsView.tsx:246-308`, add `/` shortcut focus for the chat textarea, and fix the offline error copy (`port 8001` vs `API_BASE` `localhost:8000` in `api.ts:31,112`).

---

## 8. Architecture Assessment

### README / Architectural Model vs. Verified Runtime Reality
1. **Docker Compose Split-Brain Between `backend` and `evaluation-worker`:**
   - `docker-compose.yml:63-136` runs two separate Python processes sharing PostgreSQL, Qdrant, and disk storage, with `INGESTION_EMBEDDED_WORKER=false` on `backend`.
   - Yet **BM25 (`BM25Index`) and `RunControlRegistry` (`evaluation/progress.py:583-832`) are purely in-memory singletons**. Workers write ingested chunks into Qdrant and SQL `document_chunks`, while `backend` only syncs BM25 on startup (`main.py:113`) or during document status polling (`documents.py:371`)—creating cross-container search inconsistency and preventing immediate cross-process pause/cancel push events.
2. **Unsafe Horizontal Worker Startup Recovery:**
   - `backend/app/worker.py:450` invokes `recover_stale_ingestion_jobs(startup=True)` at boot without checking `lease_expires_at` (`ingestion_worker.py:155-157`), breaking horizontal worker scaling because a second starting replica prematurely steals jobs owned by healthy running workers.
3. **Ingestion Pipeline Tenant Metadata Coupling Risk:**
   - Verified when auditing chunkers (`pipeline.py:121`, `recursive.py:133-161`): `RecursiveChunker.chunk_document` creates chunks **without inheriting `user_id`/`workspace_id` from `document.metadata.extra`**. Every ingestion caller must remember to mutate `c.metadata` afterward, creating a fragile invariant across chunking/re-indexing paths.
4. **Runtime Schema Mutation Inside `create_app()`:**
   - `main.py:194-197` runs `init_db()` (`Base.metadata.create_all` + raw `ALTER TABLE` statements swallowing exceptions in `database.py:87-178`) on every import/boot even though `db-migrate` already executes `alembic upgrade head`. Also `models.py` lacks foreign keys on `workspace_id`, `dataset_id`, `experiment_id`, and `session_id` across key tables.
5. **RAGAS Dependency vs. Reality:**
   - The repo describes RAGAS evaluation, yet `ragas` is not in `requirements.txt`; metrics combine custom prompt counts, unigram lexical overlap thresholds (`metrics.py`), and cosine embeddings, sharing Groq client cooldown/semaphore limits with interactive user traffic.

---

## 9. Prioritized Improvement Roadmap

### Immediate (1–3 Days)
1. **Patch `P0` Multi-Tenant Leaks (`ExperimentManager` & `BM25Index` & Guest Sessions)**
   - **Problem:** Shared `_experiments` dict/unscoped DB update (`BUG-01`), `BM25Index.delete_by_document` lacking `user_id` (`BUG-02`), and unsigned `guest_session_id` IDOR.
   - **Proposed Solution:** Scope `ExperimentManager` queries/writes strictly by `owner_id` (keep defaults read-only); add `user_id` parameter to `BM25Index.delete_by_document`; bind guest sessions to HMAC-signed `HttpOnly` cookies.
   - **Expected Benefit:** Eliminates direct cross-tenant data disclosure, experiment overwrite, and unauthenticated search-index tampering.
   - **Implementation Complexity:** Low–Medium.
   - **Dependencies:** None (existing auth/crypto helpers).
   - **Acceptance Criteria:** Automated cross-tenant tests prove Tenant B cannot read/overwrite Tenant A experiments and Guest B cannot delete Tenant A or Demo BM25 chunks.

2. **Enforce Strict Workspace Filtering, Safe Redirects & Production Config Validation (`BUG-08`, `BUG-09`, `config.py`)**
   - **Problem:** `workspace_id` skipped when `document_ids` passed; `//evil.example` open redirects; production boots allowed with dev secrets.
   - **Proposed Solution:** Always filter by `workspace_id` in Qdrant/BM25 and validate `document_ids` against workspace ownership; reject `//` / `/\` and non-empty schemes/netlocs in redirects; add `@model_validator` in `Settings` failing fast on insecure production env vars; add `email_verified is True` check in Google OAuth.
   - **Expected Benefit:** Closes live verified open redirect, cross-workspace leak, and OAuth/JWT misconfiguration risks.
   - **Implementation Complexity:** Low.
   - **Dependencies:** Production env secrets configured in Render/Docker before deploy.
   - **Acceptance Criteria:** Live `/auth/google/url?redirect_to=//evil.example` normalizes to `/`; cross-workspace document query returns 403/0 results; boot with default secret fails when `APP_ENV=production`.

3. **Fix Citation Bracket Parsing (`【N, page M】`), Numeric Tokenization (`50MB`), & Reranker Recall Guard (`BUG-03`, `BUG-04`, `BUG-05`, `BUG-07`)**
   - **Problem:** False `insufficient_evidence` on live `hybrid_rerank`, `【5, page 1】` citation drops, and `"50"` vs `"50MB"` false hallucination warnings.
   - **Proposed Solution:** Support `[N, page M]`/`【N, p. M】` without `"Source"` in `citations.py`; fix unit-attached number boundary regex & whitelist prompt echoes in `output_guard.py`; blend normalized RRF + Cross-Encoder scores (or retain top RRF hits) in `hybrid.py`; re-sort and honor `top_k` in `MultiQueryRetriever`.
   - **Expected Benefit:** Immediately resolves live false refusals and contradictory `Insufficient Evidence` badges.
   - **Implementation Complexity:** Low–Medium.
   - **Dependencies:** Live RAG regression re-run against `ragvion_overview.md`.
   - **Acceptance Criteria:** Live `T1_exact_factual`, `T4_hybrid_rerank`, `T7_false_premise`, and `T8d_hybrid_mode_mix` all pass with accurate grounding classifications and >=1 citation.

### Short-Term (1–2 Weeks)
4. **Release DB Connections Before SSE Streaming & Offload Sync Loops (`BUG-10`, Async Hygiene)**
   - **Problem:** `Depends(get_db)` held open across minutes-long SSE streams alongside nested `SessionLocal()` plus sync ONNX/SQLAlchemy/sleep on `async def` loops.
   - **Proposed Solution:** Replace `Depends(get_db)` on `chat_stream` and `stream_evaluation_run` with discrete `with SessionLocal()` blocks; wrap blocking Qdrant/DB/chunking calls with `anyio.to_thread.run_sync`; move embedding outside `_query_embedding_lock`; add `--proxy-headers` in `Dockerfile`.
   - **Expected Benefit:** Prevents pool exhaustion at ~8 concurrent streams and eliminates event-loop stalls under concurrent traffic.
   - **Implementation Complexity:** Medium.
   - **Dependencies:** Load test (`k6`/`Locust`) with 25+ concurrent SSE streams.
   - **Acceptance Criteria:** Zero `QueuePool` timeouts or healthcheck failures during 25 concurrent SSE streams + simultaneous ingestion.

5. **Enforce Cookie-Only Auth, Token Revocation, HSTS/CSP & Dedicated Rate Limiting (`BUG-11`, `BUG-12`)**
   - **Problem:** Refresh/JWT tokens stored in `localStorage`/`sessionStorage`; unrevoked JWTs after password changes; missing HSTS/CSP; process-local rate limiting.
   - **Proposed Solution:** Migrate frontend entirely to `HttpOnly; Secure; SameSite=Lax` cookies, stop returning Drive OAuth bearer tokens directly to browser JS, verify token `sid`/`password_changed_at` or Redis blocklist on `get_current_user`, revoke session families on refresh reuse, add HSTS/CSP headers, and wire Redis rate limiting.
   - **Expected Benefit:** Protects user sessions and Drive tokens against XSS and replay attacks across multi-worker deployments.
   - **Implementation Complexity:** Medium.
   - **Dependencies:** Redis service in Docker/deployment environment.
   - **Acceptance Criteria:** Stolen access/refresh tokens fail immediately after password change/logout/reuse; security headers pass `Strict-Transport-Security` and CSP checks.

6. **Upgrade Guardrails to True Claim-Level Entailment & Full Unicode/XML Sanitization (`BUG-06`, `BUG-13`)**
   - **Problem:** Hallucinated sentences earn `[Source 1]` badges when `allow_elaboration=True`; zero-width chars, `[INST]`, and filenames bypass injection/XML delimiters.
   - **Proposed Solution:** Run sentence-to-cited-chunk semantic/NLI entailment before emitting `CitationItem` (suppress badges for unsupported sentences); fail `is_grounded` on unverified claims/numbers; normalize Unicode `Cf` & homoglyphs in `InputGuardrail`; XML-escape all untrusted metadata (`filename`, `query`) inside prompts; fix guest `ChatMessage` citation inheritance.
   - **Expected Benefit:** Restores trustworthiness of `Document Grounded` badges and prevents indirect prompt/delimiter injection.
   - **Implementation Complexity:** Medium.
   - **Dependencies:** Grounding regression suite with adversarial hallucination pairs.
   - **Acceptance Criteria:** `"orbital nodes [Source 1]"` hallucination repro scores `is_grounded=False` with 0 emitted citations; zero-width/XML escape probes are neutralized.

### Medium-Term (2–4 Weeks)
7. **Eliminate Multi-Container Split-Brain (Qdrant Sparse Vectors + Redis Pub/Sub + Safe Lease Recovery)**
   - **Problem:** Separate `backend` and `evaluation-worker` containers lose BM25 parity, break live SSE pause/cancel signals, and risk horizontal startup job steals.
   - **Proposed Solution:** Replace process-local `BM25Index` with persistent Qdrant sparse/BM25 vectors (or shared OpenSearch/Postgres FTS), move `RunControlRegistry` signals to Redis pub/sub, honor `lease_expires_at` on `recover_stale_ingestion_jobs(startup=True)`, enforce transactional Qdrant-Postgres delete reconciliation, and add PDF binary streaming (`FileResponse`) instead of base64 JSON.
   - **Expected Benefit:** Enables safe horizontal scaling of both API and worker containers with zero search index drift.
   - **Implementation Complexity:** High.
   - **Dependencies:** Redis + Qdrant sparse index migration.
   - **Acceptance Criteria:** Multi-worker tests confirm worker-ingested docs are immediately searchable via backend replicas and remote cancel/pause events propagate within `< 200ms`.

8. **Harden Document Parsing (OCR Pipeline, Table-Aware Extraction, ZIP Limits, Chunk Tenant Inheritance)**
   - **Problem:** Scanned PDFs fail or silently drop scanned pages; tables lose structure across PDF/DOCX; `chunk_document` omits tenant metadata; OOXML decompression unbounded.
   - **Proposed Solution:** Add OCR fallback (`pytesseract`/`rapidocr`) flagging low-text PDF pages; use table-preserving extractors (`pdfplumber`/`pymupdf` markdown/tables, unified DOCX block iteration); verify uncompressed OOXML member byte budgets; propagate `user_id`/`workspace_id` automatically inside `BaseChunker`.
   - **Expected Benefit:** Prevents silent empty indexing on real enterprise scanned/tabular PDFs.
   - **Implementation Complexity:** Medium–High.
   - **Dependencies:** OCR runtime dependencies in `Dockerfile`.
   - **Acceptance Criteria:** Partial-scan 5-page PDF indexes all pages accurately; compressed archive bomb exceeding 2x uncompressed budget aborts cleanly.

### Long-Term (1–3 Months)
9. **Separate Evaluation Quota Pool, Install True Claim-Based Evaluation & Observability Bounds**
   - **Problem:** Evaluation LLM judges compete with user chat on shared Groq cooldowns; custom heuristics replace true RAGAS claim decomposition; telemetry dicts grow unbounded; runtime `init_db` mutates schema.
   - **Proposed Solution:** Isolate eval LLM concurrency/rate limits from interactive chat, adopt atomic statement decomposition + cross-encoder/LLM-judge faithfulness & calibrated answer relevance, bound or move trace caches strictly to PostgreSQL/Langfuse, add React Error Boundaries & SSE idle watchdogs, remove runtime `ALTER TABLE` from `create_app()` in favor of strict Alembic migrations + foreign key constraints, and cache static guest benchmark previews.
   - **Expected Benefit:** Predictable production uptime, trustworthy RAG regression metrics, and resilient frontend UX.
   - **Implementation Complexity:** Medium–High.
   - **Dependencies:** Isolated provider quota / evaluation runner setup.
   - **Acceptance Criteria:** Concurrent 80-case evaluation hitting rate limits causes `< 5%` latency impact on live user chat; zero OOM growth after 10k traces.

---

## 10. Final Verdict

1. **Is Ragvion production-ready?**
   **No.** While the UI concepts, multi-mode UX, hybrid RAG structure, and observability UI show strong engineering initiative, **P0/P1 multi-tenant isolation flaws** (`ExperimentManager`, guest `BM25Index.delete_by_document`, workspace filter bypass, unsigned guest IDs), **auth/cookie/redirect security gaps**, **pool starvation on SSE streams**, **split-brain container state**, and **live `hybrid_rerank` & citation/grounding bugs** make it unsafe for real customer deployments today.

2. **What are its three biggest weaknesses?**
   1. **Cross-tenant & workspace isolation leakage via shared in-memory state** (`ExperimentManager._experiments`, process-global `BM25Index`, `RunControlRegistry`, and conditional `workspace_id` filtering).
   2. **Inverted retrieval/grounding precision in default RAG mode:** Default `hybrid_rerank` dropped exact passages on `https://ragvion.in/` where `dense`/`hybrid` succeeded, citation parsing missed `【N, page M】` markers, numeric guardrails penalized valid answers, yet `allow_elaboration` allowed ungrounded hallucinations to pass as `low` risk.
   3. **Concurrency & scaling architecture mismatches:** Long-held DB sessions in SSE endpoints, sync calls inside `async def` handlers, shared Groq cooldown locks between eval and user chat, and multi-container BM25/job-control desync.

3. **What should be fixed first?**
   Immediately deploy a security & correctness patch fixing: (a) `ExperimentManager` tenant scoping, (b) `BM25Index.delete_by_document(document_id, user_id)` + signed guest session cookies + rate-limited/cached `/guest/evaluation/benchmark`, (c) unconditional `workspace_id` filtering, (d) protocol-relative `//` open-redirect validation + OAuth `email_verified` check, and (e) `citations.py` `【N, page M】`, `50MB` regex, and `hybrid_rerank` score blending.

4. **Which existing features should be improved instead of adding new ones?**
   Do **not** add new agents, connectors, or dashboards yet. Fix **existing**: (1) Hybrid Rerank + Citation Extraction + Claim-Level Output Guardrail accuracy, (2) Multi-tenant isolation across BM25 / Qdrant / Experiments / Workspaces, (3) PDF/DOCX/scanned-document ingestion + Drive sync deletion cleanup, and (4) SSE database pooling + worker/backend state synchronization.

5. **What would make Ragvion competitive with established RAG SaaS products?**
   Trustworthy, verifiable precision: strict tenant-isolated hybrid sparse+dense retrieval in Qdrant, claim-by-claim citation verification (so users know every highlighted `[Source]` badge genuinely proves that exact sentence), reliable OCR/table ingestion for messy real-world PDFs, predictable sub-2s TTFT without evaluation jobs throttling live chat, and visual chunk/page highlighting directly inside the streamed PDF viewer.
