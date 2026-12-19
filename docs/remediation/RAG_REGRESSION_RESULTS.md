# Ragvion RAG Retrieval & Grounding Regression Results (Milestone 10)

**Verification Date:** 2026-12-17  
**Golden Benchmark Suite (`backend/app/evaluation/golden_suite.py`):** 120 questions across 11 categories (`108` retrieval-scored + `12` missing-information abstention traps) over curated corpus passages using real `BAAI/bge-small-en-v1.5` (FastEmbed) + Okapi BM25 + RRF (`k=60`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` (top-k = `4`).

---

## 1. Cross-Strategy Golden Retrieval Benchmark (120 Questions)

Measured directly post-final edit against `GOLDEN_BENCHMARK_SUITE_V2`:

| Retrieval Strategy | Scored Queries (`total=120`) | Recall@4 | Precision@4 | MRR | NDCG@4 | Avg Latency (ms) | Status |
|---|---|---|---|---|---|---|---|
| `dense` (Qdrant cosine) | 108 | **0.9815** | **0.4630** | **0.9259** | **0.9202** | 224.98 | **PASS** |
| `bm25` (Okapi BM25) | 108 | **0.9846** | **0.4491** | **0.9259** | **0.9232** | 0.67 | **PASS** |
| `hybrid` (RRF `k=60`) | 108 | **0.9969** | **0.4560** | **0.9676** | **0.9387** | 3.05 | **PASS** |
| `hybrid_rerank` (Calibrated RRF + MiniLM Cross-Encoder) | 108 | **0.9969** | **0.4560** | **0.9954** | **0.9560** | 240.81 | **PASS** |

*Categories evaluated across all 4 strategies:* `citation_correctness`, `exact_factual`, `false_premise`, `follow_up`, `hallucination_trap`, `keyword_query`, `missing_info`, `multi_doc`, `multi_hop`, `numerical`, `semantic_paraphrase`.

### Key Retrieval Observations
- **BUG-03 Fix Verified:** `hybrid_rerank` retains full RRF recall (`0.9969`) while improving rank ordering over pure `hybrid` (`MRR: 0.9676 -> 0.9954`, `NDCG@4: 0.9387 -> 0.9560`).
- **Audit Regression Cases (`T1`, `T2`, `T4`, `T7`, `T8d`):** Verified in `backend/tests/test_milestone3_rag_retrieval.py` across exact, semantic, keyword, multi-hop, and fallback cross-encoder paths (`hybrid_rerank` preserves top RRF consensus chunks alongside structured `rrf_rank` / `rerank_score` / `final_rank` traces).
- **MultiQueryRetriever:** Verified global sorting by calibrated fusion score, duplicate chunk deduplication, intact citation metadata, and strict `top_k` adherence.

---

## 2. Citation Parsing, Numeric Integrity & Claim-Level Grounding

| Feature / Regression Suite | Verified Scenarios | Observed Outcome | Source Suite |
|---|---|---|---|
| **BUG-04 / BUG-05**: Citation Parsing | `[Source 1]`, `[1]`, `[1, page 2]`, `【1, page 2】`, `【N, p. M】`, invalid index filtering (`[99]`), streaming chunk boundary preservation, conversation history & hybrid mode citation inheritance | Valid formats resolved accurately against retrieved chunk metadata; phantom citations dropped; page numbers & follow-up citations preserved | `test_milestone3_rag_retrieval.py`, `test_milestone4_grounding_and_injection.py`, `test_conversational_citation_resolution.py` |
| **BUG-07**: Numeric Verification | Unit-attached literals (`50MB`, `25GB`, `512KB`, percentages, dates, versions, decimals), query-premise numbers vs fabricated claims | Valid unit-matched claims pass without false warnings (`50MB` never triggers unsupported `50`); unverified numerical hallucinations flagged | `test_milestone3_rag_retrieval.py` |
| **BUG-06**: Claim-Level Entailment Grounding | Orbital-nodes adversarial probe (`Ragvion deploys files across orbital nodes [Source 1].`), partially supported mixed answers, `allow_elaboration=True` hardening, general knowledge & conversational non-grounding checks, missing-evidence abstentions | Hallucinated orbital-nodes sentence receives **0 supporting citations** and **`is_grounded=False`**; mixed answers classify as `partially_supported` with only verified claims keeping citations; conversational & general AI answers avoid misleading document badges | `test_milestone4_grounding_and_injection.py`, `test_response_grounding_classification.py`, `test_response_quality_and_citations.py` |
| **M9 Metrics Provenance & Calibration** | Claim-decomposed faithfulness (`ragvion_custom_claim_v2`), calibrated answer relevance (`ragvion_embedding_similarity`) distinguishing evasive non-answers (`<= 0.25`) from grounded answers (`>= 0.65`) | Mixed supported + hallucinated claim scores `~0.50` (`passed=False`); honest metric method labels emitted instead of impersonating upstream `ragas` | `test_milestone9_eval_obs_migrations.py`, `test_evaluation.py` |
