# Citations and Guardrails (Milestone 5)

## 1. Architectural Overview & Motivation

Enterprise RAG deployments require hard guarantees around **traceability**, **security**, and **factual reliability**. Milestone 5 introduces two deterministic safety gates around the LangGraph execution pipeline alongside clickable page-level attribution and multi-tenant data isolation.

---

## 2. Guarded LangGraph Conditional Routing

```mermaid
graph TD
    Start([START]) --> IG[Input Guardrail Node]
    
    IG -->|Prompt Injection / Restricted Topic / Invalid Length| GR[Guardrail Refusal]
    GR --> EndNode([END])
    
    IG -->|Safe Query| QI[Query Intelligence Node]
    QI --> Ret[Tenant-Isolated Retrieval: user_id Filter]
    Ret --> RG[Relevance Gate & Unsupported Detection]
    
    RG -->|Below Threshold / Off-Topic| UR[Unsupported Refusal]
    UR --> EndNode
    
    RG -->|Grounded Context| Gen[Grounded Generation w/ XML Isolation]
    Gen --> OG[Output Guardrail: Citation Check & Hallucination Risk]
    OG --> EndNode
```

---

## 3. Core Safety & Traceability Layers

### A. Clickable Page-Level Citations (`app/guardrails/citations.py`)
- `CitationExtractor` parses inline references (`[Source 1]`, `[Source 2, Page 14]`) from LLM output.
- Binds each valid reference to a structured `CitationItem` (`citation_index`, `chunk_id`, `document_id`, `filename`, `page_number`, `quote_snippet`, `score`).
- Flags phantom/fabricated source indices cited by the LLM that do not exist in the retrieved candidate list.

### B. Direct & Indirect Prompt Injection Defense (`app/guardrails/input_guard.py`, `app/generation/prompt_templates.py`)
- **Direct Input Guard:** Blocks instruction overrides (`ignore previous instructions`), prompt extraction (`reveal system prompt`), persona jailbreaks (`DAN`), delimiter spoofing (`<|im_start|>`), and configurable `BLOCKED_TOPICS`.
- **Indirect Context Sanitization:** Scans retrieved document text before prompt assembly to redact embedded prompt hijacking directives, and isolates retrieved context vs. user input inside XML delimiters (`<retrieved_context>` / `<user_query>`).

### C. Relevance Thresholds & Unsupported-Question Detection (`app/guardrails/relevance.py`)
- Strategy-aware score cutoffs calibrated separately for `dense` (Cosine), `bm25`, `rrf`, and `cross_encoder`.
- Prevents Reciprocal Rank Fusion rank-inflation on off-topic queries by cross-checking query term presence and semantic thresholds, short-circuiting cleanly to `UNSUPPORTED_REFUSAL_MESSAGE` without invoking the LLM.

### D. Output Validation & Hallucination Risk Detection (`app/guardrails/output_guard.py`)
- Verifies citation integrity, detects system prompt leakage, and calculates an answer-to-context `grounding_score` (`[0.0, 1.0]`).
- Assigns a `hallucination_risk` tier (`low`, `medium`, `high`) attached to `ChatResponse.guardrails`.

### E. Multi-Tenant Document Access Isolation (`user_id`)
- Uploads via `POST /api/v1/documents/upload` tag every chunk with `user_id` (via `X-User-Id` header or `user_id` query param, defaulting to `"default"`).
- **Qdrant Pre-Filtering:** Single-stage `Filter(must=[FieldCondition(key="user_id", ...)])` guarantees User A's HNSW traversal never touches User B's vectors.
- **BM25 Tenant Scoping:** Filters out non-matching `user_id` passages prior to ranking.
