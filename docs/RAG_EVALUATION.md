# RAG Evaluation & Benchmarking with RAGAS (Milestone 6)

## Overview
Milestone 6 integrates an automated, production-grade **RAG Evaluation and Benchmarking Framework** modeled after the official **RAGAS** mathematical definitions.

It equips the chatbot with the ability to measure both **Retrieval Quality** and **Generation Quality** using an impartial LLM judge alongside FastEmbed neural cosine similarity.

```
Golden Dataset (Questions, Ground Truth, Expected Docs)
      │
      ▼
Automated Evaluator (Dense, BM25, Hybrid, Hybrid+Rerank)
      │
      ├──> RAG Triad Metrics:
      │      • Faithfulness (Claim-level hallucination detection)
      │      • Answer Relevance (Semantic intent alignment)
      │      • Context Precision (Rank-weighted Mean Average Precision)
      │      • Context Recall (Ground-truth fact coverage)
      │      • Semantic Similarity (Vector cosine alignment)
      │
      ▼
Executive Comparison Matrix & Statistical Summary Table
```

---

## Core Metrics (The RAG Triad)

| Metric | Category | Mathematical Formulation | Purpose |
| :--- | :---: | :--- | :--- |
| **Faithfulness** | Generation | $\frac{|\text{Supported Claims in Answer}|}{|\text{Total Claims in Answer}|}$ | Ensures zero hallucinations by verifying claims against retrieved context |
| **Answer Relevance** | Generation | $\text{Cosine}(\mathbf{e}_{\text{query}}, \mathbf{e}_{\text{answer}})$ + LLM Penalty | Penalizes evasive, off-topic, or rambling answers |
| **Context Precision** | Retrieval | $\sum_{k=1}^K \frac{\text{Precision}@k \cdot \text{rel}(k)}{|\text{Relevant Chunks in top } K|}$ | Penalizes retrievers when relevant chunks appear lower in rank |
| **Context Recall** | Retrieval | $\frac{|\text{GT Sentences Grounded in Context}|}{|\text{Total GT Sentences}|}$ | Measures whether all required ground-truth facts were retrieved |
| **Semantic Sim** | Generation | $\text{Cosine}(\mathbf{e}_{\text{answer}}, \mathbf{e}_{\text{ground\_truth}})$ | Normalized embedding distance against verified reference answer |

---

## Curated Golden Dataset
Located in [backend/app/evaluation/dataset.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/backend/app/evaluation/dataset.py):
- **eval-rag-001**: Dense vs. Sparse lexical retrieval fundamentals (Easy).
- **eval-rag-002**: Reciprocal Rank Fusion (RRF) rank-invariance rationale (Medium).
- **eval-rag-003**: Cross-Encoder full-attention reranking mechanics (Hard).
- **eval-astro-001**: Supernova stellar collapse and compact remnants (Easy).
- **eval-astro-002**: Event horizon and exoplanet detection methods (Medium).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/evaluation/dataset` | List golden dataset samples with domain & difficulty filters |
| `POST` | `/api/v1/evaluation/benchmark` | Run full automated benchmark comparing retrieval strategies |
| `POST` | `/api/v1/evaluation/score` | Compute RAGAS scores on an ad-hoc (Q, A, Context, GT) tuple |

---

## Verification & Testing
- Unit & integration tests: [backend/tests/test_evaluation.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/backend/tests/test_evaluation.py)
- Standalone CLI runner: [scripts/run_rag_evaluation.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/scripts/run_rag_evaluation.py)
- **77 of 77 automated tests passing** across the entire repository.
