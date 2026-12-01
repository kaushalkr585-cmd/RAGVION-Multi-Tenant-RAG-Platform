# Observability & Distributed Tracing with Langfuse (Milestone 7)

## Overview
Milestone 7 integrates production **LLM Observability and Distributed Tracing** powered by **Langfuse**.

It enables real-time inspection into:
1. **End-to-End Traces**: Tracking user queries from initial input, through guardrails, query intelligence, multi-stage retrieval (dense + lexical BM25), reranking, and generation.
2. **Span Waterfall Latency**: Pinpointing exact bottlenecks across every step of the LangGraph DAG.
3. **Token Accounting & USD Cost Profiling**: Automatic input/output token counting and cost computation based on model rate cards.
4. **Automated PII Masking**: Redacts emails, API keys, phone numbers, and payment details before telemetry storage or export.
5. **Closed-Loop User Feedback**: Binds explicit user feedback (thumbs up/down, ratings, and comments) directly to trace IDs.
6. **Dual Mode Operation**: Zero-latency local in-memory trace registry + seamless live Langfuse Cloud sync when API keys are configured.

```
User Query (with potential PII)
      │
      ▼
LangfuseObservabilityService.create_trace()  <-- (Auto-PII Masking applied)
      │
      ├──> Span: input_guard (Validation & Injection checks)
      ├──> Span: query_intelligence (Query rewrite / decomposition)
      ├──> Span: retrieval_hybrid (Dense vector + BM25 search)
      ├──> Span: reranker (Cross-Encoder neural scoring)
      ├──> Span: relevance_gate (Threshold confidence check)
      ├──> Generation: llm_generation (Model inference & token accounting)
      └──> Span: output_guard (Citation extraction & hallucination risk)
      │
      ▼
Trace Finalization (Token calculation -> USD Cost calculation)
      │
      ├──> Local Fast Telemetry Registry (GET /observability/traces)
      ├──> Langfuse Cloud / Self-hosted Sync (Async non-blocking)
      └──> Feedback Scoring (POST /observability/feedback)
```

---

## Model Pricing Rate Card

| Model Identifier | Prompt Cost (per 1M tokens) | Completion Cost (per 1M tokens) |
| :--- | :---: | :---: |
| `llama-3.3-70b-versatile` | $0.59 USD | $0.79 USD |
| `llama-3.1-8b-instant` | $0.05 USD | $0.08 USD |
| `default` | $0.50 USD | $0.80 USD |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/observability/stats` | Aggregated telemetry: total traces, mean latency, total tokens, USD cost, satisfaction rate |
| `GET` | `/api/v1/observability/traces` | List recent distributed root traces |
| `GET` | `/api/v1/observability/traces/{trace_id}` | Fetch trace detail with span hierarchy and token metrics |
| `POST` | `/api/v1/observability/feedback` | Record user feedback (thumbs up/down, satisfaction score, comment) |

---

## Verification & Testing
- Unit & integration tests: [backend/tests/test_observability.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/backend/tests/test_observability.py)
- Standalone CLI runner: [scripts/run_observability_demo.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/scripts/run_observability_demo.py)
- **83 of 83 automated tests passing** across the entire repository.
