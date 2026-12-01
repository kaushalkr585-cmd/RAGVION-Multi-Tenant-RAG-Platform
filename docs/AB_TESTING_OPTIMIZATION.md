# A/B Testing & Pipeline Optimization (Milestone 8)

## Overview
Milestone 8 equips our RAG architecture with a production **A/B Testing and Continuous Optimization Framework**.

It provides data-driven experimentation to scientifically test whether new retrieval algorithms, chunk sizes, reranking models, or prompt transforms improve user satisfaction and answer groundedness while balancing cost and latency.

```
Incoming User Query
      │
      ▼
Consistent Hashing Router (MD5 / SHA-256 on user_id / session_id)
      │
      ├──> Variant A (Control): Hybrid RRF Search (top_k=4, rewrite mode)
      └──> Variant B (Challenger): Cross-Encoder Neural Rerank (top_k=3, decompose mode)
      │
      ▼
Execution & Telemetry Logging (Langfuse Trace Tagging + Impression Records)
      │
      ├──> User Feedback Loop (Thumbs Up / Down -> Score recorded to trace)
      └──> Statistical Report (Two-Sample Z-Test, Win Rate, Latency Waterfall, Cost)
```

---

## Key Features

1. **Deterministic Consistent Hashing**:
   - Ensures any given `user_id` or `session_id` hashes to the exact same variant across multi-turn sessions using normalized MD5 integer modulus.
   - Prevents inconsistent experiences where a user gets a different model or prompt strategy on turn 2 vs turn 1.
2. **Configurable Traffic Allocations & Canary Deployments**:
   - Support for custom traffic splits (e.g., 50/50 A/B split, 90/10 Canary rollout).
   - Manual override headers (`X-Experiment-Id`, `X-Variant-Override`) for QA and automated test verification.
3. **Statistical Significance Testing**:
   - Computes a **Two-Proportion Z-Test** between Control and Challenger satisfaction win rates ($p < 0.05$ threshold) to prevent declaring a variant winner on sample noise.
4. **End-to-End Telemetry Correlation**:
   - Every impression logs `experiment_id`, `variant_name`, execution latency, tokens consumed, and feedback scores to Langfuse.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/experiments` | List all active experiments and variant specifications |
| `POST` | `/api/v1/experiments` | Register a new experiment or canary deployment |
| `GET` | `/api/v1/experiments/{id}` | Inspect experiment details and variants |
| `GET` | `/api/v1/experiments/{id}/assignment` | Preview deterministic variant assignment for a user |
| `GET` | `/api/v1/experiments/{id}/report` | Generate statistical performance comparison report |

---

## Verification & Testing
- Unit & integration tests: [backend/tests/test_experiments.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/backend/tests/test_experiments.py)
- Standalone CLI runner: [scripts/run_ab_experiment_demo.py](file:///e:/Projects/Production%20RAG%20Chatbot%20with%20Eval%20%26%20Observability/scripts/run_ab_experiment_demo.py)
- **89 of 89 automated tests passing** across the entire repository.
