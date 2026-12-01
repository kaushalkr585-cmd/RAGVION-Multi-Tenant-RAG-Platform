# Advanced RAG & Query Intelligence (Milestone 4)

## 1. Architectural Overview & Motivation

Naive RAG assumes user queries are clean, factual, and self-contained. In production environments, real-world conversational interactions frequently fail because:
1. **Pronoun & Anaphoric References:** Follow-up questions (*"What about its pricing?"*, *"How does it scale?"*) lack essential entity context.
2. **Multi-Faceted Queries:** Questions comparing multiple technologies cannot be captured accurately by a single dense semantic vector.
3. **Query-Document Mismatch:** Short, terse user queries live in a different vector distribution than long, detailed document passages.
4. **Context Window Saturation:** Multi-turn chat sessions eventually exceed token allowances if history is naively appended.

Milestone 4 introduces an **intelligent, stateful LangGraph Directed Acyclic Graph (DAG)** workflow to reformulate, expand, decompose, and orchestrate queries before retrieval and response synthesis.

---

## 2. LangGraph Stateful Workflow Architecture

```mermaid
graph TD
    Start([START]) --> QI[Query Intelligence Node]
    
    QI -->|mode: rewrite| QR[Coreference Resolution / Query Condensation]
    QI -->|mode: decompose| QD[Sub-Query Generation]
    QI -->|mode: hyde| QHyDE[Hypothetical Document Synthesis]
    QI -->|mode: step_back| QSB[Abstract Concept Step-Back]
    QI -->|mode: multi_query| QMQ[Multi-Perspective Expansion]
    QI -->|mode: direct| QDir[Pass Through Raw Query]
    
    QR --> Ret[Retrieval Node]
    QD --> Ret
    QHyDE --> Ret
    QSB --> Ret
    QMQ --> Ret
    QDir --> Ret
    
    Ret -->|Single Query| DirectSearch[Hybrid Search: Dense + BM25]
    Ret -->|Multiple Queries| MultiSearch[Concurrent Search + RRF Multi-Fusion]
    
    DirectSearch --> Gen[Generation Node]
    MultiSearch --> Gen
    
    Gen --> LLM[Groq LPU Grounded Synthesis]
    LLM --> Mem[Update Sliding Window Memory]
    Mem --> FollowUp[Synthesize Follow-Up Suggestions]
    FollowUp --> EndNode([END])
```

---

## 3. Query Intelligence Techniques Implemented

### A. Coreference Resolution & Query Rewriting
- **Problem:** User asks: Turn 1: *"Tell me about PostgreSQL."* Turn 2: *"What is its default transaction isolation level?"*
- **Mechanism:** The `QueryTransformer` analyzes the preceding conversation turns and reformulates Turn 2 into:
  `"What is the default transaction isolation level in PostgreSQL?"`
- **Result:** Self-contained query ensures both vector search and BM25 retrieve the intended passages.

### B. Query Decomposition
- **Problem:** *"Compare Qdrant versus Elasticsearch for dense vector indexing."*
- **Mechanism:** Breaks complex comparative questions into atomic sub-questions:
  1. *"How does Qdrant implement dense vector indexing?"*
  2. *"How does Elasticsearch implement dense vector indexing?"*
- **Result:** `MultiQueryRetriever` executes parallel searches for both sub-queries and merges the candidate pools using Reciprocal Rank Fusion (RRF).

### C. Hypothetical Document Embeddings (HyDE)
- **Problem:** Query vectors (short, interrogative) often fail to match document vectors (long, declarative).
- **Mechanism:** An LLM generates a synthetic, hypothetical answering passage. We embed this hypothetical document to retrieve actual passages with similar semantic structure and vocabulary.

### D. Step-Back Prompting
- **Problem:** Specific troubleshooting questions often fail to retrieve the foundational concepts required for a complete answer.
- **Mechanism:** The transformer abstracts the question into a foundational concept (e.g., *"How does Python asyncio interact with blocking synchronous calls?"*), retrieving both theoretical and specific passages.

### E. Conversation Memory & Context Window Management
- **Sliding Window Context:** Retains the last $K$ turns (default 6 turns / 12 messages). Older turns are safely pruned to prevent context overflow.
- **Suggested Follow-Ups:** Generates context-aware follow-up question suggestions based on the response and retrieved sources.

---

## 4. API Endpoints

### 1. `POST /api/v1/chat/completions`
Executes end-to-end question answering through the compiled LangGraph state graph.
```json
{
  "message": "What is its default transaction isolation level?",
  "conversation_id": "session-42",
  "strategy": "hybrid",
  "query_mode": "rewrite",
  "top_k": 3
}
```
**Response additions:**
- `rewritten_query`: Standalone reformulated query.
- `sub_queries`: Decomposed queries (if applicable).
- `execution_trace`: List of executed graph nodes (e.g. `["query_intelligence:rewrite", "retrieval:hybrid", "generation:grounded_synthesis"]`).
- `suggested_follow_ups`: 3 context-aware questions.

### 2. `POST /api/v1/chat/stream`
Real-time SSE token streaming incorporating query intelligence upfront, streaming tokens, and emitting `event: metadata` and `event: sources`.

### 3. `POST /api/v1/chat/transform`
Dedicated testing endpoint for inspecting query transformations (`rewrite`, `decompose`, `hyde`, `step_back`, `multi_query`) without triggering document retrieval.
