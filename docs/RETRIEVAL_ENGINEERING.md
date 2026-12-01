# Advanced Retrieval Engineering (Milestone 3)

## 1. Architectural Overview & Motivation

Retrieval is the foundation of any production Retrieval-Augmented Generation (RAG) system. While naive vector search provides broad semantic matching, it suffers from severe failure modes in enterprise settings:
- **Exact Keyword Blindness:** Bi-encoder dense embeddings struggle with exact error codes (e.g. `ERR-AUTH-401`), product SKUs, IP addresses, and acronyms.
- **Score Calibration Disparity:** Cosine similarities cannot be linearly added to BM25 scores without distorting ranking distributions.
- **Information Density Asymmetry:** Fixed vector projections compress long passages into single vectors, losing granular token-to-token interactions.

Milestone 3 implements a **Two-Stage Multi-Retrieval Architecture**:
1. **Stage 1 (High Recall Retrieval):**
   - **Dense Semantic Retrieval:** Approximate Nearest Neighbor (ANN) cosine search via Qdrant and FastEmbed `BAAI/bge-small-en-v1.5`.
   - **Sparse Lexical Retrieval:** BM25 Okapi inverted index with term frequency saturation ($k_1=1.5$) and document length normalization ($b=0.75$).
   - **Reciprocal Rank Fusion (RRF):** Scale-invariant rank consensus aggregation.
2. **Stage 2 (High Precision Reranking):**
   - **Cross-Encoder Reranking:** Full sequence query-document cross-attention using `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to re-score the top candidate pool.
   - **Relevance Score Gating:** Configurable minimum score thresholds to filter out noise passages before LLM context packing.

---

## 2. Multi-Stage Pipeline Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Client
    participant API as FastAPI Router
    participant Hybrid as HybridRetriever
    participant Qdrant as Qdrant (Dense Vector)
    participant BM25 as BM25Index (Sparse Lexical)
    participant RRF as Reciprocal Rank Fusion
    participant CE as CrossEncoder Reranker
    participant LLM as Groq LLM Client

    User->>API: POST /api/v1/chat/completions (strategy="hybrid_rerank")
    API->>Hybrid: search(query, top_k=4, strategy="hybrid_rerank")
    
    par Parallel High-Recall Retrieval
        Hybrid->>Qdrant: Dense Search (embed query + ANN cosine) -> Top-15
        Hybrid->>BM25: Sparse Search (Okapi token match) -> Top-15
    end
    
    Hybrid->>RRF: Fuse Ranked Lists (k=60)
    RRF-->>Hybrid: Top-15 Consensus Candidates
    
    Hybrid->>CE: Rerank(query, Top-15 candidates, top_k=4)
    CE-->>Hybrid: Top-4 High-Precision Passages
    
    Hybrid-->>API: Top-4 Filtered Context Chunks
    API->>LLM: generate(query, context_chunks)
    LLM-->>API: Grounded Synthesized Answer
    API-->>User: ChatResponse (answer + sources + metadata)
```

---

## 3. Mathematical Foundations

### A. BM25 Okapi Scoring
$$\text{Score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

- $f(q_i, D)$: Raw frequency of term $q_i$ in document $D$.
- $|D|$ and $\text{avgdl}$: Length of document $D$ and average document length across the corpus.
- $k_1 = 1.5$: Governs term frequency saturation. As $f(q_i, D) \to \infty$, the term frequency score asymptotically approaches $k_1 + 1$.
- $b = 0.75$: Controls document length penalization.

### B. Reciprocal Rank Fusion (RRF)
$$RRF\_Score(d \in D) = \sum_{m \in M} \frac{w_m}{k + r_m(d)}$$

- $M$: Set of candidate retrievers (Dense, BM25).
- $r_m(d)$: 1-based rank position of passage $d$ in retriever $m$.
- $k = 60$: Smoothing constant that prevents the top-ranked item from disproportionately dominating the fused ranking.
- **Why RRF over linear score combination ($w_1 S_{\text{dense}} + w_2 S_{\text{bm25}}$)?**
  Cosine similarity is bounded in $[-1, 1]$, whereas BM25 is unbounded $[0, \infty)$ and corpus-dependent. Rank reciprocal addition is scale-invariant and requires zero empirical score normalization tuning.

### C. Bi-Encoder vs. Cross-Encoder Architecture
| Dimension | Bi-Encoder (Dense Search) | Cross-Encoder (Reranker) |
| :--- | :--- | :--- |
| **Input Processing** | Query and passage embedded independently | Query and passage concatenated together `[CLS] Q [SEP] P [SEP]` |
| **Attention Mechanism** | Token self-attention isolated to own sequence | Full cross-attention between every query token and passage token |
| **Complexity** | $O(N \cdot d)$ via vector index | $O(N \cdot L^2)$ transformer forward passes |
| **Serving Latency** | $< 5$ ms over 1,000,000 chunks (HNSW) | $50 - 200$ ms for 20 candidates |
| **Accuracy** | High Recall (top-100) | High Precision (top-5) |

---

## 4. API Endpoints

### 1. `POST /api/v1/retrieval/search`
Execute standalone retrieval with explicit strategy selection and granular latency profiling:
```json
{
  "query": "ERR-AUTH-401 token expired",
  "strategy": "hybrid_rerank",
  "top_k": 3,
  "score_threshold": 0.0
}
```

### 2. `POST /api/v1/retrieval/compare`
Side-by-side benchmark comparing all 4 strategies (`dense`, `bm25`, `hybrid`, `hybrid_rerank`) on the same query, including Jaccard overlap ratios and rank agreement.

### 3. `POST /api/v1/chat/completions` & `/stream`
Updated chat endpoints accepting `strategy: "dense" | "bm25" | "hybrid" | "hybrid_rerank"`. Chunks delivered in `sources` carry explicit `retrieval_method` attribution (`"dense"`, `"bm25"`, `"rrf"`, or `"cross_encoder"`).
