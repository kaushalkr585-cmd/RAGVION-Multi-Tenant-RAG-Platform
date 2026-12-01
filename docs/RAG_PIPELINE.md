# RAG Pipeline Technical Reference

This document details the exact mathematical and algorithmic mechanics implemented in the RAG pipeline.

---

## 1. Document Extraction & Normalization Flow

Raw document payloads enter through `app/ingestion/pipeline.py`:
1. **Cryptographic Integrity**: Computes `SHA-256` digest over raw bytes to ensure idempotency and detect duplicates.
2. **Format Parsers**:
   - PDF: `pypdf.PdfReader` iterates through pages, storing per-page strings in a dictionary mapping `page_number -> raw_text`.
   - DOCX: `docx.Document` extracts paragraph streams and table row text.
   - Text/Markdown: UTF-8 decode with Latin-1 fallback.
3. **Text Normalization Engine (`app/ingestion/cleaner.py`)**:
   - `unicodedata.normalize("NFKC", text)` standardizes composite and full-width Unicode characters.
   - Decomposes typographic ligatures (`ﬁ` $\rightarrow$ `fi`, `ﬂ` $\rightarrow$ `fl`).
   - De-hyphenates words split across lines (`repre-\nsentative` $\rightarrow$ `representative`).
   - Eliminates non-printable ASCII control characters (`\x00-\x08`, `\x0b`, `\x0c`, `\x0e-\x1f`, `\x7f`).
   - Coalesces runaway whitespace and excessive newlines ($3+\rightarrow 2$).

---

## 2. Multi-Strategy Chunking Engine

Implemented in `app/chunking/*`, supporting 4 distinct algorithms selectable via `get_chunker(strategy)`:

### A. Fixed-Size Chunking (`FixedSizeChunker`)
- **Mechanism**: Moves a sliding character window of length $L$ by step size $(L - O)$, where $O$ is overlap.
- **Characteristics**: Fast ($O(N)$ execution, $< 0.5\text{ms}$), lowest size variance, but low Sentence Integrity Ratio ($\sim 20\%$) due to arbitrary mid-sentence cuts.

### B. Recursive Syntactic Chunking (`RecursiveChunker`)
- **Mechanism**: Hierarchical delimiter backtracking: `["\n\n", "\n", ". ", "? ", "! ", " ", ""]`.
- **Characteristics**: Extremely fast ($< 0.4\text{ms}$), high Sentence Integrity Ratio ($\sim 85-95\%$), balanced chunk sizes. When page maps are provided, preserves physical page boundaries.

### C. Semantic Distance Boundary Chunking (`SemanticChunker`)
- **Mechanism**:
  1. Splits text into individual sentences: $S_1, \dots, S_n$.
  2. Embeds each sentence with `BGE-small`: $\mathbf{v}_1, \dots, \mathbf{v}_n$.
  3. Computes adjacent cosine distances: $D_i = 1 - \frac{\mathbf{v}_i \cdot \mathbf{v}_{i+1}}{\|\mathbf{v}_i\| \|\mathbf{v}_{i+1}\|}$.
  4. Dynamically computes the threshold: $\text{Threshold} = \text{Percentile}(D, 85.0)$.
  5. Splits when $D_i \ge \text{Threshold}$ while respecting `min_chunk_size` and `max_chunk_size`.
- **Characteristics**: $100\%$ Sentence Integrity Ratio (never splits mid-sentence), groups logically cohesive paragraphs, but higher latency ($\sim 1.3\text{s}$) due to sentence embedding passes.

### D. Agentic Structural Chunking (`AgenticChunker`)
- **Mechanism**: Prompts Groq LPU (`llama-3.3-70b-versatile`) to evaluate thematic transitions and insert delimiter tags (`<<<CHUNK_SPLIT>>>`).
- **Characteristics**: Superior semantic topic isolation for complex or non-linear documents; high Top-1 retrieval similarity.

---

## 3. Quantitative Chunking Benchmark Results

Empirical results from running `scripts/run_chunking_benchmark.py` on a standard technical document (1,591 bytes):

```text
Strategy     | Chunks | Mean Size  | Std Dev  | SIR (%)  | Latency    | Top Cosine
----------------------------------------------------------------------------------
Fixed        | 5      | 349.0      | 100.0    | 20.0     | 0.49    ms | 0.8003
Recursive    | 7      | 225.9      | 131.7    | 85.7     | 0.32    ms | 0.7617
Semantic     | 3      | 528.3      | 337.3    | 100.0    | 1328.81 ms | 0.6856
Agentic      | 4      | 396.0      | 210.9    | 75.0     | 0.60    ms | 0.8142
----------------------------------------------------------------------------------
```

**Key Takeaways**:
- **Recursive Chunking** remains the optimal general-purpose production strategy (fastest latency at 0.32 ms with high 85.7% sentence integrity).
- **Semantic Chunking** is optimal when sentence integrity and topic isolation are strictly paramount (100% SIR).
- **Agentic Chunking** achieves the highest retrieval relevance (0.8142 cosine) by keeping complete conceptual arguments intact.

---

## 4. Dense Embedding Generation (FastEmbed BGE)

Implemented in `app/embeddings/fastembed_bge.py`:
- Model: `BAAI/bge-small-en-v1.5`.
- Embedding vector dimensionality: $d = 384$.
- Runtime: Quantized ONNX Runtime on CPU.
- Memory consumption: $\sim 90\text{ MB}$ RAM.
- Inference latency: $\sim 15-30\text{ms}$ per batch on standard CPUs.

---

## 5. Vector Storage & Cosine Nearest Neighbor Search (Qdrant)

Implemented in `app/retrieval/vector_qdrant.py`:
- Vectors are stored in a collection configured with `Distance.COSINE`:
  $$\text{Cosine Similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
- Each vector point contains a structured JSON payload:
  ```json
  {
    "chunk_id": "uuid",
    "document_id": "uuid",
    "text": "Sanitized passage content...",
    "chunk_index": 2,
    "page_number": 3,
    "filename": "document.pdf",
    "breadcrumb": "Architecture > Retrieval > Hybrid Search",
    "sha256": "digest..."
  }
  ```
- Search executes in $O(\log N)$ time using Hierarchical Navigable Small World (HNSW) graph traversal with payload pre-filtering.

---

## 6. Grounded Generation via Groq Cloud LPU

Implemented in `app/generation/groq_client.py`:
- Flagship model: `llama-3.3-70b-versatile` (or `llama-3.1-8b-instant`).
- Streaming throughput: 300–500 tokens/second via custom LPUs.
- Strict system prompt enforces non-parametric memory restriction:
  The model is prohibited from using outside training data and must cite source brackets (`[Source N]`) for all assertions.
