# Code Walkthrough & Architectural Analysis

This guide provides a thorough walkthrough of every source file created across the project milestones, detailing execution flows, design decisions, and Python concepts.

---

## MILESTONE 1 MODULES

### 1. Core Configuration: `app/core/config.py`
Provides a centralized, type-safe configuration singleton using `pydantic-settings`. All other modules import `get_settings()` from this file.
- **Pydantic Validation**: Attributes have explicit types (`str`, `int`, `float`, `Literal`). If an environment variable fails type conversion, Pydantic raises a `ValidationError` at startup.
- **`@lru_cache(maxsize=1)`**: Caches the instantiated `Settings` object in memory so that `.env` is read from disk only once.

### 2. Text Normalization: `app/ingestion/cleaner.py`
Sanitizes raw document text before chunking and embedding. Eliminates OCR and layout artifacts that degrade vector similarity and exact keyword searches.
- **Unicode NFKC Normalization**: `unicodedata.normalize("NFKC", text)` translates composite characters and full-width forms into standardized canonical Unicode representations.
- **Ligature Decomposition**: Replaces multi-character typographical glyphs like `ﬁ` with `fi` using `LIGATURE_MAP`.
- **De-Hyphenation Regex**: `re.compile(r"(\w+)-\s*\n\s*(\w+)")` stitches words split across line breaks (`implemen-\ntation` $\rightarrow$ `implementation`).
- **Control Character Stripping**: `re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")` strips unprintable ASCII bytes while preserving `\n`, `\r`, and `\t`.

### 3. Format Parsing: `app/ingestion/parsers.py`
Extracts raw text and structural page dictionaries from binary files.
- `PDFParser`: Uses `pypdf.PdfReader` to extract text page by page, returning `page_texts: Dict[int, str]`.
- `DocxParser`: Uses `python-docx` to extract both narrative paragraphs and structured table rows.
- `PlainTextParser`: Decodes UTF-8 with Latin-1 fallback for markdown and text files.
- `get_parser_for_filename`: Factory function that routes uploads to the appropriate parser strategy.

### 4. Ingestion Orchestrator: `app/ingestion/pipeline.py`
Coordinates the intake lifecycle:
1. Validates file size against `MAX_UPLOAD_SIZE_BYTES` (prevents memory exhaustion).
2. Generates a cryptographic `SHA-256` hash over raw bytes for deduplication.
3. Dispatches to the format parser.
4. Cleans both the full document text and individual page strings.
5. Returns a structured `Document` entity paired with cleaned `page_texts`.

### 5. Embedding Provider: `app/embeddings/fastembed_bge.py`
Encapsulates `fastembed.TextEmbedding` running `BAAI/bge-small-en-v1.5` on the CPU using an ONNX runtime.
- Generates 384-dimensional dense vectors in $\approx 20\text{ms}$.
- Consumes only $\sim 90\text{ MB}$ of RAM, allowing the entire backend to operate in free-tier cloud containers (512 MB limit).

### 6. Vector Store: `app/retrieval/vector_qdrant.py`
Manages vector storage and Cosine Approximate Nearest Neighbor (ANN) search using Qdrant.
- Connects in-memory (`:memory:`) or to an authenticated Qdrant Cloud cluster.
- Configures HNSW index with `Distance.COSINE`.
- Attaches chunk text, document ID, page number, and filename as payloads to every vector point.
- Searches via `client.query_points(...)` with optional metadata filtering on `document_id`.

### 7. Generation Engine: `app/generation/groq_client.py`
Interfaces with Groq's LPU API using `AsyncGroq`.
- Strict system prompt (`SYSTEM_GROUNDING_PROMPT`) enforces non-parametric adherence.
- `generate(...)`: Returns complete answer string.
- `generate_stream(...)`: Asynchronous generator yielding token deltas in real time.
- Offline Fallback: If `GROQ_API_KEY` is empty, it runs an offline mock generator so tests run without external network calls.

---

## MILESTONE 2 MODULES: ADVANCED CHUNKING STRATEGIES

### 8. Base Chunker & Breadcrumbs: `app/chunking/base.py`
Defines `BaseChunker(ABC)` and implements structural heading hierarchy tracking:
- `extract_headings(text)`: Parses Markdown-style headers (`#`, `##`, `###`) and records their character start offsets.
- `get_breadcrumb_for_offset(headings, offset)`: Traverses the active heading stack up to character `offset`, outputting hierarchical paths like `Architecture > Retrieval > Hybrid Search`.

### 9. Fixed-Size Chunker: `app/chunking/fixed.py`
Mechanical character-window sliding baseline:
- Slices text in strict windows of `chunk_size` characters, advancing by `chunk_size - chunk_overlap`.
- Serves as the quantitative baseline in benchmarks.
- Demonstrates why naive mechanical chunking yields low sentence integrity ($\sim 20\%$).

### 10. Enhanced Recursive Chunker: `app/chunking/recursive.py`
Hierarchical linguistic segmentation:
- Delimiter hierarchy: `["\n\n", "\n", ". ", "? ", "! ", " ", ""]`.
- When `page_texts` is provided, segments each page independently so chunks never cross physical page boundaries.
- Automatically computes and attaches heading breadcrumbs to each chunk.

### 11. Semantic Distance Chunker: `app/chunking/semantic.py`
Vector-distance topic shift detection:
- Splits text into individual sentences using `SENTENCE_SPLIT_REGEX`.
- Computes dense vector embeddings for all sentences using `BGE-small`.
- Calculates cosine distance between adjacent sentences: $D_i = 1 - \text{cosine\_sim}(\mathbf{v}_i, \mathbf{v}_{i+1})$.
- Determines the dynamic cutoff threshold via `numpy.percentile(distances, percentile_threshold)`.
- Splits chunks where $D_i \ge \text{threshold}$ while enforcing `min_chunk_size` and `max_chunk_size` bounds.
- Achieves $100\%$ Sentence Integrity Ratio (SIR) because chunks are always bounded by complete sentences.

### 12. Agentic Structural Chunker: `app/chunking/agentic.py`
LLM-guided contextual segmentation:
- Prompts Groq LPU (`llama-3.3-70b-versatile`) with `AGENTIC_CHUNKING_SYSTEM_PROMPT` to analyze thematic transitions and insert delimiter tags (`<<<CHUNK_SPLIT>>>`).
- Preserves verbatim wording without summarization.
- Automatically falls back to high-fidelity paragraph-boundary heuristics in offline/mock mode when no live API key is configured.

### 13. Chunking Factory: `app/chunking/factory.py`
Centralized factory method `get_chunker(strategy, chunk_size, chunk_overlap, **kwargs)` supporting `"fixed"`, `"recursive"`, `"semantic"`, and `"agentic"`. Decouples chunker creation from API routes.

### 14. Chunking Benchmark Harness: `app/chunking/benchmark.py`
Automated quantitative evaluation framework:
- Measures total chunk count, mean size, standard deviation ($\sigma$), min size, and max size.
- Calculates **Sentence Integrity Ratio (SIR)**:
  $$\text{SIR} = \frac{\text{Chunks starting with uppercase/quote and ending with punctuation}}{\text{Total Chunks}} \times 100\%$$
- Records execution latency in milliseconds.
- Computes Top-1 Cosine similarity against a test query using a transient in-memory Qdrant collection.
