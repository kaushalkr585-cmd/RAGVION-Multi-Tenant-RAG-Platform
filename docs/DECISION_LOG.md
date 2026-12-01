# Architectural Decision Log (ADR)

## ADR-001: Adoption of Groq LPU API as Primary LLM Engine
- **Context**: The application must be deployed live on free-tier cloud hosting (Render, Koyeb) so recruiters can test a public URL directly from a resume. Free-tier cloud instances have 512 MB RAM and no GPU.
- **Decision**: Adopt Groq Cloud LPU API (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`) instead of local Ollama for production deployment.
- **Consequences**:
  - Positive: 0 MB backend server RAM used for generation; streams at 300–500 tokens/sec; free tier with no credit card required.
  - Mitigated: For offline testing, `GroqLLMClient` automatically falls back to an offline mock generator when `GROQ_API_KEY` is not present, ensuring tests run with zero internet dependency.

## ADR-002: BGE-Small v1.5 with FastEmbed ONNX on CPU
- **Context**: Generating embeddings using standard PyTorch models requires ~800 MB to 1.5 GB of RAM, causing Out-Of-Memory kills in 512 MB cloud containers.
- **Decision**: Use `BAAI/bge-small-en-v1.5` via `fastembed` (quantized ONNX runtime).
- **Consequences**:
  - Positive: Memory footprint is ~90 MB; executes on CPU without GPU dependencies; generates 384-dimensional dense vectors in sub-25ms.

## ADR-003: Page-Accurate Recursive Chunking
- **Context**: Slicing documents purely as single text streams loses page attribution, resulting in vague citations (e.g., "found somewhere in file.pdf").
- **Decision**: In `RecursiveChunker`, when page mapping is available from PDF extraction, chunk each page independently.
- **Consequences**:
  - Positive: Chunks never cross physical page boundaries; every retrieved chunk carries exact, verifiable `page_number` attribution for downstream UI citation links.

## ADR-004: In-Memory / Cloud Swappable Qdrant Architecture
- **Context**: Tests need to run instantaneously in memory without external database processes, while cloud deployments need managed persistence.
- **Decision**: Configure `QdrantVectorStore` to automatically select in-memory mode (`:memory:`) or authenticated cloud cluster (`QDRANT_URL` + `QDRANT_API_KEY`) via Pydantic settings.
- **Consequences**:
  - Positive: Zero configuration needed for local unit testing; single-line `.env` change to connect to Qdrant Cloud Free Tier in production.

## ADR-005: Percentile-Based Semantic Distance Thresholding
- **Context**: Hardcoding a fixed cosine distance threshold (e.g. `0.25`) for semantic chunking fails across documents with different vocabularies, writing styles, and topic densities.
- **Decision**: Use dynamic statistical percentile thresholding (`numpy.percentile(distances, percentile_threshold=85.0)`) combined with `min_chunk_size` and `max_chunk_size` guardrails.
- **Consequences**:
  - Positive: The threshold dynamically self-calibrates to the specific vocabulary distribution of each ingested document, achieving consistent topic-shift detection.

## ADR-006: Structural Heading Breadcrumb Injection
- **Context**: Child chunks in hierarchical documents (e.g. legal contracts, technical manuals) lose their parent section context when indexed independently.
- **Decision**: Implement `extract_headings` and `get_breadcrumb_for_offset` in `BaseChunker`, attaching hierarchical breadcrumbs (`Architecture > Retrieval > Hybrid Search`) to chunk metadata.
- **Consequences**:
  - Positive: Vector search and downstream citations retain full contextual parentage without polluting the raw chunk text body.

## ADR-007: Domain Layer Decoupling from API Dependency Injection
- **Context**: Chunkers importing from `app.api.deps` caused circular import deadlocks during application bootstrap.
- **Decision**: Domain services in `app.chunking.*` must directly instantiate their domain dependencies (`GroqLLMClient()`, `FastEmbedBGEProvider()`) with dependency injection parameters, maintaining a strict unidirectional dependency graph: `API Layer` $\rightarrow$ `Domain Layer` $\rightarrow$ `Core Layer`.
- **Consequences**:
  - Positive: Eliminates circular imports, enables standalone CLI execution (`scripts/run_chunking_benchmark.py`), and simplifies unit testing.
