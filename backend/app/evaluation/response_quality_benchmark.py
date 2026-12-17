"""Version-Controlled 56-Prompt Response Quality & Format Regression Benchmark.

Covers General AI, Document-Grounded, Educational Explanations, Teaching Tutorials,
Summaries, Comparisons, Code Generation, Follow-ups, Explicit JSON, Hybrid Retrieval,
Multi-Document Queries, and Malformed/Envelope Output Recovery.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

from app.evaluation.response_quality import ResponseQualityEvaluator, ResponseQualityReport
from app.intelligence.response_intelligence import (
    IntentCategory,
    analyze_response_intent,
)
from app.intelligence.response_normalizer import normalize_response


@dataclass(frozen=True)
class ResponseBenchmarkCase:
    case_id: str
    category: str
    prompt: str
    expected_intent: IntentCategory
    expected_format: Literal["markdown", "json"]
    grounding_requirement: Literal["document_grounded", "hybrid", "general_ai", "none"]
    sample_response: str
    knowledge_mode: str = "hybrid_knowledge"
    citations_count: int = 0
    history: tuple[Dict[str, str], ...] = field(default_factory=tuple)
    expected_fallback: bool = False


_GOOD_PYDANTIC_MULTI_ANSWER = """### Pydantic Overview
Pydantic validates and parses Python data using standard type annotations via `BaseModel`.

### Basic Example
```python
from typing import Optional
from pydantic import BaseModel, Field

class User(BaseModel):
    username: str
    age: int = 18
    nickname: Optional[str] = None
    email: str = Field(..., pattern=r"^[^@]+@[^@]+\\.[^@]+$")

user = User(username="kaushal", age="25", email="k@example.com")
print(user.model_dump())
print(user.model_dump_json())
```

### Default Values, Optional Fields & Type Coercion
- **Default values:** Assigning `age: int = 18` makes the field optional during instantiation.
- **Optional fields:** `Optional[str] = None` allows omitting the field or passing `None`.
- **Coercion:** String `"25"` coerces safely to integer `25` while invalid types raise `ValidationError`.
- **Builtin validation & Field:** `Field(...)` attaches defaults, numeric constraints (`gt`, `le`), descriptions, and regex patterns (`pattern=`).
- **Conversion to dict / JSON:** Pydantic v2 returns a validated model instance supporting `.model_dump()` for dictionaries and `.model_dump_json()` for JSON strings.
"""


def _build_benchmark_cases() -> List[ResponseBenchmarkCase]:
    cases: List[ResponseBenchmarkCase] = [
        # --- 1. Educational Explanations (8 cases, starting with reproduced Pydantic screenshot prompt) ---
        ResponseBenchmarkCase(
            case_id="exp-001",
            category="explanation",
            prompt=(
                "Basic example\nDefault values\nOptional fields\nCoerce\nBuiltin validation\n"
                "Field Function -> default values, constraints, description, regex expressions\n"
                "Returns pydantic object -> convert to json/dict explain me all of these"
            ),
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response=_GOOD_PYDANTIC_MULTI_ANSWER,
        ),
        ResponseBenchmarkCase(
            case_id="exp-002",
            category="explanation",
            prompt="Explain Pydantic default values and why mutable defaults should use default_factory.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response=(
                "### Pydantic Default Values\n\nAssigning `count: int = 0` sets an immutable scalar default. "
                "For lists or dicts, pass `Field(default_factory=list)` so instances do not share mutable state.\n\n"
                "```python\nfrom pydantic import BaseModel, Field\n\nclass Cart(BaseModel):\n    items: list[str] = Field(default_factory=list)\n```\n"
            ),
        ),
        ResponseBenchmarkCase(
            case_id="exp-003",
            category="explanation",
            prompt="Explain how to convert a Pydantic model to json and a Python dict.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response=(
                "Use `model.model_dump()` for a Python `dict` and `model.model_dump_json()` for a JSON string in Pydantic v2.\n\n"
                "```python\nfrom pydantic import BaseModel\n\nclass Item(BaseModel):\n    name: str\n\ni = Item(name='book')\nprint(i.model_dump())\nprint(i.model_dump_json())\n```"
            ),
        ),
        ResponseBenchmarkCase(
            case_id="exp-004",
            category="explanation",
            prompt="Explain Reciprocal Rank Fusion (RRF) in detail.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Reciprocal Rank Fusion (RRF)\n\nRRF merges multiple ranked lists using `1 / (k + rank)` without requiring score calibration across dense cosine similarity and BM25 lexical scores.",
        ),
        ResponseBenchmarkCase(
            case_id="exp-005",
            category="explanation",
            prompt="How does attention work inside a transformer model? Explain in depth.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Scaled Dot-Product Attention\n\nTransformers project tokens into Query, Key, and Value matrices, weighting token context by `softmax(QK^T / sqrt(d_k)) V` across multi-head subspaces.",
        ),
        ResponseBenchmarkCase(
            case_id="exp-006",
            category="explanation",
            prompt="Break down how Python generators save memory compared to lists.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Generators yield one element lazily on iteration via `yield`, maintaining O(1) memory per step rather than materializing an entire list in RAM.",
        ),
        ResponseBenchmarkCase(
            case_id="exp-007",
            category="explanation",
            prompt="Explain how cross-encoder reranking differs from bi-encoder vector search.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Bi-Encoders vs Cross-Encoders\n\nBi-encoders embed queries and passages separately for fast ANN lookup, whereas cross-encoders jointly attend across query+passage pairs for higher final ranking accuracy.",
        ),
        ResponseBenchmarkCase(
            case_id="exp-008",
            category="explanation",
            prompt="Why do we need dependency injection in FastAPI? Explain clearly.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### FastAPI Dependency Injection\n\n`Depends()` decouples database sessions, authentication checks, and settings configuration from endpoint handlers, simplifying testing via overrides.",
        ),
        # --- 2. Beginner Teaching Tutorials (5 cases) ---
        ResponseBenchmarkCase(
            case_id="teach-001",
            category="teaching",
            prompt="Teach me Pydantic from scratch.",
            expected_intent="teaching",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response=(
                "### Step 1: Your First Model\n\nPydantic checks data types at runtime.\n\n"
                "```python\nfrom pydantic import BaseModel\n\nclass User(BaseModel):\n    name: str\n    age: int = 18\n\nu = User(name='Ada')\nprint(u.model_dump())\n```\n\nTry changing `age` to `'not_a_number'` to see `ValidationError`."
            ),
        ),
        ResponseBenchmarkCase(
            case_id="teach-002",
            category="teaching",
            prompt="Teach me SQL JOINs for beginners step by step.",
            expected_intent="teaching",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Step 1: INNER JOIN\n\n`INNER JOIN` returns rows present in both tables.\n\n```sql\nSELECT u.name, o.total FROM users u INNER JOIN orders o ON u.id = o.user_id;\n```",
        ),
        ResponseBenchmarkCase(
            case_id="teach-003",
            category="teaching",
            prompt="Beginner guide to Python async await.",
            expected_intent="teaching",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Event Loops Made Simple\n\nUse `async def` for coroutines and `await` when waiting on network I/O so other tasks can progress concurrently.",
        ),
        ResponseBenchmarkCase(
            case_id="teach-004",
            category="teaching",
            prompt="Walk me through React hooks as a beginner tutorial.",
            expected_intent="teaching",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Understanding React Hooks (`useState` and `useEffect`)\n\nReact hooks let function components manage state (`useState`) and side effects (`useEffect`) cleanly across renders.",
        ),
        ResponseBenchmarkCase(
            case_id="teach-005",
            category="teaching",
            prompt="Learn Docker containers from scratch.",
            expected_intent="teaching",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Images vs Containers\n\nA Docker image is an immutable filesystem template defined in a `Dockerfile`, and a container is a running instance isolated via Linux namespaces.",
        ),
        # --- 3. Summarization (5 cases) ---
        ResponseBenchmarkCase(
            case_id="sum-001",
            category="summarization",
            prompt="Summarize this document.",
            expected_intent="summarization",
            expected_format="markdown",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            citations_count=2,
            sample_response="The policy mandates 180-day attachment retention [Source 1] and 15-minute triage SLAs for enterprise P1 incidents [Source 2].",
        ),
        ResponseBenchmarkCase(
            case_id="sum-002",
            category="summarization",
            prompt="Give an executive summary of the SLA policy PDF.",
            expected_intent="summarization",
            expected_format="markdown",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            citations_count=1,
            sample_response="Enterprise SLAs commit to 99.95% monthly uptime and 15-minute P1 incident acknowledgment [Source 1].",
        ),
        ResponseBenchmarkCase(
            case_id="sum-003",
            category="summarization",
            prompt="Give me a quick overview of Qdrant vector filtering.",
            expected_intent="summarization",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Qdrant attaches indexed payload metadata to vectors so similarity searches can efficiently filter by tenant, workspace, or document ID before ranking.",
        ),
        ResponseBenchmarkCase(
            case_id="sum-004",
            category="summarization",
            prompt="TL;DR summary of REST idempotency.",
            expected_intent="summarization",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="An HTTP method like PUT or DELETE is idempotent when repeating the exact same request multiple times produces the same server state as a single call.",
        ),
        ResponseBenchmarkCase(
            case_id="sum-005",
            category="summarization",
            prompt="Provide a concise overview of semantic chunking.",
            expected_intent="summarization",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Semantic chunking splits documents at embedding similarity drops between adjacent sentences so coherent concepts stay intact within each chunk.",
        ),
        # --- 4. Comparisons & Tables (6 cases) ---
        ResponseBenchmarkCase(
            case_id="cmp-001",
            category="comparison",
            prompt="Compare BaseModel and dataclass.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="| Feature | Pydantic BaseModel | Python dataclass |\n|---|---|---|\n| Runtime validation | Yes | No |\n| Serialization | `model_dump()` / `model_dump_json()` | `dataclasses.asdict()` |",
        ),
        ResponseBenchmarkCase(
            case_id="cmp-002",
            category="comparison",
            prompt="Compare REST vs GraphQL as a table.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="| Dimension | REST | GraphQL |\n|---|---|---|\n| Endpoints | Resource URLs | Single query endpoint |\n| Overfetching | Common | Avoided via field selection |",
        ),
        ResponseBenchmarkCase(
            case_id="cmp-003",
            category="comparison",
            prompt="BM25 vs dense embeddings tradeoffs.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="| Aspect | BM25 | Dense Embeddings |\n|---|---|---|\n| Exact codes/IDs | Excellent | Weaker |\n| Synonyms/paraphrases | Weak | Strong |",
        ),
        ResponseBenchmarkCase(
            case_id="cmp-004",
            category="comparison",
            prompt="Compare PostgreSQL and Qdrant in a markdown table.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="| Property | PostgreSQL | Qdrant |\n|---|---|---|\n| Primary Strength | ACID relational data | Low-latency ANN vector search |\n| Query Language | SQL | Vector + payload filters |",
        ),
        ResponseBenchmarkCase(
            case_id="cmp-005",
            category="comparison",
            prompt="What are the differences between Pydantic v1 dict() and v2 model_dump()?",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="| Version | Dict method | JSON method |\n|---|---|---|\n| Pydantic v1 | `.dict()` | `.json()` |\n| Pydantic v2 | `.model_dump()` | `.model_dump_json()` |",
        ),
        ResponseBenchmarkCase(
            case_id="cmp-006",
            category="comparison",
            prompt="Compare P1 and P2 SLA targets in the uploaded documents.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            citations_count=2,
            sample_response="| Priority | Triage SLA |\n|---|---|\n| P1 | 15 minutes [Source 1] |\n| P2 | 1 hour [Source 2] |",
        ),
        # --- 5. Code Generation (6 cases) ---
        ResponseBenchmarkCase(
            case_id="code-001",
            category="code_generation",
            prompt="Create a Pydantic model for a student.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="```python\nfrom pydantic import BaseModel, Field\n\nclass Student(BaseModel):\n    name: str\n    age: int = Field(default=18, ge=5)\n\ns = Student(name='Kaushal')\nprint(s.model_dump())\n```",
        ),
        ResponseBenchmarkCase(
            case_id="code-002",
            category="code_generation",
            prompt="Write a Python function for binary search with type annotations.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        ),
        ResponseBenchmarkCase(
            case_id="code-003",
            category="code_generation",
            prompt="Implement a FastAPI health check endpoint.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="```python\nfrom fastapi import FastAPI\n\napp = FastAPI()\n\n@app.get('/health')\ndef health():\n    return {'status': 'ok'}\n```",
        ),
        ResponseBenchmarkCase(
            case_id="code-004",
            category="code_generation",
            prompt="Write a SQL query to find duplicate emails in a users table.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="```sql\nSELECT email, COUNT(*) AS cnt FROM users GROUP BY email HAVING COUNT(*) > 1;\n```",
        ),
        ResponseBenchmarkCase(
            case_id="code-005",
            category="code_generation",
            prompt="Create a TypeScript helper to debounce an async callback.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="```typescript\nexport function debounce<T extends (...args: never[]) => void>(fn: T, ms = 250) {\n  let timer: ReturnType<typeof setTimeout>;\n  return (...args: Parameters<T>) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), ms);\n  };\n}\n```",
        ),
        ResponseBenchmarkCase(
            case_id="code-006",
            category="code_generation",
            prompt="Build a Pydantic v2 model with regex validation and convert it using model_dump_json.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="```python\nfrom pydantic import BaseModel, Field\n\nclass Account(BaseModel):\n    handle: str = Field(..., pattern=r'^[a-z0-9_]{3,20}$')\n\nacc = Account(handle='ragvion_dev')\nprint(acc.model_dump_json())\n```",
        ),
        # --- 6. Explicit JSON Requests (6 cases) ---
        ResponseBenchmarkCase(
            case_id="json-001",
            category="explicit_json",
            prompt="Return this answer in JSON.",
            expected_intent="explicit_json",
            expected_format="json",
            grounding_requirement="general_ai",
            sample_response='{"topic": "Pydantic", "serialization": ["model_dump", "model_dump_json"]}',
        ),
        ResponseBenchmarkCase(
            case_id="json-002",
            category="explicit_json",
            prompt="Extract document title, author, publication year, and main topics in JSON.",
            expected_intent="explicit_json",
            expected_format="json",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            sample_response='{"title": "Security Policy", "author": null, "publication_year": 2026, "main_topics": ["Retention"]}',
        ),
        ResponseBenchmarkCase(
            case_id="json-003",
            category="explicit_json",
            prompt="Extract all main topics in JSON with short explanations.",
            expected_intent="explicit_json",
            expected_format="json",
            grounding_requirement="document_grounded",
            sample_response='[{"topic": "Hybrid Retrieval", "explanation": "Combines dense vectors with BM25 lexical search."}]',
        ),
        ResponseBenchmarkCase(
            case_id="json-004",
            category="explicit_json",
            prompt="Output only JSON with keys name and sla_minutes from the document.",
            expected_intent="explicit_json",
            expected_format="json",
            grounding_requirement="document_grounded",
            sample_response='{"name": "Enterprise P1", "sla_minutes": 15}',
        ),
        ResponseBenchmarkCase(
            case_id="json-005",
            category="explicit_json",
            prompt="Convert your previous answer into a JSON object.",
            expected_intent="explicit_json",
            expected_format="json",
            grounding_requirement="general_ai",
            history=({"role": "user", "content": "What is RRF?"}, {"role": "assistant", "content": "RRF merges ranked lists."}),
            sample_response='{"concept": "RRF", "purpose": "Merge ranked retrieval lists smoothly"}',
        ),
        ResponseBenchmarkCase(
            case_id="json-006",
            category="explicit_json",
            prompt="Return JSON.",
            expected_intent="explicit_json",
            expected_format="json",
            grounding_requirement="general_ai",
            history=({"role": "user", "content": "What is BM25?"}, {"role": "assistant", "content": "BM25 is sparse term scoring."}),
            sample_response='{"algorithm": "BM25", "type": "sparse_retrieval"}',
        ),
        # --- 7. General AI & Direct QA (8 cases) ---
        ResponseBenchmarkCase(
            case_id="qa-001",
            category="question_answering",
            prompt="What is type coercion?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Type coercion is the automatic conversion of an input value into the declared field type (such as `'42'` -> `42` for `int` in Pydantic).",
        ),
        ResponseBenchmarkCase(
            case_id="qa-002",
            category="question_answering",
            prompt="What is Python?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Python is a high-level, interpreted programming language designed for readability, rapid development, and strong ecosystem support across backend APIs and AI/ML.",
        ),
        ResponseBenchmarkCase(
            case_id="qa-003",
            category="question_answering",
            prompt="Why is FastEmbed fast in local Python deployments?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="FastEmbed runs quantized ONNX models directly on CPU without requiring PyTorch runtime overhead, reducing memory footprint and cold-start latency.",
        ),
        ResponseBenchmarkCase(
            case_id="qa-004",
            category="question_answering",
            prompt="How do large language models understand context?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Large language models tokenize text into subword units and apply self-attention across the entire prompt window to weight relationships between earlier and current tokens.",
        ),
        ResponseBenchmarkCase(
            case_id="qa-005",
            category="question_answering",
            prompt="What is the difference between embeddings and tokens?",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Tokens are discrete text pieces processed by the model vocabulary, whereas embeddings are continuous numeric vectors encoding semantic meaning in vector space.",
        ),
        ResponseBenchmarkCase(
            case_id="qa-006",
            category="question_answering",
            prompt="Briefly define idempotency.",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Idempotency means performing an operation multiple times yields the exact same final state as executing it once.",
        ),
        ResponseBenchmarkCase(
            case_id="casual-001",
            category="casual_conversation",
            prompt="good ragvion",
            expected_intent="casual_conversation",
            expected_format="markdown",
            grounding_requirement="none",
            sample_response="Glad to help! Let me know what you'd like to explore next.",
        ),
        ResponseBenchmarkCase(
            case_id="casual-002",
            category="casual_conversation",
            prompt="hello ragvion!",
            expected_intent="casual_conversation",
            expected_format="markdown",
            grounding_requirement="none",
            sample_response="Hello! How can I assist you with your workspace or questions today?",
        ),
        # --- 8. Grounded, Hybrid, Multi-Doc & Follow-Up RAG Queries (8 cases) ---
        ResponseBenchmarkCase(
            case_id="rag-001",
            category="document_grounded",
            prompt="What is the maximum retention rule in the Security & Data Handling policy?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            citations_count=1,
            sample_response="The Security & Data Handling policy sets the maximum retention period for support attachments at 180 calendar days [Source 1].",
        ),
        ResponseBenchmarkCase(
            case_id="rag-002",
            category="document_grounded",
            prompt="Explain the four stages of RAG from my PDF.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            citations_count=2,
            sample_response="### Four Stages of RAG\n\n1. Ingestion and chunking [Source 1]\n2. Embedding and vector indexing [Source 1]\n3. Hybrid retrieval [Source 2]\n4. Grounded LLM synthesis [Source 2]",
        ),
        ResponseBenchmarkCase(
            case_id="rag-003",
            category="multi_document",
            prompt="Cross-check SLA timelines between contract.pdf and handbook.pdf.",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="document_grounded",
            knowledge_mode="strict_document",
            citations_count=2,
            sample_response="`contract.pdf` specifies 15-minute triage [Source 1], aligning with `handbook.pdf` escalation guidelines [Source 2].",
        ),
        ResponseBenchmarkCase(
            case_id="rag-004",
            category="hybrid",
            prompt="Explain the concept in my document and compare it with modern AI practices.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="hybrid",
            knowledge_mode="hybrid_knowledge",
            citations_count=1,
            sample_response="Your document highlights recursive 500-character chunking [Source 1].\n\nGeneral AI knowledge:\nModern RAG stacks often add semantic boundary splitting and cross-encoder reranking alongside fixed chunks.",
        ),
        ResponseBenchmarkCase(
            case_id="rag-005",
            category="follow_up",
            prompt="Explain it in detail.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="hybrid",
            citations_count=1,
            history=({"role": "user", "content": "What is RRF?"}, {"role": "assistant", "content": "RRF merges lists [Source 1]."}),
            sample_response="### Detailed Breakdown\n\nReciprocal Rank Fusion assigns each candidate a score `1 / (k + rank)` across sparse and dense rankings [Source 1], eliminating scale skew.",
        ),
        ResponseBenchmarkCase(
            case_id="rag-006",
            category="follow_up",
            prompt="Give an example in Python.",
            expected_intent="code_generation",
            expected_format="markdown",
            grounding_requirement="hybrid",
            history=({"role": "user", "content": "Explain Pydantic."}, {"role": "assistant", "content": "Pydantic validates data."}),
            sample_response="```python\nfrom pydantic import BaseModel\n\nclass Product(BaseModel):\n    sku: str\n    price: float\n\nprint(Product(sku='A1', price=19.99).model_dump())\n```",
        ),
        # --- 9. Malformed / Unexpected Structured Output Normalization Recovery (4 cases) ---
        ResponseBenchmarkCase(
            case_id="norm-001",
            category="malformed_or_envelope",
            prompt="Explain Pydantic default values and optional fields.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response='{"default_values": "Assign defaults directly on fields.", "optional_fields": "Use Optional[T] = None to allow omitted values."}',
        ),
        ResponseBenchmarkCase(
            case_id="norm-002",
            category="malformed_or_envelope",
            prompt="What is FastAPI dependency injection?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response='{"content": "FastAPI dependency injection manages shared resources cleanly via Depends().", "format": "markdown", "intent": "question_answering"}',
        ),
        ResponseBenchmarkCase(
            case_id="norm-003",
            category="malformed_or_envelope",
            prompt="Explain Pydantic coercion and validation.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response='{"coercion": "Converts compatible inputs such as string 123 to int.", "validation": "Validates types and constraints automatically.',
        ),
        ResponseBenchmarkCase(
            case_id="norm-004",
            category="malformed_or_envelope",
            prompt="Explain Qdrant vector search.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="",
            expected_fallback=True,
        ),
        # --- 10. Additional Coding & Tech Questions (reaching 56 total cases) ---
        ResponseBenchmarkCase(
            case_id="tech-001",
            category="explanation",
            prompt="Explain how Pydantic validators work with Field constraints and regex patterns.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="### Field Constraints & Validators\n\nUse `Field(ge=0, le=100, pattern=r'^[A-Z]+$')` for declarative checks and `@field_validator` in Pydantic v2 for custom validation logic.",
        ),
        ResponseBenchmarkCase(
            case_id="tech-002",
            category="explanation",
            prompt="Explain how to return a JSON response in FastAPI.",
            expected_intent="explanation",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="FastAPI automatically serializes dictionaries and Pydantic v2 models into `JSONResponse` using `model_dump()` under the hood.",
        ),
        ResponseBenchmarkCase(
            case_id="tech-003",
            category="comparison",
            prompt="Compare LangGraph workflows vs simple sequential chains.",
            expected_intent="comparison",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="| Feature | LangGraph | Sequential Chain |\n|---|---|---|\n| Conditional Routing | Native cyclic/branching edges | Manual branching |\n| Shared State | Typed state across nodes | Linear dict passing |",
        ),
        ResponseBenchmarkCase(
            case_id="tech-004",
            category="question_answering",
            prompt="Why should streaming Markdown close incomplete code fences?",
            expected_intent="question_answering",
            expected_format="markdown",
            grounding_requirement="general_ai",
            sample_response="Closing unclosed code fences virtually during streaming ensures syntax highlighters render a stable code container rather than flashing raw backticks or broken HTML.",
        ),
    ]
    return cases


RESPONSE_QUALITY_BENCHMARK: List[ResponseBenchmarkCase] = _build_benchmark_cases()


def get_response_quality_benchmark() -> List[ResponseBenchmarkCase]:
    """Return the version-controlled 56-case response quality regression benchmark."""
    return list(RESPONSE_QUALITY_BENCHMARK)


def run_response_quality_benchmark(
    response_generator: Optional[Callable[[ResponseBenchmarkCase], str]] = None,
    cases: Optional[Sequence[ResponseBenchmarkCase]] = None,
) -> Dict[str, Any]:
    """Execute intent detection, normalization, and ResponseQualityEvaluator across benchmark cases."""
    dataset = list(cases) if cases is not None else get_response_quality_benchmark()
    evaluator = ResponseQualityEvaluator()
    results: List[Dict[str, Any]] = []

    for case in dataset:
        history_dicts = list(case.history) if case.history else None
        spec = analyze_response_intent(case.prompt, history_dicts)
        raw_output = response_generator(case) if response_generator is not None else case.sample_response
        normalized = normalize_response(raw_output, spec, query=case.prompt)
        q_report: ResponseQualityReport = evaluator.evaluate_response(
            query=case.prompt,
            content=normalized.content,
            response_format=normalized.format,
            intent_spec=spec,
            knowledge_mode=case.knowledge_mode,
            citations_count=case.citations_count,
            response_type=(
                "document_grounded"
                if case.grounding_requirement == "document_grounded" and case.citations_count > 0
                else ("hybrid_grounded" if case.grounding_requirement == "hybrid" and case.citations_count > 0 else "general_ai")
            ),
        )
        intent_match = spec.intent_category == case.expected_intent
        format_match = normalized.format == case.expected_format
        fallback_used = bool(normalized.metadata.get("fallback_used", False))
        if case.expected_fallback:
            case_passed = bool(
                intent_match
                and format_match
                and fallback_used
                and len(normalized.content.strip()) > 20
                and q_report.formatting >= 0.8
                and q_report.readability >= 0.8
            )
        else:
            case_passed = bool(intent_match and format_match and q_report.passed)
        results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "prompt": case.prompt,
                "expected_intent": case.expected_intent,
                "actual_intent": spec.intent_category,
                "intent_match": intent_match,
                "expected_format": case.expected_format,
                "actual_format": normalized.format,
                "format_match": format_match,
                "grounding_requirement": case.grounding_requirement,
                "normalized": bool(normalized.metadata.get("normalized", False)),
                "fallback_used": fallback_used,
                "quality": q_report.model_dump(),
                "passed": case_passed,
            }
        )

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    intent_acc = sum(1 for r in results if r["intent_match"]) / max(1, total)
    format_acc = sum(1 for r in results if r["format_match"]) / max(1, total)
    mean_overall = sum(r["quality"]["overall_score"] for r in results) / max(1, total)

    return {
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate": round(passed_count / max(1, total), 4),
        "intent_accuracy": round(intent_acc, 4),
        "format_accuracy": round(format_acc, 4),
        "mean_overall_score": round(mean_overall, 4),
        "results": results,
    }


def compare_benchmark_reports(current: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
    """Compare current benchmark run against a baseline report to spot regressions."""
    prev_by_id = {r["case_id"]: r for r in previous.get("results", [])}
    regressions: List[str] = []
    improvements: List[str] = []
    for row in current.get("results", []):
        prev = prev_by_id.get(row["case_id"])
        if not prev:
            continue
        if prev.get("passed") and not row.get("passed"):
            regressions.append(row["case_id"])
        elif not prev.get("passed") and row.get("passed"):
            improvements.append(row["case_id"])

    return {
        "pass_rate_delta": round(current.get("pass_rate", 0.0) - previous.get("pass_rate", 0.0), 4),
        "score_delta": round(current.get("mean_overall_score", 0.0) - previous.get("mean_overall_score", 0.0), 4),
        "regressions": regressions,
        "improvements": improvements,
    }


__all__ = [
    "RESPONSE_QUALITY_BENCHMARK",
    "ResponseBenchmarkCase",
    "compare_benchmark_reports",
    "get_response_quality_benchmark",
    "run_response_quality_benchmark",
]
