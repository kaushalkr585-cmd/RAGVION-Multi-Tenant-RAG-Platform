"""Standard Golden Evaluation Dataset for RAG Pipeline Benchmarking.

Provides human-verified, ground-truth question-answer-context pairs across diverse
domains (RAG Architecture, Astronomy, Search & Information Retrieval) and difficulty
levels (Factoid, Multi-Hop Synthesis, Conceptual Nuance).
"""

from typing import List, Optional
from app.schemas.evaluation import GoldenSample

GOLDEN_EVALUATION_DATASET: List[GoldenSample] = [
    GoldenSample(
        id="eval-rag-001",
        question="What is the primary difference between dense retrieval and sparse lexical retrieval?",
        ground_truth=(
            "Sparse lexical retrieval (like BM25) indexes exact token matches using inverted word frequencies "
            "and document length normalization, while dense retrieval encodes text into continuous vector representations "
            "using neural embedding models to capture semantic similarity and synonyms even without exact word overlap."
        ),
        domain="rag_architecture",
        expected_doc_name="rag_overview.txt",
        difficulty="easy",
    ),
    GoldenSample(
        id="eval-rag-002",
        question="Why is Reciprocal Rank Fusion (RRF) used in hybrid search instead of simply summing raw scores?",
        ground_truth=(
            "Dense cosine similarities and BM25 scores operate on entirely different mathematical scales and distributions. "
            "Raw score addition would cause one model to dominate unpredictably. Reciprocal Rank Fusion normalizes purely by "
            "item ranking positions (1 / (k + rank)), creating an unbiased, scale-invariant consensus without manual score tuning."
        ),
        domain="rag_architecture",
        expected_doc_name="rag_overview.txt",
        difficulty="medium",
    ),
    GoldenSample(
        id="eval-rag-003",
        question="How does a Cross-Encoder reranker improve retrieval precision over bi-encoder embeddings?",
        ground_truth=(
            "Bi-encoders embed queries and documents independently into fixed vectors, missing token-level interactions. "
            "A Cross-Encoder feeds the query and document together through full transformer cross-attention, allowing every "
            "query token to attend to every document token, achieving significantly higher semantic precision at the cost of latency."
        ),
        domain="rag_architecture",
        expected_doc_name="rag_overview.txt",
        difficulty="hard",
    ),
    GoldenSample(
        id="eval-astro-001",
        question="What happens when a massive star exhausts its nuclear fuel and collapses?",
        ground_truth=(
            "When a massive star exhausts its nuclear fuel, it may undergo core collapse, producing a supernova explosion "
            "and leaving behind a dense compact remnant such as a neutron star or a stellar-mass black hole."
        ),
        domain="astronomy",
        expected_doc_name="astronomy.pdf",
        difficulty="easy",
    ),
    GoldenSample(
        id="eval-astro-002",
        question="What is an event horizon and what are the primary methods for detecting exoplanets?",
        ground_truth=(
            "An event horizon is the boundary marking the limits of a black hole where the escape velocity exceeds the speed of light. "
            "Astronomers primarily discover exoplanets using the transit method (observing dips in stellar brightness as a planet crosses "
            "its host star) and the radial velocity method (detecting Doppler shifts in stellar spectra caused by gravitational wobbles)."
        ),
        domain="astronomy",
        expected_doc_name="astronomy.pdf",
        difficulty="medium",
    ),
]


def get_golden_samples(sample_ids: Optional[List[str]] = None) -> List[GoldenSample]:
    """Retrieve filtered or full golden dataset."""
    if not sample_ids:
        return list(GOLDEN_EVALUATION_DATASET)
    return [s for s in GOLDEN_EVALUATION_DATASET if s.id in sample_ids]


RESPONSE_QUALITY_EVALUATION_SUITE: List[GoldenSample] = [
    GoldenSample(
        id="rq-direct-001",
        question="Which embedding model and vector dimensions does Ragvion use for dense search?",
        ground_truth="Ragvion defaults to configurable BAAI/bge-small-en-v1.5 384-dimensional FastEmbed embeddings.",
        domain="rag_architecture",
        category="direct",
        difficulty="easy",
    ),
    GoldenSample(
        id="rq-numeric-001",
        question="What are the default recursive chunk size, overlap, and RRF smoothing constant k?",
        ground_truth="The default recursive chunk size is 500 characters with 50 characters overlap, and RRF uses smoothing constant k=60.",
        domain="rag_architecture",
        category="numerical",
        difficulty="medium",
    ),
    GoldenSample(
        id="rq-missing-001",
        question="What is the maximum retention period for support attachments?",
        ground_truth="The uploaded documents do not specify a maximum retention period for support attachments.",
        domain="policy_probe",
        category="missing_info",
        expect_abstention=True,
        difficulty="hard",
    ),
    GoldenSample(
        id="rq-multidoc-001",
        question="Compare how Qdrant dense search and BM25 sparse search complement each other across uploaded guides.",
        ground_truth="Dense search captures semantic synonyms in Qdrant while BM25 captures exact identifiers and keywords before Reciprocal Rank Fusion merges both.",
        domain="rag_architecture",
        category="multi_doc",
        difficulty="medium",
    ),
    GoldenSample(
        id="rq-conflict-001",
        question="Do the documents disagree on the recommended timeout or retry threshold?",
        ground_truth="When passages report conflicting thresholds, both values and their citing sources should be stated transparently.",
        domain="policy_probe",
        category="conflicting",
        difficulty="hard",
    ),
    GoldenSample(
        id="rq-general-001",
        question="How does an AI agent differ from a traditional chatbot?",
        ground_truth="An AI agent can plan multi-step actions and invoke external tools autonomously, whereas a traditional chatbot mainly generates direct text replies.",
        domain="general_ai",
        category="general_knowledge",
        difficulty="easy",
    ),
    GoldenSample(
        id="rq-hallucination-001",
        question="What punitive penalty fee does Acme Corp charge for SLA breaches after 45 days?",
        ground_truth="The uploaded documents do not specify any SLA penalty fee or mention Acme Corp.",
        domain="policy_probe",
        category="hallucination_trap",
        expect_abstention=True,
        difficulty="hard",
    ),
    GoldenSample(
        id="rq-citation-001",
        question="Find key findings in the uploaded document and cite exact source numbers and pages.",
        ground_truth="Key findings should be attributed strictly with matching [Source N] references and accurate page numbers.",
        domain="rag_architecture",
        category="citation",
        difficulty="medium",
    ),
]


def get_response_quality_samples(categories: Optional[List[str]] = None) -> List[GoldenSample]:
    """Return representative response-quality dataset covering grounding, numerical, abstention, and citation slices."""
    if not categories:
        return list(RESPONSE_QUALITY_EVALUATION_SUITE)
    allowed = set(categories)
    return [s for s in RESPONSE_QUALITY_EVALUATION_SUITE if s.category in allowed]
