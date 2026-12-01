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
