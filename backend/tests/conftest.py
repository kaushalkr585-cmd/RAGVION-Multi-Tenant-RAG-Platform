"""Pytest configuration and shared fixtures using isolated SQLite & Qdrant in-memory instances."""

import os
import hashlib
import re
import tempfile
from pathlib import Path
from typing import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

# Use a unique isolated temp SQLite database per pytest session so lingering handles never flake tests
import atexit
import uuid as _uuid

_TEST_DB_PATH = Path(tempfile.gettempdir()) / f"ragvion_pytest_{os.getpid()}_{_uuid.uuid4().hex[:8]}.db"


def _cleanup_test_db() -> None:
    for suffix in ("", "-shm", "-wal"):
        p = Path(f"{_TEST_DB_PATH}{suffix}")
        try:
            if p.exists():
                p.unlink()
        except OSError:
            pass


atexit.register(_cleanup_test_db)

os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH.as_posix()}"
os.environ["QDRANT_URL"] = ":memory:"
os.environ["APP_ENV"] = "testing"
os.environ["GROQ_API_KEY"] = ""
os.environ["NVIDIA_API_KEY"] = ""
os.environ["GOOGLE_DRIVE_MOCK_MODE"] = "true"
os.environ["GITHUB_MOCK_MODE"] = "true"
os.environ["NOTION_MOCK_MODE"] = "true"
os.environ["LANGFUSE_MOCK_MODE"] = "true"

from app.api.deps import (  # noqa: E402
    get_bm25_index,
    get_embedding_provider,
    get_hybrid_retriever,
    get_llm_client,
    get_rag_evaluator,
    get_rag_workflow,
    get_vector_store,
)
from app.db.database import init_db  # noqa: E402
from app.embeddings import fastembed_bge  # noqa: E402
from app.embeddings.fastembed_bge import FastEmbedBGEProvider  # noqa: E402
from app.evaluation.evaluator import RAGEvaluator  # noqa: E402
from app.generation.groq_client import GroqLLMClient  # noqa: E402
from app.intelligence.graph import RAGWorkflowOrchestrator  # noqa: E402
from app.main import app  # noqa: E402
from app.reranking.cross_encoder import CrossEncoderReranker  # noqa: E402
from app.retrieval.hybrid import HybridRetriever  # noqa: E402
from app.retrieval.sparse_bm25 import BM25Index  # noqa: E402
from app.retrieval.vector_qdrant import QdrantVectorStore  # noqa: E402
from tests.helpers import register_and_login  # noqa: E402


class _DeterministicEmbeddingModel:
    """Small offline stand-in so tests exercise embedding plumbing without downloads."""

    def __init__(self, model_name: str) -> None:
        self.dimension = 384

    def embed(self, texts: list[str]):
        for text in texts:
            vector = np.zeros(self.dimension, dtype=np.float32)
            for token in re.findall(r"\w+", text.lower()):
                if len(token) > 4 and token.endswith("ies"):
                    token = f"{token[:-3]}y"
                elif len(token) > 4 and token.endswith("s"):
                    token = token[:-1]
                bucket = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
                vector[bucket % self.dimension] += 1.0
            norm = np.linalg.norm(vector)
            if norm:
                vector /= norm
            yield vector


@pytest.fixture(autouse=True)
def use_offline_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the test suite deterministic and independent of Hugging Face availability."""
    monkeypatch.setattr(fastembed_bge, "TextEmbedding", _DeterministicEmbeddingModel)


@pytest.fixture(scope="function")
def client() -> Generator[TestClient, None, None]:
    """Yield an authenticated TestClient with fresh in-memory vector/BM25 stores."""
    init_db()
    test_qdrant_client = QdrantClient(":memory:")
    test_vector_store = QdrantVectorStore(client=test_qdrant_client, collection_name="test_rag_docs")
    test_embedder = FastEmbedBGEProvider()
    test_bm25 = BM25Index()
    test_reranker = CrossEncoderReranker(lazy_load=True, force_fallback=True)
    test_retriever = HybridRetriever(
        vector_store=test_vector_store,
        embedder=test_embedder,
        bm25_index=test_bm25,
        reranker=test_reranker,
    )
    test_llm = GroqLLMClient(api_key="")
    test_workflow = RAGWorkflowOrchestrator(retriever=test_retriever, llm=test_llm)
    test_eval = RAGEvaluator(orchestrator=test_workflow, retriever=test_retriever)

    app.dependency_overrides[get_vector_store] = lambda: test_vector_store
    app.dependency_overrides[get_embedding_provider] = lambda: test_embedder
    app.dependency_overrides[get_bm25_index] = lambda: test_bm25
    app.dependency_overrides[get_hybrid_retriever] = lambda: test_retriever
    app.dependency_overrides[get_llm_client] = lambda: test_llm
    app.dependency_overrides[get_rag_workflow] = lambda: test_workflow
    app.dependency_overrides[get_rag_evaluator] = lambda: test_eval

    with TestClient(app) as c:
        _, headers = register_and_login(c)
        c.headers.update(headers)
        yield c

    app.dependency_overrides.clear()


@pytest.fixture
def sample_text_document() -> str:
    """Return a multi-paragraph sample document for chunking and ingestion tests."""
    return (
        "Enterprise Retrieval-Augmented Generation (RAG) is an architectural framework "
        "that enhances the capabilities of Large Language Models (LLMs) by coupling them with "
        "external, non-parametric knowledge bases.\n\n"
        "Unlike fine-tuning, which modifies the internal weights of a neural network, "
        "RAG retrieves relevant context chunks dynamically at query time using dense vector search "
        "and sparse keyword retrieval algorithms like BM25.\n\n"
        "The combination of hybrid retrieval, reciprocal rank fusion, and cross-encoder reranking "
        "ensures that hallucination risks are minimized while preserving verifiable source citations "
        "with page and section attribution."
    )
