"""Milestone 9 regression tests: Evaluation fidelity, quota isolation, golden 120-Q suite, bounded observability, and Alembic hygiene."""

from pathlib import Path
import time
from typing import Dict
from unittest.mock import patch

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, inspect as sa_inspect, text as sa_text

from app.core.config import get_settings
from app.db.database import Base, init_db
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.golden_suite import (
    GOLDEN_BENCHMARK_SUITE_V2,
    GOLDEN_CORPUS_DOCUMENTS,
    evaluate_retrieval_regression_suite,
)
from app.evaluation.metrics import RAGMetricsEvaluator
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.generation.groq_client import (
    _EVAL_GROQ_PACING_LOCK,
    _GROQ_PACING_LOCK,
    GroqLLMClient,
    _register_groq_cooldown,
    get_groq_cooldown_remaining,
)
import app.generation.groq_client as groq_client_mod
from app.observability.langfuse import LangfuseObservabilityService
from app.retrieval.hybrid import HybridRetriever
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.document import TextChunk


def test_claim_faithfulness_provenance_and_calibrated_relevance() -> None:
    metrics = RAGMetricsEvaluator(llm_client=GroqLLMClient(api_key="", workload="evaluation"))
    contexts = [
        "Ragvion limits individual file uploads to 50MB and retains audit logs for 365 days."
    ]
    mixed_answer = (
        "Ragvion limits file uploads to 50MB and retains audit logs for 365 days [Source 1]. "
        "Ragvion deploys files across orbital nodes [Source 1]."
    )
    faith = metrics.evaluate_faithfulness(
        question="What are the upload limit and deployment nodes?",
        answer=mixed_answer,
        contexts=contexts,
    )
    assert faith.evaluation_method == "ragvion_custom_claim_v2"
    # Second claim is hallucinated so score must reflect partial support (~0.5), never 1.0
    assert 0.35 <= faith.score <= 0.65, faith.reasoning
    assert faith.passed is False

    evasive = metrics.evaluate_answer_relevance(
        question="What is the Enterprise monthly SLA uptime?",
        answer="I don't know.",
    )
    grounded_ans = metrics.evaluate_answer_relevance(
        question="What is the Enterprise monthly SLA uptime?",
        answer="Enterprise tier guarantees 99.95% monthly API uptime with a 15-minute P1 response SLA.",
    )
    assert evasive.evaluation_method == "ragvion_embedding_similarity"
    assert evasive.score <= 0.25
    assert grounded_ans.score > evasive.score
    assert grounded_ans.score >= 0.65

    prec = metrics.evaluate_context_precision(
        question="What is the upload limit?",
        ground_truth="Uploads are limited to 50MB.",
        contexts=contexts,
    )
    rec = metrics.evaluate_context_recall(
        ground_truth="Uploads are limited to 50MB. Audit logs stay for 365 days.",
        contexts=contexts,
    )
    assert prec.evaluation_method == "ragvion_custom_v2"
    assert rec.evaluation_method == "ragvion_custom_v2"
    assert prec.score >= 0.9
    assert rec.score >= 0.9


def test_groq_evaluation_cooldown_isolated_from_interactive_chat() -> None:
    try:
        with _GROQ_PACING_LOCK:
            groq_client_mod._GROQ_COOLDOWN_UNTIL = 0.0
        with _EVAL_GROQ_PACING_LOCK:
            groq_client_mod._EVAL_GROQ_COOLDOWN_UNTIL = 0.0

        _register_groq_cooldown(25.0, workload="evaluation")
        assert get_groq_cooldown_remaining(workload="evaluation") > 10.0
        assert get_groq_cooldown_remaining(workload="interactive") == 0.0

        metrics = RAGMetricsEvaluator(llm_client=GroqLLMClient(api_key="", workload="evaluation"))
        evaluator = RAGEvaluator(orchestrator=None, retriever=None, metrics_evaluator=metrics)  # type: ignore[arg-type]
        assert isinstance(evaluator.generation_llm, GroqLLMClient)
        assert evaluator.generation_llm.workload == "evaluation"
        assert evaluator.evaluation_provider_name == "Groq"
    finally:
        with _GROQ_PACING_LOCK:
            groq_client_mod._GROQ_COOLDOWN_UNTIL = 0.0
        with _EVAL_GROQ_PACING_LOCK:
            groq_client_mod._EVAL_GROQ_COOLDOWN_UNTIL = 0.0


def test_golden_120_suite_categories_and_retrieval_regression() -> None:
    assert len(GOLDEN_BENCHMARK_SUITE_V2) >= 120
    categories = {item.sample.category for item in GOLDEN_BENCHMARK_SUITE_V2}
    expected_categories = {
        "exact_factual",
        "semantic_paraphrase",
        "keyword_query",
        "multi_hop",
        "missing_info",
        "false_premise",
        "numerical",
        "citation_correctness",
        "hallucination_trap",
        "follow_up",
        "multi_doc",
    }
    assert expected_categories.issubset(categories)

    # Seed isolated Qdrant + BM25 corpus for deterministic IR evaluation
    embedder = FastEmbedBGEProvider()
    vector_store = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="m9_golden_col")
    bm25 = BM25Index(enable_db_sync=False)
    chunks: list[TextChunk] = []
    for idx, doc in enumerate(GOLDEN_CORPUS_DOCUMENTS):
        chunks.append(
            TextChunk(
                document_id=doc["document_id"],
                text=doc["text"],
                chunk_index=idx,
                page_number=doc["page_number"],
                char_count=len(doc["text"]),
                metadata={
                    "user_id": "m9-eval-user",
                    "workspace_id": "m9-eval-ws",
                    "filename": doc["filename"],
                    "page_number": doc["page_number"],
                },
            )
        )
    embeddings = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, embeddings)
    bm25.index_chunks(chunks)

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
        reranker=CrossEncoderReranker(),
    )
    report = evaluate_retrieval_regression_suite(
        retriever,
        strategy="hybrid_rerank",
        user_id="m9-eval-user",
        workspace_id="m9-eval-ws",
        top_k=4,
        items=GOLDEN_BENCHMARK_SUITE_V2[:30],
    )
    assert report["total_questions"] == 30
    assert report["recall_at_k"] >= 0.70, report
    assert report["mrr"] >= 0.70, report
    assert report["ndcg_at_k"] >= 0.65, report


def test_observability_trace_cache_bounded_lru_and_ttl() -> None:
    svc = LangfuseObservabilityService(mock_mode=True)
    LangfuseObservabilityService._global_traces.clear()
    LangfuseObservabilityService._global_trace_ts.clear()
    LangfuseObservabilityService._global_start_perf.clear()

    orig_max = svc.settings.LANGFUSE_MAX_MEMORY_TRACES
    orig_ttl = svc.settings.LANGFUSE_TRACE_TTL_SECONDS
    try:
        object.__setattr__(svc.settings, "LANGFUSE_MAX_MEMORY_TRACES", 25)
        object.__setattr__(svc.settings, "LANGFUSE_TRACE_TTL_SECONDS", 60)

        for i in range(60):
            svc.create_trace(name=f"trace-{i}", trace_id=f"m9-trace-{i}")

        assert len(LangfuseObservabilityService._global_traces) == 25
        # Oldest LRU entries evicted, newest preserved
        assert "m9-trace-0" not in LangfuseObservabilityService._global_traces
        assert "m9-trace-59" in LangfuseObservabilityService._global_traces

        # Verify TTL expiry clears completed aged traces
        t = LangfuseObservabilityService._global_traces["m9-trace-59"]
        t.status = "completed"
        LangfuseObservabilityService._global_trace_ts["m9-trace-59"] = time.monotonic() - 120.0
        svc.create_trace(name="fresh-trace", trace_id="m9-trace-fresh")
        assert "m9-trace-59" not in LangfuseObservabilityService._global_traces
    finally:
        object.__setattr__(svc.settings, "LANGFUSE_MAX_MEMORY_TRACES", orig_max)
        object.__setattr__(svc.settings, "LANGFUSE_TRACE_TTL_SECONDS", orig_ttl)
        LangfuseObservabilityService._global_traces.clear()
        LangfuseObservabilityService._global_trace_ts.clear()
        LangfuseObservabilityService._global_start_perf.clear()


def test_evaluation_mutation_lock_registry_bounded() -> None:
    from app.api.v1 import evaluation as eval_api

    with eval_api._RUN_LOCKS_GUARD:
        eval_api._RUN_MUTATION_LOCKS.clear()
    try:
        for i in range(eval_api._MAX_RUN_LOCKS + 100):
            eval_api._get_run_lock(f"m9-run-{i}")
        assert len(eval_api._RUN_MUTATION_LOCKS) <= eval_api._MAX_RUN_LOCKS
    finally:
        with eval_api._RUN_LOCKS_GUARD:
            eval_api._RUN_MUTATION_LOCKS.clear()


def test_alembic_upgrade_downgrade_foreign_keys_and_no_runtime_ddl(tmp_path: Path) -> None:
    db_file = tmp_path / "m9_migration_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    backend_dir = Path(__file__).resolve().parents[1]
    alembic_cfg = AlembicConfig(str(backend_dir / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(backend_dir / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    # 1. Production init_db must fail fast on unmigrated empty DB rather than running runtime DDL
    tmp_engine = create_engine(db_url, future=True)
    settings = get_settings()
    orig_env = settings.APP_ENV
    try:
        object.__setattr__(settings, "APP_ENV", "production")
        with patch("app.db.database.engine", tmp_engine):
            with pytest.raises(RuntimeError, match="alembic upgrade head"):
                init_db()
    finally:
        object.__setattr__(settings, "APP_ENV", orig_env)
        tmp_engine.dispose()

    # 2. Seed pre-FK schema matching 20261215, stamp it, inject orphan FK row,
    #    upgrade to head via Alembic, inspect new FK constraints, and verify downgrade rollback.
    orig_db_url = settings.DATABASE_URL
    try:
        object.__setattr__(settings, "DATABASE_URL", db_url)
        eng = create_engine(db_url, future=True)
        with eng.begin() as conn:
            conn.execute(sa_text("CREATE TABLE users (id VARCHAR(64) PRIMARY KEY)"))
            conn.execute(sa_text("CREATE TABLE workspaces (id VARCHAR(64) PRIMARY KEY)"))
            conn.execute(sa_text("CREATE TABLE conversations (id VARCHAR(64) PRIMARY KEY)"))
            conn.execute(sa_text("CREATE TABLE documents (id VARCHAR(64) PRIMARY KEY)"))
            conn.execute(
                sa_text(
                    "CREATE TABLE audit_logs ("
                    "id VARCHAR(64) PRIMARY KEY, "
                    "user_id VARCHAR(64), "
                    "action VARCHAR(64) NOT NULL, "
                    "resource_type VARCHAR(64) NOT NULL, "
                    "resource_id VARCHAR(64), "
                    "details_json JSON NOT NULL DEFAULT '{}', "
                    "ip_address VARCHAR(64), "
                    "created_at DATETIME NOT NULL)"
                )
            )
            conn.execute(
                sa_text(
                    "CREATE TABLE response_feedback ("
                    "id VARCHAR(64) PRIMARY KEY, "
                    "response_id VARCHAR(64) NOT NULL, "
                    "message_id VARCHAR(64), "
                    "conversation_id VARCHAR(64), "
                    "user_id VARCHAR(64), "
                    "workspace_id VARCHAR(64), "
                    "guest_session_id VARCHAR(64), "
                    "submitter_key VARCHAR(128) NOT NULL, "
                    "feedback_type VARCHAR(16) NOT NULL, "
                    "reason VARCHAR(64), "
                    "comment TEXT, "
                    "original_question TEXT NOT NULL, "
                    "response_content TEXT NOT NULL, "
                    "model_provider VARCHAR(64), "
                    "model_name VARCHAR(160), "
                    "notification_status VARCHAR(16) NOT NULL DEFAULT 'pending', "
                    "notification_attempts INTEGER NOT NULL DEFAULT 0, "
                    "notification_error VARCHAR(240), "
                    "created_at DATETIME NOT NULL, "
                    "updated_at DATETIME NOT NULL)"
                )
            )
            conn.execute(
                sa_text(
                    "CREATE TABLE document_chunks ("
                    "id VARCHAR(64) PRIMARY KEY, "
                    "document_id VARCHAR(64) NOT NULL, "
                    "owner_id VARCHAR(64) NOT NULL, "
                    "workspace_id VARCHAR(64) NOT NULL, "
                    "chunk_index INTEGER NOT NULL DEFAULT 0, "
                    "page_number INTEGER, "
                    "text TEXT NOT NULL, "
                    "char_count INTEGER NOT NULL DEFAULT 0, "
                    "metadata_json JSON NOT NULL DEFAULT '{}')"
                )
            )
            conn.execute(
                sa_text(
                    "INSERT INTO audit_logs (id, user_id, action, resource_type, details_json, created_at) "
                    "VALUES ('orphan-log-1', 'nonexistent-user', 'test.orphan', 'doc', '{}', '2026-12-16 00:00:00')"
                )
            )
        eng.dispose()

        alembic_command.stamp(alembic_cfg, "20261215_auth_session_security")
        alembic_command.upgrade(alembic_cfg, "head")

        eng = create_engine(db_url, future=True)
        inspector = sa_inspect(eng)
        audit_fks = inspector.get_foreign_keys("audit_logs")
        feedback_fks = inspector.get_foreign_keys("response_feedback")
        chunk_fks = inspector.get_foreign_keys("document_chunks")
        assert any(fk.get("referred_table") == "users" for fk in audit_fks)
        assert any(fk.get("referred_table") == "users" for fk in feedback_fks)
        assert any(fk.get("referred_table") == "conversations" for fk in feedback_fks)
        assert any(fk.get("referred_table") == "workspaces" for fk in chunk_fks)

        with eng.connect() as conn:
            cleaned_uid = conn.execute(
                sa_text("SELECT user_id FROM audit_logs WHERE id = 'orphan-log-1'")
            ).scalar_one()
            assert cleaned_uid is None
        eng.dispose()

        # Verify rollback migration works cleanly without error and drops the new FKs
        alembic_command.downgrade(alembic_cfg, "20261215_auth_session_security")
        eng = create_engine(db_url, future=True)
        inspector = sa_inspect(eng)
        assert not any(fk.get("referred_table") == "users" for fk in inspector.get_foreign_keys("audit_logs"))
        assert not any(fk.get("referred_table") == "workspaces" for fk in inspector.get_foreign_keys("document_chunks"))
        eng.dispose()
    finally:
        object.__setattr__(settings, "DATABASE_URL", orig_db_url)
