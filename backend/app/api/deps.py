"""FastAPI Dependency Injection Providers.

Instantiates and manages singleton lifecycles of core services (Embedding models,
Vector stores, BM25 indices, Rerankers, Hybrid retrievers, Ingestion pipelines,
LLM clients, Query transformers, Memory managers, Guardrails, and LangGraph orchestrators).
"""

from functools import lru_cache
from fastapi import Depends

from app.chunking.recursive import RecursiveChunker
from app.connectors.google_drive import GoogleDriveClient
from app.core.config import Settings, get_settings
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.evaluation.evaluator import RAGEvaluator
from app.evaluation.metrics import RAGMetricsEvaluator
from app.experiments.manager import ExperimentManager
from app.observability.langfuse import LangfuseObservabilityService
from app.generation.groq_client import GroqLLMClient
from app.guardrails.input_guard import InputGuardrail
from app.guardrails.output_guard import OutputGuardrail
from app.guardrails.relevance import RelevanceGate
from app.ingestion.pipeline import IngestionPipeline
from app.intelligence.graph import RAGWorkflowOrchestrator
from app.intelligence.memory import ConversationMemoryManager
from app.intelligence.query_transform import QueryTransformer
from app.intelligence.router import QueryRouter
from app.reranking.cross_encoder import CrossEncoderReranker
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore


@lru_cache(maxsize=1)
def get_ingestion_pipeline() -> IngestionPipeline:
    """Return shared IngestionPipeline instance."""
    return IngestionPipeline()


@lru_cache(maxsize=1)
def get_chunker() -> RecursiveChunker:
    """Return shared RecursiveChunker instance configured with default settings."""
    settings = get_settings()
    return RecursiveChunker(
        chunk_size=settings.DEFAULT_CHUNK_SIZE,
        chunk_overlap=settings.DEFAULT_CHUNK_OVERLAP,
    )


@lru_cache(maxsize=1)
def get_embedding_provider() -> FastEmbedBGEProvider:
    """Return shared FastEmbed BGE embedding provider."""
    return FastEmbedBGEProvider()


@lru_cache(maxsize=1)
def get_vector_store() -> QdrantVectorStore:
    """Return shared Qdrant vector database interface."""
    return QdrantVectorStore()


@lru_cache(maxsize=1)
def get_bm25_index() -> BM25Index:
    """Return shared DB-synchronized BM25 Okapi inverted index."""
    return BM25Index(enable_db_sync=True)


@lru_cache(maxsize=1)
def get_google_drive_client() -> GoogleDriveClient:
    """Return shared GoogleDriveClient instance."""
    return GoogleDriveClient()


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    """Return shared CrossEncoder reranker."""
    settings = get_settings()
    return CrossEncoderReranker(force_fallback=settings.RERANKER_FORCE_FALLBACK)


@lru_cache(maxsize=8)
def get_hybrid_retriever(
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    bm25_index: BM25Index = Depends(get_bm25_index),
    reranker: CrossEncoderReranker = Depends(get_reranker),
) -> HybridRetriever:
    """Return configured HybridRetriever instance."""
    return HybridRetriever(
        vector_store=vector_store,
        embedder=embedder,
        bm25_index=bm25_index,
        reranker=reranker,
    )


@lru_cache(maxsize=1)
def get_llm_client() -> GroqLLMClient:
    """Return shared Groq LPU generation client."""
    return GroqLLMClient()


@lru_cache(maxsize=1)
def get_conversation_memory() -> ConversationMemoryManager:
    """Return shared ConversationMemoryManager instance."""
    return ConversationMemoryManager()


@lru_cache(maxsize=1)
def get_input_guardrail() -> InputGuardrail:
    """Return shared InputGuardrail validator."""
    return InputGuardrail()


@lru_cache(maxsize=1)
def get_relevance_gate() -> RelevanceGate:
    """Return shared RelevanceGate threshold evaluator."""
    return RelevanceGate()


@lru_cache(maxsize=1)
def get_output_guardrail() -> OutputGuardrail:
    """Return shared OutputGuardrail grounding and citation verifier."""
    return OutputGuardrail()


@lru_cache(maxsize=4)
def get_query_transformer(
    llm: GroqLLMClient = Depends(get_llm_client),
) -> QueryTransformer:
    """Return QueryTransformer instance wired with active LLM client."""
    return QueryTransformer(llm_client=llm)


@lru_cache(maxsize=1)
def get_query_router() -> QueryRouter:
    """Return shared QueryRouter for general-chat vs RAG routing."""
    return QueryRouter()


@lru_cache(maxsize=1)
def get_observability_service() -> LangfuseObservabilityService:
    """Return shared Langfuse distributed tracing and observability service."""
    return LangfuseObservabilityService()


@lru_cache(maxsize=8)
def get_rag_workflow(
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    llm: GroqLLMClient = Depends(get_llm_client),
    transformer: QueryTransformer = Depends(get_query_transformer),
    memory: ConversationMemoryManager = Depends(get_conversation_memory),
    input_guard: InputGuardrail = Depends(get_input_guardrail),
    relevance_gate: RelevanceGate = Depends(get_relevance_gate),
    output_guard: OutputGuardrail = Depends(get_output_guardrail),
    observability: LangfuseObservabilityService = Depends(get_observability_service),
    router: QueryRouter = Depends(get_query_router),
) -> RAGWorkflowOrchestrator:
    """Return compiled LangGraph RAGWorkflowOrchestrator instance."""
    return RAGWorkflowOrchestrator(
        retriever=retriever,
        llm=llm,
        transformer=transformer,
        memory=memory,
        input_guard=input_guard,
        relevance_gate=relevance_gate,
        output_guard=output_guard,
        observability=observability,
        router=router,
    )


def warmup_rag_singletons() -> None:
    """Initialize heavy workflow, Langfuse client, and LangGraph graph during startup."""
    llm = get_llm_client()
    obs = get_observability_service()
    retriever = get_hybrid_retriever(
        vector_store=get_vector_store(),
        embedder=get_embedding_provider(),
        bm25_index=get_bm25_index(),
        reranker=get_reranker(),
    )
    get_rag_workflow(
        retriever=retriever,
        llm=llm,
        transformer=get_query_transformer(llm=llm),
        memory=get_conversation_memory(),
        input_guard=get_input_guardrail(),
        relevance_gate=get_relevance_gate(),
        output_guard=get_output_guardrail(),
        observability=obs,
        router=get_query_router(),
    )


@lru_cache(maxsize=1)
def get_metrics_evaluator() -> RAGMetricsEvaluator:
    """Return shared RAGAS metrics evaluator engine."""
    return RAGMetricsEvaluator()


@lru_cache(maxsize=1)
def get_experiment_manager() -> ExperimentManager:
    """Return shared A/B ExperimentManager instance."""
    return ExperimentManager()




def get_rag_evaluator(
    orchestrator: RAGWorkflowOrchestrator = Depends(get_rag_workflow),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    metrics: RAGMetricsEvaluator = Depends(get_metrics_evaluator),
) -> RAGEvaluator:
    """Return configured RAG benchmark evaluator."""
    return RAGEvaluator(
        orchestrator=orchestrator,
        retriever=retriever,
        metrics_evaluator=metrics,
    )


def build_rag_evaluator() -> RAGEvaluator:
    """Build the shared evaluator outside FastAPI dependency injection (worker entrypoint)."""
    retriever = get_hybrid_retriever(
        get_vector_store(), get_embedding_provider(), get_bm25_index(), get_reranker()
    )
    llm = get_llm_client()
    orchestrator = get_rag_workflow(
        retriever,
        llm,
        QueryTransformer(llm_client=llm),
        get_conversation_memory(),
        get_input_guardrail(),
        get_relevance_gate(),
        get_output_guardrail(),
        get_observability_service(),
        get_query_router(),
    )
    return get_rag_evaluator(orchestrator, retriever, get_metrics_evaluator())

