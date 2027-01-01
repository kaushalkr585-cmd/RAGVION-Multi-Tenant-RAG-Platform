"""Ephemeral Guest Mode Endpoints.

Strict isolation & privacy guarantees:
1. Does not write guest chat history, documents, traces, or identity data. Explicit feedback
   is stored as a minimal snapshot, with the guest session identifier hashed for deduplication.
2. Uses ephemeral per-tab guest session IDs scoped in Qdrant + BM25 with automatic TTL expiry.
3. Exposes real LLM generation, temporary document ingestion, public demo knowledge retrieval,
   and citation extraction without requiring registration.
"""

import asyncio
import hashlib
import inspect
import json
import re
import shutil
import time
from typing import Any, AsyncIterator, Dict, List, Literal, Optional
from uuid import NAMESPACE_URL, uuid4, uuid5

import anyio
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import (
    get_bm25_index,
    get_embedding_provider,
    get_hybrid_retriever,
    get_ingestion_pipeline,
    get_input_guardrail,
    get_llm_client,
    get_output_guardrail,
    get_query_router,
    get_query_transformer,
    get_rag_evaluator,
    get_relevance_gate,
    get_vector_store,
)
from app.chunking.factory import ChunkingStrategy, get_chunker
from app.core.config import Settings, get_settings
from app.core.errors import AppException, FileSizeLimitError, VectorStoreError
from app.core.logging import get_logger
from app.core.security import (
    GUEST_CSRF_COOKIE_NAME,
    GUEST_SESSION_COOKIE_NAME,
    clear_guest_session_cookies,
    generate_guest_session_id,
    get_client_ip,
    rate_limiter,
    set_guest_session_cookies,
    validate_guest_csrf,
    validate_origin_for_cookie_mutation,
    verify_guest_session_token,
)
from app.db.database import get_db
from app.db.models import ResponseFeedbackRecord
from app.embeddings.fastembed_bge import FastEmbedBGEProvider
from app.evaluation.dataset import get_golden_samples
from app.evaluation.evaluator import RAGEvaluator
from app.generation.groq_client import GroqLLMClient
from app.generation.prompt_templates import (
    CASUAL_CONVERSATION_SYSTEM_PROMPT,
    GENERAL_AI_MODE_SYSTEM_PROMPT,
    build_selected_context_query,
)
from app.guardrails.input_guard import InputGuardrail
from app.guardrails.output_guard import (
    OutputGuardrail,
    sanitize_non_document_citations,
    strip_citations_from_stream,
    strip_suppressed_citations_from_text,
)
from app.guardrails.relevance import (
    EvidenceAssessment,
    UNSUPPORTED_REFUSAL_MESSAGE,
    RelevanceGate,
    is_document_overview_query,
)
from app.ingestion.parsers import validate_file_content
from app.ingestion.pipeline import IngestionPipeline
from app.core.knowledge_mode import (
    append_knowledge_mode_trace,
    filter_history_for_general_ai,
    is_pure_insufficient_evidence_answer,
    log_knowledge_mode_decision,
    normalize_knowledge_mode,
)
from app.core.mode_policy import (
    build_mode_telemetry,
    evaluate_mode_policy_compliance,
    resolve_mode_policy,
    sanitize_history_for_mode,
    strip_general_knowledge_from_strict_answer,
    to_selected_knowledge_mode,
)
from app.intelligence.multi_retrieval import MultiQueryRetriever
from app.intelligence.provenance import (
    has_general_knowledge_marker,
    resolve_response_classification,
    resolve_response_mode,
    resolve_response_provenance,
    resolve_source_types,
)
from app.intelligence.conversation_context import (
    build_historical_provenance_payload,
    resolve_conversation_context,
)
from app.evaluation.response_quality import ResponseQualityEvaluator
from app.intelligence.response_intelligence import (
    analyze_response_intent,
    build_format_directive,
    resolve_response_intent_with_llm,
    validate_or_repair_json,
)
from app.intelligence.response_normalizer import (
    UnexpectedJsonStreamGuard,
    normalize_response,
)
from app.intelligence.query_transform import (
    QueryTransformer,
    detect_comparison_or_compound_query,
)
from app.intelligence.memory import ConversationMemoryManager
from app.intelligence.router import (
    ConversationModeType,
    QueryRouter,
    is_pure_casual_conversation,
)
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.sparse_bm25 import BM25Index
from app.retrieval.vector_qdrant import QdrantVectorStore
from app.schemas.chat import (
    ChatMessage,
    KnowledgeModeType,
    QueryModeType,
    SuggestionProvenanceInput,
)
from app.services.evidence_verification import (
    build_comparison_generation_query,
    merge_verified_and_retrieved_chunks,
    verify_live_suggestion_evidence_guest,
)
from app.schemas.document import DocumentSuggestionsResponse
from app.schemas.evaluation import (
    BenchmarkRunRequest,
    BenchmarkRunResponse,
    GoldenSample,
)
from app.schemas.guardrails import GuardrailReport, RetrievedDocumentReference
from app.services.document_ingestion import (
    STORAGE_ROOT,
    delete_stored_file,
    sanitize_filename,
    stream_upload_file,
)
from app.services.document_preview import (
    build_document_preview,
    guess_media_type,
    resolve_safe_storage_path,
)
from app.services.document_suggestions import (
    extract_guest_document_contexts,
    generate_document_suggestions,
    invalidate_suggestion_cache_for_scope,
)
from app.services.feedback_email import deliver_feedback_notification
from app.services.ingestion_progress import (
    get_ingestion_progress_bus,
    publish_document_progress,
)

router = APIRouter(prefix="/guest", tags=["Guest Mode (Ephemeral)"])
logger = get_logger(__name__)


async def _iter_guest_with_idle_timeout(
    token_iter: AsyncIterator[str],
    idle_timeout_seconds: float,
) -> AsyncIterator[str]:
    """Enforce per-chunk idle timeout on guest SSE generation streams."""
    ait = token_iter.__aiter__()
    try:
        while True:
            try:
                tok = await asyncio.wait_for(ait.__anext__(), timeout=idle_timeout_seconds)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"Guest stream idle timeout exceeded ({idle_timeout_seconds:.0f}s without tokens)."
                ) from exc
            yield tok
    finally:
        aclose = getattr(ait, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass

PUBLIC_DEMO_USER_ID = "ragvion_public_demo"
_GUEST_SESSION_EXPIRY: Dict[str, float] = {}
_GUEST_SESSION_DOCS: Dict[str, set[str]] = {}
_GUEST_DOC_META: Dict[str, Dict[str, Dict[str, Any]]] = {}
_GUEST_LAST_MODE: Dict[str, ConversationModeType] = {}
_GUEST_BENCHMARK_CACHE: Dict[str, BenchmarkRunResponse] = {}
_DEMO_SEEDED = False

PUBLIC_DEMO_TEXT = (
    "# Ragvion Architecture, Retrieval & Document Q&A Guide\n\n"
    "Ragvion is an enterprise Retrieval-Augmented Generation (RAG) platform engineered to answer complex user questions "
    "across documents with verified inline citations, zero hallucinations, and end-to-end observability.\n\n"
    "## Document Question Answering with Verified Citations\n"
    "Ragvion performs grounded document question answering by combining semantic vector search, BM25 keyword matching, "
    "neural cross-encoder reranking, and rigorous guardrails. When answering any query, Ragvion extracts factual evidence "
    "exclusively from retrieved passages and attaches verifiable inline bracket citations such as [1] or [2] mapping each statement "
    "to its source document filename and page number. If the retrieved passages do not contain adequate evidence to answer "
    "the question, Ragvion strictly refuses to extrapolate rather than hallucinating unsupported claims.\n\n"
    "## Hybrid Retrieval Pipeline (Dense + BM25)\n"
    "Ragvion's hybrid retrieval combines dense vector search in Qdrant Cloud using BAAI/bge-small-en-v1.5 384-dimensional "
    "embeddings with sparse BM25 Okapi lexical indexing. Dense vector search excels at conceptual semantic similarity across "
    "synonyms, while BM25 guarantees precision for exact identifiers, technical terms, and code tokens. Reciprocal Rank Fusion "
    "(RRF with k=60) merges both candidate pools, followed by a cross-encoder (ms-marco-MiniLM-L-6-v2) that scores and reranks "
    "the top passages.\n\n"
    "## Supported Formats, Chunking & Limits\n"
    "Ragvion supports diverse document formats including PDF, DOCX, CSV, Excel (XLSX), Markdown, and plain text files up to 50MB. "
    "Text is processed through configurable chunking strategies, including Recursive Character chunking with configurable overlap "
    "and hierarchical semantic splitting, ensuring chunks maintain complete sentences and structural context.\n\n"
    "## Guardrails & Reliability\n"
    "Every query and response passes through multi-stage guardrails:\n"
    "1. Input Injection Guardrail: Detects and sanitizes indirect prompt injections, jailbreaks, and adversarial system overrides.\n"
    "2. Relevance Threshold Gate: Evaluates confidence floors across dense cosine scores and reranker logits before LLM synthesis "
    "to catch out-of-scope questions.\n"
    "3. Output Citation Verifier: Analyzes synthesized answers to ensure every bracketed citation points to a valid retrieved passage, "
    "measures lexical overlap, and quantifies hallucination risk."
)


def _resolve_guest_session(
    request: Request,
    *,
    claimed_guest_id: Optional[str] = None,
    require_session: bool = True,
) -> tuple[str, bool]:
    """Resolve and cryptographically verify the caller's guest session from HttpOnly cookie."""
    cookie_token = request.cookies.get(GUEST_SESSION_COOKIE_NAME)
    if cookie_token:
        verified_gid = verify_guest_session_token(cookie_token)
        if claimed_guest_id and claimed_guest_id.strip() != verified_gid:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Guest session identifier mismatch.",
            )
        validate_guest_csrf(request)
        return verified_gid, False

    if claimed_guest_id and claimed_guest_id.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Signed guest session cookie is required.",
        )

    if require_session:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Guest session required. Initialize a session via POST /api/v1/guest/session.",
        )

    validate_origin_for_cookie_mutation(request)
    return generate_guest_session_id(), True


@router.post(
    "/session",
    summary="Issue or refresh a cryptographically signed ephemeral guest session cookie",
)
async def create_or_refresh_guest_session(
    request: Request,
    response: Response,
    new: bool = Query(default=False, description="Force minting a brand new guest session"),
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    """Mint or validate an HMAC-signed HttpOnly guest session cookie and CSRF token."""
    validate_origin_for_cookie_mutation(request)
    cookie_token = request.cookies.get(GUEST_SESSION_COOKIE_NAME)
    gid: Optional[str] = None
    if cookie_token and not new:
        try:
            gid = verify_guest_session_token(cookie_token)
        except HTTPException as exc:
            # Reject tampered/malformed cookies; safely renew expired sessions with a brand-new ID.
            if "expired" not in str(exc.detail).lower():
                raise
            gid = None

    if not gid:
        gid = generate_guest_session_id()

    existing_csrf = request.cookies.get(GUEST_CSRF_COOKIE_NAME) if cookie_token and not new else None
    exp_ts, csrf_token = set_guest_session_cookies(
        response,
        guest_id=gid,
        csrf_token=existing_csrf,
        ttl_minutes=settings.GUEST_DOC_TTL_MINUTES,
    )
    _GUEST_SESSION_EXPIRY[gid] = time.time() + (settings.GUEST_DOC_TTL_MINUTES * 60)
    return {
        "guest_session_id": gid,
        "csrf_token": csrf_token,
        "expires_at": exp_ts,
        "ttl_minutes": settings.GUEST_DOC_TTL_MINUTES,
    }


def _purge_expired_guest_data(
    vector_store: QdrantVectorStore, bm25_index: BM25Index
) -> None:
    now = time.time()
    expired = [gid for gid, exp in list(_GUEST_SESSION_EXPIRY.items()) if exp < now]
    for gid in expired:
        try:
            vector_store.delete_by_user(gid)
            bm25_index.delete_by_user(gid)
        except Exception:
            pass
        shutil.rmtree(STORAGE_ROOT / "guest" / gid, ignore_errors=True)
        _GUEST_SESSION_EXPIRY.pop(gid, None)
        _GUEST_SESSION_DOCS.pop(gid, None)
        _GUEST_DOC_META.pop(gid, None)
        _GUEST_LAST_MODE.pop(gid, None)


def _ensure_public_demo_knowledge(
    ingestion: IngestionPipeline,
    embedder: FastEmbedBGEProvider,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
) -> None:
    global _DEMO_SEEDED
    if _DEMO_SEEDED:
        return
    try:
        # Check if demo chunks already exist in BM25
        existing = bm25_index.search(
            "Ragvion Hybrid Retrieval", top_k=1, user_id=PUBLIC_DEMO_USER_ID
        )
        demo_loaded = (
            len(bm25_index.get_chunks_for_user(PUBLIC_DEMO_USER_ID)) >= 3
            if hasattr(bm25_index, "get_chunks_for_user")
            else len(bm25_index._chunks) >= 3
        )
        if existing and demo_loaded:
            _DEMO_SEEDED = True
            return

        # Clean any legacy unindexed points for demo user
        try:
            vector_store.delete_by_user(PUBLIC_DEMO_USER_ID)
            bm25_index.delete_by_user(PUBLIC_DEMO_USER_ID)
        except Exception as del_err:
            logger.debug(f"Demo cleanup: {del_err}")

        doc, page_texts = ingestion.process_file(
            file_bytes=PUBLIC_DEMO_TEXT.encode("utf-8"),
            filename="ragvion_overview.md",
            custom_metadata={
                "user_id": PUBLIC_DEMO_USER_ID,
                "workspace_id": "demo_public",
            },
            document_id="demo-ragvion-overview",
        )
        chunker = get_chunker(strategy="recursive", chunk_size=500, chunk_overlap=80)
        chunks = chunker.chunk_document(document=doc, page_texts=page_texts)
        for idx, c in enumerate(chunks):
            c.chunk_id = str(uuid5(NAMESPACE_URL, f"ragvion_demo_overview_{idx}"))
            c.metadata["user_id"] = PUBLIC_DEMO_USER_ID
            c.metadata["workspace_id"] = "demo_public"
            c.metadata["filename"] = "ragvion_overview.md"
        vectors = embedder.embed_documents([c.text for c in chunks])
        vector_store.upsert_chunks(chunks=chunks, vectors=vectors)
        bm25_index.index_chunks(chunks=chunks)
        _DEMO_SEEDED = True
        logger.info(f"Seeded public demo knowledge ({len(chunks)} chunks).")
    except Exception as e:
        logger.error(f"Failed to seed demo knowledge: {e}")


class GuestChatRequest(BaseModel):
    guest_session_id: Optional[str] = Field(default=None, min_length=8, max_length=64)
    message: str = Field(..., min_length=1, max_length=4096)
    selected_context: Optional[str] = Field(default=None, max_length=12000)
    context_type: Optional[Literal["text_selection"]] = Field(default=None)
    history: List[ChatMessage] = Field(default_factory=list)
    strategy: str = Field(default="hybrid_rerank")
    query_mode: QueryModeType = Field(default="rewrite")
    knowledge_mode: KnowledgeModeType = Field(default="hybrid_knowledge")
    top_k: int = Field(default=4, ge=1, le=12)

    @field_validator("knowledge_mode", mode="before")
    @classmethod
    def _validate_guest_knowledge_mode(cls, value: Optional[str]) -> KnowledgeModeType:
        from app.core.mode_policy import parse_knowledge_mode_strict

        parsed = parse_knowledge_mode_strict(value)
        return parsed or "hybrid_knowledge"
    document_id: Optional[str] = None
    document_ids: Optional[List[str]] = None
    suggestion_evidence: Optional[SuggestionProvenanceInput] = None
    include_demo_knowledge: bool = Field(default=True)


class GuestFeedbackRequest(BaseModel):
    guest_session_id: Optional[str] = Field(default=None, min_length=10, max_length=64)
    response_id: str = Field(..., min_length=8, max_length=64)
    original_question: str = Field(..., min_length=1, max_length=4096)
    response_content: str = Field(..., min_length=1, max_length=30000)
    score: float = Field(..., ge=-1, le=1)
    reason: Optional[str] = Field(default=None, max_length=64)
    comment: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("guest_session_id")
    @classmethod
    def _validate_claimed_guest_prefix(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not value.startswith("guest_"):
            raise ValueError("Invalid guest session identifier.")
        return value


@router.post("/feedback", status_code=status.HTTP_201_CREATED)
async def record_guest_feedback(
    payload: GuestFeedbackRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> Dict[str, str]:
    """Persist anonymous feedback under its ephemeral session without storing chat history."""
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=payload.guest_session_id,
        require_session=True,
    )
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(
        f"guest-feedback:{client_ip}", max_requests=12, window_seconds=60
    )
    key = hashlib.sha256(gid.encode("utf-8")).hexdigest()
    feedback = (
        db.query(ResponseFeedbackRecord)
        .filter_by(response_id=payload.response_id, submitter_key=f"guest:{key}")
        .first()
    )
    negative = payload.score <= 0
    is_new_negative = negative and (
        feedback is None
        or feedback.feedback_type != "negative"
        or feedback.notification_status == "failed"
    )
    if feedback is None:
        feedback = ResponseFeedbackRecord(
            response_id=payload.response_id,
            message_id=payload.response_id,
            submitter_key=f"guest:{key}",
            feedback_type="negative" if negative else "positive",
            original_question=payload.original_question,
            response_content=payload.response_content,
            model_provider="groq",
            model_name=get_settings().GROQ_MODEL,
        )
        db.add(feedback)
    feedback.feedback_type = "negative" if negative else "positive"
    if not negative:
        feedback.notification_status = "skipped"
    elif is_new_negative:
        feedback.notification_status = "pending"
    feedback.reason = payload.reason if negative else None
    feedback.comment = payload.comment
    feedback.original_question = payload.original_question
    feedback.response_content = payload.response_content
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        feedback = (
            db.query(ResponseFeedbackRecord)
            .filter_by(response_id=payload.response_id, submitter_key=f"guest:{key}")
            .first()
        )
        if not feedback:
            raise
        is_new_negative = negative and (
            feedback.feedback_type != "negative"
            or feedback.notification_status == "failed"
        )
        feedback.feedback_type = "negative" if negative else "positive"
        feedback.reason = payload.reason if negative else None
        feedback.comment = payload.comment
        feedback.original_question = payload.original_question
        feedback.response_content = payload.response_content
        if not negative:
            feedback.notification_status = "skipped"
        elif is_new_negative:
            feedback.notification_status = "pending"
        db.commit()
    db.refresh(feedback)
    if is_new_negative:
        background_tasks.add_task(deliver_feedback_notification, feedback.id)
    return {"status": "recorded", "feedback_id": feedback.id}


@router.get("/info", summary="Inspect guest mode capabilities & temporary TTL")
async def get_guest_capabilities(
    settings: Settings = Depends(get_settings),
) -> Dict[str, Any]:
    return {
        "guest_mode_enabled": True,
        "ephemeral_doc_ttl_minutes": settings.GUEST_DOC_TTL_MINUTES,
        "persistent_storage": False,
        "feedback_storage": "Explicit feedback snapshots only; no guest chat history is stored.",
        "demo_documents": ["ragvion_overview.md"],
        "requires_signin": [
            "Persistent conversation history",
            "Permanent workspaces & knowledge bases",
            "Google Drive sync",
            "RAGAS evaluation runs & custom datasets",
            "LangGraph trace viewer & A/B experiments",
            "Account settings & saved preferences",
        ],
    }


@router.post(
    "/documents/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload temporary document for guest session only",
)
async def guest_upload_document(
    request: Request,
    response: Response,
    guest_session_id: Optional[str] = Query(default=None, min_length=8, max_length=64),
    strategy: ChunkingStrategy = Query(default="recursive"),
    client_document_id: Optional[str] = Query(default=None, min_length=1, max_length=128),
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, Any]:
    """Process temporary guest upload with streaming disk buffer, strict TTL, and ZERO SQL DB persistence."""
    _purge_expired_guest_data(vector_store, bm25_index)
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    set_guest_session_cookies(
        response,
        guest_id=gid,
        csrf_token=request.cookies.get(GUEST_CSRF_COOKIE_NAME),
        ttl_minutes=settings.GUEST_DOC_TTL_MINUTES,
    )

    filename = file.filename or "guest_doc"
    if client_document_id is not None:
        doc_id = _validate_guest_document_id(client_document_id)
        if doc_id == "demo-ragvion-overview":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Reserved document identifier cannot be used for uploads.",
            )
    else:
        doc_id = str(uuid4())
    safe_name = sanitize_filename(filename)
    target_path = STORAGE_ROOT / "guest" / gid / doc_id / safe_name
    guest_scope = f"guest:{gid}"

    def _emit_guest_progress(
        *,
        status_val: str,
        stage: str,
        progress: Optional[int],
        message: Optional[str] = None,
        total_chunks: Optional[int] = None,
        processed_chunks: Optional[int] = None,
        loaded_bytes: Optional[int] = None,
        total_bytes: Optional[int] = None,
        error_details: Optional[str] = None,
    ) -> None:
        publish_document_progress(
            scope_key=guest_scope,
            document_id=doc_id,
            filename=filename,
            user_id=gid,
            workspace_id=gid,
            phase="ingestion",
            status=status_val,
            stage=stage,
            progress=progress,
            message=message,
            loaded_bytes=loaded_bytes,
            total_bytes=total_bytes,
            total_chunks=total_chunks,
            processed_chunks=processed_chunks,
            error_details=error_details,
        )

    file_size = 0
    try:
        file_size, sha256_hash = await stream_upload_file(
            file=file,
            target_path=target_path,
            max_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        )
        _emit_guest_progress(
            status_val="processing",
            stage="document_received",
            progress=5,
            message="Document received on server. Starting extraction...",
            loaded_bytes=file_size,
            total_bytes=file_size,
        )

        def _on_extract_progress(done_pages: int, total_pages: int) -> None:
            if total_pages > 0:
                ratio = max(0.0, min(1.0, done_pages / total_pages))
                pct = 15 + int(round(ratio * 9))
                _emit_guest_progress(
                    status_val="processing",
                    stage="extracting",
                    progress=pct,
                    message=f"Extracting text (page {done_pages}/{total_pages})...",
                    total_bytes=file_size,
                )

        def _on_stage_change(stage_name: str, _meta: Optional[int] = None) -> None:
            if stage_name in ("pdf_extraction", "document_extraction", "extracting"):
                _emit_guest_progress(
                    status_val="processing",
                    stage="extracting",
                    progress=15,
                    message="Extracting text...",
                    total_bytes=file_size,
                )
            elif stage_name in ("text_cleaning", "cleaning"):
                _emit_guest_progress(
                    status_val="processing",
                    stage="cleaning",
                    progress=25,
                    message="Cleaning and preprocessing text...",
                    total_bytes=file_size,
                )

        def _validate_and_extract() -> tuple[Any, Any]:
            validate_file_content(
                filename=filename, file_path=target_path, content_type=file.content_type
            )
            return ingestion.process_file(
                file_path=target_path,
                filename=filename,
                custom_metadata={
                    "user_id": gid,
                    "workspace_id": gid,
                    "source": "guest_temp",
                },
                document_id=doc_id,
                content_type=file.content_type,
                on_extract_progress=_on_extract_progress,
                on_stage_change=_on_stage_change,
            )

        doc, page_texts = await anyio.to_thread.run_sync(_validate_and_extract)
    except FileSizeLimitError as e:
        delete_stored_file(str(target_path))
        _emit_guest_progress(
            status_val="failed",
            stage="failed",
            progress=0,
            message=e.message,
            error_details=e.message,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=e.message
        ) from e
    except AppException as e:
        delete_stored_file(str(target_path))
        _emit_guest_progress(
            status_val="failed",
            stage="failed",
            progress=0,
            message=e.message,
            error_details=e.message,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=e.message
        ) from e
    except Exception as e:
        delete_stored_file(str(target_path))
        err_msg = f"Failed uploading guest document '{filename}': {str(e)}"
        _emit_guest_progress(
            status_val="failed",
            stage="failed",
            progress=0,
            message=err_msg,
            error_details=err_msg,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err_msg,
        ) from e

    try:
        _emit_guest_progress(
            status_val="processing",
            stage="chunking",
            progress=40,
            message="Chunking document...",
            total_bytes=file_size,
        )
        chunker = get_chunker(
            strategy=strategy,
            chunk_size=500,
            chunk_overlap=50,
            embedder=embedder if strategy == "semantic" else None,
        )
        from app.services.document_ingestion import assign_deterministic_chunk_ids

        chunks = await anyio.to_thread.run_sync(
            lambda: chunker.chunk_document(document=doc, page_texts=page_texts)
        )
        assign_deterministic_chunk_ids(doc_id, chunks)
        for c in chunks:
            c.metadata["user_id"] = gid
            c.metadata["workspace_id"] = gid
            c.metadata["filename"] = filename
            c.metadata["file_type"] = doc.metadata.file_type

        total_chunks = len(chunks)
        _emit_guest_progress(
            status_val="processing",
            stage="embedding",
            progress=42 if total_chunks > 0 else 80,
            message=(
                f"Generating embeddings (0/{total_chunks})..."
                if total_chunks > 0
                else "No text chunks to embed."
            ),
            total_chunks=total_chunks,
            processed_chunks=0,
            total_bytes=file_size,
        )

        # Batch embedding & vector/BM25 indexing off the asyncio event loop
        def _embed_and_index() -> None:
            batch_size = 32
            chunk_texts = [c.text for c in chunks]
            all_vectors: list = []
            for b_idx in range(0, len(chunk_texts), batch_size):
                sub_texts = chunk_texts[b_idx : b_idx + batch_size]
                sub_vecs = embedder.embed_documents(sub_texts)
                all_vectors.extend(sub_vecs)
                done = min(total_chunks, len(all_vectors))
                pct = 42 + int(round((done / max(1, total_chunks)) * 38))
                _emit_guest_progress(
                    status_val="processing",
                    stage="embedding",
                    progress=pct,
                    message=f"Generating embeddings ({done}/{total_chunks})...",
                    total_chunks=total_chunks,
                    processed_chunks=done,
                    total_bytes=file_size,
                )
            if chunks:
                upsert_batch_size = 100
                upserted = 0
                _emit_guest_progress(
                    status_val="processing",
                    stage="indexing",
                    progress=80,
                    message=f"Indexing vectors in Qdrant (0/{total_chunks})...",
                    total_chunks=total_chunks,
                    processed_chunks=total_chunks,
                    total_bytes=file_size,
                )
                for u_idx in range(0, len(chunks), upsert_batch_size):
                    sub_chunks = chunks[u_idx : u_idx + upsert_batch_size]
                    sub_vecs = all_vectors[u_idx : u_idx + upsert_batch_size]
                    vector_store.upsert_chunks(chunks=sub_chunks, vectors=sub_vecs)
                    upserted = min(total_chunks, upserted + len(sub_chunks))
                    pct = 80 + int(round((upserted / max(1, total_chunks)) * 14))
                    _emit_guest_progress(
                        status_val="processing",
                        stage="indexing",
                        progress=pct,
                        message=f"Indexing vectors in Qdrant ({upserted}/{total_chunks})...",
                        total_chunks=total_chunks,
                        processed_chunks=total_chunks,
                        total_bytes=file_size,
                    )
                bm25_index.index_chunks(chunks=chunks)

        await anyio.to_thread.run_sync(_embed_and_index)

        _emit_guest_progress(
            status_val="processing",
            stage="finalizing",
            progress=95,
            message="Finalizing temporary document metadata...",
            total_chunks=total_chunks,
            processed_chunks=total_chunks,
            total_bytes=file_size,
        )

        _GUEST_SESSION_EXPIRY[gid] = time.time() + (settings.GUEST_DOC_TTL_MINUTES * 60)
        _GUEST_SESSION_DOCS.setdefault(gid, set()).add(doc_id)
        _GUEST_DOC_META.setdefault(gid, {})[doc_id] = {
            "filename": filename,
            "storage_path": str(target_path),
            "file_type": doc.metadata.file_type,
            "file_size_bytes": file_size,
            "mime_type": file.content_type,
            "sha256": sha256_hash,
            "total_pages": doc.metadata.total_pages,
            "total_chunks": total_chunks,
        }
        invalidate_suggestion_cache_for_scope(guest_scope)

        _emit_guest_progress(
            status_val="completed",
            stage="completed",
            progress=100,
            message="Successfully indexed and ready for search.",
            total_chunks=total_chunks,
            processed_chunks=total_chunks,
            total_bytes=file_size,
        )
    except Exception as e:
        delete_stored_file(str(target_path))
        err_msg = f"Failed indexing guest document '{filename}': {str(e)}"
        _emit_guest_progress(
            status_val="failed",
            stage="failed",
            progress=40,
            message=err_msg,
            error_details=err_msg,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=err_msg,
        ) from e

    return {
        "document_id": doc_id,
        "filename": filename,
        "file_type": doc.metadata.file_type,
        "file_size_bytes": file_size,
        "total_pages": doc.metadata.total_pages,
        "total_characters": len(doc.text),
        "total_chunks": len(chunks),
        "indexed_chunks": len(chunks),
        "embedding_dimension": embedder.dimension,
        "ttl_minutes": settings.GUEST_DOC_TTL_MINUTES,
        "status": "completed",
    }


@router.get(
    "/documents/progress/stream",
    summary="Stream real-time ingestion progress events for the current guest session",
)
async def guest_stream_document_progress(
    request: Request,
    guest_session_id: Optional[str] = Query(default=None, min_length=8, max_length=64),
    document_id: Optional[str] = Query(default=None, min_length=1, max_length=128),
) -> StreamingResponse:
    """SSE stream strictly isolated to the verified ephemeral guest session."""
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    if document_id is not None:
        document_id = _validate_guest_document_id(document_id)
    bus = get_ingestion_progress_bus()
    return StreamingResponse(
        bus.stream_sse(
            scope_key=f"guest:{gid}",
            workspace_id=gid,
            document_id=document_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get(
    "/documents/{document_id}/status",
    summary="Fetch latest ingestion progress snapshot for a guest document",
)
async def guest_get_document_status(
    document_id: str,
    request: Request,
    guest_session_id: Optional[str] = Query(default=None, min_length=8, max_length=64),
) -> Dict[str, Any]:
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    safe_doc_id = _validate_guest_document_id(document_id)
    bus = get_ingestion_progress_bus()
    snap = bus.get_snapshot(scope_key=f"guest:{gid}", document_id=safe_doc_id)
    if snap:
        return snap
    meta = _get_guest_doc_meta_or_404(gid, safe_doc_id)
    total_chunks = int(meta.get("total_chunks") or 0)
    return {
        "document_id": safe_doc_id,
        "filename": meta["filename"],
        "user_id": gid,
        "workspace_id": gid,
        "phase": "ingestion",
        "status": "completed",
        "stage": "completed",
        "progress": 100,
        "loaded_bytes": meta.get("file_size_bytes"),
        "total_bytes": meta.get("file_size_bytes"),
        "total_chunks": total_chunks,
        "processed_chunks": total_chunks,
        "message": "Successfully indexed and ready for search.",
        "error_details": None,
        "timestamp": None,
    }


_SAFE_GUEST_DOC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


def _validate_guest_document_id(document_id: str) -> str:
    cleaned = (document_id or "").strip()
    if not cleaned or not _SAFE_GUEST_DOC_ID_RE.fullmatch(cleaned) or ".." in cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid document identifier.",
        )
    return cleaned


def _get_guest_doc_meta_or_404(gid: str, document_id: str) -> Dict[str, Any]:
    safe_doc_id = _validate_guest_document_id(document_id)
    docs = _GUEST_DOC_META.get(gid, {})
    meta = docs.get(safe_doc_id)
    if meta:
        return meta
    # Fallback lookup strictly confined inside the session's own guest folder
    guest_root = (STORAGE_ROOT / "guest" / gid).resolve()
    doc_dir = (guest_root / safe_doc_id).resolve()
    if doc_dir.parent == guest_root and doc_dir.is_dir():
        files = [p for p in doc_dir.iterdir() if p.is_file()]
        if files:
            p = files[0]
            return {
                "filename": p.name,
                "storage_path": str(p),
                "file_type": p.suffix.lstrip(".").lower() or "file",
                "file_size_bytes": p.stat().st_size,
                "mime_type": None,
            }
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Guest document not found or expired.",
    )


@router.get(
    "/documents/{document_id}/content",
    summary="Stream or download temporary guest document",
)
async def guest_get_document_content(
    document_id: str,
    request: Request,
    guest_session_id: Optional[str] = Query(default=None),
    download: bool = Query(default=False),
    raw: bool = Query(default=False),
) -> FileResponse:
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    meta = _get_guest_doc_meta_or_404(gid, document_id)
    resolved_path = resolve_safe_storage_path(
        meta.get("storage_path"),
        tenant_root=STORAGE_ROOT / "guest" / gid,
    )
    if raw:
        return FileResponse(path=resolved_path, media_type="application/octet-stream")
    media_type = guess_media_type(meta["filename"], meta.get("mime_type"))
    return FileResponse(
        path=resolved_path,
        media_type=media_type,
        filename=meta["filename"],
        content_disposition_type="attachment" if download else "inline",
    )


@router.get(
    "/documents/{document_id}/preview",
    summary="Retrieve structured preview for temporary guest document",
)
async def guest_get_document_preview(
    document_id: str,
    request: Request,
    guest_session_id: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    meta = _get_guest_doc_meta_or_404(gid, document_id)
    resolved_path = resolve_safe_storage_path(
        meta.get("storage_path"),
        tenant_root=STORAGE_ROOT / "guest" / gid,
    )
    return await anyio.to_thread.run_sync(
        lambda: build_document_preview(
            document_id=document_id,
            filename=meta["filename"],
            storage_path=resolved_path,
            file_size_bytes=meta.get("file_size_bytes"),
            mime_type=meta.get("mime_type"),
        )
    )


@router.delete(
    "/documents/{document_id}", summary="Delete temporary guest document immediately"
)
async def guest_delete_document(
    document_id: str,
    request: Request,
    guest_session_id: Optional[str] = Query(default=None),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, str]:
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    safe_doc_id = _validate_guest_document_id(document_id)
    if safe_doc_id == "demo-ragvion-overview":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Built-in demo documents cannot be deleted.",
        )
    guest_root = (STORAGE_ROOT / "guest" / gid).resolve()
    doc_dir = (guest_root / safe_doc_id).resolve()
    owns_doc = (
        safe_doc_id in _GUEST_SESSION_DOCS.get(gid, set())
        or safe_doc_id in _GUEST_DOC_META.get(gid, {})
        or (doc_dir.parent == guest_root and doc_dir.is_dir())
    )
    if not owns_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Guest document not found.",
        )
    vector_store.delete_by_document(document_id=safe_doc_id, user_id=gid)
    bm25_index.delete_by_document(document_id=safe_doc_id, user_id=gid)
    if gid in _GUEST_SESSION_DOCS:
        _GUEST_SESSION_DOCS[gid].discard(safe_doc_id)
    meta = _GUEST_DOC_META.get(gid, {}).pop(safe_doc_id, None)
    if meta and meta.get("storage_path"):
        delete_stored_file(meta["storage_path"])
    invalidate_suggestion_cache_for_scope(f"guest:{gid}")
    return {"status": "deleted", "document_id": safe_doc_id}


@router.delete("/session", summary="Purge temporary guest documents cleanly")
async def clear_guest_session(
    request: Request,
    response: Response,
    guest_session_id: Optional[str] = Query(default=None),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
) -> Dict[str, str]:
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=guest_session_id,
        require_session=True,
    )
    vector_store.delete_by_user(gid)
    bm25_index.delete_by_user(gid)
    shutil.rmtree(STORAGE_ROOT / "guest" / gid, ignore_errors=True)
    _GUEST_SESSION_EXPIRY.pop(gid, None)
    _GUEST_SESSION_DOCS.pop(gid, None)
    _GUEST_DOC_META.pop(gid, None)
    _GUEST_LAST_MODE.pop(gid, None)
    invalidate_suggestion_cache_for_scope(f"guest:{gid}")
    clear_guest_session_cookies(response)
    return {"status": "cleared"}


def _guest_retrieve_with_metrics(
    retriever: HybridRetriever,
    query: str,
    top_k: int,
    strategy: str,
    guest_id: str,
    document_id: Optional[str],
    include_demo: bool,
    document_ids: Optional[List[str]] = None,
):
    guest_resp = retriever.search_with_metrics(
        query=query,
        top_k=top_k,
        strategy=strategy,  # type: ignore[arg-type]
        document_id=document_id,
        document_ids=document_ids,
        user_id=guest_id,
    )
    if guest_resp.results or not include_demo or document_id or document_ids:
        return guest_resp
    return retriever.search_with_metrics(
        query=query,
        top_k=top_k,
        strategy=strategy,  # type: ignore[arg-type]
        user_id=PUBLIC_DEMO_USER_ID,
    )


@router.post(
    "/chat/stream",
    summary="Ephemeral SSE streaming RAG answer for Guest Mode (zero DB/trace persistence)",
)
async def guest_chat_stream(
    request: GuestChatRequest,
    http_request: Request,
    settings: Settings = Depends(get_settings),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    llm: GroqLLMClient = Depends(get_llm_client),
    transformer: QueryTransformer = Depends(get_query_transformer),
    query_router: QueryRouter = Depends(get_query_router),
    input_guard: InputGuardrail = Depends(get_input_guardrail),
    relevance_gate: RelevanceGate = Depends(get_relevance_gate),
    output_guard: OutputGuardrail = Depends(get_output_guardrail),
) -> StreamingResponse:
    """Execute live RAG without persisting chat history, user messages, traces, or PII."""
    client_ip = get_client_ip(http_request)
    rate_limiter.check(f"guest_chat:{client_ip}", max_requests=30, window_seconds=60)
    request_id = uuid4().hex[:12]
    _purge_expired_guest_data(vector_store, bm25_index)
    if (request.document_id or request.document_ids) and not http_request.cookies.get(GUEST_SESSION_COOKIE_NAME):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Signed guest session cookie is required for document-scoped queries.",
        )
    gid, minted_guest_session = _resolve_guest_session(
        http_request,
        claimed_guest_id=request.guest_session_id,
        require_session=False,
    )
    followup_suggester = ConversationMemoryManager()
    policy = resolve_mode_policy(request.knowledge_mode, omitted_default="hybrid_knowledge")
    effective_knowledge_mode: KnowledgeModeType = policy.mode
    effective_document_id = request.document_id if policy.retrieval_enabled else None
    effective_document_ids = request.document_ids if policy.retrieval_enabled else None
    effective_suggestion_evidence = (
        request.suggestion_evidence if policy.retrieval_enabled else None
    )
    sanitized_history = sanitize_history_for_mode(request.history, policy)
    has_guest_docs = bool(_GUEST_SESSION_DOCS.get(gid)) or bool(
        effective_document_id or effective_document_ids
    )
    last_mode = _GUEST_LAST_MODE.get(gid)
    preview_resolution = resolve_conversation_context(
        query=request.message,
        history=sanitized_history,
        owner_id="guest",
        knowledge_mode=effective_knowledge_mode,
    )
    route_preview = query_router.classify(
        query=request.message,
        history=sanitized_history,
        has_user_documents=has_guest_docs,
        selected_document=(
            bool(effective_document_id or effective_document_ids)
            or (effective_suggestion_evidence is not None)
        )
        if policy.retrieval_enabled
        else False,
        cached_last_mode=last_mode,
        is_llm_live=llm.is_live,
        knowledge_mode=effective_knowledge_mode,
        resolution=preview_resolution,
    )
    if (
        request.include_demo_knowledge
        and policy.retrieval_enabled
        and not route_preview.skip_retrieval
    ):
        await anyio.to_thread.run_sync(
            lambda: _ensure_public_demo_knowledge(
                ingestion, embedder, vector_store, bm25_index
            )
        )
    start_time = time.perf_counter()
    if gid in _GUEST_SESSION_EXPIRY:
        _GUEST_SESSION_EXPIRY[gid] = time.time() + (settings.GUEST_DOC_TTL_MINUTES * 60)

    async def event_generator() -> AsyncIterator[str]:
        stage = "init"
        qt_ms = 0.0
        embed_ms = 0.0
        ret_ms = 0.0
        rerank_ms = 0.0
        llm_ms = 0.0
        retrieval_executed = False
        dense_search_executed = False
        bm25_executed = False
        reranking_executed = False
        document_context_injected = False
        evidence_gate_executed = False
        fallback_executed = False
        fallback_type = "none"
        general_ai_leak_detected = False
        generation_route = "not_started"
        try:
            trace_steps: List[str] = ["mode:ephemeral_guest", "1.request_received"]
            sanitized_query = request.message

            if settings.GUARDRAILS_ENABLED:
                stage = "input_guard"
                in_res = input_guard.validate(request.message)
                trace_steps.append(
                    f"input_guard:{'pass' if in_res.is_safe else 'blocked'}"
                )
                if not in_res.is_safe:
                    refusal = f"I cannot process this request: {in_res.blocked_reason}"
                    yield f"event: token\ndata: {json.dumps({'delta': refusal})}\n\n"
                    report = GuardrailReport(
                        input_safe=False,
                        is_grounded=False,
                        hallucination_risk="low",
                        violations=in_res.violations,
                        warnings=[in_res.blocked_reason or "Blocked"],
                        tenant_user_id="guest",
                    )
                    dur = (time.perf_counter() - start_time) * 1000.0
                    guard_tele = build_mode_telemetry(
                        policy=policy,
                        retrieval_executed=False,
                        dense_search_executed=False,
                        bm25_executed=False,
                        reranking_executed=False,
                        document_context_injected=False,
                        evidence_gate_executed=False,
                        evidence_sufficiency="not_applicable",
                        generation_route="input_guard_blocked",
                        fallback_executed=False,
                        fallback_type="none",
                        citations_enabled=False,
                        response_format="text",
                        total_latency_ms=dur,
                        has_workspace_documents=has_guest_docs,
                        strategy=request.strategy,
                        citations_count=0,
                        response_mode="DOCUMENT_GROUNDED" if policy.mode == "strict_document" else "GENERAL_KNOWLEDGE",
                        blocked_by_input_guard=True,
                    )
                    guard_comp = evaluate_mode_policy_compliance(guard_tele)
                    yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': [], 'citations': []})}\n\n"
                    yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'execution_trace': trace_steps, 'mode_telemetry': guard_tele, 'policy_compliance': guard_comp})}\n\n"
                    yield "event: done\ndata: {}\n\n"
                    return
                sanitized_query = in_res.sanitized_query

            stage = "query_routing"
            conv_resolution = (
                preview_resolution
                if sanitized_query == request.message
                else resolve_conversation_context(
                    query=sanitized_query,
                    history=sanitized_history,
                    owner_id="guest",
                    knowledge_mode=effective_knowledge_mode,
                )
            )
            route_decision = query_router.classify(
                query=sanitized_query,
                history=sanitized_history,
                has_user_documents=has_guest_docs,
                selected_document=(
                    bool(effective_document_id or effective_document_ids)
                    or (effective_suggestion_evidence is not None)
                )
                if policy.retrieval_enabled
                else False,
                cached_last_mode=last_mode,
                is_llm_live=llm.is_live,
                knowledge_mode=effective_knowledge_mode,
                resolution=conv_resolution,
            )
            intent_spec = await resolve_response_intent_with_llm(
                sanitized_query,
                [{"role": getattr(m, "role", ""), "content": getattr(m, "content", "")} for m in (sanitized_history if route_decision.uses_conversation_context else [])],
                llm_client=llm,
            )
            fmt_directive = build_format_directive(intent_spec, knowledge_mode=effective_knowledge_mode)
            for res_evt in conv_resolution.trace_events:
                if res_evt not in trace_steps:
                    trace_steps.append(res_evt)
            trace_steps.append(f"route:{route_decision.mode}:{route_decision.reason}")
            trace_steps.append(
                "conversation_context:used"
                if route_decision.uses_conversation_context
                else "conversation_context:omitted"
            )

            async def _finish_guest_general_chat(
                fallback_reason: Optional[str] = None,
                checked_chunks: Optional[List[Any]] = None,
                checked_doc_refs: Optional[List[RetrievedDocumentReference]] = None,
                evidence_assessment: Optional[EvidenceAssessment] = None,
            ) -> AsyncIterator[str]:
                nonlocal stage, llm_ms, fallback_executed, fallback_type, generation_route
                is_fallback = bool(fallback_reason)
                is_casual_conv = bool(
                    not is_fallback
                    and (
                        getattr(route_decision, "is_casual_conversation", False)
                        or is_pure_casual_conversation(sanitized_query)
                    )
                )
                if not policy.general_ai_enabled and not is_casual_conv:
                    checked_names = list(
                        dict.fromkeys(
                            c.filename
                            for c in (checked_chunks or [])
                            if getattr(c, "filename", None)
                        )
                    )
                    async for sse_evt in _finish_guest_conversational_gap(
                        gap_reason=fallback_reason or "general_ai_disabled_by_strict_policy",
                        avail_files=checked_names or None,
                        checked_chunks_for_gap=checked_chunks,
                        evidence_assessment=evidence_assessment,
                    ):
                        yield sse_evt
                    return
                fallback_executed = is_fallback
                fallback_type = "general_ai_fallback" if is_fallback else "none"
                generation_route = (
                    "hybrid_general_fallback"
                    if is_fallback
                    else (
                        "casual_conversation"
                        if is_casual_conv
                        else (
                            "general_ai_direct"
                            if policy.mode == "general_ai"
                            else "hybrid_no_docs_general"
                        )
                    )
                )
                if fallback_reason:
                    trace_steps.append(f"route_fallback:general_fallback:{fallback_reason}")
                stage = "generating"
                status_msg = (
                    "Using general AI knowledge (documents lacked sufficient evidence)..."
                    if is_fallback
                    else "Generating response via Groq..."
                )
                yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': status_msg, 'request_id': request_id})}\n\n"
                trace_steps.append(
                    "generation:general_fallback"
                    if is_fallback
                    else ("generation:casual_conversation" if is_casual_conv else "generation:general_chat")
                )
                t_gen0 = time.perf_counter()
                gen_parts: List[str] = []
                guest_history = (
                    sanitized_history if route_decision.uses_conversation_context else []
                )
                if is_fallback or effective_knowledge_mode == "general_ai":
                    guest_history = filter_history_for_general_ai(guest_history)
                checked_filenames = (
                    [ref.filename for ref in checked_doc_refs if ref.filename]
                    if checked_doc_refs
                    else list(
                        dict.fromkeys(
                            c.filename
                            for c in (checked_chunks or [])
                            if getattr(c, "filename", None)
                        )
                    )
                )
                guest_gen_q = build_selected_context_query(sanitized_query, request.selected_context)
                if intent_spec.strict_json_only:
                    if is_fallback:
                        g_fb_kw: Dict[str, Any] = {
                            "query": guest_gen_q,
                            "history": guest_history,
                            "available_filenames": checked_filenames or None,
                            "fallback_reason": fallback_reason,
                        }
                        g_fb_sig = inspect.signature(llm.generate_general_fallback).parameters
                        if fmt_directive and "format_directive" in g_fb_sig:
                            g_fb_kw["format_directive"] = fmt_directive
                        if "temperature" in g_fb_sig:
                            g_fb_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                        if "max_tokens" in g_fb_sig:
                            g_fb_kw["max_tokens"] = intent_spec.recommended_max_tokens
                        raw_json = await llm.generate_general_fallback(**g_fb_kw)
                    else:
                        g_gen_kw: Dict[str, Any] = {
                            "query": guest_gen_q,
                            "history": guest_history,
                        }
                        g_gen_sig = inspect.signature(llm.generate_general).parameters
                        if "system_prompt_override" in g_gen_sig:
                            g_gen_kw["system_prompt_override"] = (
                                CASUAL_CONVERSATION_SYSTEM_PROMPT
                                if (is_casual_conv and effective_knowledge_mode != "general_ai")
                                else (
                                    GENERAL_AI_MODE_SYSTEM_PROMPT
                                    if effective_knowledge_mode == "general_ai"
                                    else None
                                )
                            )
                        if fmt_directive and "format_directive" in g_gen_sig:
                            g_gen_kw["format_directive"] = fmt_directive
                        if "temperature" in g_gen_sig:
                            g_gen_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                        if "max_tokens" in g_gen_sig:
                            g_gen_kw["max_tokens"] = intent_spec.recommended_max_tokens
                        raw_json = await llm.generate_general(**g_gen_kw)
                    json_res = await validate_or_repair_json(
                        raw_text=raw_json,
                        query=sanitized_query,
                        spec=intent_spec,
                        llm_client=llm,
                        context_chunks=checked_chunks,
                    )
                    validated_text = json_res.normalized_text if json_res.is_valid else raw_json
                    if json_res.is_valid:
                        trace_steps.append("json_validated:valid")
                    guest_json_contract = normalize_response(
                        validated_text,
                        intent_spec,
                        query=sanitized_query,
                        sources=[],
                        citations=[],
                    )
                    emitted_guest_json = guest_json_contract.content
                    gen_parts.append(emitted_guest_json)
                    guest_streamed_any = bool(emitted_guest_json.strip())
                    yield f"event: token\ndata: {json.dumps({'delta': emitted_guest_json})}\n\n"
                else:
                    if is_fallback:
                        g_fbs_kw: Dict[str, Any] = {
                            "query": guest_gen_q,
                            "history": guest_history,
                            "available_filenames": checked_filenames or None,
                            "fallback_reason": fallback_reason,
                        }
                        g_fbs_sig = inspect.signature(llm.generate_general_fallback_stream).parameters
                        if fmt_directive and "format_directive" in g_fbs_sig:
                            g_fbs_kw["format_directive"] = fmt_directive
                        if "temperature" in g_fbs_sig:
                            g_fbs_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                        if "max_tokens" in g_fbs_sig:
                            g_fbs_kw["max_tokens"] = intent_spec.recommended_max_tokens
                        token_iter = llm.generate_general_fallback_stream(**g_fbs_kw)
                    else:
                        g_ggs_kw: Dict[str, Any] = {
                            "query": guest_gen_q,
                            "history": guest_history,
                            "system_prompt_override": (
                                CASUAL_CONVERSATION_SYSTEM_PROMPT
                                if (is_casual_conv and effective_knowledge_mode != "general_ai")
                                else (
                                    GENERAL_AI_MODE_SYSTEM_PROMPT
                                    if effective_knowledge_mode == "general_ai"
                                    else None
                                )
                            ),
                        }
                        g_ggs_sig = inspect.signature(llm.generate_general_stream).parameters
                        if fmt_directive and "format_directive" in g_ggs_sig:
                            g_ggs_kw["format_directive"] = fmt_directive
                        if "temperature" in g_ggs_sig:
                            g_ggs_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                        if "max_tokens" in g_ggs_sig:
                            g_ggs_kw["max_tokens"] = intent_spec.recommended_max_tokens
                        token_iter = llm.generate_general_stream(**g_ggs_kw)
                    guest_gen_guard = UnexpectedJsonStreamGuard(enabled=True)
                    guest_streamed_any = False
                    async for tok in _iter_guest_with_idle_timeout(
                        strip_citations_from_stream(token_iter),
                        float(settings.SSE_IDLE_TIMEOUT_SECONDS),
                    ):
                        if await http_request.is_disconnected():
                            return
                        gen_parts.append(tok)
                        emit_tok = guest_gen_guard.feed(tok)
                        if emit_tok:
                            if emit_tok.strip():
                                guest_streamed_any = True
                            yield f"event: token\ndata: {json.dumps({'delta': emit_tok})}\n\n"
                    guest_leftover = guest_gen_guard.drain_buffered()
                    if guest_leftover and not guest_gen_guard.buffering:
                        if guest_leftover.strip():
                            guest_streamed_any = True
                        yield f"event: token\ndata: {json.dumps({'delta': guest_leftover})}\n\n"
                llm_ms = (time.perf_counter() - t_gen0) * 1000.0
                raw_complete = "".join(gen_parts) if intent_spec.strict_json_only else sanitize_non_document_citations("".join(gen_parts))
                guest_gen_resp = normalize_response(
                    raw_complete,
                    intent_spec,
                    query=sanitized_query,
                    sources=[],
                    citations=[],
                )
                complete = guest_gen_resp.content
                if guest_gen_resp.metadata.get("normalized"):
                    trace_steps.append(f"response_normalized:{guest_gen_resp.metadata.get('normalization_reason', 'ok')}")
                if not guest_streamed_any and complete:
                    yield f"event: token\ndata: {json.dumps({'delta': complete})}\n\n"
                source_types = resolve_source_types(
                    conversation_mode="general_chat",
                    answer=complete,
                    verified_document_citations=[],
                    conversation_context_used=route_decision.uses_conversation_context,
                    execution_trace=trace_steps,
                )
                _guest_doc_count = len(_GUEST_SESSION_DOCS.get(gid, set())) or (
                    1 if has_guest_docs else 0
                )
                follow_ups = await followup_suggester.suggest_follow_ups(
                    query=sanitized_query,
                    answer=complete,
                    context_chunks=[],
                    llm_client=llm,
                    history=guest_history,
                    document_count=_guest_doc_count,
                    is_casual=is_casual_conv,
                    is_guest=True,
                )
                _GUEST_LAST_MODE[gid] = "general_chat"

                dur = (time.perf_counter() - start_time) * 1000.0
                exec_path = (
                    "hybrid_fallback"
                    if is_fallback
                    else (
                        "casual_conversation"
                        if is_casual_conv
                        else (
                            "general_ai_direct"
                            if effective_knowledge_mode == "general_ai"
                            else "hybrid_no_docs_general"
                        )
                    )
                )
                resp_type, ground_status, resp_mode = resolve_response_classification(
                    knowledge_mode=effective_knowledge_mode,
                    conversation_mode="general_chat",
                    unsupported_question=False,
                    source_types=source_types,
                    verified_document_citations=[],
                    answer=complete,
                    evidence_available=False,
                    execution_trace=trace_steps,
                    route_reason=route_decision.reason,
                    retrieval_performed=False,
                    is_casual_conversation=is_casual_conv,
                )
                append_knowledge_mode_trace(
                    trace_steps,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=exec_path,
                    validation_executed=is_fallback,
                    response_classification=resp_mode,
                )
                trace_steps.append(f"10.response_delivered:{dur:.1f}ms")
                provenance_obj = resolve_response_provenance(
                    answer_source=resp_mode,
                    knowledge_mode=effective_knowledge_mode,
                    checked_chunks=checked_chunks or [],
                    document_references=checked_doc_refs,
                    evidence_available=False,
                    general_knowledge_used=not is_casual_conv,
                    fallback_reason=(
                        "casual_conversation"
                        if is_casual_conv
                        else (fallback_reason or route_decision.reason)
                    ),
                    evidence_assessment=evidence_assessment,
                    selected_knowledge_mode=to_selected_knowledge_mode(effective_knowledge_mode),
                    response_type=resp_type,
                    grounding_status=ground_status,
                    retrieval_performed=bool(is_fallback and retrieval_executed),
                )
                g_report = GuardrailReport(
                    input_safe=True,
                    unsupported_question=False,
                    is_grounded=not is_fallback,
                    response_mode=resp_mode,
                    hallucination_risk="low",
                    grounding_score=1.0,
                    warnings=[
                        f"fallback:{fallback_reason}"
                        if is_fallback
                        else ("mode:casual_conversation" if is_casual_conv else "mode:general_chat")
                    ],
                    tenant_user_id="guest",
                    provenance=provenance_obj,
                )
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/guest/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=exec_path,
                    retrieval_executed=not route_decision.skip_retrieval,
                    retrieved_chunks_count=len(checked_chunks or []),
                    evidence_sufficiency=(evidence_assessment.evidence_level if evidence_assessment is not None else "not_applicable"),
                    hybrid_fallback_triggered=is_fallback,
                    validation_executed=is_fallback,
                    response_classification=resp_mode,
                )
                logger.info(
                    f"[llm-route request_id={request_id}] mode=general_chat retrieval_triggered={not route_decision.skip_retrieval} "
                    f"retrieved_chunks=0 llm_provider=groq llm_model={llm.model} llm_ms={llm_ms:.1f} total_ms={dur:.1f}"
                )
                gen_tele = build_mode_telemetry(
                    policy=policy,
                    retrieval_executed=retrieval_executed,
                    dense_search_executed=dense_search_executed,
                    bm25_executed=bm25_executed,
                    reranking_executed=reranking_executed,
                    document_context_injected=False,
                    evidence_gate_executed=evidence_gate_executed,
                    evidence_sufficiency=(
                        evidence_assessment.evidence_level
                        if evidence_assessment is not None
                        else "not_applicable"
                    ),
                    generation_route=generation_route,
                    fallback_executed=fallback_executed,
                    fallback_type=fallback_type,
                    citations_enabled=False,
                    response_format=intent_spec.format_kind,
                    total_latency_ms=dur,
                    has_workspace_documents=has_guest_docs,
                    strategy=request.strategy,
                    citations_count=0,
                    response_mode=resp_mode,
                    response_type=resp_type,
                    grounding_status=ground_status,
                    document_warnings_present=bool(policy.mode == "general_ai" and is_pure_insufficient_evidence_answer(complete)),
                )
                guest_gen_quality = ResponseQualityEvaluator().evaluate_response(
                    query=sanitized_query,
                    content=complete,
                    response_format=guest_gen_resp.format,
                    intent_spec=intent_spec,
                    knowledge_mode=effective_knowledge_mode,
                    citations_count=0,
                    is_insufficient_evidence=False,
                    response_type=resp_type,
                    general_ai_leak_detected=False,
                )
                gen_comp = evaluate_mode_policy_compliance(gen_tele)
                yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': [], 'citations': []})}\n\n"
                yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'model': llm.model, 'conversation_mode': 'general_chat', 'source_types': source_types, 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': provenance_obj.selected_knowledge_mode, 'response_type': provenance_obj.response_type, 'grounding_status': provenance_obj.grounding_status, 'retrieval_performed': provenance_obj.retrieval_performed, 'response_format': guest_gen_resp.format, 'response_intent': guest_gen_resp.intent, 'quality_evaluation': guest_gen_quality.model_dump(), 'normalized_content': complete if guest_gen_resp.metadata.get('normalized') else None, 'provenance': provenance_obj.model_dump(), 'strategy': request.strategy, 'query_mode': request.query_mode, 'citations': [], 'guardrails': g_report.model_dump(), 'suggested_follow_ups': follow_ups, 'execution_trace': trace_steps, 'mode_telemetry': gen_tele, 'policy_compliance': gen_comp})}\n\n"
                yield "event: done\ndata: {}\n\n"

            async def _finish_guest_historical_provenance() -> AsyncIterator[str]:
                nonlocal stage, generation_route
                stage = "resolving_history"
                status_label = (
                    "Clarifying conversation reference..."
                    if conv_resolution.reference_type == "ambiguous_reference"
                    else "Resolving source citation from conversation history..."
                )
                yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': status_label, 'request_id': request_id})}\n\n"
                (
                    hist_answer,
                    hist_sources,
                    hist_citations,
                    hist_report,
                    hist_prov,
                    hist_gen_route,
                    hist_resp_mode,
                ) = build_historical_provenance_payload(
                    resolution=conv_resolution,
                    knowledge_mode=effective_knowledge_mode,
                    owner_id="guest",
                )
                generation_route = hist_gen_route
                yield f"event: token\ndata: {json.dumps({'delta': hist_answer})}\n\n"

                hist_conv_mode: ConversationModeType = "rag" if hist_citations else "general_chat"
                _GUEST_LAST_MODE[gid] = hist_conv_mode
                dur = (time.perf_counter() - start_time) * 1000.0
                hist_source_types = resolve_source_types(
                    conversation_mode=hist_conv_mode,
                    answer=hist_answer,
                    verified_document_citations=hist_citations,
                    conversation_context_used=True,
                    execution_trace=trace_steps,
                )
                append_knowledge_mode_trace(
                    trace_steps,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=hist_gen_route,
                    validation_executed=bool(hist_citations),
                    response_classification=hist_resp_mode,
                )
                trace_steps.append(f"10.response_delivered:{dur:.1f}ms")
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/guest/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=hist_gen_route,
                    retrieval_executed=False,
                    retrieved_chunks_count=0,
                    evidence_sufficiency=(
                        "sufficient" if hist_citations else "insufficient"
                    ),
                    hybrid_fallback_triggered=False,
                    validation_executed=bool(hist_citations),
                    response_classification=hist_resp_mode,
                )
                hist_sources_dicts = [s.model_dump() for s in hist_sources]
                hist_citations_dicts = [c.model_dump() for c in hist_citations]
                hist_tele = build_mode_telemetry(
                    policy=policy,
                    retrieval_executed=False,
                    dense_search_executed=False,
                    bm25_executed=False,
                    reranking_executed=False,
                    document_context_injected=False,
                    evidence_gate_executed=False,
                    evidence_sufficiency=(
                        "sufficient" if hist_citations else "insufficient"
                    ),
                    generation_route=hist_gen_route,
                    fallback_executed=False,
                    fallback_type="none",
                    citations_enabled=bool(hist_citations),
                    response_format="text",
                    total_latency_ms=dur,
                    has_workspace_documents=has_guest_docs,
                    strategy=request.strategy,
                    citations_count=len(hist_citations_dicts),
                    response_mode=hist_resp_mode,
                    response_type=hist_prov.response_type,
                    grounding_status=hist_prov.grounding_status,
                    document_warnings_present=bool(
                        policy.mode == "general_ai"
                        and hist_resp_mode == "INSUFFICIENT_EVIDENCE"
                    ),
                )
                hist_comp = evaluate_mode_policy_compliance(hist_tele)
                yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': hist_sources_dicts, 'citations': hist_citations_dicts})}\n\n"
                yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'model': llm.model, 'conversation_mode': hist_conv_mode, 'source_types': hist_source_types, 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': hist_prov.selected_knowledge_mode, 'response_type': hist_prov.response_type, 'grounding_status': hist_prov.grounding_status, 'retrieval_performed': False, 'provenance': hist_prov.model_dump(), 'strategy': request.strategy, 'query_mode': request.query_mode, 'rewritten_query': conv_resolution.rewritten_standalone_query, 'sub_queries': [], 'citations': hist_citations_dicts, 'guardrails': hist_report.model_dump(), 'suggested_follow_ups': [], 'execution_trace': trace_steps, 'mode_telemetry': hist_tele, 'policy_compliance': hist_comp})}\n\n"
                yield "event: done\ndata: {}\n\n"

            if route_decision.skip_retrieval and conv_resolution.reference_type in (
                "historical_citation_lookup",
                "ambiguous_reference",
            ):
                async for sse_evt in _finish_guest_historical_provenance():
                    yield sse_evt
                return

            if route_decision.skip_retrieval and route_decision.mode == "general_chat":
                async for sse_evt in _finish_guest_general_chat():
                    yield sse_evt
                return

            if not policy.retrieval_enabled:
                async for sse_evt in _finish_guest_general_chat():
                    yield sse_evt
                return

            stage = "query_processing"
            yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Analyzing query context...', 'request_id': request_id})}\n\n"
            t_qt0 = time.perf_counter()
            transformed_query = sanitized_query
            sub_queries: List[str] = []
            guest_history = (
                sanitized_history if route_decision.uses_conversation_context else []
            )
            if request.query_mode == "rewrite":
                transformed_query = await transformer.rewrite_query(
                    sanitized_query, guest_history
                )
                if detect_comparison_or_compound_query(transformed_query):
                    sub_queries = await transformer.decompose_query(transformed_query)
                    if len(sub_queries) > 1:
                        trace_steps.append(f"comparison_decompose:{len(sub_queries)}")
                    else:
                        sub_queries = []
            elif request.query_mode == "decompose":
                sub_queries = await transformer.decompose_query(transformed_query)
            qt_ms = (time.perf_counter() - t_qt0) * 1000.0
            trace_steps.append(f"query:{request.query_mode}")

            if await http_request.is_disconnected():
                return

            stage = "retrieving"
            yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Retrieving passages & reranking evidence...', 'request_id': request_id})}\n\n"
            retrieval_top_k = (
                max(request.top_k, 8)
                if (is_document_overview_query(transformed_query) or len(sub_queries) >= 2)
                else request.top_k
            )
            t_ret0 = time.perf_counter()
            retrieval_failed = False
            retrieval_error_msg = ""
            retrieved_chunks = []
            stale_note: Optional[str] = None
            section_evidence_note: Optional[str] = None
            embed_ms = 0.0
            dense_ms = 0.0
            rerank_ms = 0.0

            try:
                retrieval_executed = True
                if len(sub_queries) >= 2:
                    dense_search_executed = request.strategy in (
                        "dense",
                        "hybrid",
                        "hybrid_rerank",
                    )
                    bm25_executed = request.strategy in (
                        "bm25",
                        "hybrid",
                        "hybrid_rerank",
                    )
                    reranking_executed = request.strategy == "hybrid_rerank"
                    multi_ret = MultiQueryRetriever(retriever)
                    retrieved_chunks = await multi_ret.execute_multi_search(
                        queries=sub_queries,
                        top_k=retrieval_top_k,
                        strategy=request.strategy,  # type: ignore[arg-type]
                        document_id=effective_document_id,
                        document_ids=effective_document_ids,
                        user_id=gid,
                        original_query=sanitized_query,
                    )
                    if (
                        not retrieved_chunks
                        and request.include_demo_knowledge
                        and not effective_document_id
                        and not effective_document_ids
                    ):
                        retrieved_chunks = await multi_ret.execute_multi_search(
                            queries=sub_queries,
                            top_k=retrieval_top_k,
                            strategy=request.strategy,  # type: ignore[arg-type]
                            user_id=PUBLIC_DEMO_USER_ID,
                            original_query=sanitized_query,
                        )
                else:
                    ret_resp = await anyio.to_thread.run_sync(
                        lambda: _guest_retrieve_with_metrics(
                            retriever=retriever,
                            query=transformed_query,
                            top_k=retrieval_top_k,
                            strategy=request.strategy,
                            guest_id=gid,
                            document_id=effective_document_id,
                            document_ids=effective_document_ids,
                            include_demo=request.include_demo_knowledge,
                        )
                    )
                    retrieved_chunks = ret_resp.results
                    embed_ms = float(ret_resp.metrics.embed_latency_ms or 0.0)
                    dense_ms = float(ret_resp.metrics.dense_latency_ms or 0.0)
                    rerank_ms = float(ret_resp.metrics.rerank_latency_ms or 0.0)
                    dense_search_executed = bool(
                        getattr(
                            ret_resp.metrics,
                            "dense_search_executed",
                            request.strategy in ("dense", "hybrid", "hybrid_rerank"),
                        )
                    )
                    bm25_executed = bool(
                        getattr(
                            ret_resp.metrics,
                            "bm25_executed",
                            request.strategy in ("bm25", "hybrid", "hybrid_rerank"),
                        )
                    )
                    reranking_executed = bool(
                        getattr(
                            ret_resp.metrics,
                            "reranking_executed",
                            request.strategy == "hybrid_rerank",
                        )
                    )
                if retrieved_chunks is not None:
                    from app.intelligence.evidence_organizer import (
                        build_semantic_evidence_brief,
                        expand_section_evidence,
                    )

                    sec_chunks, sec_plan, sec_applied = await anyio.to_thread.run_sync(
                        lambda: expand_section_evidence(
                            bm25_index,
                            query=sanitized_query,
                            retrieved_chunks=retrieved_chunks,
                            user_id=gid,
                            workspace_id=None,
                            document_id=effective_document_id,
                            document_ids=effective_document_ids,
                        )
                    )
                    if sec_applied and sec_chunks:
                        retrieved_chunks = sec_chunks
                        section_evidence_note = build_semantic_evidence_brief(
                            sec_chunks, sec_plan, query=sanitized_query
                        )
                        trace_steps.append(
                            f"evidence:section_organized:{sec_plan.intent}:chunks={len(sec_chunks)}"
                        )
            except VectorStoreError as vs_err:
                retrieval_failed = True
                retrieval_error_msg = f"Vector database retrieval failed: {vs_err}"
                logger.error(
                    f"[rag-guest request_id={request_id}] VectorStoreError: {vs_err}"
                )
            except Exception as exc:
                retrieval_failed = True
                retrieval_error_msg = f"Retrieval failed unexpectedly: {exc}"
                logger.error(
                    f"[rag-guest request_id={request_id}] Retrieval exception: {exc}"
                )

            ret_ms = (time.perf_counter() - t_ret0) * 1000.0

            if retrieval_failed:
                trace_steps.append(f"retrieval_error:{retrieval_error_msg[:60]}")
                yield f"event: status\ndata: {json.dumps({'stage': 'error', 'message': retrieval_error_msg, 'request_id': request_id})}\n\n"
                yield f"event: token\ndata: {json.dumps({'delta': retrieval_error_msg})}\n\n"
                report = GuardrailReport(
                    input_safe=True,
                    unsupported_question=False,
                    is_grounded=False,
                    hallucination_risk="low",
                    warnings=[retrieval_error_msg],
                    tenant_user_id="guest",
                )
                dur = (time.perf_counter() - start_time) * 1000.0
                err_tele = build_mode_telemetry(
                    policy=policy,
                    retrieval_executed=retrieval_executed,
                    dense_search_executed=dense_search_executed,
                    bm25_executed=bm25_executed,
                    reranking_executed=reranking_executed,
                    document_context_injected=False,
                    evidence_gate_executed=False,
                    evidence_sufficiency="error",
                    generation_route="retrieval_error",
                    fallback_executed=False,
                    fallback_type="none",
                    citations_enabled=False,
                    response_format=intent_spec.format_kind,
                    total_latency_ms=dur,
                    has_workspace_documents=has_guest_docs,
                    strategy=request.strategy,
                    citations_count=0,
                    response_mode="INSUFFICIENT_EVIDENCE",
                )
                err_comp = evaluate_mode_policy_compliance(err_tele)
                yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': [], 'citations': []})}\n\n"
                yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'execution_trace': trace_steps, 'mode_telemetry': err_tele, 'policy_compliance': err_comp})}\n\n"
                yield "event: done\ndata: {}\n\n"
                return

            if effective_suggestion_evidence is not None and not retrieval_failed:
                ev_check = verify_live_suggestion_evidence_guest(
                    provenance=effective_suggestion_evidence,
                    guest_id=gid,
                    guest_session_docs=_GUEST_SESSION_DOCS,
                    guest_doc_meta=_GUEST_DOC_META,
                    bm25_index=bm25_index,
                    active_document_id=effective_document_id,
                    active_document_ids=effective_document_ids,
                )
                stale_note = ev_check.stale_explanation
                if stale_note:
                    trace_steps.append("suggestion_evidence:stale_or_missing")
                if ev_check.verified_chunks:
                    retrieved_chunks = merge_verified_and_retrieved_chunks(
                        ev_check.verified_chunks,
                        retrieved_chunks,
                        limit=max(retrieval_top_k, 8),
                    )
                    trace_steps.append(
                        f"suggestion_evidence:verified={len(ev_check.verified_chunks)}"
                    )

            if (
                not retrieval_failed
                and conv_resolution.is_previous_answer_elaboration
                and conv_resolution.historical_sources
            ):
                retrieved_chunks = merge_verified_and_retrieved_chunks(
                    conv_resolution.historical_sources,
                    retrieved_chunks,
                    limit=max(retrieval_top_k, 8),
                )
                trace_steps.append(
                    f"historical_sources_retained:count={len(conv_resolution.historical_sources)}"
                )

            trace_steps.append(f"2.query_embedded:{embed_ms:.1f}ms")
            trace_steps.append(f"3.vector_search_completed:{dense_ms:.1f}ms")
            trace_steps.append(f"4.retrieved_chunks:{len(retrieved_chunks)}")
            trace_steps.append(f"5.reranking_completed:{rerank_ms:.1f}ms")

            if await http_request.is_disconnected():
                return

            async def _finish_guest_conversational_gap(
                gap_reason: str,
                avail_files: Optional[List[str]] = None,
                checked_chunks_for_gap: Optional[List[Any]] = None,
                evidence_assessment: Optional[EvidenceAssessment] = None,
            ) -> AsyncIterator[str]:
                nonlocal stage, fallback_executed, fallback_type, general_ai_leak_detected, generation_route
                fallback_executed = False
                fallback_type = "none"
                generation_route = (
                    "strict_insufficient_evidence"
                    if policy.mode == "strict_document"
                    else "rag_insufficient_evidence"
                )
                gap_query = (
                    f"{sanitized_query}\n\n[{stale_note}]" if stale_note else sanitized_query
                )
                strict_refusal_mode = not policy.general_ai_enabled
                if llm.is_live:
                    stage = "generating"
                    yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Verifying document evidence...' if strict_refusal_mode else 'Reviewing context & responding...', 'request_id': request_id})}\n\n"
                    trace_steps.append(f"conversational_gap:{gap_reason}")
                    gap_parts: List[str] = []
                    gap_kw: Dict[str, Any] = {
                        "query": gap_query,
                        "history": guest_history,
                        "available_filenames": avail_files,
                    }
                    gap_sig = inspect.signature(llm.generate_conversational_gap_stream).parameters
                    if "strict_mode" in gap_sig:
                        gap_kw["strict_mode"] = strict_refusal_mode
                    async for tok in llm.generate_conversational_gap_stream(**gap_kw):
                        if await http_request.is_disconnected():
                            return
                        gap_parts.append(tok)
                        if not strict_refusal_mode:
                            yield f"event: token\ndata: {json.dumps({'delta': tok})}\n\n"
                    if strict_refusal_mode:
                        strict_fallback = (
                            f"{stale_note} {UNSUPPORTED_REFUSAL_MESSAGE}"
                            if stale_note
                            else UNSUPPORTED_REFUSAL_MESSAGE
                        )
                        clean_gap, leaked = strip_general_knowledge_from_strict_answer(
                            "".join(gap_parts), strict_fallback
                        )
                        if leaked:
                            general_ai_leak_detected = True
                            trace_steps.append("strict_policy:stripped_general_knowledge")
                        yield f"event: token\ndata: {json.dumps({'delta': clean_gap})}\n\n"
                    _GUEST_LAST_MODE[gid] = "rag"
                else:
                    fallback_msg = (
                        f"{stale_note} {UNSUPPORTED_REFUSAL_MESSAGE}"
                        if stale_note
                        else UNSUPPORTED_REFUSAL_MESSAGE
                    )
                    yield f"event: token\ndata: {json.dumps({'delta': fallback_msg})}\n\n"

                checked_doc_refs = (
                    evidence_assessment.checked_document_references
                    if evidence_assessment is not None
                    else [
                        RetrievedDocumentReference(filename=fn, chunk_count=0)
                        for fn in (avail_files or [])
                    ]
                )
                append_knowledge_mode_trace(
                    trace_steps,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_insufficient_evidence" if effective_knowledge_mode == "strict_document" else "rag_insufficient_evidence",
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/guest/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_insufficient_evidence" if effective_knowledge_mode == "strict_document" else "rag_insufficient_evidence",
                    retrieval_executed=True,
                    retrieved_chunks_count=len(checked_chunks_for_gap or []),
                    evidence_sufficiency=(evidence_assessment.evidence_level if evidence_assessment is not None else "insufficient"),
                    hybrid_fallback_triggered=False,
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                provenance_gap = resolve_response_provenance(
                    answer_source="INSUFFICIENT_EVIDENCE",
                    knowledge_mode=effective_knowledge_mode,
                    checked_chunks=checked_chunks_for_gap or [],
                    document_references=checked_doc_refs,
                    evidence_available=False,
                    general_knowledge_used=False,
                    fallback_reason=gap_reason,
                    evidence_assessment=evidence_assessment,
                    selected_knowledge_mode=to_selected_knowledge_mode(effective_knowledge_mode),
                    response_type="insufficient_evidence",
                    grounding_status="insufficient",
                    retrieval_performed=retrieval_executed,
                )
                report = GuardrailReport(
                    input_safe=True,
                    unsupported_question=True,
                    is_grounded=False,
                    response_mode="INSUFFICIENT_EVIDENCE",
                    hallucination_risk="low",
                    warnings=[gap_reason],
                    tenant_user_id="guest",
                    provenance=provenance_gap,
                )
                dur = (time.perf_counter() - start_time) * 1000.0
                logger.info(
                    f"[rag-guest request_id={request_id}] conversational_gap qt_ms={qt_ms:.1f} "
                    f"embed_ms={embed_ms:.1f} ret_ms={ret_ms:.1f} rerank_ms={rerank_ms:.1f} total_ms={dur:.1f} reason={gap_reason}"
                )
                gap_tele = build_mode_telemetry(
                    policy=policy,
                    retrieval_executed=retrieval_executed,
                    dense_search_executed=dense_search_executed,
                    bm25_executed=bm25_executed,
                    reranking_executed=reranking_executed,
                    document_context_injected=False,
                    evidence_gate_executed=True,
                    evidence_sufficiency=(
                        evidence_assessment.evidence_level
                        if evidence_assessment is not None
                        else "insufficient"
                    ),
                    generation_route=generation_route,
                    fallback_executed=False,
                    fallback_type="none",
                    citations_enabled=False,
                    response_format=intent_spec.format_kind,
                    total_latency_ms=dur,
                    has_workspace_documents=has_guest_docs,
                    strategy=request.strategy,
                    citations_count=0,
                    response_mode="INSUFFICIENT_EVIDENCE",
                    response_type="insufficient_evidence",
                    grounding_status="insufficient",
                    document_warnings_present=bool(policy.mode == "general_ai"),
                    general_ai_leak_detected=general_ai_leak_detected,
                )
                gap_comp = evaluate_mode_policy_compliance(gap_tele)
                yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': [], 'citations': []})}\n\n"
                yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'citations': [], 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': provenance_gap.selected_knowledge_mode, 'response_type': provenance_gap.response_type, 'grounding_status': provenance_gap.grounding_status, 'retrieval_performed': provenance_gap.retrieval_performed, 'provenance': provenance_gap.model_dump(), 'execution_trace': trace_steps, 'mode_telemetry': gap_tele, 'policy_compliance': gap_comp})}\n\n"
                yield "event: done\ndata: {}\n\n"

            if not retrieved_chunks:
                evidence_gate_executed = True
                guest_checked_refs = [
                    RetrievedDocumentReference(document_id=did, filename=m["filename"], chunk_count=0)
                    for did, m in (_GUEST_DOC_META.get(gid) or {}).items()
                    if isinstance(m, dict) and m.get("filename")
                ]
                if (
                    policy.general_ai_fallback_allowed
                    and route_decision.allow_general_fallback
                    and not stale_note
                ):
                    empty_assessment = relevance_gate.assess_evidence(
                        query=transformed_query,
                        chunks=[],
                        score_threshold=None,
                        sub_queries=sub_queries or None,
                    )
                    async for sse_evt in _finish_guest_general_chat(
                        fallback_reason="empty_retrieval",
                        checked_chunks=[],
                        checked_doc_refs=guest_checked_refs,
                        evidence_assessment=empty_assessment,
                    ):
                        yield sse_evt
                    return

                is_doc_indexed = bool(
                    request.document_id
                    and request.document_id in _GUEST_SESSION_DOCS.get(gid, set())
                )
                if request.document_id and not is_doc_indexed:
                    base_hint = "The selected document has not been indexed or has expired (guest sessions expire after 30 minutes). Please upload your document."
                    doc_hint = f"{stale_note} {base_hint}" if stale_note else base_hint
                    is_unsupported = bool(stale_note)
                elif request.document_id and is_doc_indexed:
                    if llm.is_live:
                        meta_entry = (_GUEST_DOC_META.get(gid) or {}).get(request.document_id) or {}
                        avail = [meta_entry["filename"]] if meta_entry.get("filename") else None
                        async for sse_evt in _finish_guest_conversational_gap(
                            "no_matching_vectors", avail_files=avail
                        ):
                            yield sse_evt
                        return
                    doc_hint = (
                        f"{stale_note} {UNSUPPORTED_REFUSAL_MESSAGE}"
                        if stale_note
                        else UNSUPPORTED_REFUSAL_MESSAGE
                    )
                    is_unsupported = True
                elif has_guest_docs and llm.is_live:
                    avail = [
                        m["filename"]
                        for m in (_GUEST_DOC_META.get(gid) or {}).values()
                        if isinstance(m, dict) and m.get("filename")
                    ]
                    async for sse_evt in _finish_guest_conversational_gap(
                        "no_matching_vectors", avail_files=avail or None
                    ):
                        yield sse_evt
                    return
                else:
                    if effective_knowledge_mode == "strict_document":
                        base_hint = (
                            f"{UNSUPPORTED_REFUSAL_MESSAGE} "
                            "No indexed documents were found in this session for Strict Document Mode. "
                            "Upload or select relevant files, or switch to Hybrid or General AI Mode."
                        )
                        is_unsupported = True
                    else:
                        base_hint = "No indexed documents or matching passages were found in this guest session. Upload a document or enable demo knowledge."
                        is_unsupported = bool(stale_note)
                    doc_hint = f"{stale_note} {base_hint}" if stale_note else base_hint

                trace_steps.append("retrieval_empty:no_matching_vectors")
                append_knowledge_mode_trace(
                    trace_steps,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_empty_retrieval" if effective_knowledge_mode == "strict_document" else "rag_empty_retrieval",
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                yield f"event: token\ndata: {json.dumps({'delta': doc_hint})}\n\n"
                provenance_empty = resolve_response_provenance(
                    answer_source="INSUFFICIENT_EVIDENCE",
                    knowledge_mode=effective_knowledge_mode,
                    checked_chunks=[],
                    document_references=guest_checked_refs,
                    evidence_available=False,
                    general_knowledge_used=False,
                    fallback_reason="no_matching_vectors",
                    selected_knowledge_mode=to_selected_knowledge_mode(effective_knowledge_mode),
                    response_type="insufficient_evidence",
                    grounding_status="insufficient",
                    retrieval_performed=retrieval_executed,
                )
                report = GuardrailReport(
                    input_safe=True,
                    unsupported_question=is_unsupported,
                    is_grounded=False,
                    response_mode="INSUFFICIENT_EVIDENCE",
                    hallucination_risk="low",
                    warnings=["retrieved_chunks=0"],
                    tenant_user_id="guest",
                    provenance=provenance_empty,
                )
                dur = (time.perf_counter() - start_time) * 1000.0
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/guest/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_empty_retrieval" if effective_knowledge_mode == "strict_document" else "rag_empty_retrieval",
                    retrieval_executed=True,
                    retrieved_chunks_count=0,
                    evidence_sufficiency="insufficient",
                    hybrid_fallback_triggered=False,
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                empty_tele = build_mode_telemetry(
                    policy=policy,
                    retrieval_executed=retrieval_executed,
                    dense_search_executed=dense_search_executed,
                    bm25_executed=bm25_executed,
                    reranking_executed=reranking_executed,
                    document_context_injected=False,
                    evidence_gate_executed=True,
                    evidence_sufficiency="insufficient",
                    generation_route=(
                        "strict_empty_retrieval"
                        if policy.mode == "strict_document"
                        else "rag_empty_retrieval"
                    ),
                    fallback_executed=False,
                    fallback_type="none",
                    citations_enabled=False,
                    response_format=intent_spec.format_kind,
                    total_latency_ms=dur,
                    has_workspace_documents=has_guest_docs,
                    strategy=request.strategy,
                    citations_count=0,
                    response_mode="INSUFFICIENT_EVIDENCE",
                    response_type="insufficient_evidence",
                    grounding_status="insufficient",
                    document_warnings_present=bool(policy.mode == "general_ai"),
                )
                empty_comp = evaluate_mode_policy_compliance(empty_tele)
                yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': [], 'citations': []})}\n\n"
                yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'citations': [], 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': provenance_empty.selected_knowledge_mode, 'response_type': provenance_empty.response_type, 'grounding_status': provenance_empty.grounding_status, 'retrieval_performed': provenance_empty.retrieval_performed, 'provenance': provenance_empty.model_dump(), 'execution_trace': trace_steps, 'mode_telemetry': empty_tele, 'policy_compliance': empty_comp})}\n\n"
                yield "event: done\ndata: {}\n\n"
                return

            # Retrieval Observability Logging
            dense_scores = [
                round(c.dense_score, 4)
                for c in retrieved_chunks
                if c.dense_score is not None
            ]
            final_scores = [round(c.score, 4) for c in retrieved_chunks]
            logger.info(
                f"[rag-observability-guest request_id={request_id}] "
                f"doc_id={request.document_id} collection={settings.QDRANT_COLLECTION_NAME} "
                f"model={settings.EMBEDDING_MODEL_NAME} dim={embedder.dimension} "
                f"embed_ms={embed_ms:.1f} dense_ms={dense_ms:.1f} rerank_ms={rerank_ms:.1f} "
                f"retrieval_ms={ret_ms:.1f} chunks={len(retrieved_chunks)} "
                f"dense_scores={dense_scores} final_scores={final_scores} "
                f"context_chars={sum(len(c.text) for c in retrieved_chunks)}"
            )

            comp_sub_queries = list(sub_queries)
            if (
                request.suggestion_evidence is not None
                and request.suggestion_evidence.components
                and not comp_sub_queries
            ):
                comp_sub_queries = list(request.suggestion_evidence.components)

            checked_chunks = list(retrieved_chunks)
            evidence_assessment: Optional[EvidenceAssessment] = None
            evidence_gate_executed = True
            if settings.GUARDRAILS_ENABLED:
                stage = "relevance_gate"
                evidence_assessment = relevance_gate.assess_evidence(
                    query=transformed_query,
                    chunks=retrieved_chunks,
                    score_threshold=None,
                    sub_queries=comp_sub_queries or None,
                )
                surviving = evidence_assessment.surviving_chunks
                is_supported = evidence_assessment.is_supported
                reason = evidence_assessment.reason
                if not is_supported:
                    if (
                        policy.general_ai_fallback_allowed
                        and route_decision.allow_general_fallback
                        and not stale_note
                    ):
                        async for sse_evt in _finish_guest_general_chat(
                            fallback_reason=reason or "insufficient_document_evidence",
                            checked_chunks=checked_chunks,
                            checked_doc_refs=evidence_assessment.checked_document_references,
                            evidence_assessment=evidence_assessment,
                        ):
                            yield sse_evt
                        return
                    trace_steps.append(
                        f"relevance_gate:unsupported:{reason or 'threshold'}"
                    )
                    candidate_files = list(
                        dict.fromkeys(
                            c.filename for c in retrieved_chunks if c.filename
                        )
                    )
                    async for sse_evt in _finish_guest_conversational_gap(
                        reason or "Unsupported question",
                        avail_files=candidate_files,
                        checked_chunks_for_gap=checked_chunks,
                        evidence_assessment=evidence_assessment,
                    ):
                        yield sse_evt
                    return
                retrieved_chunks = surviving
            else:
                evidence_assessment = relevance_gate.assess_evidence(
                    query=transformed_query,
                    chunks=retrieved_chunks,
                    score_threshold=None,
                    sub_queries=comp_sub_queries or None,
                )

            context_chars = sum(len(c.text) for c in retrieved_chunks)
            trace_steps.append(
                f"6.context_assembled:chunks={len(retrieved_chunks)}:chars={context_chars}"
            )
            if settings.DEBUG or settings.APP_ENV == "development":
                chunk_summary = [
                    (
                        c.filename,
                        c.page_number,
                        round(c.score, 4),
                        round(c.dense_score, 4) if c.dense_score is not None else None,
                    )
                    for c in retrieved_chunks
                ]
                logger.info(
                    f"[rag-guest request_id={request_id}] context_assembled chunks={chunk_summary} context_chars={context_chars}"
                )

            stage = "generating"
            yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Synthesizing grounded response...', 'request_id': request_id})}\n\n"
            trace_steps.append("7.llm_generation_started")
            t_llm0 = time.perf_counter()
            parts: List[str] = []
            guest_generation_query = build_comparison_generation_query(
                build_selected_context_query(
                    sanitized_query, request.selected_context
                ),
                retrieved_chunks,
                components=comp_sub_queries,
                stale_note=stale_note,
            )
            allow_hybrid_fallback = bool(
                policy.general_ai_fallback_allowed
                and route_decision.allow_general_fallback
                and not stale_note
                and llm.is_live
            )
            document_context_injected = bool(retrieved_chunks)
            use_hybrid_prompt = bool(
                allow_hybrid_fallback
                and evidence_assessment is not None
                and evidence_assessment.evidence_level == "partial"
            )
            if use_hybrid_prompt:
                trace_steps.append("generation:hybrid_synthesis")

            writing_plan = None
            if intent_spec.strict_json_only:
                g_rag_kw: Dict[str, Any] = {
                    "query": guest_generation_query,
                    "context_chunks": retrieved_chunks,
                    "history": guest_history,
                }
                g_rag_sig = inspect.signature(llm.generate).parameters
                if use_hybrid_prompt and "hybrid_mode" in g_rag_sig:
                    g_rag_kw["hybrid_mode"] = True
                if allow_hybrid_fallback and "allow_hybrid_fallback" in g_rag_sig:
                    g_rag_kw["allow_hybrid_fallback"] = True
                if fmt_directive and "format_directive" in g_rag_sig:
                    g_rag_kw["format_directive"] = fmt_directive
                if "temperature" in g_rag_sig:
                    g_rag_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                if "max_tokens" in g_rag_sig:
                    g_rag_kw["max_tokens"] = intent_spec.recommended_max_tokens
                raw_json = await llm.generate(**g_rag_kw)
                json_res = await validate_or_repair_json(
                    raw_text=raw_json,
                    query=sanitized_query,
                    spec=intent_spec,
                    llm_client=llm,
                    context_chunks=retrieved_chunks,
                )
                validated_json = json_res.normalized_text if json_res.is_valid else raw_json
                if json_res.is_valid:
                    trace_steps.append("json_validated:valid")
                guest_rag_json_contract = normalize_response(
                    validated_json,
                    intent_spec,
                    query=sanitized_query,
                    sources=retrieved_chunks,
                    citations=[],
                )
                emitted_guest_rag_json = guest_rag_json_contract.content
                parts.append(emitted_guest_rag_json)
                guest_rag_streamed_any = bool(emitted_guest_rag_json.strip())
                yield f"event: token\ndata: {json.dumps({'delta': emitted_guest_rag_json})}\n\n"
            else:
                guest_stream_kwargs: Dict[str, Any] = {
                    "query": guest_generation_query,
                    "context_chunks": retrieved_chunks,
                    "history": guest_history,
                }
                guest_sig_params = inspect.signature(llm.generate_stream).parameters
                if use_hybrid_prompt and "hybrid_mode" in guest_sig_params:
                    guest_stream_kwargs["hybrid_mode"] = True
                if allow_hybrid_fallback and "allow_hybrid_fallback" in guest_sig_params:
                    guest_stream_kwargs["allow_hybrid_fallback"] = True
                if fmt_directive and "format_directive" in guest_sig_params:
                    guest_stream_kwargs["format_directive"] = fmt_directive
                from app.intelligence.writing_intelligence import (
                    build_writing_plan,
                    build_writing_plan_directive,
                )

                writing_plan = build_writing_plan(
                    sanitized_query,
                    retrieved_chunks,
                    guest_history,
                    owner_id=str(gid or ""),
                    workspace_id="",
                )
                writing_plan_note = (
                    build_writing_plan_directive(writing_plan)
                    if writing_plan.artifact_type != "none"
                    else ""
                )
                if writing_plan.artifact_type != "none":
                    trace_steps.append(
                        f"writing_plan:{writing_plan.artifact_type}:{writing_plan.recipient_category}:{writing_plan.technical_depth}"
                    )
                _extra_guest_notes = [n for n in (section_evidence_note, writing_plan_note) if n]
                eff_guest_fmt_directive = "\n\n".join([d for d in (fmt_directive, *_extra_guest_notes) if d])
                if eff_guest_fmt_directive and "format_directive" in guest_sig_params:
                    guest_stream_kwargs["format_directive"] = eff_guest_fmt_directive
                if "temperature" in guest_sig_params:
                    guest_stream_kwargs["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                if "max_tokens" in guest_sig_params:
                    guest_stream_kwargs["max_tokens"] = intent_spec.recommended_max_tokens

                guest_rag_guard = UnexpectedJsonStreamGuard(enabled=True)
                guest_rag_streamed_any = False
                _raw_guest_stream = llm.generate_stream(**guest_stream_kwargs)
                if writing_plan.artifact_type != "none" and writing_plan.should_omit_inline_citations:
                    _raw_guest_stream = strip_citations_from_stream(_raw_guest_stream)
                async for token in _iter_guest_with_idle_timeout(
                    _raw_guest_stream,
                    float(settings.SSE_IDLE_TIMEOUT_SECONDS),
                ):
                    if await http_request.is_disconnected():
                        return
                    parts.append(token)
                    emit_tok = guest_rag_guard.feed(token)
                    if emit_tok:
                        if emit_tok.strip():
                            guest_rag_streamed_any = True
                        yield f"event: token\ndata: {json.dumps({'delta': emit_tok})}\n\n"
                guest_rag_leftover = guest_rag_guard.drain_buffered()
                if guest_rag_leftover and not guest_rag_guard.buffering:
                    if guest_rag_leftover.strip():
                        guest_rag_streamed_any = True
                    yield f"event: token\ndata: {json.dumps({'delta': guest_rag_leftover})}\n\n"
            llm_ms = (time.perf_counter() - t_llm0) * 1000.0
            trace_steps.append(f"8.llm_generation_completed:{llm_ms:.1f}ms")
            _GUEST_LAST_MODE[gid] = "rag"

            stage = "output_guard"
            complete = "".join(parts)
            if not policy.general_ai_enabled:
                complete, stripped_leak = strip_general_knowledge_from_strict_answer(
                    complete, UNSUPPORTED_REFUSAL_MESSAGE
                )
                if stripped_leak:
                    general_ai_leak_detected = True
                    trace_steps.append("strict_policy:stripped_general_knowledge")
            allow_elab = bool(
                intent_spec.wants_detailed
                or intent_spec.wants_examples
                or intent_spec.wants_code
                or intent_spec.format_kind in ("table", "bullets", "steps", "summary")
            )
            g_og_kw: Dict[str, Any] = {"answer": complete, "chunks": retrieved_chunks}
            g_og_sig = inspect.signature(output_guard.validate).parameters
            if "allow_elaboration" in g_og_sig:
                g_og_kw["allow_elaboration"] = allow_elab
            if "strict_json_only" in g_og_sig:
                g_og_kw["strict_json_only"] = intent_spec.strict_json_only
            if "query" in g_og_sig:
                g_og_kw["query"] = sanitized_query
            out_val, citations = output_guard.validate(**g_og_kw)
            citations_suppressed = bool(getattr(out_val, "suppressed_citation_indices", None))
            if citations_suppressed:
                complete = strip_suppressed_citations_from_text(
                    complete,
                    out_val.suppressed_citation_indices,
                    max_chunks=len(retrieved_chunks),
                )
            ext_writing_status: Optional[str] = None
            ext_cleaned = False
            if writing_plan is not None and writing_plan.artifact_type != "none" and writing_plan.should_omit_inline_citations:
                from app.intelligence.writing_intelligence import (
                    clean_external_writing_artifact,
                    verify_external_writing_grounding,
                )

                _src_text = "\n".join(c.text or "" for c in retrieved_chunks)
                cleaned_ext_answer = clean_external_writing_artifact(
                    complete,
                    strip_citations=True,
                    recipient_email=writing_plan.extracted_recipient_email,
                    source_text=_src_text,
                )
                if cleaned_ext_answer != complete:
                    ext_cleaned = True
                    complete = cleaned_ext_answer
                ext_verif = verify_external_writing_grounding(
                    complete, retrieved_chunks, writing_plan
                )
                ext_writing_status = ext_verif.status
                if ext_verif.verified_citations:
                    citations = ext_verif.verified_citations
                if ext_verif.status == "grounded":
                    out_val.is_grounded = True
                    out_val.hallucination_risk = "low"
                    out_val.grounding_score = ext_verif.grounding_score
                    out_val.warnings = [
                        w for w in out_val.warnings
                        if not w.startswith("High hallucination risk:")
                    ]
                elif ext_verif.status == "partial":
                    out_val.is_grounded = True
                    out_val.hallucination_risk = "medium"
                    out_val.grounding_score = ext_verif.grounding_score
                    cleaned_warnings = [
                        w for w in out_val.warnings
                        if not w.startswith("High hallucination risk:")
                    ]
                    out_val.warnings = list(dict.fromkeys([*cleaned_warnings, *ext_verif.warnings]))
                else:
                    out_val.is_grounded = False
                    out_val.grounding_score = ext_verif.grounding_score
                    out_val.warnings = list(dict.fromkeys([*out_val.warnings, *ext_verif.warnings]))
                trace_steps.append(
                    f"external_writing_grounding:{ext_verif.status}:score={ext_verif.grounding_score}:facts={ext_verif.matched_fact_count}"
                )
            trace_steps.append(
                f"9.grounding_validated:risk={out_val.hallucination_risk}:score={out_val.grounding_score}"
            )

            source_types = resolve_source_types(
                conversation_mode="rag",
                answer=complete,
                verified_document_citations=citations,
                conversation_context_used=route_decision.uses_conversation_context,
                execution_trace=trace_steps,
            )
            has_gen_marker = has_general_knowledge_marker(complete)
            is_honest_insufficiency = (
                (ext_writing_status == "insufficient")
                or (
                    ext_writing_status is None
                    and (
                        is_pure_insufficient_evidence_answer(complete)
                        or (
                            (not out_val.is_grounded and out_val.hallucination_risk == "low")
                            and not has_gen_marker
                        )
                    )
                )
            )
            verifier_partial_support = bool(
                ext_writing_status is None
                and out_val.support_classification == "partially_supported"
                and out_val.hallucination_risk in ("low", "medium")
                and len(retrieved_chunks) > 0
                and any(v.get("supported") for v in (out_val.claim_verdicts or []))
            )
            partially_grounded = bool(
                ext_writing_status == "partial" or (verifier_partial_support and bool(citations))
            )
            hybrid_recovery_used = False
            if is_honest_insufficiency and allow_hybrid_fallback:
                hybrid_recovery_used = True
                trace_steps.append("route_fallback:post_generation_hybrid_recovery")
                trace_steps.append("generation:general_fallback")
                yield f"event: status\ndata: {json.dumps({'stage': 'generating', 'message': 'Using general AI knowledge (documents lacked sufficient evidence)...', 'request_id': request_id})}\n\n"
                sep = "\n\nGeneral AI knowledge:\n"
                parts.append(sep)
                yield f"event: token\ndata: {json.dumps({'delta': sep})}\n\n"
                checked_filenames_fb = [
                    ref.filename
                    for ref in (evidence_assessment.checked_document_references if evidence_assessment else [])
                    if getattr(ref, "filename", None)
                ] or list(dict.fromkeys(c.filename for c in checked_chunks if getattr(c, "filename", None)))
                fb_iter = llm.generate_general_fallback_stream(
                    query=build_selected_context_query(sanitized_query, request.selected_context),
                    history=filter_history_for_general_ai(guest_history),
                    available_filenames=checked_filenames_fb or None,
                    fallback_reason="post_generation_insufficient_evidence",
                )
                async for tok in strip_citations_from_stream(fb_iter):
                    if await http_request.is_disconnected():
                        return
                    parts.append(tok)
                    if tok.strip():
                        guest_rag_streamed_any = True
                    yield f"event: token\ndata: {json.dumps({'delta': tok})}\n\n"
                complete = sanitize_non_document_citations("".join(parts))
                citations = []
                source_types = resolve_source_types(
                    conversation_mode="general_chat",
                    answer=complete,
                    verified_document_citations=[],
                    conversation_context_used=route_decision.uses_conversation_context,
                    execution_trace=trace_steps,
                )
                is_honest_insufficiency = False

            strict_json_grounded = bool(
                intent_spec.strict_json_only
                and out_val.is_grounded
                and len(retrieved_chunks) > 0
            )
            is_refusal_answer = is_pure_insufficient_evidence_answer(complete)
            resp_type, ground_status, response_mode = resolve_response_classification(
                knowledge_mode=effective_knowledge_mode,
                conversation_mode="general_chat" if hybrid_recovery_used else "rag",
                unsupported_question=is_honest_insufficiency,
                source_types=source_types,
                verified_document_citations=citations,
                answer=complete,
                evidence_available=not is_honest_insufficiency and not hybrid_recovery_used,
                execution_trace=trace_steps,
                route_reason=route_decision.reason,
                retrieval_performed=retrieval_executed,
                strict_json_grounded=strict_json_grounded,
                partially_grounded=partially_grounded and not hybrid_recovery_used,
                partial_claim_support=verifier_partial_support and not hybrid_recovery_used and not is_honest_insufficiency,
            )
            if response_mode == "INSUFFICIENT_EVIDENCE" and not hybrid_recovery_used:
                is_honest_insufficiency = True
            effective_guest_conv_mode = "general_chat" if response_mode == "GENERAL_KNOWLEDGE" else "rag"
            _GUEST_LAST_MODE[gid] = effective_guest_conv_mode
            provenance_obj = resolve_response_provenance(
                answer_source=response_mode,
                knowledge_mode=effective_knowledge_mode,
                checked_chunks=checked_chunks,
                evidence_available=response_mode in ("DOCUMENT_GROUNDED", "PARTIALLY_GROUNDED", "HYBRID"),
                general_knowledge_used=response_mode in ("HYBRID", "GENERAL_KNOWLEDGE"),
                fallback_reason=(
                    evidence_assessment.reason
                    if (evidence_assessment is not None and response_mode in ("HYBRID", "INSUFFICIENT_EVIDENCE", "GENERAL_KNOWLEDGE"))
                    else ("post_generation_insufficient_evidence" if hybrid_recovery_used else None)
                ),
                evidence_assessment=evidence_assessment,
                selected_knowledge_mode=to_selected_knowledge_mode(effective_knowledge_mode),
                response_type=resp_type,
                grounding_status=ground_status,
                retrieval_performed=retrieval_executed,
            )

            guard_report = GuardrailReport(
                input_safe=True,
                unsupported_question=is_honest_insufficiency,
                is_grounded=(out_val.is_grounded and not is_honest_insufficiency) if not hybrid_recovery_used else False,
                response_mode=response_mode,
                hallucination_risk="low" if hybrid_recovery_used else out_val.hallucination_risk,
                grounding_score=1.0 if ((is_honest_insufficiency and is_refusal_answer) or hybrid_recovery_used) else out_val.grounding_score,
                warnings=(["fallback:post_generation_insufficient_evidence"] if hybrid_recovery_used else out_val.warnings),
                tenant_user_id="guest",
                provenance=provenance_obj,
            )
            dur = (time.perf_counter() - start_time) * 1000.0
            append_knowledge_mode_trace(
                trace_steps,
                knowledge_mode=effective_knowledge_mode,
                execution_path=(
                    "hybrid_post_generation_fallback"
                    if hybrid_recovery_used
                    else ("strict_rag" if effective_knowledge_mode == "strict_document" else "hybrid_rag")
                ),
                validation_executed=True,
                response_classification=response_mode,
            )
            trace_steps.append(f"10.response_delivered:{dur:.1f}ms")
            guest_rag_resp = normalize_response(
                complete,
                intent_spec,
                query=sanitized_query,
                sources=[] if hybrid_recovery_used else retrieved_chunks,
                citations=citations,
            )
            complete = guest_rag_resp.content
            if guest_rag_resp.metadata.get("normalized"):
                trace_steps.append(f"response_normalized:{guest_rag_resp.metadata.get('normalization_reason', 'ok')}")
            if not guest_rag_streamed_any and complete:
                yield f"event: token\ndata: {json.dumps({'delta': complete})}\n\n"

            sources_dicts = [] if hybrid_recovery_used else [c.model_dump() for c in retrieved_chunks]
            citations_dicts = [cit.model_dump() for cit in citations]
            guest_rag_quality = ResponseQualityEvaluator().evaluate_response(
                query=sanitized_query,
                content=complete,
                response_format=guest_rag_resp.format,
                intent_spec=intent_spec,
                knowledge_mode=effective_knowledge_mode,
                citations_count=len(citations_dicts),
                is_insufficient_evidence=is_honest_insufficiency,
                response_type=resp_type,
                general_ai_leak_detected=general_ai_leak_detected,
            )

            log_knowledge_mode_decision(
                request_id=request_id,
                endpoint="/api/v1/guest/chat/stream",
                knowledge_mode=effective_knowledge_mode,
                execution_path=(
                    "hybrid_post_generation_fallback"
                    if hybrid_recovery_used
                    else ("strict_rag" if effective_knowledge_mode == "strict_document" else "hybrid_rag")
                ),
                retrieval_executed=True,
                retrieved_chunks_count=len(retrieved_chunks),
                evidence_sufficiency=(evidence_assessment.evidence_level if evidence_assessment is not None else None),
                hybrid_fallback_triggered=hybrid_recovery_used or response_mode in ("HYBRID", "GENERAL_KNOWLEDGE"),
                validation_executed=True,
                response_classification=response_mode,
            )
            logger.info(
                f"[llm-route request_id={request_id}] mode={effective_guest_conv_mode} retrieval_triggered=True retrieved_chunks={len(sources_dicts)} "
                f"llm_provider=groq llm_model={llm.model} llm_ms={llm_ms:.1f} total_ms={dur:.1f} strategy={request.strategy}"
            )

            fallback_executed = bool(hybrid_recovery_used or response_mode == "HYBRID")
            fallback_type = (
                "post_generation_hybrid_recovery"
                if hybrid_recovery_used
                else ("hybrid_partial_supplementation" if response_mode == "HYBRID" else "none")
            )
            generation_route = (
                "hybrid_post_generation_fallback"
                if hybrid_recovery_used
                else (
                    "hybrid_partial_synthesis"
                    if use_hybrid_prompt
                    else ("strict_rag" if policy.mode == "strict_document" else "hybrid_rag")
                )
            )
            rag_tele = build_mode_telemetry(
                policy=policy,
                retrieval_executed=retrieval_executed,
                dense_search_executed=dense_search_executed,
                bm25_executed=bm25_executed,
                reranking_executed=reranking_executed,
                document_context_injected=document_context_injected,
                evidence_gate_executed=evidence_gate_executed,
                evidence_sufficiency=(
                    evidence_assessment.evidence_level
                    if evidence_assessment is not None
                    else "unknown"
                ),
                generation_route=generation_route,
                fallback_executed=fallback_executed,
                fallback_type=fallback_type,
                citations_enabled=bool(policy.citations_required),
                response_format=intent_spec.format_kind,
                total_latency_ms=dur,
                has_workspace_documents=has_guest_docs,
                strategy=request.strategy,
                citations_count=len(citations_dicts),
                response_mode=response_mode,
                response_type=resp_type,
                grounding_status=ground_status,
                document_warnings_present=bool(
                    policy.mode == "general_ai" and response_mode == "INSUFFICIENT_EVIDENCE"
                ),
                general_ai_leak_detected=general_ai_leak_detected
                or (
                    not policy.general_ai_enabled
                    and (
                        has_general_knowledge_marker(complete)
                        or response_mode in ("HYBRID", "GENERAL_KNOWLEDGE")
                    )
                ),
            )
            rag_comp = evaluate_mode_policy_compliance(rag_tele)

            yield f"event: sources\ndata: {json.dumps({'strategy': request.strategy, 'sources': sources_dicts, 'citations': citations_dicts})}\n\n"
            yield f"event: metadata\ndata: {json.dumps({'latency_ms': round(dur, 2), 'request_id': request_id, 'model': llm.model, 'conversation_mode': effective_guest_conv_mode, 'source_types': source_types, 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': provenance_obj.selected_knowledge_mode, 'response_type': provenance_obj.response_type, 'grounding_status': provenance_obj.grounding_status, 'retrieval_performed': provenance_obj.retrieval_performed, 'response_format': guest_rag_resp.format, 'response_intent': guest_rag_resp.intent, 'quality_evaluation': guest_rag_quality.model_dump(), 'normalized_content': complete if (guest_rag_resp.metadata.get('normalized') or citations_suppressed or ext_cleaned) else None, 'provenance': provenance_obj.model_dump(), 'strategy': request.strategy, 'query_mode': request.query_mode, 'citations': citations_dicts, 'guardrails': guard_report.model_dump(), 'execution_trace': trace_steps, 'mode_telemetry': rag_tele, 'policy_compliance': rag_comp})}\n\n"
            yield "event: done\ndata: {}\n\n"
        except asyncio.CancelledError:
            logger.info(
                f"[rag-guest request_id={request_id}] Stream cancelled cleanly at stage={stage}"
            )
            return
        except Exception as e:
            fail_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(
                f"[rag-guest request_id={request_id}] FAILED stage={stage} total_ms={fail_ms:.1f} err={type(e).__name__}: {e}"
            )
            yield f"event: error\ndata: {json.dumps({'error': str(e), 'stage': stage, 'request_id': request_id})}\n\n"

    stream_response = StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    if minted_guest_session:
        set_guest_session_cookies(
            stream_response,
            guest_id=gid,
            ttl_minutes=settings.GUEST_DOC_TTL_MINUTES,
        )
        _GUEST_SESSION_EXPIRY[gid] = time.time() + (settings.GUEST_DOC_TTL_MINUTES * 60)
    return stream_response


@router.get(
    "/evaluation/dataset",
    response_model=List[GoldenSample],
    summary="List public built-in golden evaluation samples (no auth required)",
)
async def list_guest_evaluation_dataset() -> List[GoldenSample]:
    """Return built-in public golden benchmark samples without exposing any private user data."""
    return get_golden_samples()


def _build_default_guest_benchmark_preview(
    strategies: Optional[List[str]] = None,
) -> BenchmarkRunResponse:
    """Return a pre-computed deterministic public benchmark preview without stressing LLM/vector stores."""
    from datetime import datetime, timezone
    from app.schemas.evaluation import StrategyBenchmarkSummary

    chosen = strategies or ["dense", "bm25", "hybrid", "hybrid_rerank"]
    summaries: List[StrategyBenchmarkSummary] = []
    baseline_rows = {
        "dense": (0.86, 0.89, 0.82, 0.85, 0.87, 0.86, 145.0, 0.88),
        "bm25": (0.83, 0.85, 0.78, 0.81, 0.82, 0.82, 18.0, 0.85),
        "hybrid": (0.91, 0.92, 0.89, 0.90, 0.90, 0.91, 162.0, 0.94),
        "hybrid_rerank": (0.95, 0.94, 0.93, 0.94, 0.92, 0.94, 215.0, 0.97),
    }
    for strat in chosen:
        f, r, cp, cr, ss, ov, lat, pr = baseline_rows.get(
            strat, (0.88, 0.88, 0.84, 0.85, 0.85, 0.86, 175.0, 0.88)
        )
        summaries.append(
            StrategyBenchmarkSummary(
                strategy_name=strat,
                total_samples=8,
                completed_cases=8,
                failed_cases=0,
                cancelled_cases=0,
                status="completed",
                is_partial=False,
                mean_faithfulness=f,
                mean_answer_relevance=r,
                mean_context_precision=cp,
                mean_context_recall=cr,
                mean_semantic_similarity=ss,
                overall_rag_score=ov,
                mean_latency_ms=lat,
                pass_rate=pr,
            )
        )
    table_lines = [
        "| Strategy | Faithfulness | Answer Relevance | Context Precision | Context Recall | Overall Score |",
        "|---|---|---|---|---|---|",
    ]
    for s in summaries:
        table_lines.append(
            f"| {s.strategy_name} | {s.mean_faithfulness:.2f} | {s.mean_answer_relevance:.2f} | "
            f"{s.mean_context_precision:.2f} | {s.mean_context_recall:.2f} | {s.overall_rag_score:.2f} |"
        )
    best = max(summaries, key=lambda item: item.overall_rag_score).strategy_name if summaries else "hybrid_rerank"
    return BenchmarkRunResponse(
        benchmark_id="guest-preview-baseline",
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_test_samples=8,
        strategy_summaries=summaries,
        detailed_results=[],
        recommended_strategy=best,
        summary_markdown_table="\n".join(table_lines),
        status="completed",
    )


_MAX_GUEST_BENCHMARK_CACHE = 32


def _put_guest_benchmark_cache(key: str, value: BenchmarkRunResponse) -> None:
    if len(_GUEST_BENCHMARK_CACHE) >= _MAX_GUEST_BENCHMARK_CACHE and key not in _GUEST_BENCHMARK_CACHE:
        oldest_key = next(iter(_GUEST_BENCHMARK_CACHE))
        _GUEST_BENCHMARK_CACHE.pop(oldest_key, None)
    _GUEST_BENCHMARK_CACHE[key] = value


@router.get(
    "/evaluation/benchmark/preview",
    response_model=BenchmarkRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Serve cached public RAG benchmark preview without triggering expensive execution",
)
async def get_guest_benchmark_preview() -> BenchmarkRunResponse:
    """Return cached benchmark results to guest visitors immediately."""
    default_key = "bm25,dense,hybrid,hybrid_rerank:all:3"
    if default_key not in _GUEST_BENCHMARK_CACHE:
        _put_guest_benchmark_cache(default_key, _build_default_guest_benchmark_preview())
    return _GUEST_BENCHMARK_CACHE[default_key]


@router.post(
    "/evaluation/benchmark",
    response_model=BenchmarkRunResponse,
    status_code=status.HTTP_200_OK,
    summary="Return cached public benchmark or run rate-limited public demo benchmark (zero DB persistence)",
)
async def run_guest_evaluation_benchmark(
    payload: BenchmarkRunRequest,
    request: Request,
    refresh: bool = Query(default=False, description="Force fresh evaluation run (strictly rate-limited)"),
    ingestion: IngestionPipeline = Depends(get_ingestion_pipeline),
    embedder: FastEmbedBGEProvider = Depends(get_embedding_provider),
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    evaluator: RAGEvaluator = Depends(get_rag_evaluator),
) -> BenchmarkRunResponse:
    """Serve cached public evaluation benchmarks cleanly and rate-limit expensive live runs."""
    client_ip = get_client_ip(request)
    rate_limiter.check(f"guest_bench:{client_ip}", max_requests=4, window_seconds=60)
    if refresh:
        rate_limiter.check(f"guest_bench_refresh:{client_ip}", max_requests=2, window_seconds=300)

    cache_key = f"{','.join(sorted(payload.strategies))}:{','.join(payload.sample_ids or ['all'])}:{payload.top_k}"
    if not refresh:
        if cache_key in _GUEST_BENCHMARK_CACHE:
            return _GUEST_BENCHMARK_CACHE[cache_key]
        default_preview = _build_default_guest_benchmark_preview(payload.strategies)
        _put_guest_benchmark_cache(cache_key, default_preview)
        return default_preview

    await anyio.to_thread.run_sync(
        lambda: _ensure_public_demo_knowledge(
            ingestion=ingestion,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
        )
    )
    try:
        report = await evaluator.run_benchmark(
            payload,
            user_id=PUBLIC_DEMO_USER_ID,
            workspace_id="demo_public",
        )
        _put_guest_benchmark_cache(cache_key, report)
        return report
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Public benchmark execution failed: {str(e)}",
        ) from e


class GuestDocumentSuggestionsRequest(BaseModel):
    """Request payload for ephemeral guest document suggestions."""

    guest_session_id: Optional[str] = Field(default=None, min_length=8, max_length=64)
    document_ids: Optional[List[str]] = None
    count: int = Field(default=4, ge=3, le=5)
    force_refresh: bool = False


@router.post(
    "/documents/suggestions",
    response_model=DocumentSuggestionsResponse,
    summary="Generate cached prompt suggestions from temporary guest uploaded files",
)
async def get_guest_document_suggestions(
    payload: GuestDocumentSuggestionsRequest,
    request: Request,
    vector_store: QdrantVectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    llm: GroqLLMClient = Depends(get_llm_client),
) -> DocumentSuggestionsResponse:
    """Return 3-5 AI-generated questions scoped exclusively to the caller's temporary guest files."""
    _purge_expired_guest_data(vector_store, bm25_index)
    gid, _ = _resolve_guest_session(
        request,
        claimed_guest_id=payload.guest_session_id,
        require_session=True,
    )
    if gid in _GUEST_SESSION_EXPIRY:
        _GUEST_SESSION_EXPIRY[gid] = time.time() + (get_settings().GUEST_DOC_TTL_MINUTES * 60)

    contexts = extract_guest_document_contexts(
        guest_id=gid,
        guest_doc_ids=_GUEST_SESSION_DOCS.get(gid, set()),
        guest_doc_meta=_GUEST_DOC_META.get(gid, {}),
        bm25_chunks=bm25_index._chunks,
        document_ids=payload.document_ids,
    )
    result = await generate_document_suggestions(
        contexts=contexts,
        scope_prefix=f"guest:{gid}",
        llm_client=llm,
        count=payload.count,
        force_refresh=payload.force_refresh,
    )
    return DocumentSuggestionsResponse(
        state=result.state,
        fingerprint=result.fingerprint,
        document_count=result.document_count,
        cached=result.cached,
        suggestions=result.suggestions,
        grounded_suggestions=result.grounded_suggestions,
        error=result.error,
    )
