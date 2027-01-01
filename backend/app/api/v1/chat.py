"""Chat, Persistent Conversation Threads, and SSE Streaming Endpoints."""

import asyncio
import inspect
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Dict, List, Optional
from uuid import uuid4

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from app.api.deps import (
    get_experiment_manager,
    get_input_guardrail,
    get_llm_client,
    get_query_transformer,
    get_rag_workflow,
)
from app.core.config import Settings, get_settings
from app.core.errors import AppException, LLMInferenceError, VectorStoreError
from app.core.logging import get_logger
from app.core.security import get_current_user, get_current_user_detached


async def _iter_with_idle_timeout(
    token_iter: AsyncIterator[str],
    idle_timeout_seconds: float,
) -> AsyncIterator[str]:
    """Yield SSE tokens cleanly while enforcing per-chunk idle timeout and closing the underlying iterator."""
    ait = token_iter.__aiter__()
    try:
        while True:
            try:
                tok = await asyncio.wait_for(ait.__anext__(), timeout=idle_timeout_seconds)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                raise TimeoutError(
                    f"LLM stream idle timeout exceeded ({idle_timeout_seconds:.0f}s without tokens)."
                ) from exc
            yield tok
    finally:
        aclose = getattr(ait, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass
from app.db.database import SessionLocal, get_db
from app.db.models import (
    Conversation,
    ConversationPinOrderRecord,
    ConversationStateRecord,
    DocumentRecord,
    MessageRecord,
    User,
    UserPreference,
)
from app.experiments.manager import ExperimentManager
from app.generation.groq_client import GroqLLMClient
from app.generation.prompt_templates import (
    CASUAL_CONVERSATION_SYSTEM_PROMPT,
    GENERAL_AI_MODE_SYSTEM_PROMPT,
    build_selected_context_query,
)
from app.guardrails.input_guard import InputGuardrail
from app.guardrails.output_guard import (
    sanitize_non_document_citations,
    strip_citations_from_stream,
    strip_suppressed_citations_from_text,
)
from app.guardrails.relevance import (
    EvidenceAssessment,
    UNSUPPORTED_REFUSAL_MESSAGE,
    is_document_overview_query,
)
from app.intelligence.graph import RAGWorkflowOrchestrator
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
from app.intelligence.provenance import (
    has_general_knowledge_marker,
    resolve_response_classification,
    resolve_response_mode,
    resolve_response_provenance,
    resolve_source_types,
)
from app.intelligence.router import is_pure_casual_conversation
from app.intelligence.conversation_context import (
    build_historical_provenance_payload,
    merge_structured_history,
    resolve_conversation_context,
)
from app.intelligence.query_transform import detect_comparison_or_compound_query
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
from app.services.evidence_verification import (
    build_comparison_generation_query,
    merge_verified_and_retrieved_chunks,
    normalize_active_document_scope,
    verify_live_suggestion_evidence_auth,
)
from app.intelligence.query_transform import QueryTransformer
from app.schemas.chat import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ConversationCreateRequest,
    ConversationOut,
    ConversationStateUpdateRequest,
    ConversationUpdateRequest,
    DocumentEditRequest,
    DocumentEditResponse,
    EditMessageRequest,
    KnowledgeModeType,
    MessageOut,
    QueryModeType,
)
from app.schemas.guardrails import (
    GuardrailReport,
    InputValidationResult,
    ResponseProvenance,
    RetrievedDocumentReference,
)
from app.services.document_ingestion import resolve_user_workspace

router = APIRouter(prefix="/chat", tags=["Chat"])
logger = get_logger(__name__)


def _ensure_user_conversation(
    db: Session,
    owner_id: str,
    conversation_id: Optional[str],
    workspace_id: Optional[str],
    first_prompt: Optional[str] = None,
) -> Conversation:
    resolved_ws = resolve_user_workspace(
        db, owner_id, workspace_id, strict=bool(workspace_id)
    )
    if conversation_id:
        existing = (
            db.query(Conversation)
            .filter(
                Conversation.id == conversation_id,
                Conversation.owner_id == owner_id,
                Conversation.is_deleted.is_(False),
            )
            .first()
        )
        if existing:
            return existing
        # Verify caller is not trying to hijack someone else's existing conversation ID
        other = (
            db.query(Conversation).filter(Conversation.id == conversation_id).first()
        )
        if other and other.owner_id != owner_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied to requested conversation.",
            )

    title = (first_prompt or "New Conversation").strip()[:72] or "New Conversation"
    conv = Conversation(
        id=conversation_id or str(uuid4()),
        owner_id=owner_id,
        workspace_id=resolved_ws,
        title=title,
    )
    db.add(conv)
    db.commit()
    db.refresh(conv)
    return conv


def _filter_workspace_document_scope(
    db: Session,
    owner_id: str,
    workspace_id: str,
    document_id: Optional[str],
    document_ids: Optional[List[str]],
) -> tuple[Optional[str], Optional[List[str]]]:
    """Ensure any client-supplied document_id/document_ids belong to (owner_id, workspace_id)."""
    scoped_ids = normalize_active_document_scope(document_id, document_ids)
    if scoped_ids is None:
        return None, None
    if not scoped_ids:
        return None, []
    allowed_rows = (
        db.query(DocumentRecord.id)
        .filter(
            DocumentRecord.id.in_(scoped_ids),
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.workspace_id == workspace_id,
        )
        .all()
    )
    allowed_set = {row[0] for row in allowed_rows}
    filtered = [doc_id for doc_id in scoped_ids if doc_id in allowed_set]
    if len(filtered) == 1 and document_id and not document_ids:
        return filtered[0], None
    return None, filtered


def _user_has_documents(
    owner_id: str,
    workspace_id: str,
    document_id: Optional[str],
    document_ids: Optional[List[str]] = None,
) -> bool:
    """Return True if the active user workspace contains at least one uploaded document."""
    scoped_ids = normalize_active_document_scope(document_id, document_ids)
    if scoped_ids is not None and not scoped_ids:
        return False
    with SessionLocal() as bg_db:
        q = bg_db.query(DocumentRecord).filter(
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.is_deleted.is_(False),
        )
        if workspace_id:
            q = q.filter(DocumentRecord.workspace_id == workspace_id)
        if scoped_ids:
            q = q.filter(DocumentRecord.id.in_(scoped_ids))
        return q.with_entities(DocumentRecord.id).first() is not None


def _list_checked_filenames(
    owner_id: str,
    workspace_id: str,
    document_id: Optional[str],
    limit: int = 8,
    document_ids: Optional[List[str]] = None,
) -> List[str]:
    """Return active uploaded filenames checked during retrieval."""
    scoped_ids = normalize_active_document_scope(document_id, document_ids)
    if scoped_ids is not None and not scoped_ids:
        return []
    with SessionLocal() as bg_db:
        q = bg_db.query(DocumentRecord.filename).filter(
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.is_deleted.is_(False),
            DocumentRecord.status == "completed",
        )
        if workspace_id:
            q = q.filter(DocumentRecord.workspace_id == workspace_id)
        if scoped_ids:
            q = q.filter(DocumentRecord.id.in_(scoped_ids))
        rows = q.limit(limit).all()
        return [r[0] for r in rows if r and r[0]]


def _diagnose_empty_retrieval(
    owner_id: str,
    workspace_id: str,
    document_id: Optional[str],
    document_ids: Optional[List[str]] = None,
) -> tuple[str, str]:
    """Distish empty workspace vs pending/failed ingestion vs zero vector matches."""
    scoped_ids = normalize_active_document_scope(document_id, document_ids)
    if scoped_ids is not None and not scoped_ids:
        return (
            "no_documents_uploaded",
            "No active documents are currently selected. Select at least one uploaded file or upload a new document.",
        )
    with SessionLocal() as bg_db:
        q = bg_db.query(DocumentRecord).filter(
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.is_deleted.is_(False),
        )
        if workspace_id:
            q = q.filter(DocumentRecord.workspace_id == workspace_id)
        if scoped_ids:
            q = q.filter(DocumentRecord.id.in_(scoped_ids))
        docs = q.all()

    if not docs:
        return (
            "no_documents_uploaded",
            "No documents are currently uploaded in this workspace. Please upload a PDF, DOCX, CSV, XLSX, TXT, or Markdown file first.",
        )

    pending = [
        d
        for d in docs
        if d.status
        in ("queued", "validating", "extracting", "chunking", "embedding", "indexing")
    ]
    if pending:
        names = ", ".join(d.filename for d in pending[:3])
        return (
            "ingestion_in_progress",
            f"Uploaded document(s) ({names}) are still being indexed (current stage: {pending[0].status}). Please try again in a few seconds.",
        )

    failed = [d for d in docs if d.status == "failed" or d.chunk_count == 0]
    completed = [d for d in docs if d.status == "completed" and d.chunk_count > 0]
    if failed and not completed:
        err = failed[0].error_details or "Zero text chunks produced."
        return (
            "ingestion_failed_or_not_indexed",
            f"Document '{failed[0].filename}' has no indexed chunks ({err}). Check the Documents tab and click Retry.",
        )

    return (
        "no_matching_passages",
        "Zero relevant passages were retrieved from your indexed documents (retrieved_chunks=0). Try rephrasing or widening your selected documents.",
    )


def _resolve_user_knowledge_mode(
    db: Session,
    owner_id: str,
    requested_mode: Optional[KnowledgeModeType],
) -> KnowledgeModeType:
    if requested_mode is not None:
        return normalize_knowledge_mode(requested_mode, default="hybrid_knowledge")
    pref = (
        db.query(UserPreference)
        .filter(UserPreference.user_id == owner_id)
        .first()
    )
    saved = getattr(pref, "knowledge_mode", None)
    return normalize_knowledge_mode(saved, default="hybrid_knowledge")


def _list_checked_document_references(
    owner_id: str,
    workspace_id: Optional[str],
    document_id: Optional[str],
    document_ids: Optional[List[str]] = None,
) -> List[RetrievedDocumentReference]:
    scoped_ids = normalize_active_document_scope(document_id, document_ids)
    if scoped_ids is not None and not scoped_ids:
        return []
    with SessionLocal() as bg_db:
        q = bg_db.query(DocumentRecord).filter(
            DocumentRecord.owner_id == owner_id,
            DocumentRecord.is_deleted.is_(False),
            DocumentRecord.status == "completed",
        )
        if workspace_id:
            q = q.filter(DocumentRecord.workspace_id == workspace_id)
        if scoped_ids:
            q = q.filter(DocumentRecord.id.in_(scoped_ids))
        docs = q.all()
    return [
        RetrievedDocumentReference(document_id=d.id, filename=d.filename, chunk_count=0)
        for d in docs
        if d.filename
    ]


def _persist_chat_exchange(
    db: Session,
    conv: Conversation,
    user_message: str,
    assistant_message: str,
    sources: List[Dict[str, Any]],
    citations: List[Dict[str, Any]],
    guardrails: Optional[Dict[str, Any]],
    execution_trace: List[str],
    strategy_used: str,
    query_mode_used: str,
    latency_ms: float,
    trace_id: Optional[str],
    variant_name: Optional[str] = None,
    conversation_mode: str = "rag",
    source_types: Optional[List[str]] = None,
    knowledge_mode_used: Optional[str] = None,
    provenance: Optional[Dict[str, Any]] = None,
    replace_message_id: Optional[str] = None,
    generation_config: Optional[Dict[str, Any]] = None,
    response_format: Optional[str] = None,
    response_intent: Optional[str] = None,
    quality_evaluation: Optional[Dict[str, Any]] = None,
) -> tuple[str, str]:
    prompt_toks = max(1, len(user_message) // 4)
    comp_toks = max(1, len(assistant_message) // 4)
    g_payload = dict(guardrails) if guardrails else {}
    g_payload["execution_trace"] = execution_trace
    g_payload["query_mode_used"] = query_mode_used
    g_payload["conversation_mode"] = conversation_mode
    g_payload["source_types"] = source_types or []
    if knowledge_mode_used is not None:
        g_payload["knowledge_mode_used"] = knowledge_mode_used
    if provenance is not None:
        g_payload["provenance"] = provenance
    if generation_config is not None:
        g_payload["generation_config"] = generation_config
    if response_format is not None:
        g_payload["response_format"] = response_format
    if response_intent is not None:
        g_payload["response_intent"] = response_intent
    if quality_evaluation is not None:
        g_payload["quality_evaluation"] = quality_evaluation
    exchange_time = datetime.now(timezone.utc)

    if replace_message_id:
        user_row = (
            db.query(MessageRecord)
            .filter(
                MessageRecord.id == replace_message_id,
                MessageRecord.conversation_id == conv.id,
                MessageRecord.owner_id == conv.owner_id,
                MessageRecord.role == "user",
            )
            .first()
        )
        if not user_row:
            raise HTTPException(status_code=404, detail="Edited message not found.")
        user_row.content = user_message
        ordered_rows = (
            db.query(MessageRecord)
            .filter(MessageRecord.conversation_id == conv.id)
            .order_by(MessageRecord.created_at.asc(), MessageRecord.id.asc())
            .all()
        )
        user_index = next(
            (index for index, row in enumerate(ordered_rows) if row.id == user_row.id),
            None,
        )
        if user_index is not None:
            for later_row in ordered_rows[user_index + 1 :]:
                db.delete(later_row)
        persisted_user_row = user_row
    else:
        persisted_user_row = MessageRecord(
            conversation_id=conv.id,
            owner_id=conv.owner_id,
            role="user",
            content=user_message,
            created_at=exchange_time,
        )
        db.add(persisted_user_row)
    persisted_assistant_row = MessageRecord(
        conversation_id=conv.id,
        owner_id=conv.owner_id,
        role="assistant",
        content=assistant_message,
        sources_json=sources,
        citations_json=citations,
        guardrails_json=g_payload,
        strategy_used=strategy_used,
        variant_name=variant_name,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        latency_ms=round(latency_ms, 2),
        trace_id=trace_id,
        created_at=exchange_time + timedelta(microseconds=1),
    )
    db.add(persisted_assistant_row)
    db.flush()
    persisted_user_id = str(persisted_user_row.id)
    persisted_assistant_id = str(persisted_assistant_row.id)
    if conv.title == "New Conversation" and user_message.strip():
        conv.title = user_message.strip()[:72]
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return persisted_user_id, persisted_assistant_id


@router.get(
    "/conversations",
    response_model=List[ConversationOut],
    summary="List persisted conversations",
)
def list_conversations(
    workspace_id: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    archived: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[ConversationOut]:
    query = (
        db.query(
            Conversation,
            func.coalesce(ConversationStateRecord.is_pinned, False).label("is_pinned"),
            func.coalesce(ConversationStateRecord.is_unread, False).label("is_unread"),
            func.coalesce(ConversationStateRecord.is_archived, False).label("is_archived"),
            ConversationPinOrderRecord.pinned_at.label("pinned_at"),
        )
        .outerjoin(
            ConversationStateRecord,
            ConversationStateRecord.conversation_id == Conversation.id,
        )
        .outerjoin(
            ConversationPinOrderRecord,
            ConversationPinOrderRecord.conversation_id == Conversation.id,
        )
        .filter(
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
            func.coalesce(ConversationStateRecord.is_archived, False).is_(archived),
        )
    )
    if workspace_id:
        query = query.filter(Conversation.workspace_id == workspace_id)
    if search and search.strip():
        query = query.filter(Conversation.title.ilike(f"%{search.strip()}%"))
    rows = (
        query.order_by(
            func.coalesce(ConversationStateRecord.is_pinned, False).desc(),
            ConversationPinOrderRecord.pinned_at.desc().nullslast(),
            Conversation.updated_at.desc(),
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    conv_ids = [c.id for c, *_ in rows]
    msg_counts: dict[str, int] = {}
    if conv_ids:
        count_rows = (
            db.query(
                MessageRecord.conversation_id,
                func.count(MessageRecord.id),
            )
            .filter(
                MessageRecord.owner_id == current_user.id,
                MessageRecord.conversation_id.in_(conv_ids),
            )
            .group_by(MessageRecord.conversation_id)
            .all()
        )
        msg_counts = {cid: int(cnt or 0) for cid, cnt in count_rows}

    result: List[ConversationOut] = []
    for c, is_pinned, is_unread, is_archived, pinned_at in rows:
        result.append(
            ConversationOut(
                id=c.id,
                workspace_id=c.workspace_id,
                title=c.title,
                message_count=msg_counts.get(c.id, 0),
                created_at=c.created_at.isoformat(),
                updated_at=c.updated_at.isoformat(),
                is_pinned=bool(is_pinned),
                is_unread=bool(is_unread),
                is_archived=bool(is_archived),
                pinned_at=pinned_at.isoformat() if pinned_at is not None else None,
            )
        )
    return result


@router.post(
    "/conversations",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
    summary="Create new conversation",
)
def create_conversation(
    payload: ConversationCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = _ensure_user_conversation(
        db=db,
        owner_id=current_user.id,
        conversation_id=None,
        workspace_id=payload.workspace_id,
        first_prompt=payload.title,
    )
    return ConversationOut(
        id=conv.id,
        workspace_id=conv.workspace_id,
        title=conv.title,
        message_count=0,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationOut,
    summary="Get an owned conversation",
)
def get_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    state = (
        db.query(ConversationStateRecord)
        .filter_by(conversation_id=conversation_id)
        .first()
    )
    pin_order = (
        db.query(ConversationPinOrderRecord)
        .filter_by(conversation_id=conversation_id)
        .first()
    )
    message_count = (
        db.query(MessageRecord)
        .filter(MessageRecord.conversation_id == conversation_id)
        .count()
    )
    return ConversationOut(
        id=conv.id,
        workspace_id=conv.workspace_id,
        title=conv.title,
        message_count=message_count,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
        is_pinned=bool(state and state.is_pinned),
        is_unread=bool(state and state.is_unread),
        is_archived=bool(state and state.is_archived),
        pinned_at=pin_order.pinned_at.isoformat()
        if state and state.is_pinned and pin_order
        else None,
    )


@router.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationOut,
    summary="Rename conversation",
)
def update_conversation(
    conversation_id: str,
    payload: ConversationUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )
    conv.title = payload.title.strip()
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(conv)
    msg_count = (
        db.query(MessageRecord).filter(MessageRecord.conversation_id == conv.id).count()
    )
    return ConversationOut(
        id=conv.id,
        workspace_id=conv.workspace_id,
        title=conv.title,
        message_count=msg_count,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
    )


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete conversation",
)
def delete_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )
    db.delete(conv)
    db.commit()
    return {"status": "deleted", "conversation_id": conversation_id, "permanent": True}


@router.patch(
    "/conversations/{conversation_id}/messages/{message_id}",
    summary="Edit a user message and discard its later turns",
)
def edit_user_message(
    conversation_id: str,
    message_id: str,
    payload: EditMessageRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    rows = (
        db.query(MessageRecord)
        .filter(MessageRecord.conversation_id == conv.id)
        .order_by(MessageRecord.created_at.asc(), MessageRecord.id.asc())
        .all()
    )
    edit_index = next((i for i, row in enumerate(rows) if row.id == message_id), None)
    if (
        edit_index is None
        or rows[edit_index].owner_id != current_user.id
        or rows[edit_index].role != "user"
    ):
        raise HTTPException(status_code=404, detail="User message not found.")
    edited_content = payload.content.strip()
    if not edited_content:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")
    rows[edit_index].content = edited_content
    for row in rows[edit_index + 1 :]:
        db.delete(row)
    conv.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {
        "message_id": message_id,
        "content": edited_content,
        "discarded_later_turns": len(rows) - edit_index - 1,
    }


@router.patch(
    "/conversations/{conversation_id}/state",
    response_model=ConversationOut,
    summary="Update sidebar conversation state",
)
def update_conversation_state(
    conversation_id: str,
    payload: ConversationStateUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    state = (
        db.query(ConversationStateRecord)
        .filter_by(conversation_id=conversation_id)
        .first()
    )
    if not state:
        state = ConversationStateRecord(conversation_id=conversation_id)
        db.add(state)
    was_pinned = bool(state.is_pinned)
    for field in ("is_pinned", "is_unread", "is_archived"):
        value = getattr(payload, field)
        if value is not None:
            setattr(state, field, value)
    pin_order = (
        db.query(ConversationPinOrderRecord)
        .filter_by(conversation_id=conversation_id)
        .first()
    )
    if payload.is_pinned is True and (not was_pinned or pin_order is None):
        if pin_order is None:
            pin_order = ConversationPinOrderRecord(conversation_id=conversation_id)
            db.add(pin_order)
        pin_order.pinned_at = datetime.now(timezone.utc)
    elif payload.is_pinned is False and pin_order is not None:
        db.delete(pin_order)
    db.commit()
    db.refresh(state)
    if pin_order is not None and state.is_pinned:
        db.refresh(pin_order)
    count = (
        db.query(MessageRecord).filter(MessageRecord.conversation_id == conv.id).count()
    )
    return ConversationOut(
        id=conv.id,
        workspace_id=conv.workspace_id,
        title=conv.title,
        message_count=count,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
        is_pinned=state.is_pinned,
        is_unread=state.is_unread,
        is_archived=state.is_archived,
        pinned_at=pin_order.pinned_at.isoformat()
        if state.is_pinned and pin_order
        else None,
    )


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=List[MessageOut],
    summary="Load persisted messages",
)
def get_conversation_messages(
    conversation_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    before_message_id: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[MessageOut]:
    conv = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id,
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found."
        )

    message_query = db.query(MessageRecord).filter(MessageRecord.conversation_id == conv.id)
    if before_message_id:
        cursor = (
            db.query(MessageRecord.created_at, MessageRecord.id)
            .filter(
                MessageRecord.conversation_id == conv.id,
                MessageRecord.id == before_message_id,
            )
            .first()
        )
        if not cursor:
            raise HTTPException(status_code=404, detail="Message cursor not found.")
        message_query = message_query.filter(
            or_(
                MessageRecord.created_at < cursor.created_at,
                and_(
                    MessageRecord.created_at == cursor.created_at,
                    MessageRecord.id < cursor.id,
                ),
            )
        )
    message_query = message_query.order_by(
        MessageRecord.created_at.desc(), MessageRecord.id.desc()
    )
    if not before_message_id and offset:
        message_query = message_query.offset(offset)
    rows = message_query.limit(limit).all()
    rows.reverse()
    messages_out: List[MessageOut] = []
    for r in rows:
        gjson = r.guardrails_json or {}
        prov_raw = gjson.get("provenance")
        prov_dict = prov_raw if isinstance(prov_raw, dict) else {}
        km_used = gjson.get("knowledge_mode_used")
        sel_km = prov_dict.get("selected_knowledge_mode") or (
            to_selected_knowledge_mode(km_used) if km_used else None
        )
        messages_out.append(
            MessageOut(
                id=r.id,
                conversation_id=r.conversation_id,
                role=r.role,
                content=r.content,
                sources=r.sources_json or [],
                citations=r.citations_json or [],
                guardrails={
                    k: v
                    for k, v in gjson.items()
                    if k
                    not in (
                        "execution_trace",
                        "query_mode_used",
                        "conversation_mode",
                        "source_types",
                        "generation_config",
                        "knowledge_mode_used",
                        "response_format",
                        "response_intent",
                        "quality_evaluation",
                    )
                }
                if r.guardrails_json
                else None,
                execution_trace=gjson.get("execution_trace", []),
                strategy_used=r.strategy_used,
                query_mode_used=gjson.get("query_mode_used"),
                conversation_mode=gjson.get("conversation_mode"),
                source_types=gjson.get("source_types")
                or (
                    ["general_knowledge"]
                    if gjson.get("conversation_mode") == "general_chat"
                    else []
                ),
                knowledge_mode_used=km_used,
                selected_knowledge_mode=sel_km,
                response_type=prov_dict.get("response_type"),
                grounding_status=prov_dict.get("grounding_status"),
                retrieval_performed=prov_dict.get("retrieval_performed"),
                response_format=gjson.get("response_format"),
                response_intent=gjson.get("response_intent"),
                quality_evaluation=gjson.get("quality_evaluation"),
                provenance=prov_raw,
                tokens_used=(r.prompt_tokens + r.completion_tokens)
                if (r.prompt_tokens or r.completion_tokens)
                else None,
                latency_ms=r.latency_ms,
                trace_id=r.trace_id,
                generation_config=gjson.get("generation_config"),
                created_at=r.created_at.isoformat(),
            )
        )
    return messages_out


@router.post(
    "/completions",
    response_model=ChatResponse,
    summary="Ask a question against tenant-isolated documents with citations & guardrails",
)
async def chat_completions(
    request: ChatRequest,
    x_experiment_id: Optional[str] = Header(default=None, alias="X-Experiment-Id"),
    x_variant_override: Optional[str] = Header(
        default=None, alias="X-Variant-Override"
    ),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    workflow: RAGWorkflowOrchestrator = Depends(get_rag_workflow),
    experiment_mgr: ExperimentManager = Depends(get_experiment_manager),
    llm: GroqLLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    """Execute end-to-end question answering through compiled guarded LangGraph state machine."""
    start_time = time.perf_counter()
    active_user_id = current_user.id
    conv = _ensure_user_conversation(
        db=db,
        owner_id=active_user_id,
        conversation_id=request.conversation_id,
        workspace_id=request.workspace_id,
        first_prompt=request.message,
    )
    if request.replace_message_id:
        edited_row = (
            db.query(MessageRecord)
            .filter(
                MessageRecord.id == request.replace_message_id,
                MessageRecord.conversation_id == conv.id,
                MessageRecord.owner_id == active_user_id,
                MessageRecord.role == "user",
            )
            .first()
        )
        if not edited_row or edited_row.content != request.message:
            raise HTTPException(status_code=404, detail="Edited message not found.")
        workflow.memory.clear(conv.id)

    exp_id = x_experiment_id or request.experiment_id
    var_override = x_variant_override or request.variant_override
    assignment = experiment_mgr.assign_variant(
        experiment_id=exp_id,
        user_id=active_user_id,
        session_id=conv.id,
        override_variant=var_override,
    )

    effective_strategy = request.strategy or assignment.config.retrieval_strategy
    effective_query_mode = request.query_mode or assignment.config.query_mode
    effective_top_k = request.top_k or assignment.config.top_k
    effective_threshold = request.score_threshold
    effective_knowledge_mode = _resolve_user_knowledge_mode(
        db=db, owner_id=active_user_id, requested_mode=request.knowledge_mode
    )
    policy = resolve_mode_policy(effective_knowledge_mode)
    effective_knowledge_mode = policy.mode
    if policy.retrieval_enabled:
        effective_document_id, effective_document_ids = _filter_workspace_document_scope(
            db, active_user_id, conv.workspace_id, request.document_id, request.document_ids
        )
    else:
        effective_document_id, effective_document_ids = None, None
    effective_suggestion_evidence = (
        request.suggestion_evidence if policy.retrieval_enabled else None
    )
    generation_config = {
        "document_id": effective_document_id,
        "document_ids": effective_document_ids,
        "selected_context": request.selected_context,
        "top_k": effective_top_k,
        "strategy": effective_strategy,
        "query_mode": effective_query_mode,
        "knowledge_mode": effective_knowledge_mode,
    }

    try:
        has_user_docs = _user_has_documents(
            active_user_id,
            conv.workspace_id,
            effective_document_id,
            effective_document_ids,
        )
        db_history = workflow.memory.load_conversation_history(
            conv.id,
            owner_id=active_user_id,
            workspace_id=conv.workspace_id,
            exclude_message_id=request.replace_message_id,
            db=db,
        )
        history = merge_structured_history(db_history, request.history)
        history = sanitize_history_for_mode(history, policy)
        conv_resolution = resolve_conversation_context(
            query=request.message,
            history=history,
            owner_id=active_user_id,
            workspace_id=conv.workspace_id,
            knowledge_mode=effective_knowledge_mode,
            db=db,
        )
        recalled_memory = (
            workflow.memory.get_relevant_memory_message(
                owner_id=active_user_id,
                query=request.message,
                exclude_conversation_id=conv.id,
            )
            if (
                not conv_resolution.reference_detected
                and policy.retrieval_enabled
                and workflow.router.needs_conversation_context(
                    request.message, history=history
                )
                and not analyze_response_intent(
                    request.message
                ).is_metadata_or_structure_query
            )
            else None
        )
        if recalled_memory:
            history = [*history[-7:], recalled_memory]
        input_state: Dict[str, Any] = {
            "query": request.message,
            "selected_context": request.selected_context,
            "conversation_id": conv.id,
            "history": history,
            "strategy": effective_strategy,
            "query_mode": effective_query_mode,
            "top_k": effective_top_k,
            "document_id": effective_document_id,
            "document_ids": effective_document_ids,
            "suggestion_evidence": effective_suggestion_evidence,
            "workspace_id": conv.workspace_id,
            "user_id": active_user_id,
            "knowledge_mode": effective_knowledge_mode,
            "has_user_documents": has_user_docs,
            "cached_last_mode": workflow.memory.get_last_mode(conv.id),
            "generation_llm": llm,
            "score_threshold": effective_threshold,
            "enable_guardrails": request.enable_guardrails
            and settings.GUARDRAILS_ENABLED,
            "metadata": {
                "experiment_id": assignment.experiment_id,
                "variant_name": assignment.variant_name,
            },
        }

        final_state = await workflow.ainvoke(input_state)
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        conv_mode = final_state.get("conversation_mode", "rag")

        trace_id = final_state.get("trace_id")
        guardrail_report = final_state.get("guardrail_report")
        unsupported = (
            guardrail_report.unsupported_question if guardrail_report else False
        )
        experiment_mgr.record_impression(
            experiment_id=assignment.experiment_id,
            variant_name=assignment.variant_name,
            user_id=active_user_id,
            trace_id=trace_id,
            latency_ms=duration_ms,
            unsupported=unsupported,
        )

        sources = final_state.get("retrieved_chunks", [])
        citations = final_state.get("citations", [])
        source_types = resolve_source_types(
            conversation_mode=conv_mode,
            answer=final_state["answer"],
            verified_document_citations=citations,
            conversation_context_used=final_state.get("uses_conversation_context", False),
            execution_trace=final_state.get("execution_trace", []),
        )
        logger.info(
            f"[llm-route] endpoint=completions mode={conv_mode} retrieval_triggered={not final_state.get('skip_retrieval', False)} "
            f"retrieved_chunks={len(sources)} llm_provider=groq llm_model={llm.model} total_ms={duration_ms:.1f}"
        )
        assessment_comp = final_state.get("evidence_assessment")
        log_knowledge_mode_decision(
            request_id=conv.id[:12],
            endpoint="/api/v1/chat/completions",
            knowledge_mode=effective_knowledge_mode,
            execution_path=str(final_state.get("route_reason") or conv_mode),
            retrieval_executed=not bool(final_state.get("skip_retrieval", False)),
            retrieved_chunks_count=len(sources),
            evidence_sufficiency=(assessment_comp.evidence_level if assessment_comp is not None else None),
            hybrid_fallback_triggered=bool("generation:general_fallback" in (final_state.get("execution_trace") or [])),
            validation_executed=not bool(final_state.get("skip_retrieval", False)),
            response_classification=(guardrail_report.response_mode if guardrail_report else "DOCUMENT_GROUNDED"),
        )
        _persist_chat_exchange(
            db=db,
            conv=conv,
            user_message=request.message,
            assistant_message=final_state["answer"],
            sources=[s.model_dump() for s in sources],
            citations=[c.model_dump() for c in citations],
            guardrails=guardrail_report.model_dump() if guardrail_report else None,
            execution_trace=final_state.get("execution_trace", []),
            strategy_used=effective_strategy,
            query_mode_used=effective_query_mode,
            latency_ms=duration_ms,
            trace_id=trace_id,
            conversation_mode=conv_mode,
            source_types=source_types,
            knowledge_mode_used=effective_knowledge_mode,
            provenance=(
                guardrail_report.provenance.model_dump()
                if guardrail_report and guardrail_report.provenance
                else None
            ),
            replace_message_id=request.replace_message_id,
            generation_config=generation_config,
            response_format=final_state.get("response_contract_format"),
            response_intent=final_state.get("response_intent"),
            quality_evaluation=final_state.get("quality_evaluation"),
        )

        prov_out = guardrail_report.provenance if guardrail_report else None
        return ChatResponse(
            answer=final_state["answer"],
            conversation_id=conv.id,
            sources=sources,
            citations=citations,
            guardrails=guardrail_report,
            model=llm.model,
            conversation_mode=conv_mode,  # type: ignore[arg-type]
            source_types=source_types,
            knowledge_mode_used=effective_knowledge_mode,
            selected_knowledge_mode=(
                prov_out.selected_knowledge_mode
                if prov_out and prov_out.selected_knowledge_mode
                else to_selected_knowledge_mode(effective_knowledge_mode)
            ),
            response_type=prov_out.response_type if prov_out else None,
            grounding_status=prov_out.grounding_status if prov_out else None,
            retrieval_performed=(
                prov_out.retrieval_performed
                if prov_out and prov_out.retrieval_performed is not None
                else bool(final_state.get("retrieval_executed", False))
            ),
            response_format=final_state.get("response_contract_format"),
            response_intent=final_state.get("response_intent"),
            quality_evaluation=final_state.get("quality_evaluation"),
            provenance=prov_out,
            retrieval_count=len(sources),
            strategy_used=effective_strategy,
            query_mode_used=effective_query_mode,
            rewritten_query=final_state.get("transformed_query"),
            sub_queries=final_state.get("sub_queries", []),
            execution_trace=final_state.get("execution_trace", []),
            suggested_follow_ups=final_state.get("suggested_follow_ups", []),
            execution_time_ms=round(duration_ms, 2),
            trace_id=trace_id,
            experiment_id=assignment.experiment_id,
            variant_name=assignment.variant_name,
            mode_telemetry=final_state.get("mode_telemetry"),
            policy_compliance=final_state.get("policy_compliance"),
        )

    except LLMInferenceError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=e.message
        ) from e
    except AppException as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=e.message
        ) from e
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat generation failed: {str(e)}",
        ) from e


@router.post(
    "/stream",
    summary="Stream guarded answer tokens in real time via Server-Sent Events (SSE)",
)
async def chat_stream(
    request: ChatRequest,
    http_request: Request,
    current_user: User = Depends(get_current_user_detached),
    workflow: RAGWorkflowOrchestrator = Depends(get_rag_workflow),
    experiment_mgr: ExperimentManager = Depends(get_experiment_manager),
    llm: GroqLLMClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Stream answer token deltas followed by verified citations, trace telemetry, and DB persistence."""
    request_id = uuid4().hex[:12]
    start_time = time.perf_counter()
    active_user_id = current_user.id

    def _prepare_stream_state() -> Dict[str, Any]:
        with SessionLocal() as db:
            conv = _ensure_user_conversation(
                db=db,
                owner_id=active_user_id,
                conversation_id=request.conversation_id,
                workspace_id=request.workspace_id,
                first_prompt=request.message,
            )
            conv_id_local = conv.id
            conv_ws_id_local = conv.workspace_id
            if request.replace_message_id:
                edited_row = (
                    db.query(MessageRecord)
                    .filter(
                        MessageRecord.id == request.replace_message_id,
                        MessageRecord.conversation_id == conv_id_local,
                        MessageRecord.owner_id == active_user_id,
                        MessageRecord.role == "user",
                    )
                    .first()
                )
                if not edited_row or edited_row.content != request.message:
                    raise HTTPException(status_code=404, detail="Edited message not found.")
                workflow.memory.clear(conv_id_local)

            eff_kmode = _resolve_user_knowledge_mode(
                db=db, owner_id=active_user_id, requested_mode=request.knowledge_mode
            )
            policy_local = resolve_mode_policy(eff_kmode)
            eff_kmode = policy_local.mode
            if policy_local.retrieval_enabled:
                eff_doc_id, eff_doc_ids = _filter_workspace_document_scope(
                    db, active_user_id, conv_ws_id_local, request.document_id, request.document_ids
                )
            else:
                eff_doc_id, eff_doc_ids = None, None
            prefetched_db_history = workflow.memory.load_conversation_history(
                conv_id_local,
                owner_id=active_user_id,
                workspace_id=conv_ws_id_local,
                exclude_message_id=request.replace_message_id,
                db=db,
            )
            prefetched_hist = sanitize_history_for_mode(
                merge_structured_history(prefetched_db_history, request.history),
                policy_local,
            )
            prefetched_res = resolve_conversation_context(
                query=request.message,
                history=prefetched_hist,
                owner_id=active_user_id,
                workspace_id=conv_ws_id_local,
                knowledge_mode=eff_kmode,
                db=db,
            )

        # Assign A/B variant AFTER releasing outer DB connection (assign_variant opens its own short-lived SessionLocal)
        assignment_local = experiment_mgr.assign_variant(
            experiment_id=request.experiment_id,
            user_id=active_user_id,
            session_id=conv_id_local,
            override_variant=request.variant_override,
        )
        eff_strategy = (
            request.strategy or assignment_local.config.retrieval_strategy or "hybrid"
        )
        eff_query_mode = (
            request.query_mode or assignment_local.config.query_mode or "rewrite"
        )
        eff_top_k = request.top_k or assignment_local.config.top_k
        eff_threshold = request.score_threshold
        return {
            "conv_id": conv_id_local,
            "conv_ws_id": conv_ws_id_local,
            "assignment": assignment_local,
            "effective_strategy": eff_strategy,
            "effective_query_mode": eff_query_mode,
            "effective_top_k": eff_top_k,
            "effective_threshold": eff_threshold,
            "effective_knowledge_mode": eff_kmode,
            "policy": policy_local,
            "effective_document_id": eff_doc_id,
            "effective_document_ids": eff_doc_ids,
            "prefetched_history": prefetched_hist,
            "prefetched_resolution": prefetched_res,
        }

    prep = await anyio.to_thread.run_sync(_prepare_stream_state)
    conv_id = prep["conv_id"]
    conv_ws_id = prep["conv_ws_id"]
    assignment = prep["assignment"]
    guardrails_active = request.enable_guardrails and settings.GUARDRAILS_ENABLED
    effective_strategy = prep["effective_strategy"]
    effective_query_mode = prep["effective_query_mode"]
    effective_top_k = prep["effective_top_k"]
    effective_threshold = prep["effective_threshold"]
    effective_knowledge_mode = prep["effective_knowledge_mode"]
    policy = prep["policy"]
    effective_document_id = prep["effective_document_id"]
    effective_document_ids = prep["effective_document_ids"]
    effective_suggestion_evidence = (
        request.suggestion_evidence if policy.retrieval_enabled else None
    )
    generation_config = {
        "document_id": effective_document_id,
        "document_ids": effective_document_ids,
        "selected_context": request.selected_context,
        "top_k": effective_top_k,
        "strategy": effective_strategy,
        "query_mode": effective_query_mode,
        "knowledge_mode": effective_knowledge_mode,
    }
    prefetched_history = prep["prefetched_history"]
    prefetched_resolution = prep["prefetched_resolution"]
    sse_idle_timeout_s = float(settings.SSE_IDLE_TIMEOUT_SECONDS)

    async def event_generator() -> AsyncIterator[str]:
        trace_record = workflow.observability.create_trace(
            name="rag_stream_pipeline",
            session_id=conv_id,
            user_id=active_user_id,
            tags=["stream", "rag", effective_strategy, f"mode:{policy.policy_id}"],
            metadata={
                "request_id": request_id,
                "strategy": effective_strategy,
                "query_mode": effective_query_mode,
                "top_k": effective_top_k,
                "knowledge_mode": effective_knowledge_mode,
                "policy_id": policy.policy_id,
            },
        )
        trace_id = trace_record.trace_id
        stage = "init"
        query_transform_ms = 0.0
        embed_ms = 0.0
        bm25_ms = 0.0
        retrieval_ms = 0.0
        rerank_ms = 0.0
        llm_ms = 0.0
        conversation_context_ms = 0.0
        route_ms = 0.0
        retrieval_stage_timings: Dict[str, float] = {}
        retrieved_count = 0
        has_user_docs: Optional[bool] = None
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

        async def _emit_response_delivery(
            events: List[str],
            prompt_text: str,
            response_text: str,
            mode_telemetry: Optional[Dict[str, Any]] = None,
        ) -> AsyncIterator[str]:
            with workflow.observability.span(
                trace_id,
                "Response Delivery",
                metadata={"event_count": len(events)},
            ) as delivery_span:
                delivery_span.output_data = {"event_count": len(events)}
                for event in events:
                    yield event
            workflow.observability.finalize_trace(
                trace_id,
                prompt_text,
                response_text,
                model=llm.model,
                mode_telemetry=mode_telemetry,
            )

        def _record_retrieval_stage(**stage_data: Any) -> None:
            nonlocal dense_search_executed, bm25_executed, reranking_executed
            stage_name = str(stage_data.get("name", "retrieval_stage"))
            lowered_stage = stage_name.lower()
            if "dense" in lowered_stage:
                dense_search_executed = True
            if "bm25" in lowered_stage:
                bm25_executed = True
            if "rerank" in lowered_stage:
                reranking_executed = True
            retrieval_stage_timings[stage_name] = float(stage_data.get("duration_ms", 0.0))
            workflow.observability.record_span(
                trace_id=trace_id,
                parent_span_id=retrieval_span.span_id,
                **stage_data,
            )

        try:
            trace: List[str] = ["1.request_received"]
            sanitized_query = request.message

            if guardrails_active:
                stage = "input_guard"
                with workflow.observability.span(
                    trace_id,
                    "Input Validation",
                    span_type="guardrail",
                    input_data={"query": request.message},
                    metadata={"guardrails_enabled": True},
                ) as input_span:
                    input_res = workflow.input_guard.validate(request.message)
                    input_span.output_data = {
                        "is_safe": input_res.is_safe,
                        "violations": input_res.violations,
                    }
                trace.append(
                    f"input_guard:{'pass' if input_res.is_safe else 'blocked'}"
                )
                if not input_res.is_safe:
                    refusal = (
                        f"I cannot process this request: {input_res.blocked_reason}"
                    )
                    yield f"event: token\ndata: {json.dumps({'delta': refusal})}\n\n"
                    report = GuardrailReport(
                        input_safe=False,
                        is_grounded=False,
                        hallucination_risk="low",
                        violations=input_res.violations,
                        warnings=[input_res.blocked_reason or "Blocked"],
                        tenant_user_id=active_user_id,
                    )
                    dur = (time.perf_counter() - start_time) * 1000.0
                    guard_telemetry = build_mode_telemetry(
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
                        has_workspace_documents=has_user_docs,
                        strategy=effective_strategy,
                        citations_count=0,
                        response_mode="DOCUMENT_GROUNDED" if policy.mode == "strict_document" else "GENERAL_KNOWLEDGE",
                        blocked_by_input_guard=True,
                    )
                    guard_compliance = workflow.observability.record_mode_telemetry(
                        trace_id, guard_telemetry
                    )
                    with SessionLocal() as bg_db:
                        c_row = (
                            bg_db.query(Conversation)
                            .filter(Conversation.id == conv_id)
                            .first()
                        )
                        if c_row:
                            _persist_chat_exchange(
                                bg_db,
                                c_row,
                                request.message,
                                refusal,
                                [],
                                [],
                                report.model_dump(),
                                trace,
                                effective_strategy,
                                effective_query_mode,
                                dur,
                                trace_id,
                                replace_message_id=request.replace_message_id,
                                generation_config=generation_config,
                            )
                    async for event in _emit_response_delivery(
                        [
                            f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': [], 'citations': []})}\n\n",
                            f"event: metadata\ndata: {json.dumps({'conversation_id': conv_id, 'trace_id': trace_id, 'request_id': request_id, 'latency_ms': round(dur, 2), 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'execution_trace': trace, 'mode_telemetry': guard_telemetry, 'policy_compliance': guard_compliance})}\n\n",
                            "event: done\ndata: {}\n\n",
                        ],
                        request.message,
                        refusal,
                        mode_telemetry=guard_telemetry,
                    ):
                        yield event
                    return
                sanitized_query = input_res.sanitized_query

            # Stage 1: Intent Routing & Query Transformation
            stage = "query_routing"
            context_started = time.perf_counter()
            history = list(prefetched_history)
            if sanitized_query == request.message:
                conv_resolution = prefetched_resolution
            else:
                conv_resolution = resolve_conversation_context(
                    query=sanitized_query,
                    history=history,
                    owner_id=active_user_id,
                    workspace_id=conv_ws_id,
                    knowledge_mode=effective_knowledge_mode,
                )
            recalled_memory = (
                workflow.memory.get_relevant_memory_message(
                    owner_id=active_user_id,
                    query=sanitized_query,
                    exclude_conversation_id=conv_id,
                )
                if (
                    not conv_resolution.reference_detected
                    and policy.retrieval_enabled
                    and workflow.router.needs_conversation_context(
                        sanitized_query, history=history
                    )
                    and not analyze_response_intent(
                        sanitized_query
                    ).is_metadata_or_structure_query
                )
                else None
            )
            if recalled_memory:
                history = [*history[-7:], recalled_memory]
            conversation_context_ms = (time.perf_counter() - context_started) * 1000.0
            has_user_docs = _user_has_documents(
                active_user_id,
                conv_ws_id,
                effective_document_id,
                effective_document_ids,
            )
            last_mode = workflow.memory.get_last_mode(conv_id)
            route_started = time.perf_counter()
            with workflow.observability.span(
                trace_id,
                "Query Routing",
                input_data={"query": sanitized_query},
                metadata={
                    "has_user_documents": has_user_docs,
                    "knowledge_mode": effective_knowledge_mode,
                    "policy_id": policy.policy_id,
                },
            ) as route_span:
                route_decision = workflow.router.classify(
                    query=sanitized_query,
                    history=history,
                    has_user_documents=has_user_docs,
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
                route_span.output_data = {
                    "mode": route_decision.mode,
                    "skip_retrieval": route_decision.skip_retrieval,
                    "reference_type": conv_resolution.reference_type,
                }
            route_ms = (time.perf_counter() - route_started) * 1000.0
            for res_evt in conv_resolution.trace_events:
                if res_evt not in trace:
                    trace.append(res_evt)
            trace.append(f"route:{route_decision.mode}:{route_decision.reason}")
            history_for_generation = (
                history if route_decision.uses_conversation_context else []
            )
            history_for_generation = sanitize_history_for_mode(
                history_for_generation, policy
            )
            intent_spec = await resolve_response_intent_with_llm(
                sanitized_query,
                [{"role": getattr(m, "role", ""), "content": getattr(m, "content", "")} for m in history_for_generation],
                llm_client=llm,
            )
            fmt_directive = build_format_directive(intent_spec, knowledge_mode=effective_knowledge_mode)
            trace.append(
                "conversation_context:used"
                if route_decision.uses_conversation_context
                else "conversation_context:omitted"
            )

            async def _finish_general_chat(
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
                    # Strict Docs must never run General AI chat or fallback for non-casual queries.
                    checked_doc_names = list(
                        dict.fromkeys(
                            c.filename
                            for c in (checked_chunks or [])
                            if getattr(c, "filename", None)
                        )
                    )
                    async for sse_evt in _finish_conversational_gap(
                        gap_reason=fallback_reason or "general_ai_disabled_by_strict_policy",
                        avail_files=checked_doc_names or None,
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
                    trace.append(f"route_fallback:general_fallback:{fallback_reason}")
                stage = "generating"
                status_msg = (
                    "Using general AI knowledge (documents lacked sufficient evidence)..."
                    if is_fallback
                    else "Generating response via Groq..."
                )
                yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': status_msg, 'request_id': request_id})}\n\n"
                trace.append(
                    "generation:general_fallback"
                    if is_fallback
                    else ("generation:casual_conversation" if is_casual_conv else "generation:general_chat")
                )
                t_gen0 = time.perf_counter()
                generation_timings: Dict[str, float] = {}
                gen_parts: List[str] = []
                gen_chars = 0
                followup_task: Optional[asyncio.Task[List[str]]] = None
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
                with workflow.observability.span(
                    trace_id,
                    "LLM Generation and Streaming",
                    span_type="generation",
                    input_data={"query": sanitized_query},
                    metadata={
                        "model": llm.model,
                        "mode": "general_fallback" if is_fallback else "general_chat",
                        "knowledge_mode": effective_knowledge_mode,
                    },
                ) as generation_span:
                    gen_history = (
                        filter_history_for_general_ai(history_for_generation)
                        if (is_fallback or effective_knowledge_mode == "general_ai")
                        else history_for_generation
                    )
                    gen_q = build_selected_context_query(sanitized_query, request.selected_context)
                    if intent_spec.strict_json_only:
                        if is_fallback:
                            fb_kw: Dict[str, Any] = {
                                "query": gen_q,
                                "history": gen_history,
                                "available_filenames": checked_filenames or None,
                                "fallback_reason": fallback_reason,
                            }
                            fb_sig = inspect.signature(llm.generate_general_fallback).parameters
                            if fmt_directive and "format_directive" in fb_sig:
                                fb_kw["format_directive"] = fmt_directive
                            if "temperature" in fb_sig:
                                fb_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                            if "max_tokens" in fb_sig:
                                fb_kw["max_tokens"] = intent_spec.recommended_max_tokens
                            raw_json = await llm.generate_general_fallback(**fb_kw)
                        else:
                            gg_kw: Dict[str, Any] = {
                                "query": gen_q,
                                "history": gen_history,
                            }
                            gg_sig = inspect.signature(llm.generate_general).parameters
                            if "system_prompt_override" in gg_sig:
                                gg_kw["system_prompt_override"] = (
                                    CASUAL_CONVERSATION_SYSTEM_PROMPT
                                    if (is_casual_conv and effective_knowledge_mode != "general_ai")
                                    else (
                                        GENERAL_AI_MODE_SYSTEM_PROMPT
                                        if effective_knowledge_mode == "general_ai"
                                        else None
                                    )
                                )
                            if fmt_directive and "format_directive" in gg_sig:
                                gg_kw["format_directive"] = fmt_directive
                            if "temperature" in gg_sig:
                                gg_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                            if "max_tokens" in gg_sig:
                                gg_kw["max_tokens"] = intent_spec.recommended_max_tokens
                            raw_json = await llm.generate_general(**gg_kw)
                        json_res = await validate_or_repair_json(
                            raw_text=raw_json,
                            query=sanitized_query,
                            spec=intent_spec,
                            llm_client=llm,
                            context_chunks=checked_chunks,
                        )
                        validated_text = json_res.normalized_text if json_res.is_valid else raw_json
                        if json_res.is_valid:
                            trace.append("json_validated:valid")
                        json_contract_resp = normalize_response(
                            validated_text,
                            intent_spec,
                            query=sanitized_query,
                            sources=[],
                            citations=[],
                        )
                        emitted_json_text = json_contract_resp.content
                        gen_parts.append(emitted_json_text)
                        gen_chars = len(emitted_json_text)
                        streamed_any_tokens = bool(emitted_json_text.strip())
                        yield f"event: token\ndata: {json.dumps({'delta': emitted_json_text})}\n\n"
                    else:
                        if is_fallback:
                            fbs_kw: Dict[str, Any] = {
                                "query": gen_q,
                                "history": gen_history,
                                "available_filenames": checked_filenames or None,
                                "fallback_reason": fallback_reason,
                                "timing_callback": lambda name, value: generation_timings.__setitem__(name, value),
                            }
                            fbs_sig = inspect.signature(llm.generate_general_fallback_stream).parameters
                            if fmt_directive and "format_directive" in fbs_sig:
                                fbs_kw["format_directive"] = fmt_directive
                            if "temperature" in fbs_sig:
                                fbs_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                            if "max_tokens" in fbs_sig:
                                fbs_kw["max_tokens"] = intent_spec.recommended_max_tokens
                            token_iter = llm.generate_general_fallback_stream(**fbs_kw)
                        else:
                            ggs_kw: Dict[str, Any] = {
                                "query": gen_q,
                                "history": gen_history,
                                "timing_callback": lambda name, value: generation_timings.__setitem__(name, value),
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
                            ggs_sig = inspect.signature(llm.generate_general_stream).parameters
                            if fmt_directive and "format_directive" in ggs_sig:
                                ggs_kw["format_directive"] = fmt_directive
                            if "temperature" in ggs_sig:
                                ggs_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                            if "max_tokens" in ggs_sig:
                                ggs_kw["max_tokens"] = intent_spec.recommended_max_tokens
                            token_iter = llm.generate_general_stream(**ggs_kw)
                        gen_stream_guard = UnexpectedJsonStreamGuard(enabled=True)
                        streamed_any_tokens = False
                        async for tok in _iter_with_idle_timeout(
                            strip_citations_from_stream(token_iter),
                            sse_idle_timeout_s,
                        ):
                            if await http_request.is_disconnected():
                                generation_span.status = "cancelled"
                                if followup_task and not followup_task.done():
                                    followup_task.cancel()
                                return
                            gen_parts.append(tok)
                            gen_chars += len(tok)
                            emit_chunk = gen_stream_guard.feed(tok)
                            if emit_chunk:
                                if emit_chunk.strip():
                                    streamed_any_tokens = True
                                yield f"event: token\ndata: {json.dumps({'delta': emit_chunk})}\n\n"
                            if (
                                followup_task is None
                                and gen_chars >= 260
                                and llm.is_live
                                and not is_casual_conv
                            ):
                                _chat_doc_count = (
                                    len(effective_document_ids)
                                    if effective_document_ids
                                    else (1 if (effective_document_id or has_user_docs) else 0)
                                )
                                followup_task = asyncio.create_task(
                                    workflow.memory.suggest_follow_ups(
                                        query=sanitized_query,
                                        answer="".join(gen_parts)[:360],
                                        context_chunks=[],
                                        llm_client=llm,
                                        history=history,
                                        document_count=_chat_doc_count,
                                        is_casual=is_casual_conv,
                                        is_guest=False,
                                    )
                                )
                        leftover = gen_stream_guard.drain_buffered()
                        if leftover and not gen_stream_guard.buffering:
                            if leftover.strip():
                                streamed_any_tokens = True
                            yield f"event: token\ndata: {json.dumps({'delta': leftover})}\n\n"
                    generation_span.output_data = {
                        "completion_characters": gen_chars
                    }
                llm_ms = (time.perf_counter() - t_gen0) * 1000.0
                trace.append(
                    f"latency:context={conversation_context_ms:.1f}ms:route={route_ms:.1f}ms:"
                    f"prompt={generation_timings.get('prompt_construction_ms', 0.0):.1f}ms:"
                    f"ttft={generation_timings.get('llm_ttft_ms', 0.0):.1f}ms:llm_total={llm_ms:.1f}ms"
                )
                raw_complete = "".join(gen_parts) if intent_spec.strict_json_only else sanitize_non_document_citations("".join(gen_parts))
                gen_assistant_resp = normalize_response(
                    raw_complete,
                    intent_spec,
                    query=sanitized_query,
                    sources=[],
                    citations=[],
                )
                complete = gen_assistant_resp.content
                if gen_assistant_resp.metadata.get("normalized"):
                    trace.append(f"response_normalized:{gen_assistant_resp.metadata.get('normalization_reason', 'ok')}")
                if not streamed_any_tokens and complete:
                    yield f"event: token\ndata: {json.dumps({'delta': complete})}\n\n"
                source_types = resolve_source_types(
                    conversation_mode="general_chat",
                    answer=complete,
                    verified_document_citations=[],
                    conversation_context_used=route_decision.uses_conversation_context,
                    execution_trace=trace,
                )
                followup_started = time.perf_counter()
                follow_ups: List[str] = []
                if followup_task is not None:
                    try:
                        follow_ups = await asyncio.wait_for(
                            asyncio.shield(followup_task), timeout=0.5
                        )
                    except Exception:
                        if not followup_task.done():
                            followup_task.cancel()
                elif len(complete.strip()) >= 20:
                    _chat_doc_count = (
                        len(effective_document_ids)
                        if effective_document_ids
                        else (1 if (effective_document_id or has_user_docs) else 0)
                    )
                    try:
                        follow_ups = await asyncio.wait_for(
                            workflow.memory.suggest_follow_ups(
                                query=sanitized_query,
                                answer=complete,
                                context_chunks=[],
                                llm_client=llm,
                                history=history,
                                document_count=_chat_doc_count,
                                is_casual=is_casual_conv,
                                is_guest=False,
                            ),
                            timeout=0.9,
                        )
                    except Exception:
                        follow_ups = []
                followup_ms = (time.perf_counter() - followup_started) * 1000.0
                trace.append(f"latency:followups={followup_ms:.1f}ms")
                workflow.memory.add_turn(
                    conv_id,
                    sanitized_query,
                    complete,
                    knowledge_mode=effective_knowledge_mode,
                    response_mode="GENERAL_KNOWLEDGE",
                )
                workflow.memory.set_last_mode(conv_id, "general_chat")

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
                    execution_trace=trace,
                    route_reason=route_decision.reason,
                    retrieval_performed=False,
                    is_casual_conversation=is_casual_conv,
                )
                append_knowledge_mode_trace(
                    trace,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=exec_path,
                    validation_executed=is_fallback,
                    response_classification=resp_mode,
                )
                trace.append(f"10.response_delivered:{dur:.1f}ms")
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=exec_path,
                    retrieval_executed=not route_decision.skip_retrieval,
                    retrieved_chunks_count=len(checked_chunks or []),
                    evidence_sufficiency=(evidence_assessment.evidence_level if evidence_assessment is not None else "not_applicable"),
                    hybrid_fallback_triggered=is_fallback,
                    validation_executed=is_fallback,
                    response_classification=resp_mode,
                )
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
                    tenant_user_id=active_user_id,
                    provenance=provenance_obj,
                )
                experiment_mgr.record_impression(
                    experiment_id=assignment.experiment_id,
                    variant_name=assignment.variant_name,
                    user_id=active_user_id,
                    trace_id=trace_id,
                    latency_ms=dur,
                )
                gen_quality = ResponseQualityEvaluator().evaluate_response(
                    query=sanitized_query,
                    content=complete,
                    response_format=gen_assistant_resp.format,
                    intent_spec=intent_spec,
                    knowledge_mode=effective_knowledge_mode,
                    citations_count=0,
                    is_insufficient_evidence=False,
                    response_type=resp_type,
                    general_ai_leak_detected=False,
                )
                with SessionLocal() as bg_db:
                    c_row = (
                        bg_db.query(Conversation)
                        .filter(Conversation.id == conv_id)
                        .first()
                    )
                    if c_row:
                        _persist_chat_exchange(
                            bg_db,
                            c_row,
                            sanitized_query,
                            complete,
                            [],
                            [],
                            g_report.model_dump(),
                            trace,
                            effective_strategy,
                            effective_query_mode,
                            dur,
                            trace_id,
                            conversation_mode="general_chat",
                            source_types=source_types,
                            knowledge_mode_used=effective_knowledge_mode,
                            provenance=provenance_obj.model_dump(),
                            replace_message_id=request.replace_message_id,
                            generation_config=generation_config,
                            response_format=gen_assistant_resp.format,
                            response_intent=gen_assistant_resp.intent,
                            quality_evaluation=gen_quality.model_dump(),
                        )
                logger.info(
                    f"[llm-route request_id={request_id}] mode=general_chat retrieval_triggered={not route_decision.skip_retrieval} "
                    f"retrieved_chunks=0 llm_provider=groq llm_model={llm.model} "
                    f"context_ms={conversation_context_ms:.1f} route_ms={route_ms:.1f} "
                    f"prompt_ms={generation_timings.get('prompt_construction_ms', 0.0):.1f} "
                    f"ttft_ms={generation_timings.get('llm_ttft_ms', 0.0):.1f} "
                    f"llm_ms={llm_ms:.1f} total_ms={dur:.1f}"
                )
                gen_telemetry = build_mode_telemetry(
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
                    has_workspace_documents=has_user_docs,
                    strategy=effective_strategy,
                    citations_count=0,
                    response_mode=resp_mode,
                    response_type=resp_type,
                    grounding_status=ground_status,
                    document_warnings_present=bool(policy.mode == "general_ai" and is_pure_insufficient_evidence_answer(complete)),
                )
                gen_compliance = workflow.observability.record_mode_telemetry(
                    trace_id, gen_telemetry
                )
                meta_json = json.dumps(
                    {
                        "conversation_id": conv_id,
                        "trace_id": trace_id,
                        "request_id": request_id,
                        "model": llm.model,
                        "conversation_mode": "general_chat",
                        "source_types": source_types,
                        "knowledge_mode_used": effective_knowledge_mode,
                        "selected_knowledge_mode": provenance_obj.selected_knowledge_mode,
                        "response_type": provenance_obj.response_type,
                        "grounding_status": provenance_obj.grounding_status,
                        "retrieval_performed": provenance_obj.retrieval_performed,
                        "response_format": gen_assistant_resp.format,
                        "response_intent": gen_assistant_resp.intent,
                        "quality_evaluation": gen_quality.model_dump(),
                        "normalized_content": complete if gen_assistant_resp.metadata.get("normalized") else None,
                        "provenance": provenance_obj.model_dump(),
                        "latency_ms": round(dur, 2),
                        "strategy": effective_strategy,
                        "query_mode": effective_query_mode,
                        "citations": [],
                        "guardrails": g_report.model_dump(),
                        "suggested_follow_ups": follow_ups,
                        "execution_trace": trace,
                        "experiment_id": assignment.experiment_id,
                        "variant_name": assignment.variant_name,
                        "mode_telemetry": gen_telemetry,
                        "policy_compliance": gen_compliance,
                    }
                )
                async for event in _emit_response_delivery(
                    [
                        f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': [], 'citations': []})}\n\n",
                        f"event: metadata\ndata: {meta_json}\n\n",
                        "event: done\ndata: {}\n\n",
                    ],
                    sanitized_query,
                    complete,
                    mode_telemetry=gen_telemetry,
                ):
                    yield event

            async def _finish_historical_provenance() -> AsyncIterator[str]:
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
                    owner_id=active_user_id,
                )
                generation_route = hist_gen_route
                yield f"event: token\ndata: {json.dumps({'delta': hist_answer})}\n\n"

                hist_conv_mode = "rag" if hist_citations else "general_chat"
                workflow.memory.add_turn(
                    conv_id,
                    sanitized_query,
                    hist_answer,
                    citations=hist_citations,
                    sources=hist_sources,
                    knowledge_mode=effective_knowledge_mode,
                    response_mode=hist_resp_mode,
                )
                workflow.memory.set_last_mode(conv_id, hist_conv_mode)

                dur = (time.perf_counter() - start_time) * 1000.0
                hist_source_types = resolve_source_types(
                    conversation_mode=hist_conv_mode,
                    answer=hist_answer,
                    verified_document_citations=hist_citations,
                    conversation_context_used=True,
                    execution_trace=trace,
                )
                append_knowledge_mode_trace(
                    trace,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path=hist_gen_route,
                    validation_executed=bool(hist_citations),
                    response_classification=hist_resp_mode,
                )
                trace.append(f"10.response_delivered:{dur:.1f}ms")
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/chat/stream",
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
                experiment_mgr.record_impression(
                    experiment_id=assignment.experiment_id,
                    variant_name=assignment.variant_name,
                    user_id=active_user_id,
                    trace_id=trace_id,
                    latency_ms=dur,
                    unsupported=hist_report.unsupported_question,
                )
                hist_sources_dicts = [s.model_dump() for s in hist_sources]
                hist_citations_dicts = [c.model_dump() for c in hist_citations]
                with SessionLocal() as bg_db:
                    c_row = (
                        bg_db.query(Conversation)
                        .filter(Conversation.id == conv_id)
                        .first()
                    )
                    if c_row:
                        _persist_chat_exchange(
                            bg_db,
                            c_row,
                            sanitized_query,
                            hist_answer,
                            hist_sources_dicts,
                            hist_citations_dicts,
                            hist_report.model_dump(),
                            trace,
                            effective_strategy,
                            effective_query_mode,
                            dur,
                            trace_id,
                            conversation_mode=hist_conv_mode,
                            source_types=hist_source_types,
                            knowledge_mode_used=effective_knowledge_mode,
                            provenance=hist_prov.model_dump(),
                            replace_message_id=request.replace_message_id,
                            generation_config=generation_config,
                        )
                hist_telemetry = build_mode_telemetry(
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
                    has_workspace_documents=has_user_docs,
                    strategy=effective_strategy,
                    citations_count=len(hist_citations_dicts),
                    response_mode=hist_resp_mode,
                    response_type=hist_prov.response_type,
                    grounding_status=hist_prov.grounding_status,
                    document_warnings_present=bool(
                        policy.mode == "general_ai"
                        and hist_resp_mode == "INSUFFICIENT_EVIDENCE"
                    ),
                )
                hist_compliance = workflow.observability.record_mode_telemetry(
                    trace_id, hist_telemetry
                )
                hist_meta_json = json.dumps(
                    {
                        "conversation_id": conv_id,
                        "trace_id": trace_id,
                        "request_id": request_id,
                        "model": llm.model,
                        "conversation_mode": hist_conv_mode,
                        "source_types": hist_source_types,
                        "knowledge_mode_used": effective_knowledge_mode,
                        "selected_knowledge_mode": hist_prov.selected_knowledge_mode,
                        "response_type": hist_prov.response_type,
                        "grounding_status": hist_prov.grounding_status,
                        "retrieval_performed": False,
                        "provenance": hist_prov.model_dump(),
                        "latency_ms": round(dur, 2),
                        "strategy": effective_strategy,
                        "query_mode": effective_query_mode,
                        "rewritten_query": conv_resolution.rewritten_standalone_query,
                        "sub_queries": [],
                        "citations": hist_citations_dicts,
                        "guardrails": hist_report.model_dump(),
                        "suggested_follow_ups": [],
                        "execution_trace": trace,
                        "experiment_id": assignment.experiment_id,
                        "variant_name": assignment.variant_name,
                        "mode_telemetry": hist_telemetry,
                        "policy_compliance": hist_compliance,
                    }
                )
                async for event in _emit_response_delivery(
                    [
                        f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': hist_sources_dicts, 'citations': hist_citations_dicts})}\n\n",
                        f"event: metadata\ndata: {hist_meta_json}\n\n",
                        "event: done\ndata: {}\n\n",
                    ],
                    sanitized_query,
                    hist_answer,
                    mode_telemetry=hist_telemetry,
                ):
                    yield event

            if route_decision.skip_retrieval and conv_resolution.reference_type in (
                "historical_citation_lookup",
                "ambiguous_reference",
            ):
                async for sse_evt in _finish_historical_provenance():
                    yield sse_evt
                return

            if route_decision.skip_retrieval and route_decision.mode == "general_chat":
                async for sse_evt in _finish_general_chat():
                    yield sse_evt
                return

            if not policy.retrieval_enabled:
                # Defensive backstop: General AI Mode must never enter retrieval.
                async for sse_evt in _finish_general_chat():
                    yield sse_evt
                return

            stage = "query_processing"
            yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Analyzing query & conversation context...', 'request_id': request_id})}\n\n"

            t_qt0 = time.perf_counter()
            trace.append(f"query_intelligence:{effective_query_mode}")
            transformed_query = sanitized_query
            sub_queries: List[str] = []

            with workflow.observability.span(
                trace_id,
                "Query Processing",
                input_data={"query": sanitized_query},
                metadata={"query_mode": effective_query_mode},
            ) as query_span:
                if effective_query_mode == "rewrite":
                    transformed_query = await workflow.transformer.rewrite_query(
                        sanitized_query, history_for_generation
                    )
                    if not route_decision.uses_conversation_context and transformed_query == sanitized_query:
                        trace.append("query_rewrite_skipped:self_contained_query")
                    if detect_comparison_or_compound_query(transformed_query):
                        sub_queries = await workflow.transformer.decompose_query(
                            transformed_query
                        )
                        if len(sub_queries) > 1:
                            trace.append(f"comparison_decompose:{len(sub_queries)}")
                        else:
                            sub_queries = []
                elif effective_query_mode == "decompose":
                    sub_queries = await workflow.transformer.decompose_query(
                        sanitized_query
                    )
                elif effective_query_mode == "multi_query":
                    sub_queries = await workflow.transformer.generate_multi_queries(
                        sanitized_query
                    )
                elif effective_query_mode == "hyde":
                    hypo = await workflow.transformer.generate_hyde(sanitized_query)
                    sub_queries = [sanitized_query, hypo]
                elif effective_query_mode == "step_back":
                    sb = await workflow.transformer.generate_step_back_query(
                        sanitized_query
                    )
                    sub_queries = [sanitized_query, sb]
                query_span.output_data = {
                    "rewritten": transformed_query != sanitized_query,
                    "sub_query_count": len(sub_queries),
                }
            query_transform_ms = (time.perf_counter() - t_qt0) * 1000.0

            if await http_request.is_disconnected():
                logger.info(
                    f"[rag request_id={request_id}] Client disconnected after query_processing"
                )
                return

            # Stage 2: Embedding, Vector Retrieval & Reranking (off event loop!)
            stage = "retrieving"
            yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Retrieving passages & reranking evidence...', 'request_id': request_id})}\n\n"

            retrieval_top_k = (
                max(effective_top_k, 8)
                if (is_document_overview_query(transformed_query) or len(sub_queries) >= 2)
                else effective_top_k
            )
            t_ret0 = time.perf_counter()
            dense_ms = 0.0
            embed_ms = 0.0
            rerank_ms = 0.0
            retrieval_failed = False
            retrieval_error_msg = ""
            retrieved_chunks = []
            stale_note: Optional[str] = None
            exhaustive_mode_active = False
            exhaustive_context_note: Optional[str] = None
            section_evidence_note: Optional[str] = None

            with workflow.observability.span(
                trace_id,
                "Retrieval",
                span_type="retrieval",
                input_data={"query": transformed_query},
                metadata={"strategy": effective_strategy, "top_k": retrieval_top_k},
            ) as retrieval_span:
                try:
                    retrieval_executed = True
                    from app.retrieval.exhaustive import retrieve_exhaustive_chunks

                    ex_chunks, ex_spec, ex_note = await anyio.to_thread.run_sync(
                        lambda: retrieve_exhaustive_chunks(
                            workflow.retriever.bm25_index,
                            query=sanitized_query,
                            user_id=active_user_id,
                            workspace_id=conv_ws_id,
                            document_id=effective_document_id,
                            document_ids=effective_document_ids,
                        )
                    )
                    if ex_spec.is_exhaustive and ex_chunks:
                        retrieved_chunks = ex_chunks
                        exhaustive_mode_active = True
                        exhaustive_context_note = ex_note
                        dense_search_executed = False
                        bm25_executed = True
                        reranking_executed = False
                        trace.append(
                            f"retrieval:exhaustive:chunks={len(ex_chunks)}:pages={ex_spec.target_pages or 'all'}"
                        )
                    elif sub_queries:
                        dense_search_executed = effective_strategy in (
                            "dense",
                            "hybrid",
                            "hybrid_rerank",
                        )
                        bm25_executed = effective_strategy in (
                            "bm25",
                            "hybrid",
                            "hybrid_rerank",
                        )
                        reranking_executed = effective_strategy == "hybrid_rerank"
                        retrieved_chunks = (
                            await workflow.multi_retriever.execute_multi_search(
                                queries=sub_queries,
                                top_k=retrieval_top_k,
                                strategy=effective_strategy,
                                document_id=effective_document_id,
                                document_ids=effective_document_ids,
                                user_id=active_user_id,
                                workspace_id=conv_ws_id,
                                score_threshold=effective_threshold,
                                original_query=sanitized_query,
                            )
                        )
                    else:
                        ret_resp = await anyio.to_thread.run_sync(
                            lambda: workflow.retriever.search_with_metrics(
                                query=transformed_query,
                                top_k=retrieval_top_k,
                                strategy=effective_strategy,
                                document_id=effective_document_id,
                                document_ids=effective_document_ids,
                                user_id=active_user_id,
                                workspace_id=conv_ws_id,
                                score_threshold=effective_threshold,
                                stage_callback=_record_retrieval_stage,
                            )
                        )
                        retrieved_chunks = ret_resp.results
                        embed_ms = float(ret_resp.metrics.embed_latency_ms or 0.0)
                        dense_ms = float(ret_resp.metrics.dense_latency_ms or 0.0)
                        bm25_ms = float(ret_resp.metrics.bm25_latency_ms or 0.0)
                        rerank_ms = float(ret_resp.metrics.rerank_latency_ms or 0.0)
                        dense_search_executed = bool(
                            getattr(
                                ret_resp.metrics,
                                "dense_search_executed",
                                effective_strategy in ("dense", "hybrid", "hybrid_rerank"),
                            )
                        )
                        bm25_executed = bool(
                            getattr(
                                ret_resp.metrics,
                                "bm25_executed",
                                effective_strategy in ("bm25", "hybrid", "hybrid_rerank"),
                            )
                        )
                        reranking_executed = bool(
                            getattr(
                                ret_resp.metrics,
                                "reranking_executed",
                                effective_strategy == "hybrid_rerank",
                            )
                        )
                        retrieval_span.metadata.update(
                            {
                                "embed_latency_ms": ret_resp.metrics.embed_latency_ms,
                                "dense_latency_ms": ret_resp.metrics.dense_latency_ms,
                                "bm25_latency_ms": ret_resp.metrics.bm25_latency_ms,
                                "rerank_latency_ms": ret_resp.metrics.rerank_latency_ms,
                            }
                        )
                    # For structured profile/section queries (projects, internships, tech stack,
                    # achievements, project comparison, application email), organize full tenant-scoped
                    # section chunks so bullets stay grouped with their owning headings and projects
                    # are never mixed with internships.
                    if not exhaustive_mode_active and retrieved_chunks is not None:
                        from app.intelligence.evidence_organizer import (
                            build_semantic_evidence_brief,
                            expand_section_evidence,
                        )

                        sec_chunks, sec_plan, sec_applied = await anyio.to_thread.run_sync(
                            lambda: expand_section_evidence(
                                workflow.retriever.bm25_index,
                                query=sanitized_query,
                                retrieved_chunks=retrieved_chunks,
                                user_id=active_user_id,
                                workspace_id=conv_ws_id,
                                document_id=effective_document_id,
                                document_ids=effective_document_ids,
                            )
                        )
                        if sec_applied and sec_chunks:
                            retrieved_chunks = sec_chunks
                            section_evidence_note = build_semantic_evidence_brief(
                                sec_chunks, sec_plan, query=sanitized_query
                            )
                            trace.append(
                                f"evidence:section_organized:{sec_plan.intent}:chunks={len(sec_chunks)}"
                            )
                    retrieval_span.output_data = {
                        "returned_count": len(retrieved_chunks)
                    }
                except VectorStoreError as vs_err:
                    retrieval_span.status = "failed"
                    retrieval_span.level = "ERROR"
                    retrieval_span.status_message = str(vs_err)
                    retrieval_failed = True
                    retrieval_error_msg = f"Vector database retrieval failed: {vs_err}"
                    logger.error(
                        f"[rag request_id={request_id}] VectorStoreError: {vs_err}"
                    )
                except Exception as gen_err:
                    retrieval_span.status = "failed"
                    retrieval_span.level = "ERROR"
                    retrieval_span.status_message = str(gen_err)
                    retrieval_failed = True
                    retrieval_error_msg = f"Retrieval failed unexpectedly: {gen_err}"
                    logger.error(
                        f"[rag request_id={request_id}] Retrieval exception: {gen_err}"
                    )

            retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0

            if retrieval_failed:
                trace.append(f"retrieval_error:{retrieval_error_msg[:60]}")
                yield f"event: status\ndata: {json.dumps({'stage': 'error', 'message': retrieval_error_msg, 'request_id': request_id})}\n\n"
                yield f"event: token\ndata: {json.dumps({'delta': retrieval_error_msg})}\n\n"
                report = GuardrailReport(
                    input_safe=True,
                    unsupported_question=False,  # Database / network failure, NOT unsupported question
                    is_grounded=False,
                    hallucination_risk="low",
                    warnings=[retrieval_error_msg],
                    tenant_user_id=active_user_id,
                )
                dur = (time.perf_counter() - start_time) * 1000.0
                err_telemetry = build_mode_telemetry(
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
                    has_workspace_documents=has_user_docs,
                    strategy=effective_strategy,
                    citations_count=0,
                    response_mode="INSUFFICIENT_EVIDENCE",
                )
                err_compliance = workflow.observability.record_mode_telemetry(
                    trace_id, err_telemetry
                )
                workflow.observability.finalize_trace(
                    trace_id,
                    sanitized_query,
                    retrieval_error_msg,
                    model=llm.model,
                    status="failed",
                    mode_telemetry=err_telemetry,
                )
                yield f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': [], 'citations': []})}\n\n"
                yield f"event: metadata\ndata: {json.dumps({'conversation_id': conv_id, 'trace_id': trace_id, 'request_id': request_id, 'latency_ms': round(dur, 2), 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'execution_trace': trace, 'mode_telemetry': err_telemetry, 'policy_compliance': err_compliance})}\n\n"
                yield "event: done\ndata: {}\n\n"
                return

            if effective_suggestion_evidence is not None and not retrieval_failed:
                ev_check = await anyio.to_thread.run_sync(
                    lambda: verify_live_suggestion_evidence_auth(
                        provenance=effective_suggestion_evidence,
                        owner_id=active_user_id,
                        workspace_id=conv_ws_id,
                        active_document_id=effective_document_id,
                        active_document_ids=effective_document_ids,
                    )
                )
                stale_note = ev_check.stale_explanation
                if stale_note:
                    trace.append("suggestion_evidence:stale_or_missing")
                if ev_check.verified_chunks:
                    retrieved_chunks = merge_verified_and_retrieved_chunks(
                        ev_check.verified_chunks,
                        retrieved_chunks,
                        limit=max(retrieval_top_k, 8),
                    )
                    trace.append(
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
                trace.append(
                    f"historical_sources_retained:count={len(conv_resolution.historical_sources)}"
                )

            retrieved_count = len(retrieved_chunks)
            trace.append(f"2.query_embedded:{embed_ms:.1f}ms")
            trace.append(f"3.vector_search_completed:{dense_ms:.1f}ms")
            trace.append(f"4.retrieved_chunks:{retrieved_count}")
            trace.append(f"5.reranking_completed:{rerank_ms:.1f}ms")

            if await http_request.is_disconnected():
                logger.info(
                    f"[rag request_id={request_id}] Client disconnected after retrieval"
                )
                return

            async def _finish_conversational_gap(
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
                    trace.append(f"conversational_gap:{gap_reason}")
                    gap_parts: List[str] = []
                    gap_kwargs: Dict[str, Any] = {
                        "query": gap_query,
                        "history": history_for_generation,
                        "available_filenames": avail_files,
                    }
                    gap_sig = inspect.signature(llm.generate_conversational_gap_stream).parameters
                    if "strict_mode" in gap_sig:
                        gap_kwargs["strict_mode"] = strict_refusal_mode
                    async for tok in llm.generate_conversational_gap_stream(**gap_kwargs):
                        if await http_request.is_disconnected():
                            return
                        gap_parts.append(tok)
                        if not strict_refusal_mode:
                            yield f"event: token\ndata: {json.dumps({'delta': tok})}\n\n"
                    gap_answer = "".join(gap_parts)
                    if strict_refusal_mode:
                        strict_fallback = (
                            f"{stale_note} {UNSUPPORTED_REFUSAL_MESSAGE}"
                            if stale_note
                            else UNSUPPORTED_REFUSAL_MESSAGE
                        )
                        gap_answer, leaked = strip_general_knowledge_from_strict_answer(
                            gap_answer, strict_fallback
                        )
                        if leaked:
                            general_ai_leak_detected = True
                            trace.append("strict_policy:stripped_general_knowledge")
                        yield f"event: token\ndata: {json.dumps({'delta': gap_answer})}\n\n"
                else:
                    gap_answer = (
                        f"{stale_note} {UNSUPPORTED_REFUSAL_MESSAGE}"
                        if stale_note
                        else UNSUPPORTED_REFUSAL_MESSAGE
                    )
                    yield f"event: token\ndata: {json.dumps({'delta': gap_answer})}\n\n"

                workflow.memory.add_turn(
                    conv_id,
                    sanitized_query,
                    gap_answer,
                    knowledge_mode=effective_knowledge_mode,
                    response_mode="INSUFFICIENT_EVIDENCE",
                )
                workflow.memory.set_last_mode(conv_id, "rag")

                checked_doc_refs = (
                    evidence_assessment.checked_document_references
                    if evidence_assessment is not None
                    else (
                        [
                            RetrievedDocumentReference(filename=fn, chunk_count=0)
                            for fn in (avail_files or [])
                        ]
                        or _list_checked_document_references(
                            active_user_id,
                            conv_ws_id,
                            effective_document_id,
                            effective_document_ids,
                        )
                    )
                )
                append_knowledge_mode_trace(
                    trace,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_insufficient_evidence" if effective_knowledge_mode == "strict_document" else "rag_insufficient_evidence",
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_insufficient_evidence" if effective_knowledge_mode == "strict_document" else "rag_insufficient_evidence",
                    retrieval_executed=True,
                    retrieved_chunks_count=len(checked_chunks_for_gap or []),
                    evidence_sufficiency=(evidence_assessment.evidence_level if evidence_assessment is not None else "insufficient"),
                    hybrid_fallback_triggered=False,
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                provenance_obj = resolve_response_provenance(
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
                    tenant_user_id=active_user_id,
                    provenance=provenance_obj,
                )
                dur = (time.perf_counter() - start_time) * 1000.0
                gap_mode = "rag"
                source_types = resolve_source_types(
                    conversation_mode=gap_mode,
                    answer=gap_answer,
                    verified_document_citations=[],
                    conversation_context_used=route_decision.uses_conversation_context,
                    execution_trace=trace,
                )
                experiment_mgr.record_impression(
                    experiment_id=assignment.experiment_id,
                    variant_name=assignment.variant_name,
                    user_id=active_user_id,
                    trace_id=trace_id,
                    latency_ms=dur,
                    unsupported=True,
                )
                with SessionLocal() as bg_db:
                    c_row = (
                        bg_db.query(Conversation)
                        .filter(Conversation.id == conv_id)
                        .first()
                    )
                    if c_row:
                        _persist_chat_exchange(
                            bg_db,
                            c_row,
                            sanitized_query,
                            gap_answer,
                            [],
                            [],
                            report.model_dump(),
                            trace,
                            effective_strategy,
                            effective_query_mode,
                            dur,
                            trace_id,
                            conversation_mode=gap_mode,
                            source_types=source_types,
                            knowledge_mode_used=effective_knowledge_mode,
                            provenance=provenance_obj.model_dump(),
                            replace_message_id=request.replace_message_id,
                            generation_config=generation_config,
                        )
                gap_telemetry = build_mode_telemetry(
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
                    has_workspace_documents=has_user_docs,
                    strategy=effective_strategy,
                    citations_count=0,
                    response_mode="INSUFFICIENT_EVIDENCE",
                    response_type="insufficient_evidence",
                    grounding_status="insufficient",
                    document_warnings_present=bool(policy.mode == "general_ai"),
                    general_ai_leak_detected=general_ai_leak_detected,
                )
                gap_compliance = workflow.observability.record_mode_telemetry(
                    trace_id, gap_telemetry
                )
                logger.info(
                    f"[rag request_id={request_id}] conversational_gap user={active_user_id} "
                    f"qt_ms={query_transform_ms:.1f} embed_ms={embed_ms:.1f} ret_ms={retrieval_ms:.1f} "
                    f"rerank_ms={rerank_ms:.1f} total_ms={dur:.1f} chunks={retrieved_count} reason={gap_reason}"
                )
                async for event in _emit_response_delivery(
                    [
                        f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': [], 'citations': []})}\n\n",
                        f"event: metadata\ndata: {json.dumps({'conversation_id': conv_id, 'trace_id': trace_id, 'request_id': request_id, 'latency_ms': round(dur, 2), 'citations': [], 'guardrails': report.model_dump(), 'execution_trace': trace, 'conversation_mode': gap_mode, 'source_types': source_types, 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': provenance_obj.selected_knowledge_mode, 'response_type': provenance_obj.response_type, 'grounding_status': provenance_obj.grounding_status, 'retrieval_performed': provenance_obj.retrieval_performed, 'provenance': provenance_obj.model_dump(), 'mode_telemetry': gap_telemetry, 'policy_compliance': gap_compliance})}\n\n",
                        "event: done\ndata: {}\n\n",
                    ],
                    sanitized_query,
                    gap_answer,
                    mode_telemetry=gap_telemetry,
                ):
                    yield event

            if retrieved_count == 0:
                evidence_gate_executed = True
                checked_refs_empty = _list_checked_document_references(
                    active_user_id,
                    conv_ws_id,
                    effective_document_id,
                    effective_document_ids,
                )
                if (
                    policy.general_ai_fallback_allowed
                    and route_decision.allow_general_fallback
                    and not stale_note
                ):
                    empty_assessment = workflow.relevance_gate.assess_evidence(
                        query=transformed_query,
                        chunks=[],
                        score_threshold=effective_threshold,
                        sub_queries=sub_queries or None,
                    )
                    async for sse_evt in _finish_general_chat(
                        fallback_reason="empty_retrieval",
                        checked_chunks=[],
                        checked_doc_refs=checked_refs_empty,
                        evidence_assessment=empty_assessment,
                    ):
                        yield sse_evt
                    return
                diag_code, diag_msg = _diagnose_empty_retrieval(
                    active_user_id,
                    conv_ws_id,
                    effective_document_id,
                    effective_document_ids,
                )
                if stale_note:
                    diag_msg = f"{stale_note} {diag_msg}"
                if diag_code == "no_matching_passages" and llm.is_live:
                    checked_files = [
                        ref.filename for ref in checked_refs_empty
                    ] or _list_checked_filenames(
                        active_user_id,
                        conv_ws_id,
                        effective_document_id,
                        document_ids=effective_document_ids,
                    )
                    async for sse_evt in _finish_conversational_gap(
                        "no_matching_passages", avail_files=checked_files or None
                    ):
                        yield sse_evt
                    return
                if diag_code == "no_documents" and effective_knowledge_mode == "strict_document" and not stale_note:
                    diag_msg = (
                        f"{UNSUPPORTED_REFUSAL_MESSAGE} "
                        "No uploaded documents are indexed in this workspace for Strict Document Mode. "
                        "Upload or select relevant files, or switch to Hybrid or General AI Mode."
                    )
                trace.append(f"retrieval_empty:{diag_code}")
                append_knowledge_mode_trace(
                    trace,
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_empty_retrieval" if effective_knowledge_mode == "strict_document" else "rag_empty_retrieval",
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                yield f"event: token\ndata: {json.dumps({'delta': diag_msg})}\n\n"
                is_unsupported = (
                    (diag_code == "no_matching_passages")
                    or bool(stale_note)
                    or effective_knowledge_mode == "strict_document"
                )
                log_knowledge_mode_decision(
                    request_id=request_id,
                    endpoint="/api/v1/chat/stream",
                    knowledge_mode=effective_knowledge_mode,
                    execution_path="strict_empty_retrieval" if effective_knowledge_mode == "strict_document" else "rag_empty_retrieval",
                    retrieval_executed=True,
                    retrieved_chunks_count=0,
                    evidence_sufficiency="insufficient",
                    hybrid_fallback_triggered=False,
                    validation_executed=True,
                    response_classification="INSUFFICIENT_EVIDENCE",
                )
                provenance_empty = resolve_response_provenance(
                    answer_source="INSUFFICIENT_EVIDENCE",
                    knowledge_mode=effective_knowledge_mode,
                    document_references=checked_refs_empty,
                    evidence_available=False,
                    general_knowledge_used=False,
                    fallback_reason=diag_code,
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
                    warnings=[diag_code],
                    tenant_user_id=active_user_id,
                    provenance=provenance_empty,
                )
                dur = (time.perf_counter() - start_time) * 1000.0
                with SessionLocal() as bg_db:
                    c_row = (
                        bg_db.query(Conversation)
                        .filter(Conversation.id == conv_id)
                        .first()
                    )
                    if c_row:
                        _persist_chat_exchange(
                            bg_db,
                            c_row,
                            sanitized_query,
                            diag_msg,
                            [],
                            [],
                            report.model_dump(),
                            trace,
                            effective_strategy,
                            effective_query_mode,
                            dur,
                            trace_id,
                            knowledge_mode_used=effective_knowledge_mode,
                            provenance=provenance_empty.model_dump(),
                            replace_message_id=request.replace_message_id,
                            generation_config=generation_config,
                        )
                empty_telemetry = build_mode_telemetry(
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
                    has_workspace_documents=has_user_docs,
                    strategy=effective_strategy,
                    citations_count=0,
                    response_mode="INSUFFICIENT_EVIDENCE",
                    response_type="insufficient_evidence",
                    grounding_status="insufficient",
                    document_warnings_present=bool(policy.mode == "general_ai"),
                )
                empty_compliance = workflow.observability.record_mode_telemetry(
                    trace_id, empty_telemetry
                )
                async for event in _emit_response_delivery(
                    [
                        f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': [], 'citations': []})}\n\n",
                        f"event: metadata\ndata: {json.dumps({'conversation_id': conv_id, 'trace_id': trace_id, 'request_id': request_id, 'latency_ms': round(dur, 2), 'citations': [], 'guardrails': report.model_dump(), 'knowledge_mode_used': effective_knowledge_mode, 'selected_knowledge_mode': provenance_empty.selected_knowledge_mode, 'response_type': provenance_empty.response_type, 'grounding_status': provenance_empty.grounding_status, 'retrieval_performed': provenance_empty.retrieval_performed, 'provenance': provenance_empty.model_dump(), 'execution_trace': trace, 'mode_telemetry': empty_telemetry, 'policy_compliance': empty_compliance})}\n\n",
                        "event: done\ndata: {}\n\n",
                    ],
                    sanitized_query,
                    diag_msg,
                    mode_telemetry=empty_telemetry,
                ):
                    yield event
                return

            # Retrieval Observability Logging
            dense_scores = [
                round(c.dense_score, 4)
                for c in retrieved_chunks
                if c.dense_score is not None
            ]
            final_scores = [round(c.score, 4) for c in retrieved_chunks]
            logger.info(
                f"[rag-observability request_id={request_id}] "
                f"doc_id={request.document_id} collection={settings.QDRANT_COLLECTION_NAME} "
                f"model={settings.EMBEDDING_MODEL_NAME} dim={settings.EMBEDDING_DIMENSION} "
                f"embed_ms={embed_ms:.1f} dense_ms={dense_ms:.1f} bm25_ms={bm25_ms:.1f} "
                f"rrf_ms={retrieval_stage_timings.get('Reciprocal Rank Fusion', 0.0):.1f} "
                f"rerank_ms={rerank_ms:.1f} "
                f"retrieval_ms={retrieval_ms:.1f} chunks={retrieved_count} "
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
            if guardrails_active:
                stage = "relevance_gate"
                with workflow.observability.span(
                    trace_id,
                    "Relevance Filtering",
                    span_type="guardrail",
                    metadata={"score_threshold": effective_threshold},
                ) as relevance_span:
                    evidence_assessment = workflow.relevance_gate.assess_evidence(
                        query=transformed_query,
                        chunks=retrieved_chunks,
                        score_threshold=effective_threshold,
                        sub_queries=comp_sub_queries or None,
                    )
                    surviving = evidence_assessment.surviving_chunks
                    is_supported = evidence_assessment.is_supported
                    reason = evidence_assessment.reason
                    relevance_span.output_data = {
                        "supported": is_supported,
                        "evidence_level": evidence_assessment.evidence_level,
                        "input_count": len(retrieved_chunks),
                        "returned_count": len(surviving),
                    }
                trace.append(
                    f"relevance_gate:{'supported' if is_supported else 'unsupported'}:{evidence_assessment.evidence_level}"
                )
                if not is_supported and hasattr(workflow.retriever, "search_secondary_targeted"):
                    sec_hits = await anyio.to_thread.run_sync(
                        lambda: workflow.retriever.search_secondary_targeted(
                            query=sanitized_query,
                            top_k=max(int(request.top_k or 4), 4),
                            document_id=effective_document_id,
                            document_ids=effective_document_ids,
                            user_id=active_user_id,
                            workspace_id=conv_ws_id,
                        )
                    )
                    if sec_hits:
                        merged_sec = merge_verified_and_retrieved_chunks(
                            sec_hits, retrieved_chunks, limit=max(len(sec_hits) + len(retrieved_chunks), 8)
                        )
                        sec_assessment = workflow.relevance_gate.assess_evidence(
                            query=sanitized_query,
                            chunks=merged_sec,
                            score_threshold=effective_threshold,
                            sub_queries=comp_sub_queries or None,
                        )
                        if sec_assessment.is_supported:
                            retrieved_chunks = merged_sec
                            checked_chunks = list(merged_sec)
                            evidence_assessment = sec_assessment
                            surviving = sec_assessment.surviving_chunks
                            is_supported = True
                            reason = sec_assessment.reason
                            trace.append(f"retrieval:secondary_targeted:recovered={len(sec_hits)}")

                if not is_supported:
                    if (
                        policy.general_ai_fallback_allowed
                        and route_decision.allow_general_fallback
                        and not stale_note
                    ):
                        async for sse_evt in _finish_general_chat(
                            fallback_reason=reason or "insufficient_document_evidence",
                            checked_chunks=checked_chunks,
                            checked_doc_refs=evidence_assessment.checked_document_references,
                            evidence_assessment=evidence_assessment,
                        ):
                            yield sse_evt
                        return
                    candidate_files = list(
                        dict.fromkeys(
                            c.filename for c in retrieved_chunks if c.filename
                        )
                    )
                    async for sse_evt in _finish_conversational_gap(
                        reason or "Unsupported question",
                        avail_files=candidate_files,
                        checked_chunks_for_gap=checked_chunks,
                        evidence_assessment=evidence_assessment,
                    ):
                        yield sse_evt
                    return
                retrieved_chunks = surviving
            else:
                evidence_assessment = workflow.relevance_gate.assess_evidence(
                    query=transformed_query,
                    chunks=retrieved_chunks,
                    score_threshold=effective_threshold,
                    sub_queries=comp_sub_queries or None,
                )

            # Stage 3: Context Assembly & LLM Token Streaming
            with workflow.observability.span(
                trace_id,
                "Context Assembly",
                input_data={"retrieved_count": len(retrieved_chunks)},
            ) as context_span:
                context_chars = sum(len(c.text) for c in retrieved_chunks)
                context_span.output_data = {"context_characters": context_chars}
            trace.append(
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
                    f"[rag request_id={request_id}] context_assembled chunks={chunk_summary} context_chars={context_chars}"
                )

            stage = "generating"
            yield f"event: status\ndata: {json.dumps({'stage': stage, 'message': 'Synthesizing grounded response...', 'request_id': request_id})}\n\n"
            trace.append("7.llm_generation_started")

            t_llm0 = time.perf_counter()
            generation_timings: Dict[str, float] = {}
            full_answer_parts: List[str] = []
            rag_chars = 0
            rag_followup_task: Optional[asyncio.Task[List[str]]] = None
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
                trace.append("generation:hybrid_synthesis")

            with workflow.observability.span(
                trace_id,
                "LLM Generation and Streaming",
                span_type="generation",
                input_data={"query": sanitized_query},
                metadata={"model": llm.model, "hybrid_mode": use_hybrid_prompt},
            ) as generation_span:
                generation_prompt_query = build_comparison_generation_query(
                    build_selected_context_query(
                        sanitized_query, request.selected_context
                    ),
                    retrieved_chunks,
                    components=comp_sub_queries,
                    stale_note=stale_note,
                )
                writing_plan = None
                if intent_spec.strict_json_only:
                    gen_kw: Dict[str, Any] = {
                        "query": generation_prompt_query,
                        "context_chunks": retrieved_chunks,
                        "history": history_for_generation,
                    }
                    g_sig = inspect.signature(llm.generate).parameters
                    if use_hybrid_prompt and "hybrid_mode" in g_sig:
                        gen_kw["hybrid_mode"] = True
                    if allow_hybrid_fallback and "allow_hybrid_fallback" in g_sig:
                        gen_kw["allow_hybrid_fallback"] = True
                    if fmt_directive and "format_directive" in g_sig:
                        gen_kw["format_directive"] = fmt_directive
                    if "temperature" in g_sig:
                        gen_kw["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                    if "max_tokens" in g_sig:
                        gen_kw["max_tokens"] = intent_spec.recommended_max_tokens
                    raw_json = await llm.generate(**gen_kw)
                    json_res = await validate_or_repair_json(
                        raw_text=raw_json,
                        query=sanitized_query,
                        spec=intent_spec,
                        llm_client=llm,
                        context_chunks=retrieved_chunks,
                    )
                    validated_json = json_res.normalized_text if json_res.is_valid else raw_json
                    if json_res.is_valid:
                        trace.append("json_validated:valid")
                    rag_json_contract = normalize_response(
                        validated_json,
                        intent_spec,
                        query=sanitized_query,
                        sources=retrieved_chunks,
                        citations=[],
                    )
                    emitted_rag_json = rag_json_contract.content
                    full_answer_parts.append(emitted_rag_json)
                    rag_chars = len(emitted_rag_json)
                    rag_streamed_any = bool(emitted_rag_json.strip())
                    yield f"event: token\ndata: {json.dumps({'delta': emitted_rag_json})}\n\n"
                else:
                    stream_kwargs: Dict[str, Any] = {
                        "query": generation_prompt_query,
                        "context_chunks": retrieved_chunks,
                        "history": history_for_generation,
                        "timing_callback": lambda name, value: generation_timings.__setitem__(name, value),
                    }
                    sig_params = inspect.signature(llm.generate_stream).parameters
                    if use_hybrid_prompt and "hybrid_mode" in sig_params:
                        stream_kwargs["hybrid_mode"] = True
                    if allow_hybrid_fallback and "allow_hybrid_fallback" in sig_params:
                        stream_kwargs["allow_hybrid_fallback"] = True
                    from app.intelligence.writing_intelligence import (
                        build_writing_plan,
                        build_writing_plan_directive,
                    )

                    writing_plan = build_writing_plan(
                        sanitized_query,
                        retrieved_chunks,
                        history_for_generation,
                        owner_id=str(active_user_id or ""),
                        workspace_id=str(conv_ws_id or ""),
                    )
                    writing_plan_note = (
                        build_writing_plan_directive(writing_plan)
                        if writing_plan.artifact_type != "none"
                        else ""
                    )
                    if writing_plan.artifact_type != "none":
                        trace.append(
                            f"writing_plan:{writing_plan.artifact_type}:{writing_plan.recipient_category}:{writing_plan.technical_depth}"
                        )
                    _extra_notes = [n for n in (exhaustive_context_note, section_evidence_note, writing_plan_note) if n]
                    eff_fmt_directive = "\n\n".join([d for d in (fmt_directive, *_extra_notes) if d])
                    if eff_fmt_directive and "format_directive" in sig_params:
                        stream_kwargs["format_directive"] = eff_fmt_directive
                    if "temperature" in sig_params:
                        stream_kwargs["temperature"] = intent_spec.recommended_temperature(effective_knowledge_mode)
                    if "max_tokens" in sig_params:
                        stream_kwargs["max_tokens"] = (
                            max(intent_spec.recommended_max_tokens, 4096)
                            if exhaustive_mode_active
                            else intent_spec.recommended_max_tokens
                        )
                    rag_stream_guard = UnexpectedJsonStreamGuard(enabled=True)
                    rag_streamed_any = False
                    _raw_rag_stream = llm.generate_stream(**stream_kwargs)
                    if writing_plan.artifact_type != "none" and writing_plan.should_omit_inline_citations:
                        _raw_rag_stream = strip_citations_from_stream(_raw_rag_stream)
                    async for token in _iter_with_idle_timeout(
                        _raw_rag_stream,
                        sse_idle_timeout_s,
                    ):
                        if await http_request.is_disconnected():
                            generation_span.status = "cancelled"
                            if rag_followup_task and not rag_followup_task.done():
                                rag_followup_task.cancel()
                            logger.info(
                                f"[rag request_id={request_id}] Client disconnected mid-stream"
                            )
                            return
                        full_answer_parts.append(token)
                        rag_chars += len(token)
                        emit_tok = rag_stream_guard.feed(token)
                        if emit_tok:
                            if emit_tok.strip():
                                rag_streamed_any = True
                            yield f"event: token\ndata: {json.dumps({'delta': emit_tok})}\n\n"
                        if (
                            rag_followup_task is None
                            and rag_chars >= 260
                            and llm.is_live
                        ):
                            _rag_doc_count = (
                                len(effective_document_ids)
                                if effective_document_ids
                                else (1 if (effective_document_id or has_user_docs) else 0)
                            )
                            rag_followup_task = asyncio.create_task(
                                workflow.memory.suggest_follow_ups(
                                    query=sanitized_query,
                                    answer="".join(full_answer_parts)[:360],
                                    context_chunks=retrieved_chunks,
                                    llm_client=llm,
                                    history=history,
                                    document_count=_rag_doc_count,
                                    is_casual=False,
                                    is_guest=False,
                                )
                            )
                    rag_leftover = rag_stream_guard.drain_buffered()
                    if rag_leftover and not rag_stream_guard.buffering:
                        if rag_leftover.strip():
                            rag_streamed_any = True
                        yield f"event: token\ndata: {json.dumps({'delta': rag_leftover})}\n\n"
                generation_span.output_data = {
                    "completion_characters": rag_chars
                }
            llm_ms = (time.perf_counter() - t_llm0) * 1000.0
            trace.append(f"8.llm_generation_completed:{llm_ms:.1f}ms")
            trace.append(
                f"latency:context={conversation_context_ms:.1f}ms:route={route_ms:.1f}ms:"
                f"query_transform={query_transform_ms:.1f}ms:embed={embed_ms:.1f}ms:"
                f"dense={dense_ms:.1f}ms:bm25={bm25_ms:.1f}ms:"
                f"rrf={retrieval_stage_timings.get('Reciprocal Rank Fusion', 0.0):.1f}ms:"
                f"rerank={rerank_ms:.1f}ms:"
                f"prompt={generation_timings.get('prompt_construction_ms', 0.0):.1f}ms:"
                f"ttft={generation_timings.get('llm_ttft_ms', 0.0):.1f}ms"
            )

            stage = "output_guard"
            complete_answer = "".join(full_answer_parts)
            if not policy.general_ai_enabled:
                complete_answer, stripped_leak = strip_general_knowledge_from_strict_answer(
                    complete_answer, UNSUPPORTED_REFUSAL_MESSAGE
                )
                if stripped_leak:
                    general_ai_leak_detected = True
                    trace.append("strict_policy:stripped_general_knowledge")
            with workflow.observability.span(
                trace_id,
                "Grounding Validation and Citation Extraction",
                span_type="guardrail",
            ) as validation_span:
                allow_elab = bool(
                    intent_spec.wants_detailed
                    or intent_spec.wants_examples
                    or intent_spec.wants_code
                    or intent_spec.format_kind in ("table", "bullets", "steps", "summary")
                )
                og_kwargs: Dict[str, Any] = {
                    "answer": complete_answer,
                    "chunks": retrieved_chunks,
                }
                og_sig = inspect.signature(workflow.output_guard.validate).parameters
                if "allow_elaboration" in og_sig:
                    og_kwargs["allow_elaboration"] = allow_elab
                if "strict_json_only" in og_sig:
                    og_kwargs["strict_json_only"] = intent_spec.strict_json_only
                if "query" in og_sig:
                    og_kwargs["query"] = sanitized_query
                output_val, citations = workflow.output_guard.validate(**og_kwargs)
                citations_suppressed = bool(getattr(output_val, "suppressed_citation_indices", None))
                if citations_suppressed:
                    complete_answer = strip_suppressed_citations_from_text(
                        complete_answer,
                        output_val.suppressed_citation_indices,
                        max_chunks=len(retrieved_chunks),
                    )
                # External emails intentionally omit inline `[Source N]` tags, so verify
                # claims/emails/metrics/names genuinely against retrieved chunks instead of
                # falsely labeling grounded emails as `Insufficient Evidence`.
                ext_writing_status: Optional[str] = None
                ext_cleaned = False
                if writing_plan is not None and writing_plan.artifact_type != "none" and writing_plan.should_omit_inline_citations:
                    from app.intelligence.writing_intelligence import (
                        clean_external_writing_artifact,
                        verify_external_writing_grounding,
                    )

                    _src_text = "\n".join(c.text or "" for c in retrieved_chunks)
                    cleaned_ext_answer = clean_external_writing_artifact(
                        complete_answer,
                        strip_citations=True,
                        recipient_email=writing_plan.extracted_recipient_email,
                        source_text=_src_text,
                    )
                    if cleaned_ext_answer != complete_answer:
                        ext_cleaned = True
                        complete_answer = cleaned_ext_answer
                    ext_verif = verify_external_writing_grounding(
                        complete_answer, retrieved_chunks, writing_plan
                    )
                    ext_writing_status = ext_verif.status
                    if ext_verif.verified_citations:
                        citations = ext_verif.verified_citations
                    if ext_verif.status == "grounded":
                        output_val.is_grounded = True
                        output_val.hallucination_risk = "low"
                        output_val.grounding_score = ext_verif.grounding_score
                        output_val.warnings = [
                            w for w in output_val.warnings
                            if not w.startswith("High hallucination risk:")
                        ]
                    elif ext_verif.status == "partial":
                        output_val.is_grounded = True
                        output_val.hallucination_risk = "medium"
                        output_val.grounding_score = ext_verif.grounding_score
                        cleaned_warnings = [
                            w for w in output_val.warnings
                            if not w.startswith("High hallucination risk:")
                        ]
                        output_val.warnings = list(dict.fromkeys([*cleaned_warnings, *ext_verif.warnings]))
                    else:
                        output_val.is_grounded = False
                        output_val.grounding_score = ext_verif.grounding_score
                        output_val.warnings = list(dict.fromkeys([*output_val.warnings, *ext_verif.warnings]))
                    trace.append(
                        f"external_writing_grounding:{ext_verif.status}:score={ext_verif.grounding_score}:facts={ext_verif.matched_fact_count}"
                    )
                validation_span.output_data = {
                    "is_grounded": output_val.is_grounded,
                    "grounding_score": output_val.grounding_score,
                    "support_classification": output_val.support_classification,
                    "citation_count": len(citations),
                    "suppressed_citation_indices": list(output_val.suppressed_citation_indices or []),
                    "unsupported_claim_count": len(output_val.unsupported_claims or []),
                    "warnings": list(output_val.warnings or [])[:5],
                }
            source_types = resolve_source_types(
                conversation_mode="rag",
                answer=complete_answer,
                verified_document_citations=citations,
                conversation_context_used=route_decision.uses_conversation_context,
                execution_trace=trace,
            )
            trace.append(
                f"9.grounding_validated:risk={output_val.hallucination_risk}:score={output_val.grounding_score}"
                f":support={output_val.support_classification}:cits={len(citations)}"
                f":suppressed={len(output_val.suppressed_citation_indices or [])}"
            )

            has_gen_marker = has_general_knowledge_marker(complete_answer)
            is_honest_insufficiency = (
                (ext_writing_status == "insufficient")
                or (
                    ext_writing_status is None
                    and (
                        is_pure_insufficient_evidence_answer(complete_answer)
                        or (
                            (not output_val.is_grounded and output_val.hallucination_risk == "low")
                            and not has_gen_marker
                        )
                    )
                )
            )
            verifier_partial_support = bool(
                ext_writing_status is None
                and output_val.support_classification == "partially_supported"
                and output_val.hallucination_risk in ("low", "medium")
                and len(retrieved_chunks) > 0
                and any(v.get("supported") for v in (output_val.claim_verdicts or []))
            )
            partially_grounded = bool(
                ext_writing_status == "partial" or (verifier_partial_support and bool(citations))
            )

            hybrid_recovery_used = False
            if is_honest_insufficiency and allow_hybrid_fallback:
                # Safety net: if LLM in Hybrid Knowledge Mode still stopped with an
                # insufficient-evidence statement on weak/irrelevant chunks, seamlessly append
                # General AI fallback tokens without fabricated citations.
                hybrid_recovery_used = True
                trace.append("route_fallback:post_generation_hybrid_recovery")
                trace.append("generation:general_fallback")
                yield f"event: status\ndata: {json.dumps({'stage': 'generating', 'message': 'Using general AI knowledge (documents lacked sufficient evidence)...', 'request_id': request_id})}\n\n"
                sep = "\n\nGeneral AI knowledge:\n"
                full_answer_parts.append(sep)
                yield f"event: token\ndata: {json.dumps({'delta': sep})}\n\n"
                checked_filenames_fb = [
                    ref.filename
                    for ref in (evidence_assessment.checked_document_references if evidence_assessment else [])
                    if getattr(ref, "filename", None)
                ] or list(dict.fromkeys(c.filename for c in checked_chunks if getattr(c, "filename", None)))
                fb_iter = llm.generate_general_fallback_stream(
                    query=build_selected_context_query(sanitized_query, request.selected_context),
                    history=filter_history_for_general_ai(history_for_generation),
                    available_filenames=checked_filenames_fb or None,
                    fallback_reason="post_generation_insufficient_evidence",
                )
                async for tok in strip_citations_from_stream(fb_iter):
                    if await http_request.is_disconnected():
                        return
                    full_answer_parts.append(tok)
                    if tok.strip():
                        rag_streamed_any = True
                    yield f"event: token\ndata: {json.dumps({'delta': tok})}\n\n"
                complete_answer = sanitize_non_document_citations("".join(full_answer_parts))
                citations = []
                source_types = resolve_source_types(
                    conversation_mode="general_chat",
                    answer=complete_answer,
                    verified_document_citations=[],
                    conversation_context_used=route_decision.uses_conversation_context,
                    execution_trace=trace,
                )
                is_honest_insufficiency = False

            strict_json_grounded = bool(
                intent_spec.strict_json_only
                and output_val.is_grounded
                and len(retrieved_chunks) > 0
            )
            is_refusal_answer = is_pure_insufficient_evidence_answer(complete_answer)
            resp_type, ground_status, response_mode = resolve_response_classification(
                knowledge_mode=effective_knowledge_mode,
                conversation_mode="general_chat" if hybrid_recovery_used else "rag",
                unsupported_question=is_honest_insufficiency,
                source_types=source_types,
                verified_document_citations=citations,
                answer=complete_answer,
                evidence_available=not is_honest_insufficiency and not hybrid_recovery_used,
                execution_trace=trace,
                route_reason=route_decision.reason,
                retrieval_performed=retrieval_executed,
                strict_json_grounded=strict_json_grounded,
                partially_grounded=partially_grounded and not hybrid_recovery_used,
                partial_claim_support=verifier_partial_support and not hybrid_recovery_used and not is_honest_insufficiency,
            )
            if response_mode == "INSUFFICIENT_EVIDENCE" and not hybrid_recovery_used:
                is_honest_insufficiency = True
            effective_conv_mode = "general_chat" if response_mode == "GENERAL_KNOWLEDGE" else "rag"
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

            guardrail_report = GuardrailReport(
                input_safe=True,
                unsupported_question=is_honest_insufficiency,
                is_grounded=(output_val.is_grounded and not is_honest_insufficiency) if not hybrid_recovery_used else False,
                response_mode=response_mode,
                hallucination_risk="low" if hybrid_recovery_used else output_val.hallucination_risk,
                grounding_score=1.0 if ((is_honest_insufficiency and is_refusal_answer) or hybrid_recovery_used) else output_val.grounding_score,
                warnings=(["fallback:post_generation_insufficient_evidence"] if hybrid_recovery_used else output_val.warnings),
                tenant_user_id=active_user_id,
                provenance=provenance_obj,
            )

            follow_ups: List[str] = []
            if is_honest_insufficiency:
                if rag_followup_task and not rag_followup_task.done():
                    rag_followup_task.cancel()
            elif rag_followup_task is not None:
                try:
                    follow_ups = await asyncio.wait_for(
                        asyncio.shield(rag_followup_task), timeout=0.45
                    )
                except Exception:
                    if not rag_followup_task.done():
                        rag_followup_task.cancel()
            elif len(complete_answer.strip()) >= 40 and llm.is_live:
                _rag_doc_count = (
                    len(effective_document_ids)
                    if effective_document_ids
                    else (1 if (effective_document_id or has_user_docs) else 0)
                )
                try:
                    follow_ups = await asyncio.wait_for(
                        workflow.memory.suggest_follow_ups(
                            query=sanitized_query,
                            answer=complete_answer,
                            context_chunks=retrieved_chunks,
                            llm_client=llm,
                            history=history,
                            document_count=_rag_doc_count,
                            is_casual=False,
                            is_guest=False,
                        ),
                        timeout=0.9,
                    )
                except Exception:
                    follow_ups = []
            rag_assistant_resp = normalize_response(
                complete_answer,
                intent_spec,
                query=sanitized_query,
                sources=[] if hybrid_recovery_used else retrieved_chunks,
                citations=citations,
            )
            complete_answer = rag_assistant_resp.content
            if rag_assistant_resp.metadata.get("normalized"):
                trace.append(f"response_normalized:{rag_assistant_resp.metadata.get('normalization_reason', 'ok')}")
            if not rag_streamed_any and complete_answer:
                yield f"event: token\ndata: {json.dumps({'delta': complete_answer})}\n\n"

            workflow.memory.add_turn(
                conversation_id=conv_id,
                user_message=sanitized_query,
                assistant_message=complete_answer,
                citations=citations,
                sources=retrieved_chunks,
                knowledge_mode=effective_knowledge_mode,
                response_mode=response_mode,
            )
            workflow.memory.set_last_mode(conv_id, effective_conv_mode)

            duration_ms = (time.perf_counter() - start_time) * 1000.0
            append_knowledge_mode_trace(
                trace,
                knowledge_mode=effective_knowledge_mode,
                execution_path=(
                    "hybrid_post_generation_fallback"
                    if hybrid_recovery_used
                    else ("strict_rag" if effective_knowledge_mode == "strict_document" else "hybrid_rag")
                ),
                validation_executed=True,
                response_classification=response_mode,
            )
            trace.append(f"10.response_delivered:{duration_ms:.1f}ms")
            prompt_toks = max(1, len(sanitized_query) // 4)
            comp_toks = max(1, len(complete_answer) // 4)
            experiment_mgr.record_impression(
                experiment_id=assignment.experiment_id,
                variant_name=assignment.variant_name,
                user_id=active_user_id,
                trace_id=trace_id,
                latency_ms=duration_ms,
                unsupported=guardrail_report.unsupported_question,
            )

            sources_dicts = [] if hybrid_recovery_used else [c.model_dump() for c in retrieved_chunks]
            citations_dicts = [cit.model_dump() for cit in citations]

            rag_quality = ResponseQualityEvaluator().evaluate_response(
                query=sanitized_query,
                content=complete_answer,
                response_format=rag_assistant_resp.format,
                intent_spec=intent_spec,
                knowledge_mode=effective_knowledge_mode,
                citations_count=len(citations_dicts),
                is_insufficient_evidence=is_honest_insufficiency,
                response_type=resp_type,
                general_ai_leak_detected=general_ai_leak_detected,
            )
            persisted_user_msg_id: Optional[str] = None
            persisted_assistant_msg_id: Optional[str] = None
            with SessionLocal() as bg_db:
                c_row = (
                    bg_db.query(Conversation).filter(Conversation.id == conv_id).first()
                )
                if c_row:
                    persisted_user_msg_id, persisted_assistant_msg_id = _persist_chat_exchange(
                        bg_db,
                        c_row,
                        sanitized_query,
                        complete_answer,
                        sources_dicts,
                        citations_dicts,
                        guardrail_report.model_dump(),
                        trace,
                        effective_strategy,
                        effective_query_mode,
                        duration_ms,
                        trace_id,
                        conversation_mode=effective_conv_mode,
                        source_types=source_types,
                        knowledge_mode_used=effective_knowledge_mode,
                        provenance=provenance_obj.model_dump(),
                        replace_message_id=request.replace_message_id,
                        generation_config=generation_config,
                        response_format=rag_assistant_resp.format,
                        response_intent=rag_assistant_resp.intent,
                        quality_evaluation=rag_quality.model_dump(),
                    )

            log_knowledge_mode_decision(
                request_id=request_id,
                endpoint="/api/v1/chat/stream",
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
                f"[llm-route request_id={request_id}] mode={effective_conv_mode} retrieval_triggered=True retrieved_chunks={len(sources_dicts)} "
                f"llm_provider=groq llm_model={llm.model} context_ms={conversation_context_ms:.1f} "
                f"route_ms={route_ms:.1f} query_transform_ms={query_transform_ms:.1f} "
                f"embed_ms={embed_ms:.1f} dense_ms={dense_ms:.1f} bm25_ms={bm25_ms:.1f} "
                f"rrf_ms={retrieval_stage_timings.get('Reciprocal Rank Fusion', 0.0):.1f} "
                f"rerank_ms={rerank_ms:.1f} prompt_ms={generation_timings.get('prompt_construction_ms', 0.0):.1f} "
                f"ttft_ms={generation_timings.get('llm_ttft_ms', 0.0):.1f} "
                f"llm_ms={llm_ms:.1f} total_ms={duration_ms:.1f} strategy={effective_strategy}"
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
            rag_telemetry = build_mode_telemetry(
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
                total_latency_ms=duration_ms,
                has_workspace_documents=has_user_docs,
                strategy=effective_strategy,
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
                        has_general_knowledge_marker(complete_answer)
                        or response_mode in ("HYBRID", "GENERAL_KNOWLEDGE")
                    )
                ),
            )
            rag_compliance = workflow.observability.record_mode_telemetry(
                trace_id, rag_telemetry
            )

            metadata_payload = json.dumps(
                {
                    "conversation_id": conv_id,
                    "user_message_id": persisted_user_msg_id,
                    "assistant_message_id": persisted_assistant_msg_id,
                    "trace_id": trace_id,
                    "request_id": request_id,
                    "model": llm.model,
                    "conversation_mode": effective_conv_mode,
                    "source_types": source_types,
                    "knowledge_mode_used": effective_knowledge_mode,
                    "selected_knowledge_mode": provenance_obj.selected_knowledge_mode,
                    "response_type": provenance_obj.response_type,
                    "grounding_status": provenance_obj.grounding_status,
                    "retrieval_performed": provenance_obj.retrieval_performed,
                    "response_format": rag_assistant_resp.format,
                    "response_intent": rag_assistant_resp.intent,
                    "quality_evaluation": rag_quality.model_dump(),
                    "normalized_content": (
                        complete_answer
                        if (rag_assistant_resp.metadata.get("normalized") or citations_suppressed or ext_cleaned)
                        else None
                    ),
                    "provenance": provenance_obj.model_dump(),
                    "latency_ms": round(duration_ms, 2),
                    "strategy": effective_strategy,
                    "query_mode": effective_query_mode,
                    "rewritten_query": transformed_query,
                    "sub_queries": sub_queries,
                    "citations": citations_dicts,
                    "guardrails": guardrail_report.model_dump(),
                    "suggested_follow_ups": follow_ups,
                    "execution_trace": trace,
                    "experiment_id": assignment.experiment_id,
                    "variant_name": assignment.variant_name,
                    "mode_telemetry": rag_telemetry,
                    "policy_compliance": rag_compliance,
                }
            )
            async for event in _emit_response_delivery(
                [
                    f"event: sources\ndata: {json.dumps({'strategy': effective_strategy, 'sources': sources_dicts, 'citations': citations_dicts})}\n\n",
                    f"event: metadata\ndata: {metadata_payload}\n\n",
                    "event: done\ndata: {}\n\n",
                ],
                sanitized_query,
                complete_answer,
                mode_telemetry=rag_telemetry,
            ):
                yield event

        except asyncio.CancelledError:
            logger.info(
                f"[rag request_id={request_id}] Stream cancelled cleanly at stage={stage}"
            )
            workflow.observability.finalize_trace(
                trace_id,
                sanitized_query if "sanitized_query" in locals() else request.message,
                model=llm.model,
                status="cancelled",
            )
            return
        except Exception as e:
            fail_ms = (time.perf_counter() - start_time) * 1000.0
            logger.error(
                f"[rag request_id={request_id}] FAILED stage={stage} user={active_user_id} "
                f"total_ms={fail_ms:.1f} err={type(e).__name__}: {e}"
            )
            workflow.observability.finalize_trace(
                trace_id,
                sanitized_query if "sanitized_query" in locals() else request.message,
                model=llm.model,
                status="failed",
            )
            yield f"event: error\ndata: {json.dumps({'error': str(e), 'stage': stage, 'request_id': request_id})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/transform", summary="Directly inspect query intelligence transformations"
)
async def test_query_transformation(
    query: str = Query(..., min_length=1, description="Query string to transform"),
    mode: QueryModeType = Query(default="rewrite", description="Transformation mode"),
    current_user: User = Depends(get_current_user),
    transformer: QueryTransformer = Depends(get_query_transformer),
) -> Dict[str, Any]:
    if mode == "rewrite":
        sample_history = [
            ChatMessage(role="user", content="Tell me about Qdrant vector database."),
            ChatMessage(
                role="assistant",
                content="Qdrant is an open-source vector similarity search engine.",
            ),
        ]
        result = await transformer.rewrite_query(query=query, history=sample_history)
        return {"mode": mode, "input_query": query, "output": result}
    elif mode == "decompose":
        return {
            "mode": mode,
            "input_query": query,
            "sub_queries": await transformer.decompose_query(query=query),
        }
    elif mode == "hyde":
        return {
            "mode": mode,
            "input_query": query,
            "hypothetical_document": await transformer.generate_hyde(query=query),
        }
    elif mode == "step_back":
        return {
            "mode": mode,
            "input_query": query,
            "step_back_query": await transformer.generate_step_back_query(query=query),
        }
    elif mode == "multi_query":
        return {
            "mode": mode,
            "input_query": query,
            "query_variants": await transformer.generate_multi_queries(query=query),
        }
    return {"mode": mode, "input_query": query, "output": query}


@router.post(
    "/guardrails/check",
    response_model=InputValidationResult,
    summary="Inspect input guardrail validation (prompt injection & topic restrictions)",
)
async def check_input_guardrails(
    query: str = Query(
        ..., description="User query to inspect against safety policies"
    ),
    current_user: User = Depends(get_current_user),
    input_guard: InputGuardrail = Depends(get_input_guardrail),
) -> InputValidationResult:
    return input_guard.validate(query)


_DOCUMENT_EDIT_INSTRUCTIONS: Dict[str, str] = {
    "improve_writing": "Improve clarity, flow, and phrasing while keeping the exact meaning, facts, names, emails, and formatting.",
    "make_shorter": "Make this document more concise and direct while keeping all essential facts, names, emails, and intent.",
    "make_longer": "Expand this document thoughtfully with clearer supporting detail while never inventing false personal facts or credentials.",
    "change_tone": "Adjust the tone as requested while preserving every factual detail and clear paragraph structure.",
    "fix_grammar": "Fix grammar, spelling, punctuation, and sentence mechanics without altering facts, meaning, or structure.",
    "simplify_language": "Rewrite in simpler, clearer plain language while preserving accuracy and key information.",
    "make_more_professional": "Refine this into a polished, respectful, executive-ready professional tone without inventing facts.",
    "custom": "Follow the user's custom editing instruction carefully while preserving accuracy and never inventing personal facts.",
}


@router.post(
    "/edit-document",
    summary="Edit a generated document or email draft in-place using AI without creating a new conversation",
)
async def edit_document_with_ai(
    request: DocumentEditRequest,
    current_user: User = Depends(get_current_user),
    input_guard: InputGuardrail = Depends(get_input_guardrail),
    llm: GroqLLMClient = Depends(get_llm_client),
) -> DocumentEditResponse:
    """Apply a targeted AI edit directly to an editor buffer (never alters conversation history)."""
    instruction = (request.instruction or "").strip()
    if instruction:
        check = input_guard.validate(instruction)
        if not check.is_safe:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Editing instruction was blocked by safety guardrails.",
            )

    if not llm.is_live or llm._client is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI editing requires a live LLM provider configuration.",
        )

    base_directive = _DOCUMENT_EDIT_INSTRUCTIONS.get(
        request.action, _DOCUMENT_EDIT_INSTRUCTIONS["improve_writing"]
    )
    tone_note = f"Target tone: {request.tone.strip()}." if request.tone else ""
    custom_note = f"Custom instruction: {instruction}" if instruction else ""
    selection_note = (
        f"\nApply the edit focusing primarily on this excerpt, returning the complete updated document:\n<excerpt>\n{request.selected_text.strip()}\n</excerpt>\n"
        if request.selected_text and request.selected_text.strip()
        else ""
    )

    prompt = (
        "You are an expert editor working inside Ragvion's document editor.\n"
        f"Editing task: {base_directive}\n"
        f"{tone_note}\n"
        f"{custom_note}\n"
        "STRICT RULES:\n"
        "- Return ONLY the updated document text (no preamble, no commentary, no markdown code fences around the document).\n"
        "- For email drafts, preserve `**Subject:** ...` on its own line followed by a blank line and normal paragraphs.\n"
        "- Never invent names, email addresses, degrees, projects, or metrics that were not present in the document or instruction.\n"
        f"{selection_note}\n"
        "<document>\n"
        f"{request.content.strip()}\n"
        "</document>\n\n"
        "Updated Document:"
    )

    edited = (
        await llm.generate_prompt(
            prompt=prompt,
            temperature=0.3,
            max_tokens=3072,
            timeout=30.0,
        )
    ).strip()

    from app.intelligence.response_normalizer import unwrap_accidental_prose_code_fences

    edited, _ = unwrap_accidental_prose_code_fences(edited)
    if not edited:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="AI editor returned an empty document.",
        )

    return DocumentEditResponse(
        content=edited,
        title=request.title,
        action=request.action,
        model=getattr(llm, "model", None),
    )
