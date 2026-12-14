"""Observability and Tracing Endpoints (Authenticated & Tenant-Isolated)."""

from typing import Optional
from datetime import datetime, timezone

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    status,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_observability_service
from app.core.config import get_settings
from app.core.security import get_current_user, rate_limiter
from app.db.database import get_db
from app.db.models import Conversation, MessageRecord, ResponseFeedbackRecord, User
from app.observability.langfuse import LangfuseObservabilityService
from app.schemas.observability import (
    ObservabilityStats,
    TraceRecord,
    UserFeedbackRequest,
    UserFeedbackResponse,
)
from app.services.feedback_email import deliver_feedback_notification

router = APIRouter(prefix="/observability", tags=["Observability & Tracing"])


@router.get(
    "/stats",
    response_model=ObservabilityStats,
    summary="Get aggregated operational telemetry and token cost metrics",
)
async def get_observability_stats(
    current_user: User = Depends(get_current_user),
    service: LangfuseObservabilityService = Depends(get_observability_service),
) -> ObservabilityStats:
    """Retrieve macro-level metrics on latency, token volume, USD cost, and user satisfaction."""
    return service.get_stats(user_id=current_user.id)


@router.get(
    "/traces",
    response_model=list[TraceRecord],
    summary="List recent execution traces",
)
async def list_traces(
    limit: int = Query(default=20, ge=1, le=100, description="Max traces to return"),
    mode: Optional[str] = Query(default=None, description="Filter by mode: strict_docs, hybrid, general_ai"),
    compliance: Optional[str] = Query(default=None, description="Filter by policy compliance: passed, warning, critical"),
    evidence_sufficiency: Optional[str] = Query(default=None, description="Filter by evidence sufficiency"),
    fallback_executed: Optional[bool] = Query(default=None, description="Filter by fallback execution"),
    current_user: User = Depends(get_current_user),
    service: LangfuseObservabilityService = Depends(get_observability_service),
) -> list[TraceRecord]:
    """List recent distributed root traces captured for the authenticated user."""
    return service.list_traces(
        limit=limit,
        user_id=current_user.id,
        mode=mode,
        compliance=compliance,
        evidence_sufficiency=evidence_sufficiency,
        fallback_executed=fallback_executed,
    )


@router.get(
    "/traces/{trace_id}",
    response_model=TraceRecord,
    summary="Inspect detailed trace waterfall and span hierarchy",
)
async def get_trace_detail(
    trace_id: str,
    current_user: User = Depends(get_current_user),
    service: LangfuseObservabilityService = Depends(get_observability_service),
) -> TraceRecord:
    """Retrieve full span hierarchy, tokens, and guardrail reports for a specific trace."""
    trace = service.get_trace(trace_id, user_id=current_user.id)
    if not trace:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Trace '{trace_id}' was not found for this account.",
        )
    return trace


@router.post(
    "/feedback",
    response_model=UserFeedbackResponse,
    status_code=status.HTTP_200_OK,
    summary="Record user rating (thumbs up/down) for an answer",
)
async def record_user_feedback(
    payload: UserFeedbackRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    current_user: User = Depends(get_current_user),
    service: LangfuseObservabilityService = Depends(get_observability_service),
    db: Session = Depends(get_db),
) -> UserFeedbackResponse:
    """Persist a response rating, then enqueue an owner alert for new dislikes."""
    client_ip = request.client.host if request.client else "unknown"
    rate_limiter.check(
        f"response-feedback:{current_user.id}:{client_ip}",
        max_requests=30,
        window_seconds=60,
    )
    assistant = (
        db.query(MessageRecord)
        .join(Conversation, Conversation.id == MessageRecord.conversation_id)
        .filter(
            MessageRecord.trace_id == payload.trace_id,
            MessageRecord.role == "assistant",
            Conversation.owner_id == current_user.id,
            Conversation.is_deleted.is_(False),
        )
        .first()
    )
    if not assistant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Cannot attach feedback: trace '{payload.trace_id}' not found.",
        )

    conversation = assistant.conversation
    earlier_messages = (
        db.query(MessageRecord)
        .filter(
            MessageRecord.conversation_id == assistant.conversation_id,
            MessageRecord.role == "user",
            MessageRecord.created_at <= assistant.created_at,
        )
        .order_by(MessageRecord.created_at.desc(), MessageRecord.id.desc())
        .all()
    )
    question = earlier_messages[0].content if earlier_messages else ""
    negative = payload.score <= 0
    feedback = (
        db.query(ResponseFeedbackRecord)
        .filter_by(
            response_id=payload.trace_id, submitter_key=f"user:{current_user.id}"
        )
        .first()
    )
    is_new_negative = negative and (
        feedback is None
        or feedback.feedback_type != "negative"
        or feedback.notification_status == "failed"
    )
    if feedback is None:
        feedback = ResponseFeedbackRecord(
            response_id=payload.trace_id,
            message_id=assistant.id,
            conversation_id=conversation.id,
            user_id=current_user.id,
            workspace_id=conversation.workspace_id,
            submitter_key=f"user:{current_user.id}",
            feedback_type="negative" if negative else "positive",
            original_question=question,
            response_content=assistant.content,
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
    feedback.original_question = question
    feedback.response_content = assistant.content
    assistant.feedback_score = payload.score
    assistant.feedback_comment = payload.comment
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        feedback = (
            db.query(ResponseFeedbackRecord)
            .filter_by(
                response_id=payload.trace_id,
                submitter_key=f"user:{current_user.id}",
            )
            .first()
        )
        assistant = (
            db.query(MessageRecord)
            .join(Conversation, Conversation.id == MessageRecord.conversation_id)
            .filter(
                MessageRecord.trace_id == payload.trace_id,
                MessageRecord.role == "assistant",
                Conversation.owner_id == current_user.id,
                Conversation.is_deleted.is_(False),
            )
            .first()
        )
        if not feedback or not assistant:
            raise
        is_new_negative = negative and (
            feedback.feedback_type != "negative"
            or feedback.notification_status == "failed"
        )
        feedback.feedback_type = "negative" if negative else "positive"
        feedback.reason = payload.reason if negative else None
        feedback.comment = payload.comment
        feedback.original_question = question
        feedback.response_content = assistant.content
        if not negative:
            feedback.notification_status = "skipped"
        elif is_new_negative:
            feedback.notification_status = "pending"
        assistant.feedback_score = payload.score
        assistant.feedback_comment = payload.comment
        db.commit()
    db.refresh(feedback)

    # Keep trace-based analytics working; durable feedback remains valid if telemetry is unavailable.
    try:
        service.record_feedback(
            trace_id=payload.trace_id,
            score=payload.score,
            comment=payload.comment,
            user_id=current_user.id,
        )
    except Exception:
        pass
    if is_new_negative:
        background_tasks.add_task(deliver_feedback_notification, feedback.id)

    return UserFeedbackResponse(
        status="recorded",
        trace_id=payload.trace_id,
        recorded_at=datetime.now(timezone.utc).isoformat(),
        updated=True,
    )
