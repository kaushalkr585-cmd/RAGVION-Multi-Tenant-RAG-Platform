"""Backend-only Resend delivery for persisted response feedback."""

import asyncio
from datetime import timezone
from html import escape

import httpx
from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.database import SessionLocal
from app.db.models import ResponseFeedbackRecord

logger = get_logger(__name__)
RESEND_URL = "https://api.resend.com/emails"
MAX_ATTEMPTS = 3


def _email_content(feedback: ResponseFeedbackRecord) -> tuple[str, str]:
    created = feedback.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    timestamp = created.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    user_type = "Authenticated" if feedback.user_id else "Anonymous"
    details = [
        ("Feedback ID", feedback.id),
        ("Submitted", timestamp),
        ("User type", user_type),
        ("User ID", feedback.user_id),
        ("Conversation ID", feedback.conversation_id),
        ("Workspace ID", feedback.workspace_id),
        ("Reason", feedback.reason or "Not provided"),
        ("Comment", feedback.comment or "Not provided"),
        ("LLM provider", feedback.model_provider or "Unknown"),
        ("Model", feedback.model_name or "Unknown"),
        ("Response ID", feedback.response_id),
        ("Message ID", feedback.message_id),
    ]
    rows = "".join(
        '<tr><td style="padding:8px 12px;color:#64748b;'
        'border-bottom:1px solid #e2e8f0">'
        f"{escape(label)}</td>"
        '<td style="padding:8px 12px;color:#0f172a;'
        'border-bottom:1px solid #e2e8f0;overflow-wrap:anywhere">'
        f"{escape(str(value)) if value else '—'}</td></tr>"
        for label, value in details
    )
    question = escape(feedback.original_question)
    answer = escape(feedback.response_content)
    html = "".join(
        (
            '<div style="margin:0;background:#f8fafc;padding:28px 12px;'
            'font-family:Arial,sans-serif;color:#0f172a">',
            '<div style="max-width:680px;margin:0 auto;background:#fff;'
            'border:1px solid #e2e8f0;border-radius:14px;overflow:hidden">',
            '<header style="padding:24px 28px;background:#102b25;color:#fff">',
            '<div style="font-size:13px;letter-spacing:.08em">RAGVION</div>',
            '<h1 style="font-size:22px;margin:12px 0 0">'
            "New negative response feedback</h1></header>",
            '<main style="padding:24px 28px">',
            '<h2 style="font-size:15px">Feedback details</h2>',
            '<table style="width:100%;border-collapse:collapse;font-size:13px">',
            rows,
            "</table>",
            '<h2 style="font-size:15px;margin:24px 0 8px">Original question</h2>',
            '<div style="white-space:pre-wrap;background:#f8fafc;padding:14px;'
            f'border-radius:8px;font-size:14px">{question}</div>',
            '<h2 style="font-size:15px;margin:20px 0 8px">AI-generated response</h2>',
            '<div style="white-space:pre-wrap;background:#f8fafc;padding:14px;'
            f'border-radius:8px;font-size:14px">{answer}</div>',
            "</main>",
            '<footer style="padding:16px 28px;border-top:1px solid #e2e8f0;'
            'color:#64748b;font-size:12px">Ragvion Feedback Monitoring</footer>',
            "</div></div>",
        )
    )
    plain = (
        "Ragvion — New negative response feedback\n\n"
        + "\n".join(f"{label}: {value or '—'}" for label, value in details)
        + f"\n\nOriginal question\n{feedback.original_question}"
        + f"\n\nAI-generated response\n{feedback.response_content}"
        + "\n\nRagvion Feedback Monitoring"
    )
    return html, plain


async def deliver_feedback_notification(feedback_id: str) -> None:
    """Deliver a saved negative feedback notification with bounded retries without holding a DB connection across HTTP I/O."""
    settings = get_settings()
    with SessionLocal() as db:
        feedback = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).first()
        if (
            not feedback
            or feedback.feedback_type != "negative"
            or feedback.notification_status == "sent"
        ):
            return
        if not (
            settings.RESEND_API_KEY
            and settings.OWNER_NOTIFICATION_EMAIL
            and settings.EMAIL_FROM
        ):
            feedback.notification_status = "failed"
            feedback.notification_error = "Missing Resend notification configuration."
            db.commit()
            logger.error(
                "Feedback email not sent: Resend notification configuration "
                "is incomplete."
            )
            return
        html, plain = _email_content(feedback)
        idempotency_key = f"ragvion-feedback/{feedback.id}"

    payload = {
        "from": settings.EMAIL_FROM,
        "to": [settings.OWNER_NOTIFICATION_EMAIL],
        "subject": "[Ragvion] New Negative Response Feedback",
        "html": html,
        "text": plain,
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        with SessionLocal() as db:
            row = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).first()
            if not row or row.notification_status == "sent":
                return
            row.notification_attempts = attempt
            db.commit()

        retry = False
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                response = await client.post(
                    RESEND_URL,
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {settings.RESEND_API_KEY}",
                        "Idempotency-Key": idempotency_key,
                    },
                )
            if response.is_success:
                with SessionLocal() as db:
                    row = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).first()
                    if row:
                        row.notification_status = "sent"
                        row.notification_error = None
                        db.commit()
                return
            retry = response.status_code == 429 or response.status_code >= 500
            error = (
                f"Resend rejected request (HTTP {response.status_code}); "
                "verify the API key and that EMAIL_FROM is a verified sender."
            )
        except (httpx.TimeoutException, httpx.NetworkError):
            retry = True
            error = "Resend request failed due to a transient network error."
        except Exception:  # noqa: BLE001 - keep email failures isolated from persisted feedback.
            retry = False
            error = "Email service failed unexpectedly."

        if retry and attempt < MAX_ATTEMPTS:
            await asyncio.sleep(2 ** (attempt - 1))
            continue

        with SessionLocal() as db:
            row = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).first()
            if row:
                row.notification_status = "failed"
                row.notification_error = error
                db.commit()
        logger.error(
            "Feedback email delivery failed (attempts=%s): %s", attempt, error
        )
        return
