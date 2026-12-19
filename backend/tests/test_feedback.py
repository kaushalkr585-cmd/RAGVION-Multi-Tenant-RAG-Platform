"""Durable response feedback and Resend notification behavior."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

from app.api.v1 import observability
from app.db.database import SessionLocal
from app.db.models import ResponseFeedbackRecord
from app.services import feedback_email


def _chat_response(
    client, prompt: str = "Which value should I use?"
) -> tuple[str, str]:
    response = client.post(
        "/api/v1/chat/completions",
        json={"message": prompt, "strategy": "hybrid"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    return payload["trace_id"], payload["answer"]


def test_authenticated_negative_feedback_persists_server_content_and_schedules_notice(
    client, monkeypatch
):
    scheduled = []
    monkeypatch.setattr(
        observability,
        "deliver_feedback_notification",
        lambda feedback_id: scheduled.append(feedback_id),
    )
    response_id, answer = _chat_response(client, "What is the test question?")

    response = client.post(
        "/api/v1/observability/feedback",
        json={
            "trace_id": response_id,
            "score": 0,
            "reason": "Inaccurate answer",
            "comment": "Please check this.",
        },
    )

    assert response.status_code == 200
    assert len(scheduled) == 1
    with SessionLocal() as db:
        row = db.query(ResponseFeedbackRecord).filter_by(response_id=response_id).one()
        assert row.feedback_type == "negative"
        assert row.original_question == "What is the test question?"
        assert row.response_content == answer
        assert row.reason == "Inaccurate answer"
        assert row.comment == "Please check this."
        assert row.notification_status == "pending"
        assert row.workspace_id


def test_feedback_without_reason_is_allowed(client, monkeypatch):
    monkeypatch.setattr(observability, "deliver_feedback_notification", lambda _: None)
    response_id, _ = _chat_response(client)
    response = client.post(
        "/api/v1/observability/feedback", json={"trace_id": response_id, "score": 0}
    )
    assert response.status_code == 200
    with SessionLocal() as db:
        assert (
            db.query(ResponseFeedbackRecord)
            .filter_by(response_id=response_id)
            .one()
            .reason
            is None
        )


def test_feedback_comment_is_optional_and_persisted(client, monkeypatch):
    monkeypatch.setattr(observability, "deliver_feedback_notification", lambda _: None)
    response_id, _ = _chat_response(client)
    response = client.post(
        "/api/v1/observability/feedback",
        json={
            "trace_id": response_id,
            "score": 0,
            "comment": "Useful detail",
        },
    )
    assert response.status_code == 200
    with SessionLocal() as db:
        assert (
            db.query(ResponseFeedbackRecord)
            .filter_by(response_id=response_id)
            .one()
            .comment
            == "Useful detail"
        )


def test_duplicate_negative_feedback_updates_without_duplicate_notification(
    client, monkeypatch
):
    scheduled = []
    monkeypatch.setattr(
        observability,
        "deliver_feedback_notification",
        lambda key: scheduled.append(key),
    )
    response_id, _ = _chat_response(client)
    path = "/api/v1/observability/feedback"
    for comment in ("first", "updated"):
        response = client.post(
            path, json={"trace_id": response_id, "score": 0, "comment": comment}
        )
        assert response.status_code == 200
    assert len(scheduled) == 1
    with SessionLocal() as db:
        rows = db.query(ResponseFeedbackRecord).filter_by(response_id=response_id).all()
        assert len(rows) == 1
        assert rows[0].comment == "updated"


def test_positive_feedback_does_not_schedule_negative_notification(client, monkeypatch):
    scheduled = []
    monkeypatch.setattr(
        observability,
        "deliver_feedback_notification",
        lambda key: scheduled.append(key),
    )
    response_id, _ = _chat_response(client)
    response = client.post(
        "/api/v1/observability/feedback", json={"trace_id": response_id, "score": 1}
    )
    assert response.status_code == 200
    assert scheduled == []
    with SessionLocal() as db:
        row = db.query(ResponseFeedbackRecord).filter_by(response_id=response_id).one()
        assert row.feedback_type == "positive"
        assert row.notification_status == "skipped"


def test_anonymous_feedback_persists_without_user_identity(client, monkeypatch):
    from app.api.v1 import guest
    from tests.helpers import create_guest_session

    gid, _ = create_guest_session(client)
    scheduled = []
    monkeypatch.setattr(
        guest, "deliver_feedback_notification", lambda key: scheduled.append(key)
    )
    response = client.post(
        "/api/v1/guest/feedback",
        json={
            "guest_session_id": gid,
            "response_id": "guestresp_123456",
            "original_question": "Anonymous question",
            "response_content": "Anonymous answer",
            "score": 0,
        },
    )
    assert response.status_code == 201, response.text
    assert len(scheduled) == 1
    with SessionLocal() as db:
        row = (
            db.query(ResponseFeedbackRecord)
            .filter_by(response_id="guestresp_123456")
            .one()
        )
        assert row.user_id is None
        assert row.feedback_type == "negative"
        assert row.original_question == "Anonymous question"


def test_anonymous_duplicate_is_scoped_to_guest_session(client, monkeypatch):
    from app.api.v1 import guest
    from tests.helpers import create_guest_session

    gid, _ = create_guest_session(client)
    monkeypatch.setattr(guest, "deliver_feedback_notification", lambda _: None)
    payload = {
        "guest_session_id": gid,
        "response_id": "guestresp_654321",
        "original_question": "Q",
        "response_content": "A",
        "score": 0,
    }
    assert client.post("/api/v1/guest/feedback", json=payload).status_code == 201
    assert client.post("/api/v1/guest/feedback", json=payload).status_code == 201
    with SessionLocal() as db:
        assert (
            db.query(ResponseFeedbackRecord)
            .filter_by(response_id=payload["response_id"])
            .count()
            == 1
        )


def test_unknown_or_other_users_response_is_rejected(client):
    response = client.post(
        "/api/v1/observability/feedback",
        json={"trace_id": "not-owned-response", "score": 0},
    )
    assert response.status_code == 404


def test_other_user_cannot_rate_an_owned_workspace_response(client, monkeypatch):
    scheduled = []
    monkeypatch.setattr(
        observability,
        "deliver_feedback_notification",
        lambda key: scheduled.append(key),
    )
    response_id, _ = _chat_response(client, "Private workspace question")
    from tests.helpers import register_and_login

    _, other_headers = register_and_login(client)
    response = client.post(
        "/api/v1/observability/feedback",
        json={"trace_id": response_id, "score": 0},
        headers=other_headers,
    )
    assert response.status_code == 404
    assert scheduled == []


def test_guest_feedback_requires_a_valid_ephemeral_session_id(client):
    response = client.post(
        "/api/v1/guest/feedback",
        json={
            "guest_session_id": "invalid-session",
            "response_id": "guestresp_invalid",
            "original_question": "Q",
            "response_content": "A",
            "score": 0,
        },
    )
    assert response.status_code == 422


def test_guest_payload_bounds_limit_untrusted_email_content(client):
    response = client.post(
        "/api/v1/guest/feedback",
        json={
            "guest_session_id": "guest_1234567890abcdef",
            "response_id": "guestresp_abcdef",
            "original_question": "Q",
            "response_content": "A",
            "score": 0,
            "comment": "x" * 2001,
        },
    )
    assert response.status_code == 422


def test_email_html_escapes_user_supplied_fields():
    feedback = ResponseFeedbackRecord(
        id="fb-1",
        response_id="resp-1",
        submitter_key="user:test",
        feedback_type="negative",
        original_question="<script>alert(1)</script>",
        response_content="<img src=x>",
        comment="<b>bad</b>",
        created_at=datetime.now(timezone.utc),
    )
    html, plain = feedback_email._email_content(feedback)
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert "&lt;img" in html and "<img src=x>" not in html
    assert "<b>bad</b>" in plain


def test_email_includes_question_answer_and_required_subject_fields():
    feedback = ResponseFeedbackRecord(
        id="fb-2",
        response_id="resp-2",
        submitter_key="user:test",
        feedback_type="negative",
        original_question="Exact original question",
        response_content="Exact answer text",
        created_at=datetime.now(timezone.utc),
    )
    html, plain = feedback_email._email_content(feedback)
    assert "Exact original question" in html and "Exact answer text" in html
    assert "Exact original question" in plain and "Exact answer text" in plain
    assert "Ragvion Feedback Monitoring" in html


def test_missing_resend_configuration_marks_email_failed_safely(monkeypatch):
    monkeypatch.setattr(
        feedback_email,
        "get_settings",
        lambda: SimpleNamespace(
            RESEND_API_KEY="",
            OWNER_NOTIFICATION_EMAIL="",
            EMAIL_FROM="",
        ),
    )
    with SessionLocal() as db:
        row = ResponseFeedbackRecord(
            response_id="missing-config-resp",
            submitter_key="guest:missing",
            feedback_type="negative",
            original_question="Q",
            response_content="A",
            notification_status="pending",
        )
        db.add(row)
        db.commit()
        feedback_id = row.id
    asyncio.run(feedback_email.deliver_feedback_notification(feedback_id))
    with SessionLocal() as db:
        row = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).one()
        assert row.notification_status == "failed"
        assert row.notification_attempts == 0
        assert "configuration" in row.notification_error


def test_resend_failure_does_not_change_saved_feedback(monkeypatch):
    monkeypatch.setattr(
        feedback_email,
        "get_settings",
        lambda: SimpleNamespace(
            RESEND_API_KEY="re_test",
            OWNER_NOTIFICATION_EMAIL="owner@example.com",
            EMAIL_FROM="alerts@example.com",
        ),
    )

    class FailedResponse:
        status_code = 403
        is_success = False

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, *_args, **_kwargs):
            return FailedResponse()

    monkeypatch.setattr(feedback_email.httpx, "AsyncClient", lambda **_: FakeClient())
    with SessionLocal() as db:
        row = ResponseFeedbackRecord(
            response_id="saved-on-email-failure",
            submitter_key="guest:failure",
            feedback_type="negative",
            original_question="Persisted Q",
            response_content="Persisted A",
        )
        db.add(row)
        db.commit()
        feedback_id = row.id
    asyncio.run(feedback_email.deliver_feedback_notification(feedback_id))
    with SessionLocal() as db:
        row = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).one()
        assert row.original_question == "Persisted Q"
        assert row.response_content == "Persisted A"
        assert row.notification_status == "failed"
        assert row.notification_attempts == 1


def test_resend_retries_retryable_failures_then_sends(monkeypatch):
    monkeypatch.setattr(
        feedback_email,
        "get_settings",
        lambda: SimpleNamespace(
            RESEND_API_KEY="re_test",
            OWNER_NOTIFICATION_EMAIL="owner@example.com",
            EMAIL_FROM="alerts@example.com",
        ),
    )
    statuses = iter((503, 429, 200))
    requests = []

    class FakeResponse:
        def __init__(self, status_code):
            self.status_code = status_code
            self.is_success = status_code == 200

    class FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, url, **kwargs):
            requests.append((url, kwargs))
            return FakeResponse(next(statuses))

    async def no_wait(_):
        pass

    monkeypatch.setattr(feedback_email.httpx, "AsyncClient", lambda **_: FakeClient())
    monkeypatch.setattr(feedback_email.asyncio, "sleep", no_wait)
    with SessionLocal() as db:
        row = ResponseFeedbackRecord(
            response_id="retry-resp",
            submitter_key="guest:retry",
            feedback_type="negative",
            original_question="Retry Q",
            response_content="Retry A",
        )
        db.add(row)
        db.commit()
        feedback_id = row.id
    asyncio.run(feedback_email.deliver_feedback_notification(feedback_id))
    with SessionLocal() as db:
        row = db.query(ResponseFeedbackRecord).filter_by(id=feedback_id).one()
        assert row.notification_status == "sent"
        assert row.notification_attempts == 3
    assert len(requests) == 3
    assert (
        requests[-1][1]["json"]["subject"] == "[Ragvion] New Negative Response Feedback"
    )
    assert requests[-1][1]["headers"]["Idempotency-Key"] == (
        f"ragvion-feedback/{feedback_id}"
    )
