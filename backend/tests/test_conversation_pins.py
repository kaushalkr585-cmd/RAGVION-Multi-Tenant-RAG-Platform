"""Pin ordering and persistence checks without loading the RAG embedding model."""

import asyncio
from uuid import uuid4

from fastapi import HTTPException
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1.chat import delete_conversation, list_conversations, update_conversation_state
from app.db.database import Base
from app.db.models import Conversation, ConversationPinOrderRecord, ConversationStateRecord, MessageRecord, User
from app.schemas.chat import ConversationStateUpdateRequest


@pytest.fixture
def session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autoflush=False, bind=engine, future=True)
    yield factory
    engine.dispose()


def test_pinning_order_persistence_user_isolation_and_lifecycle(session_factory) -> None:
    db = session_factory()
    suffix = uuid4().hex
    owner = User(name="Pin Owner", email=f"pin-owner-{suffix}@example.test")
    other = User(name="Other User", email=f"pin-other-{suffix}@example.test")
    db.add_all([owner, other])
    db.flush()
    conversations = [
        Conversation(owner_id=owner.id, workspace_id="pin-test-workspace", title=f"Thread {index}")
        for index in range(3)
    ]
    db.add_all(conversations)
    db.flush()
    for index, conversation in enumerate(conversations):
        db.add(
            MessageRecord(
                conversation_id=conversation.id,
                owner_id=owner.id,
                role="user",
                content=f"message {index}",
            )
        )
    db.commit()

    first, second, _regular = conversations
    first_id, second_id = first.id, second.id
    asyncio.run(update_conversation_state(
        first_id, ConversationStateUpdateRequest(is_pinned=True), owner, db
    ))
    asyncio.run(update_conversation_state(
        second_id, ConversationStateUpdateRequest(is_pinned=True), owner, db
    ))

    def listed(user: User, archived: bool = False):
        return asyncio.run(list_conversations(None, None, archived, 50, 0, user, db))

    initial = listed(owner)
    assert [row.id for row in initial[:2]] == [second_id, first_id]
    assert [row.id for row in initial].count(first_id) == 1
    assert [row.id for row in initial].count(second_id) == 1
    assert initial[0].pinned_at is not None

    # Marking a pin unread must not change its pin order.
    asyncio.run(update_conversation_state(
        first_id, ConversationStateUpdateRequest(is_unread=True), owner, db
    ))
    db.close()
    db = session_factory()
    owner = db.query(User).filter_by(email=f"pin-owner-{suffix}@example.test").one()
    other = db.query(User).filter_by(email=f"pin-other-{suffix}@example.test").one()
    after_refresh = listed(owner)
    assert [row.id for row in after_refresh[:2]] == [second_id, first_id]
    assert next(row for row in after_refresh if row.id == first_id).is_unread

    try:
        asyncio.run(update_conversation_state(
            first_id, ConversationStateUpdateRequest(is_pinned=False), other, db
        ))
        raise AssertionError("A different user changed another user's pin state.")
    except HTTPException as error:
        assert error.status_code == 404
    assert [row.id for row in listed(other)] == []

    # Unpinning returns the same conversation to Recent without changing its ID or messages.
    asyncio.run(update_conversation_state(
        second_id, ConversationStateUpdateRequest(is_pinned=False), owner, db
    ))
    after_unpin = listed(owner)
    assert [row.id for row in after_unpin if row.is_pinned] == [first_id]
    assert [row.id for row in after_unpin if not row.is_pinned].count(second_id) == 1
    assert db.query(MessageRecord).filter_by(conversation_id=second_id).count() == 1

    # Archived pins leave Pinned and remain available through the archived view.
    asyncio.run(update_conversation_state(
        first_id, ConversationStateUpdateRequest(is_archived=True), owner, db
    ))
    assert first_id not in [row.id for row in listed(owner)]
    archived = listed(owner, archived=True)
    assert [row.id for row in archived] == [first_id]

    asyncio.run(delete_conversation(first_id, owner, db))
    assert db.query(ConversationStateRecord).filter_by(conversation_id=first_id).count() == 0
    assert db.query(ConversationPinOrderRecord).filter_by(conversation_id=first_id).count() == 0
    db.close()
