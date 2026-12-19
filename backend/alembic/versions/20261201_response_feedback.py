"""Persist response feedback and notification delivery state.

Revision ID: 20261201_feedback
Revises: 9c47b121d988
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261201_feedback"
down_revision: Union[str, None] = "9c47b121d988"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("response_feedback"):
        op.create_table(
            "response_feedback",
            sa.Column("id", sa.String(length=64), primary_key=True, nullable=False),
            sa.Column("response_id", sa.String(length=64), nullable=False),
            sa.Column("message_id", sa.String(length=64), nullable=True),
            sa.Column("conversation_id", sa.String(length=64), nullable=True),
            sa.Column("user_id", sa.String(length=64), nullable=True),
            sa.Column("workspace_id", sa.String(length=64), nullable=True),
            sa.Column("guest_session_id", sa.String(length=64), nullable=True),
            sa.Column("submitter_key", sa.String(length=128), nullable=False),
            sa.Column("feedback_type", sa.String(length=16), nullable=False),
            sa.Column("reason", sa.String(length=64), nullable=True),
            sa.Column("comment", sa.Text(), nullable=True),
            sa.Column("original_question", sa.Text(), nullable=False),
            sa.Column("response_content", sa.Text(), nullable=False),
            sa.Column("model_provider", sa.String(length=64), nullable=True),
            sa.Column("model_name", sa.String(length=160), nullable=True),
            sa.Column(
                "notification_status",
                sa.String(length=16),
                nullable=False,
                server_default="pending",
            ),
            sa.Column(
                "notification_attempts", sa.Integer(), nullable=False, server_default="0"
            ),
            sa.Column("notification_error", sa.String(length=240), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("response_feedback")}
    if "uq_feedback_response_submitter" not in existing_indexes:
        op.create_index(
            "uq_feedback_response_submitter",
            "response_feedback",
            ["response_id", "submitter_key"],
            unique=True,
        )
    if "ix_feedback_notification_status" not in existing_indexes:
        op.create_index(
            "ix_feedback_notification_status",
            "response_feedback",
            ["notification_status"],
            unique=False,
        )


def downgrade() -> None:
    op.drop_index("ix_feedback_notification_status", table_name="response_feedback")
    op.drop_index("uq_feedback_response_submitter", table_name="response_feedback")
    op.drop_table("response_feedback")
