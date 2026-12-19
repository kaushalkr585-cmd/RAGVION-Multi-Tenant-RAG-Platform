"""Add user token_version, session family_id, and shared rate_limit_entries table.

Revision ID: 20261215_auth_session_security
Revises: 20261214_trace_log_metadata
Create Date: 2026-12-15
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261215_auth_session_security"
down_revision: Union[str, Sequence[str], None] = "20261214_trace_log_metadata"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if inspector.has_table("users"):
        cols = {c["name"] for c in inspector.get_columns("users")}
        if "token_version" not in cols:
            op.add_column(
                "users",
                sa.Column("token_version", sa.Integer(), nullable=False, server_default="1"),
            )

    if inspector.has_table("user_sessions"):
        cols = {c["name"] for c in inspector.get_columns("user_sessions")}
        if "family_id" not in cols:
            op.add_column(
                "user_sessions",
                sa.Column("family_id", sa.String(length=64), nullable=False, server_default=""),
            )
            op.execute("UPDATE user_sessions SET family_id = id WHERE family_id = ''")
            op.create_index("ix_user_sessions_family_id", "user_sessions", ["family_id"], unique=False)

    if not inspector.has_table("rate_limit_entries"):
        op.create_table(
            "rate_limit_entries",
            sa.Column("bucket_key", sa.String(length=160), primary_key=True),
            sa.Column("window_start", sa.Float(), nullable=False),
            sa.Column("count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if inspector.has_table("rate_limit_entries"):
        op.drop_table("rate_limit_entries")

    if inspector.has_table("user_sessions"):
        cols = {c["name"] for c in inspector.get_columns("user_sessions")}
        indexes = {i["name"] for i in inspector.get_indexes("user_sessions")}
        if "ix_user_sessions_family_id" in indexes:
            op.drop_index("ix_user_sessions_family_id", table_name="user_sessions")
        if "family_id" in cols:
            op.drop_column("user_sessions", "family_id")

    if inspector.has_table("users"):
        cols = {c["name"] for c in inspector.get_columns("users")}
        if "token_version" in cols:
            op.drop_column("users", "token_version")
