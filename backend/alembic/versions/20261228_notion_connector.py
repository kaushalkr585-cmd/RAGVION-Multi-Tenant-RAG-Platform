"""Add notion_integrations table for per-user Notion Public OAuth connector.

Revision ID: 20261228_notion_connector
Revises: 20261223_unified_ingestion_jobs
Create Date: 2026-12-28
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261228_notion_connector"
down_revision: Union[str, Sequence[str], None] = "20261223_unified_ingestion_jobs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    ts_type = sa.DateTime(timezone=True)

    if not inspector.has_table("notion_integrations"):
        op.create_table(
            "notion_integrations",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column(
                "owner_id",
                sa.String(length=64),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
                unique=True,
            ),
            sa.Column("workspace_id", sa.String(length=64), nullable=True),
            sa.Column("connected", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("notion_workspace_id", sa.String(length=128), nullable=True),
            sa.Column("notion_workspace_name", sa.String(length=255), nullable=True),
            sa.Column("notion_workspace_icon", sa.Text(), nullable=True),
            sa.Column("bot_id", sa.String(length=128), nullable=True),
            sa.Column("owner_name", sa.String(length=255), nullable=True),
            sa.Column("owner_email", sa.String(length=255), nullable=True),
            sa.Column("encrypted_access_token", sa.Text(), nullable=True),
            sa.Column("token_revoked", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("last_sync_at", ts_type, nullable=True),
            sa.Column("last_sync_status", sa.String(length=32), nullable=False, server_default="idle"),
            sa.Column("discovered_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("indexed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("skipped_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("last_error", sa.Text(), nullable=True),
            sa.Column("connected_at", ts_type, nullable=True),
            sa.Column("updated_at", ts_type, nullable=False),
        )
        op.create_index(
            "ix_notion_integrations_owner_id",
            "notion_integrations",
            ["owner_id"],
            unique=True,
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("notion_integrations"):
        op.drop_index("ix_notion_integrations_owner_id", table_name="notion_integrations")
        op.drop_table("notion_integrations")
