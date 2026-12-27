"""Add GitHub App connector table and document GitHub SHA tracking columns.

Revision ID: 20261222_github_connector
Revises: 20261219_user_accent_color
Create Date: 2026-12-22

Rollback Guidance:
    Run `alembic downgrade 20261219_user_accent_color` (inside `backend/`).
    Drops `github_integrations` and GitHub tracking columns on `documents`.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261222_github_connector"
down_revision: Union[str, Sequence[str], None] = "20261219_user_accent_color"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _column_exists(inspector: sa.Inspector, table_name: str, column_name: str) -> bool:
    return any(col["name"] == column_name for col in inspector.get_columns(table_name))


def _index_exists(inspector: sa.Inspector, table_name: str, index_name: str) -> bool:
    return any(idx["name"] == index_name for idx in inspector.get_indexes(table_name))


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not inspector.has_table("github_integrations"):
        op.create_table(
            "github_integrations",
            sa.Column("id", sa.String(length=64), primary_key=True, nullable=False),
            sa.Column(
                "owner_id",
                sa.String(length=64),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
                unique=True,
            ),
            sa.Column("workspace_id", sa.String(length=64), nullable=True),
            sa.Column("connected", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("github_user_id", sa.String(length=64), nullable=True),
            sa.Column("github_login", sa.String(length=255), nullable=True),
            sa.Column("github_name", sa.String(length=255), nullable=True),
            sa.Column("github_avatar_url", sa.Text(), nullable=True),
            sa.Column("installation_id", sa.String(length=64), nullable=True),
            sa.Column("encrypted_access_token", sa.Text(), nullable=True),
            sa.Column("encrypted_refresh_token", sa.Text(), nullable=True),
            sa.Column("token_expiry", sa.DateTime(timezone=True), nullable=True),
            sa.Column("token_revoked", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("selected_repo_full_name", sa.String(length=255), nullable=False, server_default=""),
            sa.Column("selected_branch", sa.String(length=128), nullable=False, server_default=""),
            sa.Column("last_synced_commit_sha", sa.String(length=64), nullable=True),
            sa.Column("last_sync_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("last_sync_status", sa.String(length=32), nullable=False, server_default="idle"),
            sa.Column("discovered_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("indexed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("skipped_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("last_error", sa.Text(), nullable=True),
            sa.Column("connected_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_github_integrations_owner_id", "github_integrations", ["owner_id"], unique=True)

    if inspector.has_table("documents"):
        if not _column_exists(inspector, "documents", "github_repo"):
            op.add_column("documents", sa.Column("github_repo", sa.String(length=255), nullable=True))
        if not _column_exists(inspector, "documents", "github_path"):
            op.add_column("documents", sa.Column("github_path", sa.String(length=512), nullable=True))
        if not _column_exists(inspector, "documents", "github_sha"):
            op.add_column("documents", sa.Column("github_sha", sa.String(length=64), nullable=True))
        if not _index_exists(inspector, "documents", "ix_documents_github_repo_path"):
            op.create_index(
                "ix_documents_github_repo_path",
                "documents",
                ["owner_id", "github_repo", "github_path"],
            )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("documents"):
        if _index_exists(inspector, "documents", "ix_documents_github_repo_path"):
            op.drop_index("ix_documents_github_repo_path", table_name="documents")
        for col in ("github_sha", "github_path", "github_repo"):
            if _column_exists(inspector, "documents", col):
                op.drop_column("documents", col)
    if inspector.has_table("github_integrations"):
        op.drop_table("github_integrations")
