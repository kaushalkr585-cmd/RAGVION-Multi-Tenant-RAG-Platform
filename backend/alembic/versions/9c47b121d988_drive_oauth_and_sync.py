"""drive_oauth_and_sync

Revision ID: 9c47b121d988
Revises: 5fca68779f82
Create Date: 2026-11-28 14:33:36.369264

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "9c47b121d988"
down_revision: Union[str, None] = "5fca68779f82"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Earlier deployments created tables with Base.metadata.create_all before
    # Alembic ran. Fresh Compose deployments run Alembic first, so this table may
    # not exist yet; the backend creates it from current metadata at startup.
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("drive_integrations"):
        return

    existing = {
        column["name"] for column in inspector.get_columns("drive_integrations")
    }
    additions = (
        (
            "auth_mode",
            sa.Column(
                "auth_mode",
                sa.String(length=32),
                nullable=False,
                server_default="oauth",
            ),
        ),
        (
            "google_user_name",
            sa.Column("google_user_name", sa.String(length=255), nullable=True),
        ),
        ("google_avatar_url", sa.Column("google_avatar_url", sa.Text(), nullable=True)),
        ("granted_scopes", sa.Column("granted_scopes", sa.Text(), nullable=True)),
        (
            "encrypted_access_token",
            sa.Column("encrypted_access_token", sa.Text(), nullable=True),
        ),
        (
            "encrypted_refresh_token",
            sa.Column("encrypted_refresh_token", sa.Text(), nullable=True),
        ),
        (
            "token_expiry",
            sa.Column("token_expiry", sa.DateTime(timezone=True), nullable=True),
        ),
        (
            "token_revoked",
            sa.Column(
                "token_revoked", sa.Boolean(), nullable=False, server_default=sa.false()
            ),
        ),
        (
            "drive_changes_page_token",
            sa.Column("drive_changes_page_token", sa.String(length=255), nullable=True),
        ),
        (
            "skipped_count",
            sa.Column(
                "skipped_count", sa.Integer(), nullable=False, server_default="0"
            ),
        ),
        (
            "connected_at",
            sa.Column("connected_at", sa.DateTime(timezone=True), nullable=True),
        ),
    )
    for name, column in additions:
        if name not in existing:
            op.add_column("drive_integrations", column)


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("drive_integrations"):
        return
    existing = {
        column["name"] for column in inspector.get_columns("drive_integrations")
    }
    for name in (
        "connected_at",
        "skipped_count",
        "drive_changes_page_token",
        "token_revoked",
        "token_expiry",
        "encrypted_refresh_token",
        "encrypted_access_token",
        "granted_scopes",
        "google_avatar_url",
        "google_user_name",
        "auth_mode",
    ):
        if name in existing:
            op.drop_column("drive_integrations", name)
