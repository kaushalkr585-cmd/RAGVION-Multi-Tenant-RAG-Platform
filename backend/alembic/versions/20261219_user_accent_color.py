"""Add user accent_color preference column to user_preferences.

Revision ID: 20261219_user_accent_color
Revises: 20261216_hygiene_and_foreign_keys
Create Date: 2026-12-19

Rollback Guidance:
    Run `alembic downgrade 20261216_hygiene_and_foreign_keys` (inside `backend/`).
    Downgrade drops the `accent_color` column from `user_preferences` without
    affecting any other user preference columns or records.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261219_user_accent_color"
down_revision: Union[str, Sequence[str], None] = "20261216_hygiene_and_foreign_keys"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _column_exists(inspector: sa.Inspector, table_name: str, column_name: str) -> bool:
    return any(col["name"] == column_name for col in inspector.get_columns(table_name))


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("user_preferences") and not _column_exists(
        inspector, "user_preferences", "accent_color"
    ):
        op.add_column(
            "user_preferences",
            sa.Column(
                "accent_color",
                sa.String(length=16),
                nullable=False,
                server_default="#F1F1F1",
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("user_preferences") and _column_exists(
        inspector, "user_preferences", "accent_color"
    ):
        with op.batch_alter_table("user_preferences") as batch_op:
            batch_op.drop_column("accent_color")
