"""Add persisted user knowledge_mode preference column.

Revision ID: 20261212_user_knowledge_mode
Revises: 20261211_evaluation_cases_table
Create Date: 2026-12-12
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261212_user_knowledge_mode"
down_revision: Union[str, Sequence[str], None] = "20261211_evaluation_cases_table"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("user_preferences"):
        cols = {c["name"] for c in inspector.get_columns("user_preferences")}
        if "knowledge_mode" not in cols:
            op.add_column(
                "user_preferences",
                sa.Column(
                    "knowledge_mode",
                    sa.String(length=32),
                    nullable=False,
                    server_default="hybrid_knowledge",
                ),
            )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("user_preferences"):
        cols = {c["name"] for c in inspector.get_columns("user_preferences")}
        if "knowledge_mode" in cols:
            op.drop_column("user_preferences", "knowledge_mode")
