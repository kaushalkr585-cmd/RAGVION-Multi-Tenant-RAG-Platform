"""Add dedicated evaluation_cases relational table for atomic case tracking.

Revision ID: 20261211_evaluation_cases_table
Revises: 20261211_evaluation_lifecycle_pause_timing
Create Date: 2026-12-11
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261211_evaluation_cases_table"
down_revision: Union[str, Sequence[str], None] = "20261211_evaluation_lifecycle_pause_timing"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("evaluation_cases"):
        op.create_table(
            "evaluation_cases",
            sa.Column("id", sa.String(length=200), nullable=False),
            sa.Column("evaluation_run_id", sa.String(length=64), nullable=False),
            sa.Column("strategy_id", sa.String(length=64), nullable=False),
            sa.Column("sample_id", sa.String(length=128), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False, server_default="pending"),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("execution_duration_ms", sa.Float(), nullable=True),
            sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("error_details", sa.Text(), nullable=True),
            sa.Column("stage", sa.String(length=255), nullable=True),
            sa.Column("worker_id", sa.String(length=128), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["evaluation_run_id"], ["evaluation_runs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("evaluation_run_id", "strategy_id", "sample_id", name="uq_eval_case_run_strategy_sample"),
        )
        op.create_index("ix_eval_case_run_status", "evaluation_cases", ["evaluation_run_id", "status"], unique=False)
        op.create_index("ix_evaluation_cases_evaluation_run_id", "evaluation_cases", ["evaluation_run_id"], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("evaluation_cases"):
        op.drop_index("ix_evaluation_cases_evaluation_run_id", table_name="evaluation_cases")
        op.drop_index("ix_eval_case_run_status", table_name="evaluation_cases")
        op.drop_table("evaluation_cases")
