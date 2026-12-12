"""Add lifecycle_epoch, transition metadata, and evaluation_transitions audit table.

Revision ID: 20261212_eval_lifecycle_audit
Revises: 20261212_user_knowledge_mode
Create Date: 2026-12-12
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261212_eval_lifecycle_audit"
down_revision: Union[str, Sequence[str], None] = "20261212_user_knowledge_mode"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("evaluation_runs"):
        cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
        if "lifecycle_epoch" not in cols:
            op.add_column(
                "evaluation_runs",
                sa.Column("lifecycle_epoch", sa.Integer(), nullable=False, server_default="1"),
            )
        if "last_transition_source" not in cols:
            op.add_column(
                "evaluation_runs",
                sa.Column("last_transition_source", sa.String(length=48), nullable=True),
            )
        if "last_transition_reason" not in cols:
            op.add_column(
                "evaluation_runs",
                sa.Column("last_transition_reason", sa.Text(), nullable=True),
            )

    if not inspector.has_table("evaluation_transitions"):
        op.create_table(
            "evaluation_transitions",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("evaluation_run_id", sa.String(length=64), nullable=False),
            sa.Column("previous_status", sa.String(length=32), nullable=True),
            sa.Column("new_status", sa.String(length=32), nullable=False),
            sa.Column("lifecycle_epoch", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("trigger_source", sa.String(length=48), nullable=False),
            sa.Column("trigger_reason", sa.Text(), nullable=False),
            sa.Column("worker_id", sa.String(length=128), nullable=True),
            sa.Column("exception_details", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(["evaluation_run_id"], ["evaluation_runs.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
        )
        op.create_index(
            "ix_eval_transition_run_created",
            "evaluation_transitions",
            ["evaluation_run_id", "created_at"],
            unique=False,
        )
        op.create_index(
            "ix_evaluation_transitions_evaluation_run_id",
            "evaluation_transitions",
            ["evaluation_run_id"],
            unique=False,
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("evaluation_transitions"):
        op.drop_index("ix_evaluation_transitions_evaluation_run_id", table_name="evaluation_transitions")
        op.drop_index("ix_eval_transition_run_created", table_name="evaluation_transitions")
        op.drop_table("evaluation_transitions")

    if inspector.has_table("evaluation_runs"):
        cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
        for col_name in ("last_transition_reason", "last_transition_source", "lifecycle_epoch"):
            if col_name in cols:
                op.drop_column("evaluation_runs", col_name)
