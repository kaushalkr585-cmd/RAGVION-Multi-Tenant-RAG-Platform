"""Add evaluation pause/resume timestamps and active/paused execution time accumulators."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261211_eval_lifecycle_timing"
down_revision: Union[str, None] = "20261211_eval_progress_cancel"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("evaluation_runs"):
        return

    existing_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
    for col_name in ("paused_at", "resumed_at", "active_started_at"):
        if col_name not in existing_cols:
            op.add_column(
                "evaluation_runs",
                sa.Column(col_name, sa.DateTime(timezone=True), nullable=True),
            )
    for col_name in ("accumulated_active_ms", "accumulated_paused_ms"):
        if col_name not in existing_cols:
            op.add_column(
                "evaluation_runs",
                sa.Column(col_name, sa.Float(), nullable=False, server_default="0.0"),
            )

    existing_indexes = {idx["name"] for idx in inspector.get_indexes("evaluation_runs")}
    if "uq_evaluation_run_active_owner" in existing_indexes:
        op.drop_index("uq_evaluation_run_active_owner", table_name="evaluation_runs")
    op.create_index(
        "uq_evaluation_run_active_owner",
        "evaluation_runs",
        ["owner_id"],
        unique=True,
        postgresql_where=sa.text(
            "status IN ('queued', 'running', 'pausing', 'resuming', 'cancelling', 'cancellation_requested')"
        ),
        sqlite_where=sa.text(
            "status IN ('queued', 'running', 'pausing', 'resuming', 'cancelling', 'cancellation_requested')"
        ),
    )


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("evaluation_runs"):
        return

    existing_indexes = {idx["name"] for idx in inspector.get_indexes("evaluation_runs")}
    if "uq_evaluation_run_active_owner" in existing_indexes:
        op.drop_index("uq_evaluation_run_active_owner", table_name="evaluation_runs")
    op.create_index(
        "uq_evaluation_run_active_owner",
        "evaluation_runs",
        ["owner_id"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running', 'cancellation_requested')"),
        sqlite_where=sa.text("status IN ('queued', 'running', 'cancellation_requested')"),
    )

    existing_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
    for col_name in (
        "accumulated_paused_ms",
        "accumulated_active_ms",
        "active_started_at",
        "resumed_at",
        "paused_at",
    ):
        if col_name in existing_cols:
            op.drop_column("evaluation_runs", col_name)
