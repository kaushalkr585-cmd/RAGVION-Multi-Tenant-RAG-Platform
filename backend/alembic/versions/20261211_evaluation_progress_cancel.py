"""Add evaluation run lifecycle timestamps and cancellation_requested lease index."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261211_eval_progress_cancel"
down_revision: Union[str, None] = "20261203_eval_leases"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("evaluation_runs"):
        return

    existing_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
    for col_name in ("started_at", "cancel_requested_at", "cancelled_at", "completed_at", "updated_at"):
        if col_name not in existing_cols:
            op.add_column(
                "evaluation_runs",
                sa.Column(col_name, sa.DateTime(timezone=True), nullable=True),
            )

    op.execute("UPDATE evaluation_runs SET updated_at = created_at WHERE updated_at IS NULL")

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
        postgresql_where=sa.text("status IN ('queued', 'running')"),
        sqlite_where=sa.text("status IN ('queued', 'running')"),
    )

    existing_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
    for col_name in ("updated_at", "completed_at", "cancelled_at", "cancel_requested_at", "started_at"):
        if col_name in existing_cols:
            op.drop_column("evaluation_runs", col_name)
