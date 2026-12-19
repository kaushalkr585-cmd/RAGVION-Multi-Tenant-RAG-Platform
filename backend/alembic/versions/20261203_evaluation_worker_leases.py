"""Persist evaluation worker ownership and heartbeat leases."""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "20261203_eval_leases"
down_revision: Union[str, None] = "20261201_feedback"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Evaluation tables predate the checked-in Alembic baseline and are created
    # by Base.metadata.create_all during application startup. A clean database
    # reaches that startup after this migration, so leave their creation to the
    # existing schema bootstrap in that case.
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("evaluation_runs"):
        return
    existing_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
    if "worker_id" not in existing_cols:
        op.add_column("evaluation_runs", sa.Column("worker_id", sa.String(length=128), nullable=True))
    if "heartbeat_at" not in existing_cols:
        op.add_column("evaluation_runs", sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True))
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("evaluation_runs")}
    if "ix_evaluation_runs_worker_id" not in existing_indexes:
        op.create_index("ix_evaluation_runs_worker_id", "evaluation_runs", ["worker_id"], unique=False)
    if "uq_evaluation_run_active_owner" not in existing_indexes:
        op.create_index(
            "uq_evaluation_run_active_owner",
            "evaluation_runs",
            ["owner_id"],
            unique=True,
            postgresql_where=sa.text("status IN ('queued', 'running')"),
            sqlite_where=sa.text("status IN ('queued', 'running')"),
        )
    op.execute(
        "UPDATE evaluation_runs SET heartbeat_at = created_at "
        "WHERE status = 'running' AND heartbeat_at IS NULL"
    )


def downgrade() -> None:
    if not sa.inspect(op.get_bind()).has_table("evaluation_runs"):
        return
    op.drop_index("ix_evaluation_runs_worker_id", table_name="evaluation_runs")
    op.drop_index("uq_evaluation_run_active_owner", table_name="evaluation_runs")
    op.drop_column("evaluation_runs", "heartbeat_at")
    op.drop_column("evaluation_runs", "worker_id")
