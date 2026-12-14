"""Add metadata_json and tags_json columns to trace_logs table.

Revision ID: 20261214_trace_log_metadata
Revises: 20261214_document_ingestion_jobs
Create Date: 2026-12-14
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261214_trace_log_metadata"
down_revision: Union[str, Sequence[str], None] = (
    "20261214_document_ingestion_jobs",
    "20261212_eval_lifecycle_audit",
)
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("trace_logs"):
        cols = {c["name"] for c in inspector.get_columns("trace_logs")}
        if "metadata_json" not in cols:
            op.add_column(
                "trace_logs",
                sa.Column("metadata_json", sa.JSON(), nullable=False, server_default=sa.text("'{}'")),
            )
        if "tags_json" not in cols:
            op.add_column(
                "trace_logs",
                sa.Column("tags_json", sa.JSON(), nullable=False, server_default=sa.text("'[]'")),
            )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("trace_logs"):
        cols = {c["name"] for c in inspector.get_columns("trace_logs")}
        if "tags_json" in cols:
            op.drop_column("trace_logs", "tags_json")
        if "metadata_json" in cols:
            op.drop_column("trace_logs", "metadata_json")
