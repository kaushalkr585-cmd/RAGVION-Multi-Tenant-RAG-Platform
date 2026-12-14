"""Add durable document ingestion jobs table and progress columns on documents.

Revision ID: 20261214_document_ingestion_jobs
Revises: 20261212_user_knowledge_mode
Create Date: 2026-12-14
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261214_document_ingestion_jobs"
down_revision: Union[str, Sequence[str], None] = "20261212_user_knowledge_mode"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    ts_type = sa.DateTime(timezone=True)

    if inspector.has_table("documents"):
        cols = {c["name"] for c in inspector.get_columns("documents")}
        additions = [
            ("current_stage", sa.String(length=64), True, "uploaded"),
            ("total_chunks", sa.Integer(), False, "0"),
            ("processed_chunks", sa.Integer(), False, "0"),
            ("retry_count", sa.Integer(), False, "0"),
            ("idempotency_key", sa.String(length=128), True, None),
            ("started_at", ts_type, True, None),
            ("completed_at", ts_type, True, None),
        ]
        for col_name, col_type, nullable, default in additions:
            if col_name not in cols:
                kwargs = {"nullable": nullable}
                if default is not None:
                    kwargs["server_default"] = default
                op.add_column("documents", sa.Column(col_name, col_type, **kwargs))

        doc_indexes = {idx["name"] for idx in inspector.get_indexes("documents")}
        if "ix_documents_idempotency_key" not in doc_indexes:
            op.create_index("ix_documents_idempotency_key", "documents", ["idempotency_key"])

    if not inspector.has_table("document_ingestion_jobs"):
        op.create_table(
            "document_ingestion_jobs",
            sa.Column("id", sa.String(length=64), primary_key=True),
            sa.Column(
                "document_id",
                sa.String(length=64),
                sa.ForeignKey("documents.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "owner_id",
                sa.String(length=64),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "workspace_id",
                sa.String(length=64),
                sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("idempotency_key", sa.String(length=128), nullable=True),
            sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
            sa.Column("current_stage", sa.String(length=64), nullable=False, server_default="uploaded"),
            sa.Column("progress_percentage", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_chunks", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("processed_chunks", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("max_retries", sa.Integer(), nullable=False, server_default="3"),
            sa.Column("worker_id", sa.String(length=128), nullable=True),
            sa.Column("lease_expires_at", ts_type, nullable=True),
            sa.Column("heartbeat_at", ts_type, nullable=True),
            sa.Column("next_retry_at", ts_type, nullable=True),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("created_at", ts_type, nullable=False, server_default=sa.func.now()),
            sa.Column("started_at", ts_type, nullable=True),
            sa.Column("completed_at", ts_type, nullable=True),
            sa.Column("updated_at", ts_type, nullable=False, server_default=sa.func.now()),
        )
        op.create_index("ix_document_ingestion_jobs_document_id", "document_ingestion_jobs", ["document_id"])
        op.create_index("ix_document_ingestion_jobs_owner_id", "document_ingestion_jobs", ["owner_id"])
        op.create_index("ix_document_ingestion_jobs_workspace_id", "document_ingestion_jobs", ["workspace_id"])
        op.create_index("ix_doc_jobs_status_retry", "document_ingestion_jobs", ["status", "next_retry_at", "created_at"])
        op.create_index("ix_doc_jobs_doc_created", "document_ingestion_jobs", ["document_id", "created_at"])
        op.create_index(
            "ix_doc_jobs_owner_ws_idem",
            "document_ingestion_jobs",
            ["owner_id", "workspace_id", "idempotency_key"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("document_ingestion_jobs"):
        op.drop_table("document_ingestion_jobs")
    if inspector.has_table("documents"):
        cols = {c["name"] for c in inspector.get_columns("documents")}
        for col_name in (
            "completed_at",
            "started_at",
            "idempotency_key",
            "retry_count",
            "processed_chunks",
            "total_chunks",
            "current_stage",
        ):
            if col_name in cols:
                op.drop_column("documents", col_name)
