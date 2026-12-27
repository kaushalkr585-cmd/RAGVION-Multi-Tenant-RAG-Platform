"""Add unified persistent ingestion_jobs table shared by all knowledge sources.

Revision ID: 20261223_unified_ingestion_jobs
Revises: 20261223_web_knowledge_crawler
Create Date: 2026-12-23
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261223_unified_ingestion_jobs"
down_revision: Union[str, Sequence[str], None] = "20261223_web_knowledge_crawler"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    ts_type = sa.DateTime(timezone=True)

    if not inspector.has_table("ingestion_jobs"):
        op.create_table(
            "ingestion_jobs",
            sa.Column("id", sa.String(length=64), primary_key=True),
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
            sa.Column("source_type", sa.String(length=32), nullable=False),
            sa.Column("source_name", sa.String(length=255), nullable=False),
            sa.Column("source_ref_id", sa.String(length=255), nullable=True),
            sa.Column(
                "document_id",
                sa.String(length=64),
                sa.ForeignKey("documents.id", ondelete="SET NULL"),
                nullable=True,
            ),
            sa.Column("parent_job_id", sa.String(length=64), nullable=True),
            sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
            sa.Column("current_stage", sa.String(length=64), nullable=False, server_default="receiving"),
            sa.Column("progress_pct", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("is_indeterminate", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("message", sa.String(length=500), nullable=True),
            sa.Column("chunking_strategy", sa.String(length=32), nullable=True),
            sa.Column("embedding_model", sa.String(length=128), nullable=True),
            sa.Column("loaded_bytes", sa.Integer(), nullable=True),
            sa.Column("total_bytes", sa.Integer(), nullable=True),
            sa.Column("pages_processed", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_pages", sa.Integer(), nullable=True),
            sa.Column("files_total", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("files_processed", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("files_succeeded", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("files_skipped", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("files_failed", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_chunks", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("embeddings_generated", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("embedding_batch", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_embedding_batches", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("indexed_vectors", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_vectors", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("duration_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("items_json", sa.JSON(), nullable=False),
            sa.Column("error_stage", sa.String(length=64), nullable=True),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("last_event_seq", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", ts_type, nullable=False, server_default=sa.func.now()),
            sa.Column("started_at", ts_type, nullable=True),
            sa.Column("completed_at", ts_type, nullable=True),
            sa.Column("updated_at", ts_type, nullable=False, server_default=sa.func.now()),
        )
        op.create_index("ix_ingestion_jobs_owner_id", "ingestion_jobs", ["owner_id"])
        op.create_index("ix_ingestion_jobs_workspace_id", "ingestion_jobs", ["workspace_id"])
        op.create_index("ix_ingestion_jobs_document_id", "ingestion_jobs", ["document_id"])
        op.create_index("ix_ingestion_jobs_parent_job_id", "ingestion_jobs", ["parent_job_id"])
        op.create_index(
            "ix_ingestion_jobs_owner_ws_created",
            "ingestion_jobs",
            ["owner_id", "workspace_id", "created_at"],
        )
        op.create_index("ix_ingestion_jobs_owner_status", "ingestion_jobs", ["owner_id", "status"])
        op.create_index(
            "ix_ingestion_jobs_source_ref",
            "ingestion_jobs",
            ["source_type", "source_ref_id"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("ingestion_jobs"):
        op.drop_table("ingestion_jobs")
