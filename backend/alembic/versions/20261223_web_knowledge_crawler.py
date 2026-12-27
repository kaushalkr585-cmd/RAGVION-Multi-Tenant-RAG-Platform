"""Add web knowledge crawler tables and document web metadata columns.

Revision ID: 20261223_web_knowledge_crawler
Revises: 20261222_github_connector
Create Date: 2026-12-23

Rollback Guidance:
    Run `alembic downgrade 20261222_github_connector` (inside `backend/`).
    Drops `crawl_pages`, `crawl_jobs`, `crawl_collections` and web metadata columns on `documents`.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261223_web_knowledge_crawler"
down_revision: Union[str, Sequence[str], None] = "20261222_github_connector"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _table_exists(inspector: sa.Inspector, table_name: str) -> bool:
    return table_name in inspector.get_table_names()


def _column_exists(inspector: sa.Inspector, table_name: str, column_name: str) -> bool:
    return any(col["name"] == column_name for col in inspector.get_columns(table_name))


def _index_exists(inspector: sa.Inspector, table_name: str, index_name: str) -> bool:
    return any(idx["name"] == index_name for idx in inspector.get_indexes(table_name))


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not _table_exists(inspector, "crawl_collections"):
        op.create_table(
            "crawl_collections",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(64), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("workspace_id", sa.String(64), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
            sa.Column("name", sa.String(255), nullable=False),
            sa.Column("root_url", sa.String(1024), nullable=False),
            sa.Column("origin", sa.String(255), nullable=False),
            sa.Column("mode", sa.String(32), nullable=False, server_default="crawl"),
            sa.Column("max_pages", sa.Integer(), nullable=False, server_default="100"),
            sa.Column("max_depth", sa.Integer(), nullable=False, server_default="3"),
            sa.Column("respect_robots", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("chunking_strategy", sa.String(32), nullable=False, server_default="recursive"),
            sa.Column("status", sa.String(32), nullable=False, server_default="queued"),
            sa.Column("robots_status", sa.String(32), nullable=True),
            sa.Column("discovered_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("indexed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("skipped_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_chunks", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("last_crawled_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("last_error", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        )
        op.create_index("ix_crawl_collections_owner_ws", "crawl_collections", ["owner_id", "workspace_id"])
        op.create_index("ix_crawl_collections_owner_id", "crawl_collections", ["owner_id"])
        op.create_index("ix_crawl_collections_workspace_id", "crawl_collections", ["workspace_id"])

    if not _table_exists(inspector, "crawl_jobs"):
        op.create_table(
            "crawl_jobs",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("collection_id", sa.String(64), sa.ForeignKey("crawl_collections.id", ondelete="CASCADE"), nullable=False),
            sa.Column("owner_id", sa.String(64), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("workspace_id", sa.String(64), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
            sa.Column("job_type", sa.String(32), nullable=False, server_default="initial"),
            sa.Column("status", sa.String(32), nullable=False, server_default="queued"),
            sa.Column("stage", sa.String(64), nullable=False, server_default="queued"),
            sa.Column("current_url", sa.String(1024), nullable=True),
            sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("discovered_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("queued_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("fetched_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("extracted_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("indexed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("unchanged_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("skipped_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("total_chunks_created", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("elapsed_ms", sa.Float(), nullable=False, server_default="0"),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        )
        op.create_index("ix_crawl_jobs_collection_created", "crawl_jobs", ["collection_id", "created_at"])
        op.create_index("ix_crawl_jobs_owner_status", "crawl_jobs", ["owner_id", "status"])
        op.create_index("ix_crawl_jobs_collection_id", "crawl_jobs", ["collection_id"])

    if not _table_exists(inspector, "crawl_pages"):
        op.create_table(
            "crawl_pages",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("collection_id", sa.String(64), sa.ForeignKey("crawl_collections.id", ondelete="CASCADE"), nullable=False),
            sa.Column("owner_id", sa.String(64), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            sa.Column("workspace_id", sa.String(64), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
            sa.Column("document_id", sa.String(64), sa.ForeignKey("documents.id", ondelete="SET NULL"), nullable=True),
            sa.Column("normalized_url", sa.String(1024), nullable=False),
            sa.Column("canonical_url", sa.String(1024), nullable=True),
            sa.Column("page_title", sa.String(255), nullable=True),
            sa.Column("depth", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("status", sa.String(32), nullable=False, server_default="discovered"),
            sa.Column("extraction_status", sa.String(32), nullable=True),
            sa.Column("skip_reason", sa.String(255), nullable=True),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("content_hash", sa.String(64), nullable=True),
            sa.Column("content_type", sa.String(128), nullable=True),
            sa.Column("last_modified", sa.String(128), nullable=True),
            sa.Column("chunk_count", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.UniqueConstraint("collection_id", "normalized_url", name="uq_crawl_page_collection_url"),
        )
        op.create_index("ix_crawl_pages_owner_ws", "crawl_pages", ["owner_id", "workspace_id"])
        op.create_index("ix_crawl_pages_collection_status", "crawl_pages", ["collection_id", "status"])
        op.create_index("ix_crawl_pages_collection_id", "crawl_pages", ["collection_id"])

    inspector = sa.inspect(bind)
    doc_cols = [
        ("source_url", sa.String(1024)),
        ("canonical_url", sa.String(1024)),
        ("page_title", sa.String(255)),
        ("crawl_collection_id", sa.String(64)),
        ("fetched_at", sa.DateTime(timezone=True)),
        ("last_modified", sa.String(128)),
        ("extraction_status", sa.String(32)),
    ]
    with op.batch_alter_table("documents") as batch_op:
        for col_name, col_type in doc_cols:
            if not _column_exists(inspector, "documents", col_name):
                batch_op.add_column(sa.Column(col_name, col_type, nullable=True))

    inspector = sa.inspect(bind)
    if not _index_exists(inspector, "documents", "ix_documents_web_source_url"):
        op.create_index("ix_documents_web_source_url", "documents", ["owner_id", "workspace_id", "source_url"])
    if not _index_exists(inspector, "documents", "ix_documents_crawl_collection"):
        op.create_index("ix_documents_crawl_collection", "documents", ["crawl_collection_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if _index_exists(inspector, "documents", "ix_documents_crawl_collection"):
        op.drop_index("ix_documents_crawl_collection", table_name="documents")
    if _index_exists(inspector, "documents", "ix_documents_web_source_url"):
        op.drop_index("ix_documents_web_source_url", table_name="documents")

    doc_col_names = [
        "extraction_status", "last_modified", "fetched_at",
        "crawl_collection_id", "page_title", "canonical_url", "source_url",
    ]
    with op.batch_alter_table("documents") as batch_op:
        for col_name in doc_col_names:
            if _column_exists(inspector, "documents", col_name):
                batch_op.drop_column(col_name)

    if _table_exists(inspector, "crawl_pages"):
        op.drop_table("crawl_pages")
    if _table_exists(inspector, "crawl_jobs"):
        op.drop_table("crawl_jobs")
    if _table_exists(inspector, "crawl_collections"):
        op.drop_table("crawl_collections")
