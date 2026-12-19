"""Enforce referential-integrity foreign keys after cleaning orphaned references.

Revision ID: 20261216_hygiene_and_foreign_keys
Revises: 20261215_auth_session_security
Create Date: 2026-12-16

Rollback Guidance:
    Run `alembic downgrade 20261215_auth_session_security` (inside `backend/`).
    Downgrade drops the foreign-key constraints on `audit_logs`, `response_feedback`,
    and `document_chunks` non-destructively without removing any rows or columns.
    (Any orphaned references nullified or purged during `upgrade()` are not restored.)
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261216_hygiene_and_foreign_keys"
down_revision: Union[str, Sequence[str], None] = "20261215_auth_session_security"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _fk_exists(inspector: sa.Inspector, table_name: str, constraint_name: str, constrained_col: str) -> bool:
    for fk in inspector.get_foreign_keys(table_name):
        if fk.get("name") == constraint_name:
            return True
        if fk.get("constrained_columns") == [constrained_col]:
            return True
    return False


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if inspector.has_table("audit_logs") and inspector.has_table("users"):
        bind.execute(
            sa.text(
                "UPDATE audit_logs SET user_id = NULL "
                "WHERE user_id IS NOT NULL AND user_id NOT IN (SELECT id FROM users)"
            )
        )
        if not _fk_exists(inspector, "audit_logs", "fk_audit_logs_user_id", "user_id"):
            with op.batch_alter_table("audit_logs") as batch_op:
                batch_op.create_foreign_key(
                    "fk_audit_logs_user_id",
                    "users",
                    ["user_id"],
                    ["id"],
                    ondelete="SET NULL",
                )

    if inspector.has_table("response_feedback"):
        if inspector.has_table("users"):
            bind.execute(
                sa.text(
                    "UPDATE response_feedback SET user_id = NULL "
                    "WHERE user_id IS NOT NULL AND user_id NOT IN (SELECT id FROM users)"
                )
            )
            if not _fk_exists(inspector, "response_feedback", "fk_response_feedback_user_id", "user_id"):
                with op.batch_alter_table("response_feedback") as batch_op:
                    batch_op.create_foreign_key(
                        "fk_response_feedback_user_id",
                        "users",
                        ["user_id"],
                        ["id"],
                        ondelete="SET NULL",
                    )

        if inspector.has_table("conversations"):
            bind.execute(
                sa.text(
                    "UPDATE response_feedback SET conversation_id = NULL "
                    "WHERE conversation_id IS NOT NULL "
                    "AND conversation_id NOT IN (SELECT id FROM conversations)"
                )
            )
            if not _fk_exists(
                inspector, "response_feedback", "fk_response_feedback_conversation_id", "conversation_id"
            ):
                with op.batch_alter_table("response_feedback") as batch_op:
                    batch_op.create_foreign_key(
                        "fk_response_feedback_conversation_id",
                        "conversations",
                        ["conversation_id"],
                        ["id"],
                        ondelete="SET NULL",
                    )

    if inspector.has_table("document_chunks") and inspector.has_table("workspaces"):
        bind.execute(
            sa.text(
                "DELETE FROM document_chunks "
                "WHERE workspace_id NOT IN (SELECT id FROM workspaces)"
            )
        )
        if not _fk_exists(inspector, "document_chunks", "fk_document_chunks_workspace_id", "workspace_id"):
            with op.batch_alter_table("document_chunks") as batch_op:
                batch_op.create_foreign_key(
                    "fk_document_chunks_workspace_id",
                    "workspaces",
                    ["workspace_id"],
                    ["id"],
                    ondelete="CASCADE",
                )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if inspector.has_table("document_chunks"):
        if _fk_exists(inspector, "document_chunks", "fk_document_chunks_workspace_id", "workspace_id"):
            with op.batch_alter_table("document_chunks") as batch_op:
                batch_op.drop_constraint("fk_document_chunks_workspace_id", type_="foreignkey")

    if inspector.has_table("response_feedback"):
        if _fk_exists(inspector, "response_feedback", "fk_response_feedback_conversation_id", "conversation_id"):
            with op.batch_alter_table("response_feedback") as batch_op:
                batch_op.drop_constraint("fk_response_feedback_conversation_id", type_="foreignkey")
        if _fk_exists(inspector, "response_feedback", "fk_response_feedback_user_id", "user_id"):
            with op.batch_alter_table("response_feedback") as batch_op:
                batch_op.drop_constraint("fk_response_feedback_user_id", type_="foreignkey")

    if inspector.has_table("audit_logs"):
        if _fk_exists(inspector, "audit_logs", "fk_audit_logs_user_id", "user_id"):
            with op.batch_alter_table("audit_logs") as batch_op:
                batch_op.drop_constraint("fk_audit_logs_user_id", type_="foreignkey")
