"""initial_schema

Revision ID: 5fca68779f82
Revises: 
Create Date: 2026-11-28 12:59:21.968951

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '5fca68779f82'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("users"):
        # Existing database already has baseline tables (from init_db or prior bootstrap).
        return

    # Blank database bootstrap: create core tables so subsequent Alembic migrations
    # (which enforce FKs to users/workspaces/documents/evaluation_runs) succeed cleanly.
    from app.db.database import Base
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=bind)


def downgrade() -> None:
    # Deliberately non-destructive: never drop production user tables automatically.
    pass
