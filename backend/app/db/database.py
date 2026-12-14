"""Database Engine, Session Management, and Migration Initialization.

Supports SQLite (for zero-setup local dev & isolated testing) and PostgreSQL
(Supabase / Neon Serverless) seamlessly via SQLAlchemy 2.0.
"""

from typing import Generator
from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative SQLAlchemy base class for all persistent models."""


def _build_engine():
    settings = get_settings()
    db_url = settings.DATABASE_URL

    if db_url.startswith("sqlite"):
        is_memory = db_url == "sqlite://" or ":memory:" in db_url
        connect_args = {"check_same_thread": False}
        if is_memory:
            engine = create_engine(
                db_url,
                connect_args=connect_args,
                poolclass=StaticPool,
                future=True,
            )
        else:
            engine = create_engine(
                db_url,
                connect_args=connect_args,
                future=True,
            )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.close()

        return engine

    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db() -> None:
    """Create all tables and missing composite indexes if not already created."""
    from sqlalchemy import inspect as sa_inspect
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    inspector = sa_inspect(engine)
    if inspector.has_table("evaluation_runs"):
        from sqlalchemy import text as sa_text

        existing_eval_cols = {c["name"] for c in inspector.get_columns("evaluation_runs")}
        col_type = "TIMESTAMP WITH TIME ZONE" if engine.dialect.name != "sqlite" else "DATETIME"
        additive_cols = [
            ("worker_id", "VARCHAR(128)"),
            ("heartbeat_at", col_type),
            ("started_at", col_type),
            ("paused_at", col_type),
            ("resumed_at", col_type),
            ("active_started_at", col_type),
            ("accumulated_active_ms", "DOUBLE PRECISION DEFAULT 0.0" if engine.dialect.name != "sqlite" else "FLOAT DEFAULT 0.0"),
            ("accumulated_paused_ms", "DOUBLE PRECISION DEFAULT 0.0" if engine.dialect.name != "sqlite" else "FLOAT DEFAULT 0.0"),
            ("lifecycle_epoch", "INTEGER NOT NULL DEFAULT 1"),
            ("last_transition_source", "VARCHAR(48)"),
            ("last_transition_reason", "TEXT"),
            ("cancel_requested_at", col_type),
            ("cancelled_at", col_type),
            ("completed_at", col_type),
            ("updated_at", col_type),
        ]
        with engine.begin() as conn:
            for col_name, sql_type in additive_cols:
                if col_name not in existing_eval_cols:
                    try:
                        conn.execute(
                            sa_text(f"ALTER TABLE evaluation_runs ADD COLUMN {col_name} {sql_type}")
                        )
                    except Exception:
                        pass
            if "updated_at" not in existing_eval_cols:
                try:
                    conn.execute(
                        sa_text("UPDATE evaluation_runs SET updated_at = created_at WHERE updated_at IS NULL")
                    )
                except Exception:
                    pass
    if inspector.has_table("documents"):
        from sqlalchemy import text as sa_text

        existing_doc_cols = {c["name"] for c in inspector.get_columns("documents")}
        ts_type = "TIMESTAMP WITH TIME ZONE" if engine.dialect.name != "sqlite" else "DATETIME"
        doc_additive_cols = [
            ("current_stage", "VARCHAR(64) DEFAULT 'uploaded'"),
            ("total_chunks", "INTEGER NOT NULL DEFAULT 0"),
            ("processed_chunks", "INTEGER NOT NULL DEFAULT 0"),
            ("retry_count", "INTEGER NOT NULL DEFAULT 0"),
            ("idempotency_key", "VARCHAR(128)"),
            ("started_at", ts_type),
            ("completed_at", ts_type),
        ]
        with engine.begin() as conn:
            for col_name, sql_type in doc_additive_cols:
                if col_name not in existing_doc_cols:
                    try:
                        conn.execute(sa_text(f"ALTER TABLE documents ADD COLUMN {col_name} {sql_type}"))
                    except Exception:
                        pass
            try:
                conn.execute(
                    sa_text("CREATE INDEX IF NOT EXISTS ix_documents_idempotency_key ON documents (idempotency_key)")
                )
            except Exception:
                pass
    if inspector.has_table("user_preferences"):
        from sqlalchemy import text as sa_text

        existing_pref_cols = {c["name"] for c in inspector.get_columns("user_preferences")}
        if "knowledge_mode" not in existing_pref_cols:
            with engine.begin() as conn:
                try:
                    conn.execute(
                        sa_text(
                            "ALTER TABLE user_preferences ADD COLUMN knowledge_mode VARCHAR(32) NOT NULL DEFAULT 'hybrid_knowledge'"
                        )
                    )
                except Exception:
                    pass
    if inspector.has_table("trace_logs"):
        from sqlalchemy import text as sa_text

        existing_trace_cols = {c["name"] for c in inspector.get_columns("trace_logs")}
        with engine.begin() as conn:
            if "metadata_json" not in existing_trace_cols:
                try:
                    conn.execute(sa_text("ALTER TABLE trace_logs ADD COLUMN metadata_json JSON NOT NULL DEFAULT '{}'"))
                except Exception:
                    pass
            if "tags_json" not in existing_trace_cols:
                try:
                    conn.execute(sa_text("ALTER TABLE trace_logs ADD COLUMN tags_json JSON NOT NULL DEFAULT '[]'"))
                except Exception:
                    pass
    inspector = sa_inspect(engine)
    for table in Base.metadata.tables.values():
        try:
            existing_cols = {c["name"] for c in inspector.get_columns(table.name)}
        except Exception:
            continue
        for idx in table.indexes:
            if all(col.name in existing_cols for col in idx.columns):
                try:
                    idx.create(bind=engine, checkfirst=True)
                except Exception:
                    pass


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a scoped SQLAlchemy session with safe cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
