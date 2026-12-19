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

    connect_args: dict[str, object] = {}
    if db_url.startswith(("postgresql", "postgres://")):
        connect_args.update(
            {
                "connect_timeout": 10,
                "keepalives": 1,
                "keepalives_idle": 30,
                "keepalives_interval": 10,
                "keepalives_count": 5,
            }
        )
        explicit_ssl = (settings.DB_SSL_MODE or "").strip()
        if explicit_ssl and "sslmode=" not in db_url:
            connect_args["sslmode"] = explicit_ssl
        elif (
            settings.APP_ENV == "production"
            and ".rds.amazonaws.com" in db_url.lower()
            and "sslmode=" not in db_url
        ):
            connect_args["sslmode"] = "require"

    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_size=settings.DB_POOL_SIZE,
        max_overflow=settings.DB_MAX_OVERFLOW,
        pool_timeout=settings.DB_POOL_TIMEOUT_SECONDS,
        pool_recycle=settings.DB_POOL_RECYCLE_SECONDS,
        connect_args=connect_args,
        future=True,
    )


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db() -> None:
    """Ensure tables exist for clean/testing databases; production schema evolution is strictly Alembic-managed."""
    from sqlalchemy import inspect as sa_inspect
    from app.db import models  # noqa: F401

    settings = get_settings()
    if settings.APP_ENV == "production":
        # Never perform runtime schema mutation DDL in production startup; require `alembic upgrade head`.
        inspector = sa_inspect(engine)
        if not inspector.has_table("users"):
            raise RuntimeError(
                "Database schema is not initialized in production. Run `alembic upgrade head` before starting the server."
            )
        return

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a scoped SQLAlchemy session with safe cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
