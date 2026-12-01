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
    """Create all tables if not already created and ensure default schema state."""
    from app.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency providing a scoped SQLAlchemy session with safe cleanup."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
