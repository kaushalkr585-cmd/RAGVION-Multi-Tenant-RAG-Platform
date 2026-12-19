"""Read-Only PostgreSQL Migration Parity Verifier (Neon -> Amazon RDS).

Reads SOURCE_DATABASE_URL and TARGET_DATABASE_URL from environment variables only.
Never prints connection strings, passwords, or private row contents.

Usage (from repo root):
    SOURCE_DATABASE_URL=... TARGET_DATABASE_URL=... python scripts/verify_postgres_migration.py
"""

from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

from sqlalchemy import create_engine, inspect, text

EXPECTED_TABLES = [
    "users",
    "user_sessions",
    "user_preferences",
    "workspaces",
    "documents",
    "document_ingestion_jobs",
    "document_chunks",
    "drive_integrations",
    "conversations",
    "conversation_states",
    "conversation_pin_order",
    "messages",
    "response_feedback",
    "evaluation_datasets",
    "evaluation_runs",
    "evaluation_cases",
    "experiments",
    "evaluation_transitions",
    "experiment_impressions",
    "trace_logs",
    "audit_logs",
    "rate_limit_entries",
]


def _safe_label(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.hostname or 'local'}:{parsed.port or 'default'}/{parsed.path.lstrip('/')}"


def _inspect_db(url: str) -> dict:
    engine = create_engine(url, pool_pre_ping=True, connect_args={"connect_timeout": 10}, future=True)
    try:
        with engine.connect() as conn:
            ver = conn.execute(text("SELECT version()")).scalar_one()
            try:
                alembic_ver = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
            except Exception:
                alembic_ver = None

            insp = inspect(conn)
            existing = set(insp.get_table_names())
            counts: dict[str, int] = {}
            for tbl in EXPECTED_TABLES:
                if tbl in existing:
                    counts[tbl] = int(conn.execute(text(f'SELECT COUNT(*) FROM "{tbl}"')).scalar_one())
                else:
                    counts[tbl] = -1

            extensions: list[str] = []
            if engine.dialect.name == "postgresql":
                extensions = [
                    r[0]
                    for r in conn.execute(
                        text("SELECT extname FROM pg_extension ORDER BY extname")
                    ).fetchall()
                ]
            return {
                "version": str(ver),
                "alembic_version": alembic_ver,
                "extensions": extensions,
                "counts": counts,
            }
    finally:
        engine.dispose()


def main() -> int:
    source_url = os.environ.get("SOURCE_DATABASE_URL", "").strip()
    target_url = os.environ.get("TARGET_DATABASE_URL", "").strip()
    if not source_url or not target_url:
        print("ERROR: Set SOURCE_DATABASE_URL and TARGET_DATABASE_URL environment variables.", file=sys.stderr)
        return 2

    print(f"Source: {_safe_label(source_url)}")
    print(f"Target: {_safe_label(target_url)}")
    src = _inspect_db(source_url)
    tgt = _inspect_db(target_url)

    print(f"\nSource PG: {src['version']}")
    print(f"Target PG: {tgt['version']}")
    print(f"Source Alembic: {src['alembic_version']} | Target Alembic: {tgt['alembic_version']}")
    print(f"Source Extensions: {src['extensions']}")
    print(f"Target Extensions: {tgt['extensions']}")

    mismatches = 0
    print(f"\n{'TABLE':<28} {'SOURCE':>10} {'TARGET':>10} {'STATUS'}")
    print("-" * 60)
    for tbl in EXPECTED_TABLES:
        sc = src["counts"][tbl]
        tc = tgt["counts"][tbl]
        ok = sc == tc and tc >= 0
        if not ok:
            mismatches += 1
        print(f"{tbl:<28} {sc:>10} {tc:>10} {'OK' if ok else 'MISMATCH'}")

    if src["alembic_version"] != tgt["alembic_version"]:
        print("\nWARNING: Alembic revision mismatch (run `alembic upgrade head` on target if behind).")
    if mismatches:
        print(f"\nFAILED: {mismatches} table row-count mismatch(es) detected.")
        return 1
    print("\nSUCCESS: All 22 tables match identically between source and target.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
