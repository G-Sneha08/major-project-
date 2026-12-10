"""Prepare a separate SQLite development database for safe browser testing.

This script never touches the configured MySQL database or `backend/fallback.db`.
It creates legacy base tables on a separate SQLite file and applies
`backend/migrations/module3_face_challenges_sqlite.sql` explicitly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sqlite3
import sys

from sqlalchemy import create_engine

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.database import Base
import app.models.user  # noqa: F401 - register ORM models on Base.metadata


DEFAULT_DEV_DB_PATH = BACKEND_ROOT / "dev_browser_test.db"
SQLITE_MIGRATION_PATH = BACKEND_ROOT / "migrations" / "module3_face_challenges_sqlite.sql"
LEGACY_TABLES = ("users", "account_sessions", "biometric_templates", "auth_logs", "voice_challenges")


def init_dev_browser_db(db_path: Path = DEFAULT_DEV_DB_PATH) -> Path:
    resolved = Path(db_path).resolve()
    if resolved.name.lower() == "fallback.db":
        raise ValueError("Refusing to initialize fallback.db; use a separate dev database path.")

    resolved.parent.mkdir(parents=True, exist_ok=True)
    dev_engine = create_engine(
        f"sqlite:///{resolved.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    try:
        tables = [Base.metadata.tables[name] for name in LEGACY_TABLES]
        Base.metadata.create_all(bind=dev_engine, tables=tables)
    finally:
        dev_engine.dispose()

    sql_script = SQLITE_MIGRATION_PATH.read_text(encoding="utf-8")
    with sqlite3.connect(str(resolved)) as conn:
        conn.executescript(sql_script)
        conn.commit()
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize isolated dev SQLite DB for browser testing.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DEV_DB_PATH,
        help=f"Target SQLite database file (default: {DEFAULT_DEV_DB_PATH})",
    )
    parser.add_argument(
        "--print-uri",
        action="store_true",
        help="Print only the SQLAlchemy DATABASE_URL URI.",
    )
    args = parser.parse_args()

    resolved = init_dev_browser_db(args.db_path)
    uri = f"sqlite:///{resolved.as_posix()}"
    if args.print_uri:
        print(uri)
    else:
        print(f"Isolated browser-test database ready: {resolved}")
        print(f"Run backend safely with: DATABASE_URL={uri}")


if __name__ == "__main__":
    main()
