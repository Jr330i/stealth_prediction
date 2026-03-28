"""Create or upgrade SQLite database from config/schema.sql."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_db_path() -> Path:
    return _project_root() / "data" / "processed" / "matches.sqlite"


def init_database(db_path: Path | None = None, schema_path: Path | None = None) -> Path:
    root = _project_root()
    db = db_path or default_db_path()
    schema = schema_path or (root / "config" / "schema.sql")

    db.parent.mkdir(parents=True, exist_ok=True)
    sql = schema.read_text(encoding="utf-8")

    with sqlite3.connect(db) as conn:
        conn.executescript(sql)
        conn.commit()

    return db.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize matches SQLite database.")
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help=f"Database file (default: {default_db_path()})",
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=None,
        help="Path to schema.sql",
    )
    args = parser.parse_args()
    path = init_database(db_path=args.db, schema_path=args.schema)
    print(f"Initialized database at {path}")


if __name__ == "__main__":
    main()
