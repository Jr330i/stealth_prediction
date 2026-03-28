"""SQLite access: team aliases and match upserts."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from db.init_db import default_db_path


def _field_str(row: Mapping[str, Any], *keys: str) -> str:
    """CSV/JSON may use float NaN for empty cells."""
    for k in keys:
        v = row.get(k)
        if v is None:
            continue
        if isinstance(v, float) and v != v:
            continue
        s = str(v).strip()
        if s and s.lower() != "nan":
            return s
    return ""


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or default_db_path()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def load_alias_map(conn: sqlite3.Connection, league_id: str | None = None) -> dict[str, str]:
    """Lowercase alias -> canonical name."""
    if league_id:
        cur = conn.execute(
            "SELECT canonical_name, alias FROM team_aliases WHERE league_id IS NULL OR league_id = ?",
            (league_id,),
        )
    else:
        cur = conn.execute("SELECT canonical_name, alias FROM team_aliases")
    out: dict[str, str] = {}
    for row in cur:
        out[row["alias"].strip().lower()] = row["canonical_name"].strip()
    return out


def vocabulary_for_league(conn: sqlite3.Connection, league_id: str) -> list[str]:
    names: set[str] = set()
    for col in ("home_team", "away_team"):
        cur = conn.execute(
            f"SELECT DISTINCT {col} AS n FROM matches WHERE league_id = ? AND n IS NOT NULL AND TRIM(n) != ''",
            (league_id,),
        )
        for row in cur:
            names.add(row["n"].strip())
    cur = conn.execute(
        "SELECT DISTINCT canonical_name AS n FROM team_aliases WHERE league_id IS NULL OR league_id = ?",
        (league_id,),
    )
    for row in cur:
        names.add(row["n"].strip())
    return sorted(names)


def add_team_alias(
    conn: sqlite3.Connection,
    canonical_name: str,
    alias: str,
    league_id: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO team_aliases (canonical_name, alias, league_id)
        VALUES (?, ?, ?)
        ON CONFLICT(alias, league_id) DO UPDATE SET canonical_name = excluded.canonical_name
        """,
        (canonical_name.strip(), alias.strip(), league_id),
    )
    conn.commit()


def upsert_match_from_row(conn: sqlite3.Connection, row: Mapping[str, Any], raw_relpath: str | None) -> None:
    eid = row.get("sofascore_event_id")
    league_id = row.get("league_id")
    if not eid or not league_id:
        raise ValueError("sofascore_event_id and league_id required for upsert")

    home = _field_str(row, "home_team_canonical", "home_team") or "unknown"
    away = _field_str(row, "away_team_canonical", "away_team") or "unknown"
    mdate = _field_str(row, "match_date", "match_date_text") or "unknown"

    ht_h = row.get("ht_corners_home")
    ht_a = row.get("ht_corners_away")
    if ht_h is None and row.get("first_half_corners_home") is not None:
        ht_h = row["first_half_corners_home"]
    if ht_a is None and row.get("first_half_corners_away") is not None:
        ht_a = row["first_half_corners_away"]

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn.execute(
        """
        INSERT INTO matches (
            sofascore_event_id, league_id, season_label, match_date,
            home_team, away_team, status,
            corners_home, corners_away,
            ht_corners_home, ht_corners_away,
            shots_on_target_home, shots_on_target_away,
            dangerous_attacks_home, dangerous_attacks_away,
            referee, raw_json_relpath, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(sofascore_event_id) DO UPDATE SET
            league_id = excluded.league_id,
            season_label = excluded.season_label,
            match_date = excluded.match_date,
            home_team = excluded.home_team,
            away_team = excluded.away_team,
            status = excluded.status,
            corners_home = excluded.corners_home,
            corners_away = excluded.corners_away,
            ht_corners_home = excluded.ht_corners_home,
            ht_corners_away = excluded.ht_corners_away,
            shots_on_target_home = excluded.shots_on_target_home,
            shots_on_target_away = excluded.shots_on_target_away,
            dangerous_attacks_home = excluded.dangerous_attacks_home,
            dangerous_attacks_away = excluded.dangerous_attacks_away,
            referee = excluded.referee,
            raw_json_relpath = COALESCE(excluded.raw_json_relpath, matches.raw_json_relpath),
            updated_at = excluded.updated_at
        """,
        (
            str(eid),
            str(league_id),
            row.get("season_label"),
            mdate,
            home,
            away,
            str(row.get("status") or "completed"),
            row.get("corners_home"),
            row.get("corners_away"),
            ht_h,
            ht_a,
            row.get("shots_on_target_home"),
            row.get("shots_on_target_away"),
            row.get("dangerous_attacks_home"),
            row.get("dangerous_attacks_away"),
            row.get("referee"),
            raw_relpath,
            now,
        ),
    )
    conn.commit()


def upsert_many(
    conn: sqlite3.Connection,
    rows: Iterable[Mapping[str, Any]],
    raw_relpath_fn: Any | None = None,
) -> None:
    for r in rows:
        rel = raw_relpath_fn(r) if raw_relpath_fn else r.get("raw_json_relpath")
        upsert_match_from_row(conn, r, rel)
