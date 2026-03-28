"""Scrape every configured season for a league (separate sessions, optional pause)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from scraper.config_io import load_settings
from scraper.paths import project_root
from scraper.pipeline import league_by_id, scrape_league_persist


def backfill_league_seasons(
    league_id: str,
    *,
    root: Path | None = None,
    write_raw: bool = True,
    write_csv: bool = True,
    upsert_db: bool = True,
    strict_validation: bool = False,
    max_matches: int | None = None,
) -> dict[str, Any]:
    root = root or project_root()
    league = league_by_id(league_id, root=root)
    seasons: list[dict[str, Any]] = list(league.get("seasons") or [])
    if not seasons:
        return {
            "league_id": league_id,
            "sessions": [],
            "message": "No seasons in config/leagues.yaml; add entries with season_id and label.",
        }

    settings = load_settings(root)
    pause = float((settings.get("backfill") or {}).get("sleep_between_sessions_seconds", 0))
    sessions: list[dict[str, Any]] = []
    for i, season in enumerate(seasons):
        if not season.get("season_id"):
            sessions.append({"season": season, "error": "missing season_id"})
            continue
        print(
            f"[backfill] {league_id} season {season.get('label')!r} — starting browser scrape "
            f"(this can be silent for many minutes until each match finishes; max {max_matches or 'settings'} matches).",
            flush=True,
        )
        summary = scrape_league_persist(
            league,
            season=season,
            root=root,
            write_raw=write_raw,
            write_csv=write_csv,
            upsert_db=upsert_db,
            strict_validation=strict_validation,
            max_matches=max_matches,
        )
        summary["season"] = season.get("label")
        sessions.append(summary)
        if pause > 0 and i + 1 < len(seasons):
            time.sleep(pause)

    return {"league_id": league_id, "sessions": sessions}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Backfill all seasons listed for a league in leagues.yaml.")
    p.add_argument("league_id")
    p.add_argument("--no-raw", action="store_true")
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--no-db", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Cap matches per season (default: settings scraper.max_matches_per_run)",
    )
    args = p.parse_args()
    out = backfill_league_seasons(
        args.league_id,
        write_raw=not args.no_raw,
        write_csv=not args.no_csv,
        upsert_db=not args.no_db,
        strict_validation=args.strict,
        max_matches=args.max_matches,
    )
    print(out, flush=True)


if __name__ == "__main__":
    main()
