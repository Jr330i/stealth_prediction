"""Scrape a league, write raw JSON, clean + CSV + optional SQLite upsert."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from scraper.config_io import load_leagues, load_settings
from scraper.data_cleaner import clean_scraped_batch, persist_cleaned_to_db, write_processed_csv
from scraper.paths import project_root
from scraper.raw_io import relative_to_project, write_raw_match_json
from scraper.scraper import scrape_league_matches


def _path_from_settings(settings: dict[str, Any], key: str, root: Path) -> Path:
    rel = (settings.get("paths") or {}).get(key) or key
    return root / rel


def _csv_suffix(season: dict[str, Any] | None) -> str:
    if not season or not season.get("label"):
        return ""
    safe = re.sub(r"[^\w\-.]+", "_", str(season["label"]).strip())
    return f"_{safe}"


def scrape_league_persist(
    league: dict[str, Any],
    *,
    season: dict[str, Any] | None = None,
    root: Path | None = None,
    write_raw: bool = True,
    write_csv: bool = True,
    upsert_db: bool = True,
    strict_validation: bool = False,
    max_matches: int | None = None,
) -> dict[str, Any]:
    """
    Run browser scrape, then raw JSON, cleaning, processed CSV, and DB upsert (each togglable).
    Pass ``season`` (``season_id`` + ``label``) for historical tournament URLs.
    """
    root = root or project_root()
    settings = load_settings(root)
    raw_dir = _path_from_settings(settings, "data_raw", root)
    proc_dir = _path_from_settings(settings, "data_processed", root)

    rows = scrape_league_matches(
        league,
        season=season,
        settings=settings,
        root=root,
        max_matches=max_matches,
    )
    if write_raw:
        for r in rows:
            path = write_raw_match_json(r, raw_dir)
            r["raw_json_relpath"] = relative_to_project(path, root)

    valid, invalid = clean_scraped_batch(
        rows,
        root=root,
        db_path=root / (settings.get("paths") or {}).get("database", "data/processed/matches.sqlite"),
        strict_validation=strict_validation,
    )

    league_slug = league.get("id", "league")
    sfx = _csv_suffix(season)
    csv_paths: dict[str, str] = {}
    if write_csv:
        vpath = write_processed_csv(valid, proc_dir / f"{league_slug}{sfx}_valid.csv")
        ipath = write_processed_csv(invalid, proc_dir / f"{league_slug}{sfx}_invalid.csv")
        csv_paths["valid"] = str(vpath)
        csv_paths["invalid"] = str(ipath)

    if upsert_db and valid:
        db_path = root / (settings.get("paths") or {}).get("database", "data/processed/matches.sqlite")
        persist_cleaned_to_db(valid, db_path=db_path)

    return {
        "scraped_count": len(rows),
        "valid_count": len(valid),
        "invalid_count": len(invalid),
        "csv_paths": csv_paths,
        "db_upserted": upsert_db and bool(valid),
        "season_label": (season or {}).get("label"),
    }


def league_by_id(league_id: str, root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    for L in load_leagues(root):
        if L.get("id") == league_id:
            return L
    raise KeyError(f"Unknown league id: {league_id!r}")


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Scrape SofaScore league and persist raw/clean/DB.")
    p.add_argument("league_id", help="League id from config/leagues.yaml, e.g. premier_league")
    p.add_argument("--season-id", help="SofaScore season segment id (historical URL …/season/<id>)")
    p.add_argument("--season-label", default="", help="Tag for CSV filenames, e.g. 24/25")
    p.add_argument("--no-raw", action="store_true")
    p.add_argument("--no-csv", action="store_true")
    p.add_argument("--no-db", action="store_true")
    p.add_argument("--strict", action="store_true", help="Require integer corners_home/corners_away")
    p.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Cap matches this run (default: settings scraper.max_matches_per_run)",
    )
    args = p.parse_args()
    league = league_by_id(args.league_id)
    season = None
    if args.season_id:
        season = {"season_id": args.season_id, "label": args.season_label or args.season_id}
    summary = scrape_league_persist(
        league,
        season=season,
        write_raw=not args.no_raw,
        write_csv=not args.no_csv,
        upsert_db=not args.no_db,
        strict_validation=args.strict,
        max_matches=args.max_matches,
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
