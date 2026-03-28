"""Fill ``seasons`` in ``config/leagues.yaml`` from SofaScore's public tournament API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

from scraper.config_io import load_settings
from scraper.paths import project_root

API_TEMPLATE = "https://api.sofascore.com/api/v1/unique-tournament/{tournament_id}/seasons"

_FILE_HEADER = """# Leagues to scrape (completed matches). URLs: scraper.tournament_results_url
# season_id / label: refresh via  python run_pipeline.py discover-seasons
# Season order below is oldest → newest: backfill runs top-to-bottom (finish history before current).
# Manual check: …/football/tournament/<country>/<slug>/<tid>/season/<season_id>

"""


def _fetch_seasons_json(tournament_id: str, *, user_agent: str, timeout: float = 30.0) -> list[dict[str, Any]]:
    url = API_TEMPLATE.format(tournament_id=tournament_id)
    req = Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except HTTPError as e:
        raise RuntimeError(f"SofaScore API HTTP {e.code} for tournament {tournament_id}: {e.reason}") from e
    except URLError as e:
        raise RuntimeError(f"SofaScore API request failed for tournament {tournament_id}: {e}") from e
    data = json.loads(raw)
    seasons = data.get("seasons")
    if not isinstance(seasons, list):
        raise RuntimeError(f"Unexpected API shape for tournament {tournament_id}: missing 'seasons' list")
    return seasons


def seasons_for_yaml(seasons_json: list[dict[str, Any]], *, max_seasons: int) -> list[dict[str, str]]:
    """Take API objects (newest-first); emit ``season_id`` + ``label`` for leagues.yaml."""
    out: list[dict[str, str]] = []
    for row in seasons_json[:max_seasons]:
        sid = row.get("id")
        if sid is None:
            continue
        label = str(row.get("year") or row.get("name") or sid).strip()
        out.append({"season_id": str(sid), "label": label})
    return out


def discover_leagues_yaml(
    *,
    root: Path | None = None,
    league_ids: set[str] | None = None,
    max_seasons: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    root = root or project_root()
    settings = load_settings(root)
    sd = settings.get("season_discovery") or {}
    keep = max_seasons if max_seasons is not None else int(sd.get("max_seasons", 3))
    keep = max(1, keep)
    ua = str(sd.get("user_agent") or "Mozilla/5.0 (compatible; corner-engine/1.0)")

    path = root / "config" / "leagues.yaml"
    with path.open(encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    leagues: list[dict[str, Any]] = list(doc.get("leagues") or [])

    report: dict[str, Any] = {"file": str(path), "dry_run": dry_run, "leagues": []}

    for league in leagues:
        lid = league.get("id")
        if league_ids is not None and str(lid) not in league_ids:
            report["leagues"].append({"id": lid, "skipped": True})
            continue
        tid = str(league.get("sofascore_tournament_id") or "").strip()
        if not tid:
            report["leagues"].append({"id": lid, "error": "missing sofascore_tournament_id"})
            continue
        api_rows = _fetch_seasons_json(tid, user_agent=ua)
        picked = seasons_for_yaml(api_rows, max_seasons=keep)
        # Oldest first: backfill should scrape completed seasons before the in-progress current one.
        new_seasons = list(reversed(picked))
        league["seasons"] = new_seasons
        report["leagues"].append({"id": lid, "sofascore_tournament_id": tid, "seasons": new_seasons})

    if dry_run:
        return report

    out_text = _FILE_HEADER + yaml.dump(
        doc,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
        width=1000,
    )
    with path.open("w", encoding="utf-8") as f:
        f.write(out_text)

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Update config/leagues.yaml seasons from SofaScore API.")
    p.add_argument(
        "--league",
        action="append",
        dest="league_ids",
        metavar="LEAGUE_ID",
        help="Only this league id (repeatable). Default: all leagues in file.",
    )
    p.add_argument(
        "--max-seasons",
        type=int,
        default=None,
        help="Most recent seasons to keep per league (default: settings season_discovery.max_seasons).",
    )
    p.add_argument("--dry-run", action="store_true", help="Fetch and print summary; do not write YAML.")
    args = p.parse_args()
    ids = set(args.league_ids) if args.league_ids else None
    try:
        report = discover_leagues_yaml(
            league_ids=ids,
            max_seasons=args.max_seasons,
            dry_run=args.dry_run,
        )
    except (RuntimeError, OSError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    print(yaml.dump(report, default_flow_style=False, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()
