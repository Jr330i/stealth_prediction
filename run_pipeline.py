#!/usr/bin/env python3
"""
Single entrypoint that shells out to feature / train / predict / export / scrape CLIs (cwd = project root).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _py() -> list[str]:
    return [sys.executable]


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _run(script: str, args: list[str]) -> None:
    cmd = _py() + [str(ROOT / script)] + args
    subprocess.check_call(cmd, cwd=str(ROOT), env=_subprocess_env())


def main() -> None:
    p = argparse.ArgumentParser(description="Corner engine pipeline commands.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-db", help="Create SQLite schema")
    p_init.set_defaults(_fn="init_db")

    p_feat = sub.add_parser("features", help="Build features CSV from processed matches")
    p_feat.add_argument("glob", nargs="?", default="data/processed/*_valid.csv")
    p_feat.add_argument("-o", "--output", default="data/processed/features.csv")
    p_feat.add_argument("--odds-csv", default=None)

    p_train = sub.add_parser("train", help="Train XGB + isotonic bundle")
    p_train.add_argument("glob", nargs="?", default="data/processed/*_valid.csv")
    p_train.add_argument("--features-csv", default=None)
    p_train.add_argument("--odds-csv", default=None)

    p_pred = sub.add_parser("predict", help="Write reports/predictions.json")
    p_pred.add_argument("features_csv", default="data/processed/features.csv", nargs="?")
    p_pred.add_argument("-m", "--model", default=None)
    p_pred.add_argument("-o", "--output", default="reports/predictions.json")
    p_pred.add_argument("--odds-csv", default=None)

    p_exp = sub.add_parser("export", help="Excel + JSON report bundle")
    p_exp.add_argument("predictions_json", nargs="?", default="reports/predictions.json")
    p_exp.add_argument("--odds-csv", default=None)
    p_exp.add_argument("--bankroll", type=float, default=1000.0)

    p_scrape = sub.add_parser("scrape", help="Scrape one league (browser)")
    p_scrape.add_argument("league_id")
    p_scrape.add_argument("--season-id", default=None, dest="season_id")
    p_scrape.add_argument("--season-label", default="", dest="season_label")
    p_scrape.add_argument("--no-raw", action="store_true")
    p_scrape.add_argument("--no-csv", action="store_true")
    p_scrape.add_argument("--no-db", action="store_true")
    p_scrape.add_argument("--strict", action="store_true")
    p_scrape.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Cap matches this run (default: settings scraper.max_matches_per_run)",
    )

    p_back = sub.add_parser("backfill", help="All seasons from leagues.yaml")
    p_back.add_argument("league_id")
    p_back.add_argument("--no-raw", action="store_true")
    p_back.add_argument("--no-csv", action="store_true")
    p_back.add_argument("--no-db", action="store_true")
    p_back.add_argument("--strict", action="store_true")
    p_back.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Cap matches per season each backfill session",
    )

    p_disc = sub.add_parser(
        "discover-seasons",
        help="Fetch season ids from SofaScore API → config/leagues.yaml",
    )
    p_disc.add_argument(
        "--league",
        action="append",
        dest="league_ids",
        metavar="LEAGUE_ID",
        help="Only this league id (repeatable). Default: all.",
    )
    p_disc.add_argument(
        "--max-seasons",
        type=int,
        default=None,
        help="Override settings season_discovery.max_seasons",
    )
    p_disc.add_argument("--dry-run", action="store_true", help="Print plan only; do not write leagues.yaml")

    p_daily = sub.add_parser("daily", help="features → predict → export (no scrape)")
    p_daily.add_argument("--glob", default="data/processed/*_valid.csv")
    p_daily.add_argument("--features-out", default="data/processed/features.csv")
    p_daily.add_argument(
        "--market-odds-csv",
        default=None,
        help="Odds for model features (mkt_*): passed to feature_engineering + generate_predictions only",
    )
    p_daily.add_argument(
        "--export-odds-csv",
        default=None,
        help="Odds for staking/export merge only; if omitted, export uses --market-odds-csv when set",
    )
    p_daily.add_argument("--bankroll", type=float, default=1000.0)

    args = p.parse_args()

    if getattr(args, "_fn", None) == "init_db":
        subprocess.check_call(_py() + ["-m", "db.init_db"], cwd=str(ROOT), env=_subprocess_env())
        return

    if args.cmd == "features":
        a = [args.glob, "-o", args.output]
        if args.odds_csv:
            a += ["--odds-csv", args.odds_csv]
        _run("feature_engineering.py", a)
        return

    if args.cmd == "train":
        a: list[str] = []
        if args.features_csv:
            a += ["--features-csv", args.features_csv]
        else:
            a.append(args.glob)
        if args.odds_csv:
            a += ["--odds-csv", args.odds_csv]
        _run("train_model.py", a)
        return

    if args.cmd == "predict":
        a = [args.features_csv]
        if args.model:
            a += ["-m", args.model]
        a += ["-o", args.output]
        if args.odds_csv:
            a += ["--odds-csv", args.odds_csv]
        _run("generate_predictions.py", a)
        return

    if args.cmd == "export":
        a = [args.predictions_json, "--bankroll", str(args.bankroll)]
        if args.odds_csv:
            a += ["--odds-csv", args.odds_csv]
        _run("export_reports.py", a)
        return

    if args.cmd == "scrape":
        a = [args.league_id]
        if args.season_id:
            a += ["--season-id", args.season_id, "--season-label", args.season_label]
        if args.no_raw:
            a.append("--no-raw")
        if args.no_csv:
            a.append("--no-csv")
        if args.no_db:
            a.append("--no-db")
        if args.strict:
            a.append("--strict")
        if args.max_matches is not None:
            a += ["--max-matches", str(args.max_matches)]
        subprocess.check_call(_py() + ["-m", "scraper.pipeline"] + a, cwd=str(ROOT), env=_subprocess_env())
        return

    if args.cmd == "backfill":
        a = [args.league_id]
        if args.no_raw:
            a.append("--no-raw")
        if args.no_csv:
            a.append("--no-csv")
        if args.no_db:
            a.append("--no-db")
        if args.strict:
            a.append("--strict")
        if args.max_matches is not None:
            a += ["--max-matches", str(args.max_matches)]
        subprocess.check_call(_py() + ["-m", "scraper.backfill"] + a, cwd=str(ROOT), env=_subprocess_env())
        return

    if args.cmd == "discover-seasons":
        a = []
        if args.league_ids:
            for x in args.league_ids:
                a += ["--league", x]
        if args.max_seasons is not None:
            a += ["--max-seasons", str(args.max_seasons)]
        if args.dry_run:
            a.append("--dry-run")
        subprocess.check_call(_py() + ["-m", "scraper.discover_seasons"] + a, cwd=str(ROOT), env=_subprocess_env())
        return

    if args.cmd == "daily":
        fa = [args.glob, "-o", args.features_out]
        if args.market_odds_csv:
            fa += ["--odds-csv", args.market_odds_csv]
        _run("feature_engineering.py", fa)
        pa = [args.features_out, "-o", "reports/predictions.json"]
        if args.market_odds_csv:
            pa += ["--odds-csv", args.market_odds_csv]
        _run("generate_predictions.py", pa)
        ea = ["reports/predictions.json", "--bankroll", str(args.bankroll)]
        export_odds = args.export_odds_csv or args.market_odds_csv
        if export_odds:
            ea += ["--odds-csv", export_odds]
        _run("export_reports.py", ea)
        return


if __name__ == "__main__":
    main()
