"""
Fetch next scheduled fixtures from SofaScore, engineer features using full match history,
then run the trained corner bundle. Writes ``reports/upcoming_predictions.json`` for the web UI.

Requires network. Run from project root::

    python predict_upcoming.py
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from feature_engineering import build_features, load_processed_glob
from generate_predictions import over_probability, predict_totals
from odds_features import apply_odds_defaults_for_predict, attach_market_odds_features
from scraper.paths import project_root
from scraper.sofascore_api import fetch_season_next_events, team_names_from_event


def _modeling(root: Path) -> dict[str, Any]:
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("modeling") or {}


def _season_discovery_ua(root: Path) -> str:
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sd = cfg.get("season_discovery") or {}
    return str(sd.get("user_agent") or "Mozilla/5.0 (compatible; CornerPredict/1.0)")


def _load_leagues(root: Path) -> list[dict[str, Any]]:
    with (root / "config" / "leagues.yaml").open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return list(data.get("leagues") or [])


def _stub_from_event(
    event: dict[str, Any],
    *,
    league_id: str,
    season_label: str,
) -> tuple[dict[str, Any], int] | None:
    status = event.get("status") if isinstance(event.get("status"), dict) else {}
    if status.get("type") != "notstarted":
        return None
    eid = event.get("id")
    ts = event.get("startTimestamp")
    if eid is None or ts is None:
        return None
    hn, an = team_names_from_event(event)
    if not hn or not an:
        return None
    try:
        eid_i = int(eid)
        ts_i = int(ts)
    except (TypeError, ValueError):
        return None
    md = datetime.fromtimestamp(ts_i, tz=timezone.utc).strftime("%Y-%m-%d")
    nan = float("nan")
    row = {
        "sofascore_event_id": eid_i,
        "league_id": league_id,
        "season_label": season_label,
        "match_date": md,
        "match_date_text": "",
        "home_team": hn,
        "away_team": an,
        "home_team_canonical": hn,
        "away_team_canonical": an,
        "home_team_fuzzy_score": 100.0,
        "away_team_fuzzy_score": 100.0,
        "corners_home": nan,
        "corners_away": nan,
        "ht_corners_home": nan,
        "ht_corners_away": nan,
        "first_half_corners_home": nan,
        "first_half_corners_away": nan,
        "second_half_corners_home": nan,
        "second_half_corners_away": nan,
        "shots_on_target_home": nan,
        "shots_on_target_away": nan,
        "dangerous_attacks_home": nan,
        "dangerous_attacks_away": nan,
        "referee": "",
        "match_url": "",
        "raw_json_relpath": "",
        "validation_errors": "",
    }
    return row, ts_i


def build_upcoming_frame(root: Path, *, user_agent: str) -> tuple[pd.DataFrame, dict[int, str], dict[str, str]]:
    """
    Returns (feature_rows_for_upcoming_only, kickoff_iso_by_event_id, league_display_name).
    """
    leagues = _load_leagues(root)
    ua = user_agent
    stubs: list[dict[str, Any]] = []
    kickoff: dict[int, str] = {}
    league_names = {L["id"]: str(L.get("name") or L["id"]) for L in leagues}

    for L in leagues:
        lid = L["id"]
        tid = str(L.get("sofascore_tournament_id") or "").strip()
        seasons = L.get("seasons") or []
        if not tid or not seasons:
            continue
        last_season = seasons[-1]
        sid = str(last_season.get("season_id") or "").strip()
        label = str(last_season.get("label") or "")
        if not sid:
            continue
        events = fetch_season_next_events(tid, sid, user_agent=ua, max_pages=4)
        for ev in events:
            got = _stub_from_event(ev, league_id=lid, season_label=label)
            if not got:
                continue
            row, ts_i = got
            stubs.append(row)
            kickoff[row["sofascore_event_id"]] = datetime.fromtimestamp(
                ts_i, tz=timezone.utc
            ).isoformat()

    hist = load_processed_glob("data/processed/*_valid.csv", root=root)
    if hist.empty and not stubs:
        return pd.DataFrame(), kickoff, league_names

    done_ids = set()
    if not hist.empty and "sofascore_event_id" in hist.columns:
        done_ids = set(pd.to_numeric(hist["sofascore_event_id"], errors="coerce").dropna().astype(int))

    stubs = [s for s in stubs if s["sofascore_event_id"] not in done_ids]
    if not stubs:
        return pd.DataFrame(), kickoff, league_names

    stub_df = pd.DataFrame(stubs)
    upcoming_ids = set(stub_df["sofascore_event_id"].astype(int))

    if hist.empty:
        combined = stub_df
    else:
        combined = pd.concat([hist, stub_df], ignore_index=True)

    feat_all = build_features(combined)
    feat_all = attach_market_odds_features(feat_all, None, root=root)
    mask = feat_all["sofascore_event_id"].astype(int).isin(upcoming_ids)
    feat_up = feat_all.loc[mask].copy()
    return feat_up, kickoff, league_names


def _filter_matches_by_horizon(matches: list[dict[str, Any]], *, days: int) -> list[dict[str, Any]]:
    if days <= 0:
        return matches
    now = datetime.now(timezone.utc)
    end = now + timedelta(days=days)
    out: list[dict[str, Any]] = []
    for m in matches:
        k = m.get("kickoff_utc")
        if not k:
            continue
        try:
            kd = datetime.fromisoformat(k.replace("Z", "+00:00"))
        except ValueError:
            continue
        if kd.tzinfo is None:
            kd = kd.replace(tzinfo=timezone.utc)
        if now <= kd <= end:
            out.append(m)
    return out


def run_predict_upcoming(
    root: Path | None = None,
    *,
    user_agent: str | None = None,
    horizon_days: int = 21,
) -> dict[str, Any]:
    root = root or project_root()
    modeling = _modeling(root)
    line = float(modeling.get("ou_line", 9.5))
    ua = user_agent or _season_discovery_ua(root)
    mpath = root / str(modeling.get("model_path", "models/corner_bundle.pkl"))
    with mpath.open("rb") as f:
        bundle = pickle.load(f)

    feat_up, kickoff, league_names = build_upcoming_frame(root, user_agent=ua)
    generated_at = datetime.now(timezone.utc).isoformat()

    if feat_up.empty:
        return {
            "generated_at": generated_at,
            "corners_ou_line": line,
            "matches": [],
        }

    feat_up = apply_odds_defaults_for_predict(feat_up, bundle)
    raw, cal = predict_totals(bundle, feat_up)
    p_over = over_probability(cal, line)
    p_key = f"p_over_{line:g}"

    matches: list[dict[str, Any]] = []
    for idx in range(len(feat_up)):
        row = feat_up.iloc[idx]
        try:
            eid = int(float(row["sofascore_event_id"]))
        except (TypeError, ValueError):
            continue
        lid = str(row.get("league_id", "")).strip()
        hn = row.get("home_team_canonical") or row.get("home_team_u") or row.get("home_team")
        an = row.get("away_team_canonical") or row.get("away_team_u") or row.get("away_team")
        matches.append(
            {
                "sofascore_event_id": str(eid),
                "league_id": lid or None,
                "league_name": league_names.get(lid, lid),
                "home_team": str(hn).strip() if hn is not None and pd.notna(hn) else None,
                "away_team": str(an).strip() if an is not None and pd.notna(an) else None,
                "kickoff_utc": kickoff.get(eid),
                "expected_total_raw": float(raw[idx]),
                "expected_total_calibrated": float(cal[idx]),
                p_key: float(p_over[idx]),
                "corners_ou_line": line,
            }
        )

    matches.sort(key=lambda m: (m.get("kickoff_utc") or "", m.get("league_id") or ""))
    matches = _filter_matches_by_horizon(matches, days=horizon_days)
    return {"generated_at": generated_at, "corners_ou_line": line, "matches": matches}


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Predict total corners for upcoming SofaScore fixtures.")
    p.add_argument(
        "-o",
        "--output",
        default="reports/upcoming_predictions.json",
        help="Output JSON path (under project root unless absolute)",
    )
    p.add_argument(
        "--horizon-days",
        type=int,
        default=21,
        help="Only include kickoffs within this many days from now (0 = all fetched fixtures)",
    )
    args = p.parse_args()
    root = project_root()
    payload = run_predict_upcoming(root, horizon_days=args.horizon_days)
    out_path = Path(args.output)
    out_path = out_path if out_path.is_absolute() else root / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    n = len(payload.get("matches") or [])
    print(f"Wrote {n} upcoming match predictions -> {out_path}")


if __name__ == "__main__":
    main()
