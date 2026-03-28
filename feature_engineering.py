"""
Build modeling features from processed match CSVs (RSD §6).

Rolling corners (3/5/10) by venue, shots/corners and dangerous-attacks/corners ratios,
league prior average total corners (leak-safe), simple home advantage proxy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from odds_features import attach_market_odds_features
from scraper.paths import project_root


def _parse_dates(df: pd.DataFrame) -> pd.Series:
    d = pd.to_datetime(df.get("match_date"), errors="coerce")
    if df.get("match_date_text") is not None:
        d2 = pd.to_datetime(df["match_date_text"], errors="coerce", dayfirst=True)
        d = d.fillna(d2)
    return d


def load_processed_csvs(paths: list[Path | str]) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["sofascore_event_id"], keep="last")
    return out


def load_processed_glob(pattern: str, root: Path | None = None) -> pd.DataFrame:
    root = root or project_root()
    paths = sorted(root.glob(pattern))
    return load_processed_csvs(paths)


def _team_col(df: pd.DataFrame, side: str) -> pd.Series:
    canon = df[f"{side}_team_canonical"] if f"{side}_team_canonical" in df.columns else None
    raw = df[f"{side}_team"]
    if canon is None:
        return raw.astype(str).str.strip()
    return canon.fillna(raw).astype(str).str.strip()


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    d = den.replace(0, np.nan)
    return (num / d).replace([np.inf, -np.inf], np.nan)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects processed valid CSV columns including corners, teams, league_id, dates.
    Returns a row per match with numeric features and ``total_corners`` target.
    """
    if df.empty:
        return df
    out = df.copy()
    out["match_date_parsed"] = _parse_dates(out)
    out["home_team_u"] = _team_col(out, "home")
    out["away_team_u"] = _team_col(out, "away")

    out["corners_home"] = pd.to_numeric(out["corners_home"], errors="coerce")
    out["corners_away"] = pd.to_numeric(out["corners_away"], errors="coerce")
    out["total_corners"] = out["corners_home"] + out["corners_away"]

    for c in ("shots_on_target_home", "shots_on_target_away", "dangerous_attacks_home", "dangerous_attacks_away"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.sort_values(["league_id", "match_date_parsed", "sofascore_event_id"]).reset_index(drop=True)

    out["league_prior_avg_total"] = out.groupby("league_id")["total_corners"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    home_rows = pd.DataFrame(
        {
            "sofascore_event_id": out["sofascore_event_id"],
            "league_id": out["league_id"],
            "match_date_parsed": out["match_date_parsed"],
            "team": out["home_team_u"],
            "team_corners": out["corners_home"],
            "opp_corners": out["corners_away"],
        }
    )
    away_rows = pd.DataFrame(
        {
            "sofascore_event_id": out["sofascore_event_id"],
            "league_id": out["league_id"],
            "match_date_parsed": out["match_date_parsed"],
            "team": out["away_team_u"],
            "team_corners": out["corners_away"],
            "opp_corners": out["corners_home"],
        }
    )
    home_rows["venue"] = "H"
    away_rows["venue"] = "A"
    long = pd.concat([home_rows, away_rows], ignore_index=True)
    long = long.sort_values(["league_id", "team", "venue", "match_date_parsed"])

    for n in (3, 5, 10):
        long[f"for_roll_{n}"] = long.groupby(["league_id", "team", "venue"])["team_corners"].transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).mean()
        )
        long[f"against_roll_{n}"] = long.groupby(["league_id", "team", "venue"])["opp_corners"].transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).mean()
        )

    home_f = long[long["venue"] == "H"].drop(columns=["venue"])
    away_f = long[long["venue"] == "A"].drop(columns=["venue"])
    skip = ("sofascore_event_id", "league_id", "match_date_parsed", "team")
    rename_h = {c: f"home_{c}" for c in home_f.columns if c not in skip}
    rename_a = {c: f"away_{c}" for c in away_f.columns if c not in skip}
    home_f = home_f.rename(columns=rename_h)
    away_f = away_f.rename(columns=rename_a)

    merged = out.merge(
        home_f.drop(columns=["team"], errors="ignore"),
        on=["sofascore_event_id", "league_id", "match_date_parsed"],
        how="left",
    ).merge(
        away_f.drop(columns=["team"], errors="ignore"),
        on=["sofascore_event_id", "league_id", "match_date_parsed"],
        how="left",
    )

    if "shots_on_target_home" in merged.columns:
        merged["home_sot_per_corner"] = _safe_ratio(merged["shots_on_target_home"], merged["corners_home"])
        merged["away_sot_per_corner"] = _safe_ratio(merged["shots_on_target_away"], merged["corners_away"])
    if "dangerous_attacks_home" in merged.columns:
        merged["home_da_per_corner"] = _safe_ratio(merged["dangerous_attacks_home"], merged["corners_home"])
        merged["away_da_per_corner"] = _safe_ratio(merged["dangerous_attacks_away"], merged["corners_away"])

    merged = merged.sort_values(["league_id", "match_date_parsed"]).reset_index(drop=True)
    merged["corner_diff_match"] = merged["corners_home"] - merged["corners_away"]
    merged["league_prior_home_corner_diff"] = merged.groupby("league_id")["corner_diff_match"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    merged = merged.drop(columns=["corner_diff_match"])

    fill_cols = [c for c in merged.columns if "roll" in c or "prior" in c or "per_corner" in c]
    # Same-match raw stats used as model inputs: for upcoming fixtures (no corners yet) impute
    # like rolling features so predict does not see zeros (train never has 0 for these).
    _match_level = [
        "home_team_corners",
        "away_team_corners",
        "home_opp_corners",
        "away_opp_corners",
        "shots_on_target_home",
        "shots_on_target_away",
        "dangerous_attacks_home",
        "dangerous_attacks_away",
    ]
    for c in _match_level:
        if c in merged.columns and c not in fill_cols:
            fill_cols.append(c)
    for c in fill_cols:
        merged[c] = merged[c].fillna(merged.groupby("league_id")[c].transform("median"))
        merged[c] = merged[c].fillna(merged[c].median())

    return merged


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {
        "sofascore_event_id",
        "match_url",
        "raw_json_relpath",
        "validation_errors",
        "referee",
        "match_date_text",
        "match_date",
        "season_label",
        "home_team",
        "away_team",
        "home_team_canonical",
        "away_team_canonical",
        "home_team_u",
        "away_team_u",
        "home_team_fuzzy_score",
        "away_team_fuzzy_score",
        "match_date_parsed",
        "total_corners",
        "corners_home",
        "corners_away",
        "ht_corners_home",
        "ht_corners_away",
        "first_half_corners_home",
        "first_half_corners_away",
        "second_half_corners_home",
        "second_half_corners_away",
    }
    nums = []
    for c in df.columns:
        if c in exclude:
            continue
        if df[c].dtype == object:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            nums.append(c)
    return sorted(nums)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Build feature CSV from processed valid CSVs.")
    p.add_argument("glob", help="Glob under project root, e.g. data/processed/*_valid.csv")
    p.add_argument("-o", "--output", default="data/processed/features.csv")
    p.add_argument(
        "--odds-csv",
        help="Optional book prices keyed by sofascore_event_id → adds mkt_* feature columns",
    )
    args = p.parse_args()
    root = project_root()
    df = load_processed_glob(args.glob, root=root)
    feat = build_features(df)
    odds_path = Path(args.odds_csv) if args.odds_csv else None
    feat = attach_market_odds_features(feat, odds_path, root=root)
    cols = feature_columns(feat)
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_cols = ["sofascore_event_id", "league_id", "match_date_parsed", "total_corners"]
    feat[[c for c in base_cols if c in feat.columns] + cols].to_csv(out_path, index=False)
    print(f"Wrote {len(feat)} rows, {len(cols)} features -> {out_path}")


if __name__ == "__main__":
    main()
