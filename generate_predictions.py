"""
Load trained bundle and produce calibrated total-corner expectations and O/U probabilities.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from odds_features import apply_odds_defaults_for_predict, attach_market_odds_features
from scraper.paths import project_root


def _modeling(root: Path) -> dict[str, Any]:
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("modeling") or {}


def predict_totals(bundle: dict[str, Any], feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    num_cols = bundle["num_feature_columns"]
    dum_cols = bundle["league_dummy_columns"]
    X_num = feat.reindex(columns=num_cols, fill_value=0.0).fillna(0.0)
    dummies = pd.get_dummies(feat["league_id"].astype(str), prefix="league").reindex(columns=dum_cols, fill_value=0.0)
    X = pd.concat([X_num, dummies], axis=1)
    if list(X.columns) != bundle["feature_columns"]:
        X = X.reindex(columns=bundle["feature_columns"], fill_value=0.0)
    base = feat["league_prior_avg_total"].fillna(feat["league_prior_avg_total"].median()).fillna(8.0).values
    raw = base + bundle["xgb"].predict(X.values)
    raw = np.clip(raw, 0.5, 25.0)
    cal = bundle["isotonic"].predict(raw)
    return raw, cal


def over_probability(mu: np.ndarray, line: float) -> np.ndarray:
    mu = np.clip(mu, 0.01, 30.0)
    k = int(np.floor(line))
    return stats.poisson.sf(k, mu)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Generate corner O/U predictions from features CSV.")
    p.add_argument("features_csv", help="Engineered features (e.g. data/processed/features.csv)")
    p.add_argument("-m", "--model", help="Pickle bundle path", default=None)
    p.add_argument("-o", "--output", default="reports/predictions.json")
    p.add_argument(
        "--odds-csv",
        help="Merge current book prices into features (mkt_*); missing filled from train medians",
    )
    args = p.parse_args()
    root = project_root()
    modeling = _modeling(root)
    line = float(modeling.get("ou_line", 9.5))
    mpath = Path(args.model) if args.model else root / str(modeling.get("model_path", "models/corner_bundle.pkl"))
    with mpath.open("rb") as f:
        bundle = pickle.load(f)

    feat = pd.read_csv(root / args.features_csv)
    if "match_date_parsed" in feat.columns:
        feat["match_date_parsed"] = pd.to_datetime(feat["match_date_parsed"])
    if "league_prior_avg_total" not in feat.columns:
        raise SystemExit("features_csv must include league_prior_avg_total (run feature_engineering first).")
    feat = attach_market_odds_features(
        feat,
        Path(args.odds_csv) if args.odds_csv else None,
        root=root,
    )
    feat = apply_odds_defaults_for_predict(feat, bundle)
    raw, cal = predict_totals(bundle, feat)
    p_over = over_probability(cal, line)
    out_rows: list[dict[str, Any]] = []
    for idx in range(len(feat)):
        row = feat.iloc[idx]
        eid = row.get("sofascore_event_id")
        lid = row.get("league_id")
        try:
            eid_out = str(int(float(eid))) if pd.notna(eid) else None
        except (TypeError, ValueError):
            eid_out = str(eid) if eid is not None and pd.notna(eid) else None
        rec: dict[str, Any] = {
            "prediction_target": "total_match_corners",
            "corners_ou_line": float(line),
            "sofascore_event_id": eid_out,
            "league_id": str(lid) if lid is not None and pd.notna(lid) else None,
            "total_corners_actual": float(row["total_corners"]) if pd.notna(row.get("total_corners")) else None,
            "expected_total_raw": float(raw[idx]),
            "expected_total_calibrated": float(cal[idx]),
            f"p_over_{line:g}": float(p_over[idx]),
        }
        for k in ("match_date_parsed", "match_date_text", "match_date", "season_label"):
            if k in row.index and pd.notna(row.get(k)):
                v = row.get(k)
                rec[k] = str(v) if k == "match_date_parsed" else v
        for k in ("home_team_canonical", "home_team_u", "home_team"):
            if k in row.index and pd.notna(row.get(k)):
                rec["home_team"] = str(row.get(k)).strip()
                break
        for k in ("away_team_canonical", "away_team_u", "away_team"):
            if k in row.index and pd.notna(row.get(k)):
                rec["away_team"] = str(row.get(k)).strip()
                break
        out_rows.append(rec)
    out_path = root / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(out_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
