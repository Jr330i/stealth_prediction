"""
Train Poisson-style baseline + XGBoost on residuals and isotonic calibration (RSD §6).

Baseline offset per row: ``league_prior_avg_total``. XGB predicts residual;
calibrated total = isotonic( baseline + xgb_pred ) on a time-based validation slice.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.isotonic import IsotonicRegression
from xgboost import XGBRegressor

from feature_engineering import build_features, feature_columns, load_processed_glob
from odds_features import attach_market_odds_features
from scraper.paths import project_root


def _load_modeling_settings(root: Path) -> dict[str, Any]:
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg.get("modeling") or {}


def _league_dummies(df: pd.DataFrame, *, columns: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    d = pd.get_dummies(df["league_id"].astype(str), prefix="league")
    if columns is not None:
        d = d.reindex(columns=columns, fill_value=0)
        return d, columns
    return d, list(d.columns)


def _build_X_matrix(
    feat: pd.DataFrame,
    num_cols: list[str],
    league_dummy_columns: list[str] | None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    base = feat["league_prior_avg_total"].fillna(feat["league_prior_avg_total"].median()).fillna(8.0).values
    y = feat["total_corners"].values.astype(float)
    y_resid = y - base
    X_num = feat.reindex(columns=num_cols, fill_value=0.0).fillna(0.0)
    dummies, dcols = _league_dummies(feat, columns=league_dummy_columns)
    X = pd.concat([X_num, dummies], axis=1)
    colnames = list(X.columns)
    return X, y, y_resid, base, colnames, dcols


def train_from_features(
    feat: pd.DataFrame,
    *,
    modeling: dict[str, Any],
) -> dict[str, Any]:
    feat = feat.sort_values(["league_id", "match_date_parsed"]).reset_index(drop=True)
    n = len(feat)
    min_n = int(modeling.get("min_train_rows", 30))
    if n < min_n:
        raise ValueError(
            f"Need at least {min_n} matches (config modeling.min_train_rows); got {n}"
        )

    val_frac = float(modeling.get("train_val_split", 0.2))
    split = max(int(n * (1 - val_frac)), n // 2)
    split = min(max(split, 1), n - 2)
    if n - split < 2:
        split = max(1, n - 2)
    train = feat.iloc[:split].copy()
    val = feat.iloc[split:].copy()

    num_cols = [c for c in feature_columns(feat) if c != "league_prior_avg_total"]
    X_tr, y_tr, res_tr, base_tr, colnames, dum_cols = _build_X_matrix(train, num_cols, None)
    X_va, y_va, res_va, base_va, _, _ = _build_X_matrix(val, num_cols, dum_cols)

    xgb_kw = dict(modeling.get("xgb") or {})
    xgb_kw.setdefault("n_estimators", 400)
    xgb_kw.setdefault("max_depth", 4)
    xgb_kw.setdefault("learning_rate", 0.06)
    xgb_kw.setdefault("subsample", 0.85)
    xgb_kw.setdefault("colsample_bytree", 0.85)
    xgb_kw.setdefault("random_state", modeling.get("random_state", 42))
    model = XGBRegressor(**xgb_kw)
    model.fit(X_tr, res_tr)

    pred_val = base_va + model.predict(X_va.values)
    pred_val = np.clip(pred_val, 0.5, 25.0)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(pred_val, y_va)

    odds_feature_fill: dict[str, float] = {}
    for c in num_cols:
        if c.startswith("mkt_"):
            odds_feature_fill[c] = float(train[c].median())

    return {
        "version": 1,
        "num_feature_columns": num_cols,
        "league_dummy_columns": dum_cols,
        "feature_columns": colnames,
        "xgb": model,
        "isotonic": iso,
        "modeling_snapshot": modeling,
        "odds_feature_fill": odds_feature_fill,
    }


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Train corner total model from processed CSVs.")
    p.add_argument("glob", nargs="?", default="data/processed/*_valid.csv")
    p.add_argument("--features-csv", help="Load pre-built features CSV instead of glob")
    p.add_argument(
        "--odds-csv",
        help="When building from glob: merge book odds into features before training",
    )
    args = p.parse_args()
    root = project_root()
    modeling = _load_modeling_settings(root)

    if args.features_csv:
        feat = pd.read_csv(root / args.features_csv)
        if "match_date_parsed" not in feat.columns:
            raise ValueError(
                "features CSV missing match_date_parsed; run: python run_pipeline.py features 'data/processed/*_valid.csv'"
            )
        feat["match_date_parsed"] = pd.to_datetime(feat["match_date_parsed"], errors="coerce")
    else:
        raw = load_processed_glob(args.glob, root=root)
        feat = build_features(raw)
        feat = attach_market_odds_features(
            feat,
            Path(args.odds_csv) if args.odds_csv else None,
            root=root,
        )

    feat = feat.dropna(subset=["total_corners"])
    bundle = train_from_features(feat, modeling=modeling)
    out = root / str(modeling.get("model_path", "models/corner_bundle.pkl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved bundle -> {out}")


if __name__ == "__main__":
    main()
