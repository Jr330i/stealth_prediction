"""Train XGBoost models for team PTS and player PTS. Writes nba/models/*.pkl"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from nba.features_player import build_player_training_frame
from nba.features_team import build_team_training_frame
from nba.ingest_filters import filter_team_player_logs
from nba.io_util import ensure_dirs, load_config
from nba.paths import project_root


def _xgb_from_cfg(mcfg: dict[str, Any], rs: int) -> XGBRegressor:
    x = dict(mcfg.get("xgb") or {})
    kw: dict[str, Any] = dict(
        n_estimators=int(x.get("n_estimators", 300)),
        max_depth=int(x.get("max_depth", 4)),
        learning_rate=float(x.get("learning_rate", 0.06)),
        subsample=float(x.get("subsample", 0.85)),
        colsample_bytree=float(x.get("colsample_bytree", 0.85)),
        random_state=rs,
        n_jobs=-1,
    )
    if x.get("reg_alpha") is not None:
        kw["reg_alpha"] = float(x["reg_alpha"])
    if x.get("reg_lambda") is not None:
        kw["reg_lambda"] = float(x["reg_lambda"])
    es = int(x.get("early_stopping_rounds", 0) or 0)
    if es > 0:
        kw["early_stopping_rounds"] = es
    return XGBRegressor(**kw)


def _walk_forward_maes(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict[str, Any],
    *,
    kind: str,
) -> tuple[list[float], float]:
    """Non-overlapping validation blocks from the timeline tail; fair config comparison."""
    wf = (cfg.get("modeling") or {}).get("walk_forward") or {}
    n_folds = int(wf.get("n_folds", 4))
    val_frac = float(wf.get("val_frac", 0.03))
    min_train_frac = float(wf.get("min_train_frac", 0.52))
    mcfg = cfg.get("modeling") or {}
    rs = int(mcfg.get("random_state", 42))
    n = len(y)
    v = max(150, int(n * val_frac))
    t0 = max(500, int(n * min_train_frac))
    maes: list[float] = []
    for k in range(n_folds):
        ts = t0 + k * v
        te = ts + v
        if te > n - 30:
            break
        X_tr, y_tr = X.iloc[:ts], y.iloc[:ts]
        X_va, y_va = X.iloc[ts:te], y.iloc[ts:te]
        model = _xgb_from_cfg(mcfg, rs + k)
        if getattr(model, "early_stopping_rounds", None):
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        else:
            model.fit(X_tr, y_tr)
        pred = model.predict(X_va)
        maes.append(float(mean_absolute_error(y_va, pred)))
    mean_m = float(np.mean(maes)) if maes else float("nan")
    if maes:
        print(f"[nba/train] walk-forward {kind}: folds={len(maes)} MAEs={[round(m, 2) for m in maes]} mean≈{mean_m:.2f}")
    return maes, mean_m


def train_team(team_csv: Path, out_path: Path, cfg: dict[str, Any], *, walkforward: bool) -> dict[str, Any]:
    raw = pd.read_csv(team_csv, parse_dates=["GAME_DATE"])
    raw = filter_team_player_logs(raw, cfg)
    df = build_team_training_frame(raw).sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    feat_cols = [
        "is_home",
        "rest_days",
        "own_roll3_pts",
        "own_roll5_pts",
        "own_roll10_pts",
        "own_roll5_pts_allowed",
        "own_roll5_pace",
        "own_roll5_poss",
        "own_roll5_ortg",
        "own_roll5_drtg",
        "own_roll5_efg",
        "own_roll5_tov_pct",
        "opp_roll5_pts",
        "opp_roll5_pts_allowed",
        "opp_roll5_pace",
        "opp_roll5_poss",
        "opp_roll5_ortg",
        "opp_roll5_drtg",
        "opp_roll5_efg",
        "opp_roll5_tov_pct",
    ]
    X = df[feat_cols].astype(float)
    y = df["PTS"].astype(float)
    n = len(df)
    mcfg = cfg.get("modeling") or {}
    vf = float(mcfg.get("train_val_split", 0.15))
    split = max(int(n * (1 - vf)), n - 50)
    split = min(max(split, 50), n - 20)
    X_tr, y_tr = X.iloc[:split], y.iloc[:split]
    X_va, y_va = X.iloc[split:], y.iloc[split:]
    model = _xgb_from_cfg(mcfg, int(mcfg.get("random_state", 42)))
    if getattr(model, "early_stopping_rounds", None):
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        model.fit(X_tr, y_tr)
    pred = model.predict(X_va)
    mae = float(mean_absolute_error(y_va, pred))
    bundle: dict[str, Any] = {
        "kind": "team_pts",
        "feature_columns": feat_cols,
        "model": model,
        "val_mae": mae,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
    }
    wf_on = walkforward and (mcfg.get("walk_forward") or {}).get("enabled", True)
    if wf_on:
        wmaes, wm = _walk_forward_maes(X, y, cfg, kind="team_pts")
        bundle["walk_forward_maes"] = wmaes
        bundle["walk_forward_mean_mae"] = wm
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"[nba/train] team_pts val MAE≈{mae:.2f} pts -> {out_path}")
    return bundle


def train_player(
    player_csv: Path,
    team_csv: Path,
    out_path: Path,
    cfg: dict[str, Any],
    *,
    walkforward: bool,
) -> dict[str, Any]:
    pl_raw = pd.read_csv(player_csv, parse_dates=["GAME_DATE"])
    tm_raw = pd.read_csv(team_csv, parse_dates=["GAME_DATE"])
    pl_raw = filter_team_player_logs(pl_raw, cfg)
    tm_raw = filter_team_player_logs(tm_raw, cfg)
    df = build_player_training_frame(pl_raw, tm_raw).sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    feat_cols = [
        "is_home",
        "roll3_pts",
        "roll5_pts",
        "roll10_pts",
        "roll3_min",
        "roll5_min",
        "roll10_min",
        "season_avg_pts",
        "opp_roll5_pts_allowed",
        "opp_roll5_pts",
        "opp_roll5_drtg",
    ]
    X = df[feat_cols].astype(float)
    y = df["PTS"].astype(float)
    n = len(df)
    mcfg = cfg.get("modeling") or {}
    wf_on = walkforward and (mcfg.get("walk_forward") or {}).get("enabled", True)
    vf = float(mcfg.get("train_val_split", 0.15))
    split = max(int(n * (1 - vf)), n - 500)
    split = min(max(split, 200), n - 100)
    X_tr, y_tr = X.iloc[:split], y.iloc[:split]
    X_va, y_va = X.iloc[split:], y.iloc[split:]
    model = _xgb_from_cfg(mcfg, int(mcfg.get("random_state", 42)))
    if getattr(model, "early_stopping_rounds", None):
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    else:
        model.fit(X_tr, y_tr)
    pred = model.predict(X_va)
    mae = float(mean_absolute_error(y_va, pred))
    bundle: dict[str, Any] = {
        "kind": "player_pts",
        "feature_columns": feat_cols,
        "model": model,
        "val_mae": mae,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
    }
    if wf_on:
        wmaes, wm = _walk_forward_maes(X, y, cfg, kind="player_pts")
        bundle["walk_forward_maes"] = wmaes
        bundle["walk_forward_mean_mae"] = wm
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"[nba/train] player_pts val MAE≈{mae:.2f} pts -> {out_path}")
    return bundle


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Train NBA XGBoost models.")
    ap.add_argument(
        "--walkforward",
        action="store_true",
        help="Run blocked walk-forward MAE on timeline (see modeling.walk_forward in config)",
    )
    args = ap.parse_args()
    root = project_root()
    cfg = load_config()
    _, proc, _ = ensure_dirs()
    team_csv = proc / "team_game_logs.csv"
    player_csv = proc / "player_game_logs.csv"
    if not team_csv.is_file() or not player_csv.is_file():
        raise SystemExit(f"Missing {team_csv} or {player_csv}; run: python -m nba.ingest")
    mdir = root / "nba" / "models"
    train_team(team_csv, mdir / "team_pts_xgb.pkl", cfg, walkforward=args.walkforward)
    train_player(player_csv, team_csv, mdir / "player_pts_xgb.pkl", cfg, walkforward=args.walkforward)


if __name__ == "__main__":
    main()
