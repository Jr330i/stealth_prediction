"""Train XGBoost models for team PTS and player PTS. Writes nba/models/*.pkl"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from nba.features_player import build_player_training_frame
from nba.features_team import build_team_training_frame
from nba.io_util import ensure_dirs, load_config
from nba.paths import project_root


def _xgb_from_cfg(mcfg: dict[str, Any], rs: int) -> XGBRegressor:
    x = dict(mcfg.get("xgb") or {})
    return XGBRegressor(
        n_estimators=int(x.get("n_estimators", 300)),
        max_depth=int(x.get("max_depth", 4)),
        learning_rate=float(x.get("learning_rate", 0.06)),
        subsample=float(x.get("subsample", 0.85)),
        colsample_bytree=float(x.get("colsample_bytree", 0.85)),
        random_state=rs,
        n_jobs=-1,
    )


def train_team(team_csv: Path, out_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    raw = pd.read_csv(team_csv, parse_dates=["GAME_DATE"])
    df = build_team_training_frame(raw).sort_values("GAME_DATE").reset_index(drop=True)
    feat_cols = [
        "is_home",
        "own_roll3_pts",
        "own_roll5_pts",
        "own_roll10_pts",
        "own_roll5_pts_allowed",
        "own_roll5_pace",
        "opp_roll5_pts",
        "opp_roll5_pts_allowed",
        "opp_roll5_pace",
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
    model.fit(X_tr, y_tr)
    pred = model.predict(X_va)
    mae = float(mean_absolute_error(y_va, pred))
    bundle = {
        "kind": "team_pts",
        "feature_columns": feat_cols,
        "model": model,
        "val_mae": mae,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"[nba/train] team_pts val MAE≈{mae:.2f} pts -> {out_path}")
    return bundle


def train_player(player_csv: Path, team_csv: Path, out_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    pl_raw = pd.read_csv(player_csv, parse_dates=["GAME_DATE"])
    tm_raw = pd.read_csv(team_csv, parse_dates=["GAME_DATE"])
    df = build_player_training_frame(pl_raw, tm_raw).sort_values("GAME_DATE").reset_index(drop=True)
    feat_cols = [
        "roll3_pts",
        "roll5_pts",
        "roll3_min",
        "roll5_min",
        "season_avg_pts",
        "opp_roll5_pts_allowed",
        "opp_roll5_pts",
    ]
    X = df[feat_cols].astype(float)
    y = df["PTS"].astype(float)
    n = len(df)
    mcfg = cfg.get("modeling") or {}
    vf = float(mcfg.get("train_val_split", 0.15))
    split = max(int(n * (1 - vf)), n - 500)
    split = min(max(split, 200), n - 100)
    X_tr, y_tr = X.iloc[:split], y.iloc[:split]
    X_va, y_va = X.iloc[split:], y.iloc[split:]
    model = _xgb_from_cfg(mcfg, int(mcfg.get("random_state", 42)))
    model.fit(X_tr, y_tr)
    pred = model.predict(X_va)
    mae = float(mean_absolute_error(y_va, pred))
    bundle = {
        "kind": "player_pts",
        "feature_columns": feat_cols,
        "model": model,
        "val_mae": mae,
        "n_train": int(len(X_tr)),
        "n_val": int(len(X_va)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"[nba/train] player_pts val MAE≈{mae:.2f} pts -> {out_path}")
    return bundle


def main() -> None:
    root = project_root()
    cfg = load_config()
    _, proc, _ = ensure_dirs()
    team_csv = proc / "team_game_logs.csv"
    player_csv = proc / "player_game_logs.csv"
    if not team_csv.is_file() or not player_csv.is_file():
        raise SystemExit(f"Missing {team_csv} or {player_csv}; run: python -m nba.ingest")
    mdir = root / "nba" / "models"
    train_team(team_csv, mdir / "team_pts_xgb.pkl", cfg)
    train_player(player_csv, team_csv, mdir / "player_pts_xgb.pkl", cfg)


if __name__ == "__main__":
    main()
