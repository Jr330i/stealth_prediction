"""
Load trained NBA models, pull upcoming games (ScoreboardV3), write JSON for the web UI.

  python -m nba.predict

Output: reports/nba_predictions.json (under project root)
"""

from __future__ import annotations

import json
import pickle
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import scoreboardv3

from nba.features_player import enrich_player_logs
from nba.features_team import add_team_rolling, latest_team_features
from nba.io_util import load_config
from nba.paths import project_root


def _load_pickle(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return pickle.load(f)


def _team_feat_row(
    focal_id: int,
    opp_id: int,
    is_home: int,
    latest: pd.DataFrame,
) -> pd.DataFrame:
    L = latest.set_index("TEAM_ID")
    o = L.loc[focal_id]
    x = L.loc[opp_id]
    return pd.DataFrame(
        [
            {
                "is_home": float(is_home),
                "own_roll3_pts": float(o["roll3_pts"]),
                "own_roll5_pts": float(o["roll5_pts"]),
                "own_roll10_pts": float(o["roll10_pts"]),
                "own_roll5_pts_allowed": float(o["roll5_opp_pts"]),
                "own_roll5_pace": float(o["roll5_pace"]),
                "opp_roll5_pts": float(x["roll5_pts"]),
                "opp_roll5_pts_allowed": float(x["roll5_opp_pts"]),
                "opp_roll5_pace": float(x["roll5_pace"]),
            }
        ]
    )


def _upcoming_games(horizon_days: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    today = date.today()
    for d in range(horizon_days + 1):
        day = today + timedelta(days=d)
        sb = scoreboardv3.ScoreboardV3(game_date=day.isoformat())
        raw = sb.get_dict()
        for g in raw.get("scoreboard", {}).get("games", []):
            st = int(g.get("gameStatus", 0))
            if st not in (1, 2):
                continue
            ht = g.get("homeTeam") or {}
            at = g.get("awayTeam") or {}
            hid = int(ht.get("teamId", 0))
            aid = int(at.get("teamId", 0))
            if not hid or not aid:
                continue
            out.append(
                {
                    "game_id": str(g.get("gameId", "")),
                    "game_date": day.isoformat(),
                    "game_time_utc": g.get("gameTimeUTC"),
                    "home_team_id": hid,
                    "away_team_id": aid,
                    "home_tricode": ht.get("teamTricode", ""),
                    "away_tricode": at.get("teamTricode", ""),
                    "home_name": f"{ht.get('teamCity', '')} {ht.get('teamName', '')}".strip(),
                    "away_name": f"{at.get('teamCity', '')} {at.get('teamName', '')}".strip(),
                }
            )
    seen = set()
    uniq = []
    for g in out:
        k = g["game_id"]
        if k in seen:
            continue
        seen.add(k)
        uniq.append(g)
    return uniq


def _top_players_for_team(
    enriched: pd.DataFrame,
    team_id: int,
    n: int = 6,
) -> pd.DataFrame:
    sub = enriched[enriched["TEAM_ID"] == team_id].sort_values("GAME_DATE")
    last = sub.groupby("PLAYER_ID", as_index=False).tail(1)
    last = last.sort_values("roll5_pts", ascending=False, na_position="last")
    return last.head(n)


def _player_pred_row(
    row: pd.Series,
    opp_latest: pd.Series,
    feat_cols: list[str],
) -> np.ndarray:
    d = {
        "roll3_pts": float(row["roll3_pts"]),
        "roll5_pts": float(row["roll5_pts"]),
        "roll3_min": float(row["roll3_min"]),
        "roll5_min": float(row["roll5_min"]),
        "season_avg_pts": float(row["season_avg_pts"]),
        "opp_roll5_pts_allowed": float(opp_latest["roll5_opp_pts"]),
        "opp_roll5_pts": float(opp_latest["roll5_pts"]),
    }
    X = pd.DataFrame([d])[feat_cols].astype(float)
    return X.values


def run_predict() -> dict[str, Any]:
    root = project_root()
    cfg = load_config()
    horizon = int(cfg.get("schedule_horizon_days", 4))
    pmin = int(cfg.get("player_min_games", 5))

    proc = root / "nba" / "data" / "processed"
    team_csv = proc / "team_game_logs.csv"
    player_csv = proc / "player_game_logs.csv"
    t_team = root / "nba" / "models" / "team_pts_xgb.pkl"
    t_play = root / "nba" / "models" / "player_pts_xgb.pkl"

    if not t_team.is_file() or not t_play.is_file():
        raise SystemExit("Train models first: python -m nba.train")

    team_logs = pd.read_csv(team_csv, parse_dates=["GAME_DATE"])
    player_logs = pd.read_csv(player_csv, parse_dates=["GAME_DATE"])
    latest = latest_team_features(team_logs)
    tl_roll = add_team_rolling(team_logs)
    latest_roll = tl_roll.groupby("TEAM_ID", as_index=False).tail(1).set_index("TEAM_ID")

    tb = _load_pickle(t_team)
    pb = _load_pickle(t_play)
    team_model = tb["model"]
    team_cols = tb["feature_columns"]
    play_model = pb["model"]
    play_cols = pb["feature_columns"]

    enriched = enrich_player_logs(player_logs, team_logs)
    player_gp = player_logs.groupby("PLAYER_ID").size()

    games = _upcoming_games(horizon)
    payload_games: list[dict[str, Any]] = []

    for g in games:
        hid, aid = g["home_team_id"], g["away_team_id"]
        try:
            Xh = _team_feat_row(hid, aid, 1, latest)
            Xa = _team_feat_row(aid, hid, 0, latest)
            ph = float(team_model.predict(Xh.reindex(columns=team_cols).astype(float).values)[0])
            pa = float(team_model.predict(Xa.reindex(columns=team_cols).astype(float).values)[0])
        except (KeyError, ValueError):
            continue

        ph = float(np.clip(ph, 85, 150))
        pa = float(np.clip(pa, 85, 150))

        home_players = []
        away_players = []
        try:
            h_roll = latest_roll.loc[hid]
            a_roll = latest_roll.loc[aid]
        except (KeyError, TypeError):
            h_roll = a_roll = None

        if h_roll is not None and a_roll is not None:
            for _, pr in _top_players_for_team(enriched, hid).iterrows():
                if pd.isna(pr.get("roll5_pts")):
                    continue
                try:
                    Xp = _player_pred_row(pr, a_roll, play_cols)
                    pp = float(play_model.predict(Xp)[0])
                except (KeyError, ValueError, TypeError):
                    continue
                if int(player_gp.get(int(pr["PLAYER_ID"]), 0)) < pmin:
                    continue
                home_players.append(
                    {
                        "player_id": int(pr["PLAYER_ID"]),
                        "name": str(pr["PLAYER_NAME"]),
                        "predicted_pts": round(np.clip(pp, 0, 55), 1),
                    }
                )
            for _, pr in _top_players_for_team(enriched, aid).iterrows():
                if pd.isna(pr.get("roll5_pts")):
                    continue
                try:
                    Xp = _player_pred_row(pr, h_roll, play_cols)
                    pp = float(play_model.predict(Xp)[0])
                except (KeyError, ValueError, TypeError):
                    continue
                if int(player_gp.get(int(pr["PLAYER_ID"]), 0)) < pmin:
                    continue
                away_players.append(
                    {
                        "player_id": int(pr["PLAYER_ID"]),
                        "name": str(pr["PLAYER_NAME"]),
                        "predicted_pts": round(np.clip(pp, 0, 55), 1),
                    }
                )

        payload_games.append(
            {
                **g,
                "predicted_home_pts": round(ph, 1),
                "predicted_away_pts": round(pa, 1),
                "predicted_total_pts": round(ph + pa, 1),
                "home_players": home_players,
                "away_players": away_players,
            }
        )

    btc = cfg.get("betting") or {}
    meta = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "season": cfg.get("season"),
        "team_model_val_mae": tb.get("val_mae"),
        "player_model_val_mae": pb.get("val_mae"),
        "game_total_sigma": float(btc.get("game_total_sigma", 14.0)),
        "total_probability_note": "P(over) uses a normal tail on μ=predicted total; σ from nba/config.yaml betting.game_total_sigma.",
    }
    return {"meta": meta, "games": payload_games}


def main() -> None:
    root = project_root()
    out = root / "reports" / "nba_predictions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = run_predict()
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[nba/predict] wrote {len(payload['games'])} games -> {out.relative_to(root)}")


if __name__ == "__main__":
    main()
