"""Player points: rolling game stats + opponent team defensive context."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.features_team import add_team_rolling
from nba.ingest_filters import normalize_game_id_series


def _resolve_opp_id(team_id: int, matchup: str, logs: pd.DataFrame) -> int | None:
    sub = logs[["TEAM_ID", "TEAM_ABBREVIATION"]].drop_duplicates()
    ab2id = dict(zip(sub["TEAM_ABBREVIATION"], sub["TEAM_ID"]))
    s = str(matchup).strip()
    if " vs. " in s:
        left, right = [x.strip() for x in s.split(" vs. ", 1)]
        t_ab = logs.loc[logs["TEAM_ID"] == team_id, "TEAM_ABBREVIATION"].iloc[-1]
        if t_ab == left:
            return ab2id.get(right)
        if t_ab == right:
            return ab2id.get(left)
    elif " @ " in s:
        away, home = [x.strip() for x in s.split(" @ ", 1)]
        t_ab = logs.loc[logs["TEAM_ID"] == team_id, "TEAM_ABBREVIATION"].iloc[-1]
        if t_ab == away:
            return ab2id.get(home)
        if t_ab == home:
            return ab2id.get(away)
    return None


def enrich_player_logs(player_logs: pd.DataFrame, team_logs: pd.DataFrame) -> pd.DataFrame:
    pl = player_logs.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).copy()
    if "GAME_ID" in pl.columns:
        pl["GAME_ID"] = normalize_game_id_series(pl["GAME_ID"])
    tl = add_team_rolling(team_logs)
    team_roll = tl.set_index(["GAME_ID", "TEAM_ID"])
    a5, s5, d5 = [], [], []
    for _, r in pl.iterrows():
        oid = _resolve_opp_id(int(r["TEAM_ID"]), r["MATCHUP"], team_logs)
        if oid is None:
            a5.append(np.nan)
            s5.append(np.nan)
            d5.append(np.nan)
            continue
        try:
            o_row = team_roll.loc[(r["GAME_ID"], oid)]
            a5.append(float(o_row["roll5_opp_pts"]))
            s5.append(float(o_row["roll5_pts"]))
            d5.append(float(o_row["roll5_drtg"]))
        except (KeyError, TypeError, ValueError):
            a5.append(np.nan)
            s5.append(np.nan)
            d5.append(np.nan)
    pl["opp_roll5_pts_allowed"] = a5
    pl["opp_roll5_pts"] = s5
    pl["opp_roll5_drtg"] = d5

    home = tl[["GAME_ID", "TEAM_ID", "is_home"]].drop_duplicates()
    pl = pl.merge(home, on=["GAME_ID", "TEAM_ID"], how="left")

    g = pl.groupby("PLAYER_ID", group_keys=False)
    for w in (3, 5, 10):
        pl[f"roll{w}_pts"] = g["PTS"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        pl[f"roll{w}_min"] = g["MIN"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
    pl["season_avg_pts"] = g["PTS"].transform(lambda s: s.shift(1).expanding(min_periods=3).mean())
    pl["is_home"] = pl["is_home"].fillna(0).astype(int)
    return pl


def build_player_training_frame(player_logs: pd.DataFrame, team_logs: pd.DataFrame) -> pd.DataFrame:
    df = enrich_player_logs(player_logs, team_logs)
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
    for c in feat_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce")
    df = df.dropna(subset=["PTS"] + feat_cols, how="any")
    df = df[df["MIN"] >= 18]
    return df
