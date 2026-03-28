"""Build team-side training rows: own / opponent rolling features → target PTS."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _is_home(matchup: str) -> bool:
    return " vs. " in str(matchup)


def add_team_rolling(team_logs: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: opponent points same game + shifted rolling features."""
    df = (
        team_logs.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
        .drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="last")
        .copy()
    )
    base = df[["GAME_ID", "TEAM_ID", "PTS"]]
    rhs = base.rename(columns={"TEAM_ID": "OID", "PTS": "OPTS"})
    m = base.merge(rhs, on="GAME_ID")
    m = m[m["TEAM_ID"] != m["OID"]]
    m = m.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="first")
    opp = m[["GAME_ID", "TEAM_ID", "OPTS"]].rename(columns={"OPTS": "opp_pts_game"})
    df = df.merge(opp, on=["GAME_ID", "TEAM_ID"], how="left")
    df["opp_pts_game"] = pd.to_numeric(df["opp_pts_game"], errors="coerce")

    df["is_home"] = df["MATCHUP"].map(_is_home).astype(int)
    g = df.groupby("TEAM_ID", group_keys=False)
    for w in (3, 5, 10):
        df[f"roll{w}_pts"] = g["PTS"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        df[f"roll{w}_opp_pts"] = g["opp_pts_game"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
    df["roll5_pace"] = df["roll5_pts"] + df["roll5_opp_pts"]
    return df


def build_team_training_frame(team_logs: pd.DataFrame) -> pd.DataFrame:
    """One row per team appearance: focal team vs opponent pre-game rolls."""
    df = add_team_rolling(team_logs)
    pairs = df.merge(df, on="GAME_ID", suffixes=("", "_opp"))
    pairs = pairs[pairs["TEAM_ID"] != pairs["TEAM_ID_opp"]].copy()

    out = pd.DataFrame(
        {
            "GAME_ID": pairs["GAME_ID"],
            "GAME_DATE": pairs["GAME_DATE"],
            "TEAM_ID": pairs["TEAM_ID"],
            "TEAM_ABBREVIATION": pairs["TEAM_ABBREVIATION"],
            "OPP_TEAM_ID": pairs["TEAM_ID_opp"],
            "OPP_ABBREVIATION": pairs["TEAM_ABBREVIATION_opp"],
            "PTS": pairs["PTS"],
            "is_home": pairs["is_home"],
            "own_roll3_pts": pairs["roll3_pts"],
            "own_roll5_pts": pairs["roll5_pts"],
            "own_roll10_pts": pairs["roll10_pts"],
            "own_roll5_pts_allowed": pairs["roll5_opp_pts"],
            "own_roll5_pace": pairs["roll5_pace"],
            "opp_roll5_pts": pairs["roll5_pts_opp"],
            "opp_roll5_pts_allowed": pairs["roll5_opp_pts_opp"],
            "opp_roll5_pace": pairs["roll5_pace_opp"],
        }
    )
    num = [c for c in out.columns if c.startswith(("own_", "opp_"))]
    out[num] = out[num].fillna(out[num].median(numeric_only=True))
    return out.dropna(subset=["PTS", "own_roll5_pts", "opp_roll5_pts"])


def latest_team_features(team_logs: pd.DataFrame) -> pd.DataFrame:
    df = add_team_rolling(team_logs)
    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
    return df.groupby("TEAM_ID", as_index=False).tail(1)
