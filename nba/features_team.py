"""Build team-side training rows: own / opponent rolling features → target PTS."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nba.ingest_filters import normalize_game_id_series


def _is_home(matchup: str) -> bool:
    return " vs. " in str(matchup)


def _append_possession_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Per-game poss estimate, ORtg, DRtg, eFG%, TOV% (same game, not shifted)."""
    need = ["FGA", "FTA", "TOV", "OREB", "FGM", "FG3M", "PTS"]
    for c in need:
        if c not in df.columns:
            df[c] = np.nan
    fga = pd.to_numeric(df["FGA"], errors="coerce").fillna(0.0)
    fta = pd.to_numeric(df["FTA"], errors="coerce").fillna(0.0)
    tov = pd.to_numeric(df["TOV"], errors="coerce").fillna(0.0)
    oreb = pd.to_numeric(df["OREB"], errors="coerce").fillna(0.0)
    fgm = pd.to_numeric(df["FGM"], errors="coerce").fillna(0.0)
    fg3m = pd.to_numeric(df["FG3M"], errors="coerce").fillna(0.0)
    pts = pd.to_numeric(df["PTS"], errors="coerce").fillna(0.0)
    poss = fga - oreb + tov + 0.44 * fta
    poss = poss.clip(lower=1.0)
    df["poss_est"] = poss
    df["ortg_game"] = 100.0 * pts / poss
    opp = pd.to_numeric(df["opp_pts_game"], errors="coerce").fillna(0.0)
    df["drtg_game"] = 100.0 * opp / poss
    fa_safe = fga.replace(0, np.nan)
    df["efg_game"] = (fgm + 0.5 * fg3m) / fa_safe
    den_tov = fga + 0.44 * fta + tov
    den_tov = den_tov.replace(0, np.nan)
    df["tov_pct_game"] = tov / den_tov
    return df


def add_team_rolling(team_logs: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: opponent points same game + shifted rolling features."""
    df = (
        team_logs.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
        .drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="last")
        .copy()
    )
    if "GAME_ID" in df.columns:
        df["GAME_ID"] = normalize_game_id_series(df["GAME_ID"])
    base = df[["GAME_ID", "TEAM_ID", "PTS"]]
    rhs = base.rename(columns={"TEAM_ID": "OID", "PTS": "OPTS"})
    m = base.merge(rhs, on="GAME_ID")
    m = m[m["TEAM_ID"] != m["OID"]]
    m = m.drop_duplicates(subset=["GAME_ID", "TEAM_ID"], keep="first")
    opp = m[["GAME_ID", "TEAM_ID", "OPTS"]].rename(columns={"OPTS": "opp_pts_game"})
    df = df.merge(opp, on=["GAME_ID", "TEAM_ID"], how="left")
    df["opp_pts_game"] = pd.to_numeric(df["opp_pts_game"], errors="coerce")

    df["is_home"] = df["MATCHUP"].map(_is_home).astype(int)
    df = _append_possession_rates(df)
    g = df.groupby("TEAM_ID", group_keys=False)
    for w in (3, 5, 10):
        df[f"roll{w}_pts"] = g["PTS"].transform(lambda s: s.shift(1).rolling(w, min_periods=1).mean())
        df[f"roll{w}_opp_pts"] = g["opp_pts_game"].transform(
            lambda s: s.shift(1).rolling(w, min_periods=1).mean()
        )
    df["roll5_pace"] = df["roll5_pts"] + df["roll5_opp_pts"]
    for col, short in (
        ("poss_est", "poss"),
        ("ortg_game", "ortg"),
        ("drtg_game", "drtg"),
        ("efg_game", "efg"),
        ("tov_pct_game", "tov_pct"),
    ):
        df[f"roll5_{short}"] = g[col].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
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
            "own_roll5_poss": pairs["roll5_poss"],
            "own_roll5_ortg": pairs["roll5_ortg"],
            "own_roll5_drtg": pairs["roll5_drtg"],
            "own_roll5_efg": pairs["roll5_efg"],
            "own_roll5_tov_pct": pairs["roll5_tov_pct"],
            "opp_roll5_pts": pairs["roll5_pts_opp"],
            "opp_roll5_pts_allowed": pairs["roll5_opp_pts_opp"],
            "opp_roll5_pace": pairs["roll5_pace_opp"],
            "opp_roll5_poss": pairs["roll5_poss_opp"],
            "opp_roll5_ortg": pairs["roll5_ortg_opp"],
            "opp_roll5_drtg": pairs["roll5_drtg_opp"],
            "opp_roll5_efg": pairs["roll5_efg_opp"],
            "opp_roll5_tov_pct": pairs["roll5_tov_pct_opp"],
        }
    )
    out = out.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
    rd = out.groupby("TEAM_ID")["GAME_DATE"].diff().dt.days
    out["rest_days"] = rd.fillna(3.0).clip(lower=0, upper=14).astype(float)
    num = [c for c in out.columns if c.startswith(("own_", "opp_")) or c == "rest_days"]
    out[num] = out[num].fillna(out[num].median(numeric_only=True))
    return out.dropna(subset=["PTS", "own_roll5_pts", "opp_roll5_pts"])


def latest_team_features(team_logs: pd.DataFrame) -> pd.DataFrame:
    df = add_team_rolling(team_logs)
    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"])
    return df.groupby("TEAM_ID", as_index=False).tail(1)
