"""Shared filters for NBA game logs (regular season, 30 NBA franchises only)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from nba_api.stats.static import teams as nba_teams


def nba_franchise_team_ids() -> frozenset[int]:
    return frozenset(int(t["id"]) for t in nba_teams.get_teams())


def normalize_game_id_series(s: pd.Series) -> pd.Series:
    """10-digit NBA GAME_ID strings (stats API drops leading zeros in CSV ints)."""
    out: list[str] = []
    for v in s:
        try:
            n = int(float(v))
            out.append(f"{n:010d}")
        except (TypeError, ValueError):
            out.append(str(v).strip().zfill(10))
    return pd.Series(out, index=s.index, dtype=str)


def filter_team_player_logs(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Apply ingest.* filters in place on a copy."""
    ing = cfg.get("ingest") or {}
    out = df.copy()
    if "GAME_ID" in out.columns:
        out["GAME_ID"] = normalize_game_id_series(out["GAME_ID"])
    if ing.get("nba_teams_only", True):
        allowed = nba_franchise_team_ids()
        if "TEAM_ID" in out.columns:
            out = out[out["TEAM_ID"].astype(int).isin(allowed)]
    if ing.get("regular_season_only", True):
        prefix = str(ing.get("regular_season_game_id_prefix", "002"))
        out = out[out["GAME_ID"].str.startswith(prefix)]
    return out.reset_index(drop=True)


def seasons_to_fetch(cfg: dict[str, Any]) -> list[str]:
    raw = cfg.get("ingest", {}).get("seasons")
    if raw is None:
        s = cfg.get("season")
        if not s:
            raise ValueError("Set nba/config.yaml ingest.seasons or season")
        return [str(s)]
    if isinstance(raw, str):
        return [raw]
    return [str(x) for x in raw]
