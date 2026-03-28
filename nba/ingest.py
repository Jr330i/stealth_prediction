"""
Download NBA team and player game logs via stats.nba.com (nba_api).

Writes:
  nba/data/processed/team_game_logs.csv
  nba/data/processed/player_game_logs.csv
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder, playergamelogs
from nba_api.stats.static import teams as nba_teams

from nba.io_util import ensure_dirs, load_config
from nba.paths import project_root


def fetch_team_game_logs(season: str, league_id: str) -> pd.DataFrame:
    g = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        league_id_nullable=league_id,
    )
    df = g.get_data_frames()[0]
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    return df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def fetch_all_player_logs(season: str, league_id: str, delay_s: float = 0.55) -> pd.DataFrame:
    teams = nba_teams.get_teams()
    frames: list[pd.DataFrame] = []
    for i, t in enumerate(teams):
        tid = str(t["id"])
        g = playergamelogs.PlayerGameLogs(
            season_nullable=season,
            league_id_nullable=league_id,
            team_id_nullable=tid,
        )
        df = g.get_data_frames()[0]
        if not df.empty:
            df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
            frames.append(df)
        if i < len(teams) - 1:
            time.sleep(delay_s)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Ingest NBA team + player game logs.")
    p.add_argument("--season", default=None, help="Override config season, e.g. 2025-26")
    args = p.parse_args()
    cfg = load_config()
    season = args.season or cfg["season"]
    league_id = str(cfg.get("league_id", "00"))
    _, proc, _ = ensure_dirs()
    root = project_root()

    print(f"[nba/ingest] season={season} team logs…")
    team_df = fetch_team_game_logs(season, league_id)
    tpath = proc / "team_game_logs.csv"
    team_df.to_csv(tpath, index=False)
    print(f"  wrote {len(team_df)} rows -> {tpath.relative_to(root)}")

    print(f"[nba/ingest] player logs (30 teams, ~{0.55 * 30:.0f}s)…")
    play_df = fetch_all_player_logs(season, league_id)
    ppath = proc / "player_game_logs.csv"
    play_df.to_csv(ppath, index=False)
    print(f"  wrote {len(play_df)} rows -> {ppath.relative_to(root)}")


if __name__ == "__main__":
    main()
