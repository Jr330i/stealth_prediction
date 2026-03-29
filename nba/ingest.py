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

from nba.ingest_filters import filter_team_player_logs, seasons_to_fetch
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
    p.add_argument(
        "--season",
        default=None,
        help="Single season override (disables multi-season from config for this run)",
    )
    args = p.parse_args()
    cfg = load_config()
    league_id = str(cfg.get("league_id", "00"))
    ing = cfg.get("ingest") or {}
    delay_s = float(ing.get("player_fetch_delay_s", 0.55))
    _, proc, _ = ensure_dirs()
    root = project_root()

    if args.season:
        seasons = [args.season]
    else:
        seasons = seasons_to_fetch(cfg)

    team_parts: list[pd.DataFrame] = []
    for season in seasons:
        print(f"[nba/ingest] season={season} team logs…")
        tdf = fetch_team_game_logs(season, league_id)
        tdf["INGEST_SEASON"] = season
        team_parts.append(tdf)
    team_df = pd.concat(team_parts, ignore_index=True)
    team_df = filter_team_player_logs(team_df, cfg)
    team_df = team_df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).drop_duplicates(
        subset=["GAME_ID", "TEAM_ID"], keep="last"
    )
    tpath = proc / "team_game_logs.csv"
    team_df.to_csv(tpath, index=False)
    print(f"  combined {len(seasons)} season(s) -> {len(team_df)} rows after filters -> {tpath.relative_to(root)}")

    play_parts: list[pd.DataFrame] = []
    for season in seasons:
        print(f"[nba/ingest] season={season} player logs (30 teams, ~{delay_s * 30:.0f}s)…")
        pdf = fetch_all_player_logs(season, league_id, delay_s=delay_s)
        if not pdf.empty:
            pdf["INGEST_SEASON"] = season
            play_parts.append(pdf)
    play_df = pd.concat(play_parts, ignore_index=True) if play_parts else pd.DataFrame()
    play_df = filter_team_player_logs(play_df, cfg)
    play_df = play_df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).drop_duplicates(
        subset=["GAME_ID", "PLAYER_ID"], keep="last"
    )
    ppath = proc / "player_game_logs.csv"
    play_df.to_csv(ppath, index=False)
    print(f"  wrote {len(play_df)} rows -> {ppath.relative_to(root)}")


if __name__ == "__main__":
    main()
