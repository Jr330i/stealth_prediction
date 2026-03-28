import pandas as pd

from odds_link import link_odds_to_reference, load_odds_raw, to_standard_odds_df


def test_link_fills_id_from_teams(tmp_path) -> None:
    ref = pd.DataFrame(
        {
            "sofascore_event_id": ["999", "1000"],
            "league_id": ["premier_league", "premier_league"],
            "home_team": ["Arsenal FC", "Chelsea"],
            "away_team": ["Wolves", "Fulham"],
            "match_date_parsed": pd.to_datetime(["2024-08-10", "2024-08-11"]),
        }
    )
    p = tmp_path / "o.csv"
    p.write_text(
        "p_implied_over,decimal_odds_over,league_id,home_team,away_team,match_date\n"
        "0.52,1.92,premier_league,Arsenal,Wolves,2024-08-10\n",
        encoding="utf-8",
    )
    raw = load_odds_raw(p)
    linked = link_odds_to_reference(raw, ref, score_cutoff=75.0, day_window=2)
    std = to_standard_odds_df(linked)
    assert len(std) == 1
    assert std.iloc[0]["sofascore_event_id"] == "999"
