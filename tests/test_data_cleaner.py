from pathlib import Path

import pandas as pd

from scraper.data_cleaner import dedupe_by_event_id, validate_match_row, write_processed_csv


def test_dedupe_last_wins() -> None:
    rows = [
        {"sofascore_event_id": "1", "league_id": "l", "home_team": "A", "away_team": "B", "corners_home": 1},
        {"sofascore_event_id": "1", "league_id": "l", "home_team": "A", "away_team": "B", "corners_home": 9},
    ]
    out = dedupe_by_event_id(rows)
    assert len(out) == 1
    assert out[0]["corners_home"] == 9


def test_validate_requires_ids() -> None:
    errs = validate_match_row({"league_id": "l", "home_team": "A", "away_team": "B"})
    assert any("sofascore_event_id" in e for e in errs)


def test_write_processed_csv_merges_by_event_id(tmp_path: Path) -> None:
    p = tmp_path / "v.csv"
    row = {
        "sofascore_event_id": "1",
        "league_id": "l",
        "season_label": "",
        "match_date": "",
        "match_date_text": "",
        "home_team": "A",
        "away_team": "B",
        "home_team_canonical": "A",
        "away_team_canonical": "B",
        "home_team_fuzzy_score": 100.0,
        "away_team_fuzzy_score": 100.0,
        "corners_home": 3,
        "corners_away": 4,
        "ht_corners_home": None,
        "ht_corners_away": None,
        "first_half_corners_home": None,
        "first_half_corners_away": None,
        "second_half_corners_home": None,
        "second_half_corners_away": None,
        "shots_on_target_home": None,
        "shots_on_target_away": None,
        "dangerous_attacks_home": None,
        "dangerous_attacks_away": None,
        "referee": "",
        "match_url": "",
        "raw_json_relpath": "",
        "validation_errors": "",
    }
    write_processed_csv([row], p)
    row2 = {**row, "corners_home": 9}
    write_processed_csv([row2], p)
    df = pd.read_csv(p)
    assert len(df) == 1
    assert int(df.iloc[0]["corners_home"]) == 9
