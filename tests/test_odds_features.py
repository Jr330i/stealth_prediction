from pathlib import Path

import pandas as pd
import pytest

from odds_features import attach_market_odds_features, load_odds_csv


def test_load_odds_csv(tmp_path: Path) -> None:
    p = tmp_path / "o.csv"
    p.write_text("sofascore_event_id,p_implied_over,decimal_odds_over\n1,0.5,2.0\n", encoding="utf-8")
    df = load_odds_csv(p)
    assert len(df) == 1
    assert df.iloc[0]["p_implied_over"] == pytest.approx(0.5)


def test_attach_adds_mkt_columns(tmp_path: Path) -> None:
    feat = pd.DataFrame(
        {
            "sofascore_event_id": ["10", "11"],
            "league_id": ["x", "x"],
            "total_corners": [8, 9],
            "league_prior_avg_total": [8.0, 8.0],
        }
    )
    p = tmp_path / "o.csv"
    p.write_text("sofascore_event_id,p_implied_over,decimal_odds_over\n10,0.55,1.9\n", encoding="utf-8")
    out = attach_market_odds_features(feat, p)
    assert "mkt_p_implied_over" in out.columns
    assert out.loc[out["sofascore_event_id"] == "10", "mkt_p_implied_over"].iloc[0] == pytest.approx(0.55)


def test_attach_none_unchanged() -> None:
    feat = pd.DataFrame({"sofascore_event_id": ["1"], "x": [1]})
    out = attach_market_odds_features(feat, None)
    assert list(out.columns) == list(feat.columns)
