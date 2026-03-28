from scraper.sofascore_api import (
    apply_event_api_enrichment,
    corner_kicks_by_period,
    team_names_from_event,
)


def test_team_names_from_event():
    ev = {
        "homeTeam": {"name": "Ipswich Town"},
        "awayTeam": {"shortName": "Brentford"},
    }
    assert team_names_from_event(ev) == ("Ipswich Town", "Brentford")


def test_corner_kicks_by_period():
    payload = {
        "statistics": [
            {
                "period": "ALL",
                "groups": [
                    {
                        "statisticsItems": [
                            {"key": "cornerKicks", "homeValue": 5, "awayValue": 6},
                        ]
                    }
                ],
            },
            {
                "period": "1ST",
                "groups": [
                    {"statisticsItems": [{"key": "cornerKicks", "homeValue": 2, "awayValue": 3}]}
                ],
            },
        ]
    }
    ck = corner_kicks_by_period(payload)
    assert ck["ALL"] == (5, 6)
    assert ck["1ST"] == (2, 3)


def test_apply_event_api_enrichment_no_id():
    row: dict = {"corners_home": 1, "corners_away": 2}
    apply_event_api_enrichment(row, user_agent="pytest")
    assert row["corners_home"] == 1
