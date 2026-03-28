from scraper.scraper import match_url_from_api_event


def test_match_url_from_api_event():
    u = match_url_from_api_event(
        {"id": 12436564, "slug": "brentford-ipswich-town", "customId": "Hsab"}
    )
    assert u == (
        "https://www.sofascore.com/football/match/brentford-ipswich-town/Hsab#id:12436564"
    )


def test_match_url_from_api_event_incomplete():
    assert match_url_from_api_event({"id": 1}) is None
