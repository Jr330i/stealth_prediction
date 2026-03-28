"""SofaScore public JSON API (event detail + statistics). Aligns stats with API home/away."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def _get_json(url: str, user_agent: str, timeout: float = 20.0) -> dict[str, Any] | None:
    req = Request(url, headers={"User-Agent": user_agent, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, OSError, json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def team_names_from_event(event: dict[str, Any] | None) -> tuple[str | None, str | None]:
    if not isinstance(event, dict):
        return None, None
    ht = event.get("homeTeam") if isinstance(event.get("homeTeam"), dict) else {}
    at = event.get("awayTeam") if isinstance(event.get("awayTeam"), dict) else {}
    hn = (ht.get("name") or ht.get("shortName") or "").strip() or None
    an = (at.get("name") or at.get("shortName") or "").strip() or None
    return hn, an


def _int_pair(hv: Any, av: Any) -> tuple[int, int] | None:
    try:
        if hv is None or av is None:
            return None
        return int(hv), int(av)
    except (TypeError, ValueError):
        return None


def _stat_item_for_key(
    statistics_payload: dict[str, Any],
    *,
    period: str,
    key: str,
) -> tuple[int, int] | None:
    for block in statistics_payload.get("statistics") or []:
        if block.get("period") != period:
            continue
        for grp in block.get("groups") or []:
            for it in grp.get("statisticsItems") or []:
                if it.get("key") == key:
                    return _int_pair(it.get("homeValue"), it.get("awayValue"))
    return None


def corner_kicks_by_period(statistics_payload: dict[str, Any]) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for block in statistics_payload.get("statistics") or []:
        period = block.get("period")
        if not isinstance(period, str):
            continue
        pair = None
        for grp in block.get("groups") or []:
            for it in grp.get("statisticsItems") or []:
                if it.get("key") == "cornerKicks":
                    pair = _int_pair(it.get("homeValue"), it.get("awayValue"))
                    break
            if pair:
                break
        if pair:
            out[period] = pair
    return out


def event_team_names(event_id: str, *, user_agent: str, timeout: float = 15.0) -> tuple[str | None, str | None]:
    data = _get_json(f"https://api.sofascore.com/api/v1/event/{event_id}", user_agent, timeout)
    if not data:
        return None, None
    return team_names_from_event(data.get("event"))


def apply_event_api_enrichment(
    row: dict[str, Any],
    *,
    user_agent: str,
    capture_half_stats: bool = False,
    timeout: float = 22.0,
) -> None:
    """
    Overwrite home/away team names, corners, and shots on target from API when available.
    ``home`` / ``away`` in JSON match SofaScore's homeTeam / awayTeam (not visual left/right).
    """
    eid = row.get("sofascore_event_id")
    if not eid:
        return
    eid_s = str(eid)

    ev = _get_json(f"https://api.sofascore.com/api/v1/event/{eid_s}", user_agent, timeout)
    if ev:
        hn, an = team_names_from_event(ev.get("event"))
        if hn:
            row["home_team"] = hn
        if an:
            row["away_team"] = an

    st = _get_json(f"https://api.sofascore.com/api/v1/event/{eid_s}/statistics", user_agent, timeout)
    if not st:
        return

    ck = corner_kicks_by_period(st)
    if "ALL" in ck:
        row["corners_home"], row["corners_away"] = ck["ALL"]

    sot = _stat_item_for_key(st, period="ALL", key="shotsOnGoal")
    if sot:
        row["shots_on_target_home"], row["shots_on_target_away"] = sot

    if capture_half_stats:
        if "1ST" in ck:
            row["first_half_corners_home"], row["first_half_corners_away"] = ck["1ST"]
        if "2ND" in ck:
            row["second_half_corners_home"], row["second_half_corners_away"] = ck["2ND"]


def fetch_season_next_events_page(
    tournament_id: str,
    season_id: str,
    page: int,
    *,
    user_agent: str,
    timeout: float = 20.0,
) -> tuple[list[dict[str, Any]], bool]:
    """
    Upcoming / not-yet-played fixtures for a SofaScore unique tournament season.

    Returns (events, has_next_page). Each item is the top-level event dict from the API
    (includes id, startTimestamp, homeTeam, awayTeam, status, …).
    """
    url = (
        f"https://api.sofascore.com/api/v1/unique-tournament/{tournament_id}/"
        f"season/{season_id}/events/next/{page}"
    )
    data = _get_json(url, user_agent, timeout)
    if not data:
        return [], False
    evs = data.get("events")
    if not isinstance(evs, list):
        return [], False
    has_next = bool(data.get("hasNextPage"))
    return evs, has_next


def fetch_season_next_events(
    tournament_id: str,
    season_id: str,
    *,
    user_agent: str,
    max_pages: int = 4,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in range(max(1, int(max_pages))):
        evs, has_next = fetch_season_next_events_page(
            tournament_id, season_id, page, user_agent=user_agent, timeout=timeout
        )
        out.extend(evs)
        if not has_next:
            break
    return out
