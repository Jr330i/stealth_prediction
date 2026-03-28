"""
SofaScore sync scraper: tournament URLs, match flow (Statistics tab, scroll), text extraction.

Selectors and copy on SofaScore change; tune locators if the site updates.
"""
from __future__ import annotations

import json
import sys
import random
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError

from scraper.config_io import load_settings
from scraper.paths import project_root
from scraper.sofascore_api import apply_event_api_enrichment
from scraper.session_manager import (
    humanize_pointer_and_scroll,
    random_match_delay,
    session_config_from_settings,
    SyncStealthSession,
)

SOFASCORE_ORIGIN = "https://www.sofascore.com"


def tournament_results_url(league: dict[str, Any], season: dict[str, Any] | None = None) -> str:
    """League hub with fixtures/results; optional ``season`` adds ``/season/<season_id>``."""
    country = league["country_slug"]
    slug = league["tournament_slug"]
    tid = league["sofascore_tournament_id"]
    base = f"{SOFASCORE_ORIGIN}/football/tournament/{country}/{slug}/{tid}"
    if not season:
        return base
    sid = season.get("season_id") or season.get("sofascore_season_id")
    if not sid:
        return base
    return f"{base}/season/{sid}"


def event_id_from_url(url: str) -> str | None:
    m = re.search(r"#id:(\d+)", url)
    return m.group(1) if m else None


def match_url_with_statistics_tab(match_url: str) -> str:
    """
    SofaScore opens the Statistics view when the hash includes `,tab:statistics`
    (see e.g. ``#id:14025278,tab:statistics``). That avoids relying on ARIA tab
    roles, which often differ between manual Chrome and automated Chromium.
    """
    if "tab:statistics" in match_url:
        return match_url
    if re.search(r"#id:\d+", match_url):
        return re.sub(r"(#id:\d+)(?!,)", r"\1,tab:statistics", match_url)
    return match_url


def normalize_match_url(href: str) -> str | None:
    if not href or "/football/match/" not in href:
        return None
    if href.startswith("http://") or href.startswith("https://"):
        return href
    path = href if href.startswith("/") else f"/{href}"
    return f"{SOFASCORE_ORIGIN}{path}"


def _try_accept_cookies(page: Page) -> None:
    for name in (
        "Accept",
        "Accept all",
        "I agree",
        "Agree",
        "Consent",
    ):
        try:
            page.get_by_role("button", name=re.compile(re.escape(name), re.I)).click(timeout=2000)
            time.sleep(0.3)
            return
        except PlaywrightTimeoutError:
            continue


def _statistics_content_visible(page: Page) -> bool:
    """Match overview (corners etc.) is present — tab step can be skipped."""
    return bool(
        page.get_by_text(re.compile(r"Corner kicks", re.I)).count()
        or page.get_by_text(re.compile(r"Match overview", re.I)).count()
    )


def open_statistics_tab(page: Page) -> None:
    if _statistics_content_visible(page):
        return
    # Prefer explicit tab role (when exposed to a11y tree)
    stat = page.get_by_role("tab", name=re.compile(r"statistics", re.I))
    if stat.count():
        stat.first.click(timeout=15000)
        time.sleep(0.4)
        if _statistics_content_visible(page):
            return
    # Often implemented as links or buttons, not role=tab
    for locator in (
        page.get_by_role("link", name=re.compile(r"statistics", re.I)),
        page.locator('a[href*="tab:statistics"]'),
        page.get_by_text(re.compile(r"^statistics$", re.I)),
    ):
        if locator.count():
            try:
                locator.first.click(timeout=15000)
                time.sleep(0.4)
            except PlaywrightTimeoutError:
                continue
            if _statistics_content_visible(page):
                return
    if _statistics_content_visible(page):
        return
    raise RuntimeError("Statistics tab not found")


def open_half_subtab(page: Page, half: str) -> None:
    """half: '1st' or '2nd' — best-effort for SofaScore half filters."""
    label = "1ST" if half.lower().startswith("1") else "2ND"
    tab = page.get_by_role("tab", name=re.compile(rf"{label}", re.I))
    if tab.count():
        tab.first.click(timeout=10000)


def _pair_after_label(text: str, labels: tuple[str, ...]) -> tuple[int | None, int | None]:
    for lab in labels:
        esc = re.escape(lab)
        m = re.search(rf"{esc}\s*[:\s]*[^\d]*(\d+)\s*[^\d]+(\d+)", text, re.I | re.DOTALL)
        if m:
            return int(m.group(1)), int(m.group(2))
        m2 = re.search(rf"{esc}.*?(\d+)\s*[-–]\s*(\d+)", text, re.I | re.DOTALL)
        if m2:
            return int(m2.group(1)), int(m2.group(2))
    return None, None


def extract_stats_from_page_text(text: str) -> dict[str, int | None]:
    ch, ca = _pair_after_label(text, ("Corner kicks", "Corners"))
    sh, sa = _pair_after_label(text, ("Shots on target", "Shots on goal", "On target"))
    dh, da = _pair_after_label(text, ("Dangerous attacks", "Dangerous attack"))
    return {
        "corners_home": ch,
        "corners_away": ca,
        "shots_on_target_home": sh,
        "shots_on_target_away": sa,
        "dangerous_attacks_home": dh,
        "dangerous_attacks_away": da,
    }


def extract_teams_from_text(text: str) -> tuple[str | None, str | None]:
    """Best-effort from visible page text (header often 'Home - Away' or similar)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    score_only = re.compile(r"^\d{1,2}\s*[-–]\s*\d{1,2}$")
    for ln in lines[:40]:
        if score_only.match(ln):
            continue
        if " - " in ln and len(ln) < 120:
            parts = [p.strip() for p in ln.split(" - ", 1)]
            if len(parts) == 2 and parts[0] and parts[1]:
                return parts[0], parts[1]
    return None, None


def extract_referee(text: str) -> str | None:
    m = re.search(r"Referee\s*[:\s]+([^\n]+)", text, re.I)
    return m.group(1).strip() if m else None


def extract_match_date(text: str) -> str | None:
    m = re.search(
        r"(\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d{4}-\d{2}-\d{2})",
        text,
    )
    return m.group(1) if m else None


def scrape_match_page(
    page: Page,
    match_url: str,
    *,
    capture_half_stats: bool = False,
    goto_timeout_ms: int = 60000,
) -> dict[str, Any]:
    """
    Navigate to a match URL, open Statistics, humanize scroll, parse labeled stats.
    """
    url = match_url_with_statistics_tab(match_url)
    page.goto(url, wait_until="domcontentloaded", timeout=goto_timeout_ms)
    _try_accept_cookies(page)
    _short_pause(0.4, 1.2)
    try:
        page.wait_for_function(
            "() => /corner kicks/i.test(document.body?.innerText || '')",
            timeout=20000,
        )
    except PlaywrightTimeoutError:
        pass
    open_statistics_tab(page)
    humanize_pointer_and_scroll(page)
    _short_pause(0.3, 0.9)

    body_text = page.locator("body").inner_text(timeout=20000)
    stats = extract_stats_from_page_text(body_text)
    home_team, away_team = extract_teams_from_text(body_text)
    out: dict[str, Any] = {
        "match_url": match_url,
        "sofascore_event_id": event_id_from_url(match_url),
        "home_team": home_team,
        "away_team": away_team,
        "match_date_text": extract_match_date(body_text),
        "referee": extract_referee(body_text),
        **stats,
    }

    if capture_half_stats:
        for half_key, half in (("first_half", "1st"), ("second_half", "2nd")):
            try:
                open_half_subtab(page, half)
                humanize_pointer_and_scroll(page)
                t = page.locator("body").inner_text(timeout=15000)
                hstats = extract_stats_from_page_text(t)
                out[f"{half_key}_corners_home"] = hstats.get("corners_home")
                out[f"{half_key}_corners_away"] = hstats.get("corners_away")
            except Exception:
                out[f"{half_key}_corners_home"] = None
                out[f"{half_key}_corners_away"] = None

    apply_event_api_enrichment(
        out,
        user_agent=_sofascore_api_user_agent(load_settings()),
        capture_half_stats=capture_half_stats,
    )
    return out


def _short_pause(lo: float, hi: float) -> None:
    time.sleep(random.uniform(lo, hi))


def _sofascore_api_user_agent(settings: dict[str, Any]) -> str:
    sd = settings.get("season_discovery") or {}
    return str(sd.get("user_agent") or "Mozilla/5.0")


def match_url_from_api_event(ev: dict[str, Any]) -> str | None:
    """Canonical match URL from SofaScore event JSON (``/events/last/N``)."""
    slug = ev.get("slug")
    custom_id = ev.get("customId")
    eid = ev.get("id")
    if not slug or not custom_id or eid is None:
        return None
    return f"{SOFASCORE_ORIGIN}/football/match/{slug}/{custom_id}#id:{eid}"


def list_match_urls_for_season_via_api(
    league: dict[str, Any],
    season: dict[str, Any],
    *,
    max_urls: int,
    user_agent: str,
    timeout: float = 45.0,
) -> list[str]:
    """
    Browser ``…/tournament/…/season/<id>`` often returns 404 while the JSON API still lists
    finished events. Collect match URLs for scraping without loading the dead tournament page.
    """
    tid = str(league.get("sofascore_tournament_id") or "").strip()
    sid = str(season.get("season_id") or season.get("sofascore_season_id") or "").strip()
    if not tid or not sid:
        return []
    ordered: list[str] = []
    seen: set[str] = set()
    page_idx = 0
    while len(ordered) < max_urls:
        api_url = (
            f"https://api.sofascore.com/api/v1/unique-tournament/{tid}/season/{sid}/events/last/{page_idx}"
        )
        req = Request(api_url, headers={"User-Agent": user_agent, "Accept": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (HTTPError, URLError, OSError, json.JSONDecodeError):
            break
        events = data.get("events") or []
        if not events:
            break
        for ev in events:
            if len(ordered) >= max_urls:
                break
            st = ev.get("status") or {}
            if st.get("type") != "finished":
                continue
            mu = match_url_from_api_event(ev)
            if mu and mu not in seen:
                seen.add(mu)
                ordered.append(mu)
        if len(events) < 30:
            break
        page_idx += 1
    return ordered


def list_finished_match_urls_on_tournament_page(
    page: Page,
    league: dict[str, Any],
    season: dict[str, Any] | None = None,
) -> list[str]:
    """
    Open tournament page and collect /football/match/ links that look finished (FT in row).
    """
    url = tournament_results_url(league, season)
    page.goto(url, wait_until="domcontentloaded", timeout=60000)
    _try_accept_cookies(page)
    humanize_pointer_and_scroll(page)

    seen: set[str] = set()
    ordered: list[str] = []
    for link in page.locator('a[href*="/football/match/"]').all():
        href = link.get_attribute("href")
        full = normalize_match_url(href or "")
        if not full or full in seen:
            continue
        try:
            row_text = link.evaluate("el => el.closest('div')?.innerText || el.innerText || ''")
        except Exception:
            row_text = ""
        if not row_text:
            try:
                row_text = link.inner_text(timeout=2000)
            except Exception:
                row_text = ""
        if re.search(r"\bFT\b", row_text) or re.search(r"\bFinished\b", row_text, re.I):
            seen.add(full)
            ordered.append(full)
    return ordered


def scrape_league_matches(
    league: dict[str, Any],
    *,
    season: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    root: Path | None = None,
    capture_half_stats: bool = False,
    max_matches: int | None = None,
) -> list[dict[str, Any]]:
    root = root or project_root()
    s = settings if settings is not None else load_settings(root)
    cfg = session_config_from_settings(s)
    if max_matches is not None:
        cfg = replace(cfg, max_matches_per_run=max(1, int(max_matches)))
    results: list[dict[str, Any]] = []
    with SyncStealthSession(cfg=cfg, settings=s, root=root) as session:
        assert session.page is not None
        page = session.page
        ua = _sofascore_api_user_agent(s)
        if season and (season.get("season_id") or season.get("sofascore_season_id")):
            urls = list_match_urls_for_season_via_api(
                league, season, max_urls=cfg.max_matches_per_run, user_agent=ua
            )
        else:
            urls = list_finished_match_urls_on_tournament_page(page, league, season)
        cap = min(len(urls), cfg.max_matches_per_run)
        lbl = (season or {}).get("label") or "current"
        print(
            f"[scrape] league={league.get('id')} season={lbl!r}: {cap} matches queued",
            file=sys.stderr,
            flush=True,
        )
        for i, mu in enumerate(urls[: cfg.max_matches_per_run]):
            row = scrape_match_page(page, mu, capture_half_stats=capture_half_stats)
            row["league_id"] = league.get("id")
            if season and season.get("label"):
                row["season_label"] = season["label"]
            results.append(row)
            print(
                f"[scrape] {i + 1}/{cap} event_id={row.get('sofascore_event_id')} corners "
                f"{row.get('corners_home')}-{row.get('corners_away')}",
                file=sys.stderr,
                flush=True,
            )
            if i + 1 < min(len(urls), cfg.max_matches_per_run):
                random_match_delay(cfg)
    return results
