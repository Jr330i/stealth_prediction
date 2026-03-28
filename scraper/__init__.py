"""SofaScore automated navigation scraper (sync Playwright + stealth)."""

from scraper.data_cleaner import clean_scraped_batch, write_processed_csv
from scraper.pipeline import scrape_league_persist
from scraper.scraper import (
    scrape_league_matches,
    scrape_match_page,
    tournament_results_url,
)
from scraper.session_manager import SyncStealthSession, session_config_from_settings

__all__ = [
    "SyncStealthSession",
    "session_config_from_settings",
    "scrape_league_matches",
    "scrape_match_page",
    "tournament_results_url",
    "clean_scraped_batch",
    "write_processed_csv",
    "scrape_league_persist",
]
