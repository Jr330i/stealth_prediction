"""Sync Playwright session with playwright-stealth, delays, and light humanization."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright
from playwright_stealth import Stealth

from scraper.config_io import load_settings
from scraper.paths import project_root


@dataclass
class SessionConfig:
    delay_min_seconds: float
    delay_max_seconds: float
    max_matches_per_run: int
    headless: bool
    remote_debugging_enabled: bool
    remote_debugging_port: int


def session_config_from_settings(settings: dict[str, Any]) -> SessionConfig:
    sc = settings.get("scraper") or {}
    rd = sc.get("remote_debugging") or {}
    browser = settings.get("browser") or {}
    return SessionConfig(
        delay_min_seconds=float(sc.get("delay_min_seconds", 8)),
        delay_max_seconds=float(sc.get("delay_max_seconds", 15)),
        max_matches_per_run=int(sc.get("max_matches_per_run", 40)),
        headless=bool(browser.get("headless", True)),
        remote_debugging_enabled=bool(rd.get("enabled", False)),
        remote_debugging_port=int(rd.get("port", 9222)),
    )


def random_match_delay(cfg: SessionConfig) -> None:
    time.sleep(random.uniform(cfg.delay_min_seconds, cfg.delay_max_seconds))


def humanize_pointer_and_scroll(page: Page) -> None:
    size = page.viewport_size
    if not size:
        size = {"width": 1280, "height": 720}
    w, h = size["width"], size["height"]
    for _ in range(random.randint(2, 5)):
        page.mouse.move(
            random.randint(0, max(1, w - 1)),
            random.randint(0, max(1, h - 1)),
            steps=random.randint(8, 20),
        )
        time.sleep(random.uniform(0.05, 0.28))
    pattern = random.choice(("down", "down_up", "chunked"))
    if pattern == "down":
        for _ in range(random.randint(1, 3)):
            page.mouse.wheel(0, random.randint(180, 520))
            time.sleep(random.uniform(0.12, 0.45))
    elif pattern == "down_up":
        page.mouse.wheel(0, random.randint(250, 700))
        time.sleep(random.uniform(0.15, 0.35))
        page.mouse.wheel(0, -random.randint(80, 220))
        time.sleep(random.uniform(0.1, 0.3))
    else:
        for _ in range(random.randint(3, 6)):
            page.mouse.wheel(0, random.randint(60, 180))
            time.sleep(random.uniform(0.08, 0.22))


class SyncStealthSession:
    """
    Context manager: Stealth-hooked sync Playwright, browser, context, primary page.

    If remote debugging is enabled, connects with connect_over_cdp and reuses the
    default browser context when present (session cookies).
    """

    def __init__(
        self,
        cfg: SessionConfig | None = None,
        *,
        settings: dict[str, Any] | None = None,
        root: Path | None = None,
    ) -> None:
        self._root = root or project_root()
        s = settings if settings is not None else load_settings(self._root)
        self.cfg = cfg if cfg is not None else session_config_from_settings(s)
        self._pw_cm: Any = None
        self._p: Playwright | None = None
        self._stealth: Stealth | None = None
        self.browser: Browser | None = None
        self.context: BrowserContext | None = None
        self.page: Page | None = None

    def __enter__(self) -> SyncStealthSession:
        self._stealth = Stealth()
        self._pw_cm = self._stealth.use_sync(sync_playwright())
        self._p = self._pw_cm.__enter__()
        assert self._p is not None
        if self.cfg.remote_debugging_enabled:
            endpoint = f"http://127.0.0.1:{self.cfg.remote_debugging_port}"
            self.browser = self._p.chromium.connect_over_cdp(endpoint)
            if self.browser.contexts:
                self.context = self.browser.contexts[0]
                self._stealth.apply_stealth_sync(self.context)
            else:
                self.context = self.browser.new_context()
        else:
            self.browser = self._p.chromium.launch(headless=self.cfg.headless)
            self.context = self.browser.new_context()
        self.page = self.context.new_page()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self.browser and not self.cfg.remote_debugging_enabled:
                self.browser.close()
        finally:
            if self._pw_cm is not None:
                self._pw_cm.__exit__(exc_type, exc, tb)
        self.page = None
        self.context = None
        self.browser = None
        self._p = None
        self._pw_cm = None
        self._stealth = None
