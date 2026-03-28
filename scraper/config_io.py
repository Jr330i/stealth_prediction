"""Load YAML config from the project config/ directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from scraper.paths import project_root


def load_settings(root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    path = root / "config" / "settings.yaml"
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_leagues(root: Path | None = None) -> list[dict[str, Any]]:
    root = root or project_root()
    path = root / "config" / "leagues.yaml"
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return list(data.get("leagues") or [])
