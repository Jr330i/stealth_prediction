from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from nba.paths import nba_dir, project_root


def load_config(path: Path | None = None) -> dict[str, Any]:
    p = path or nba_dir() / "config.yaml"
    with p.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs() -> tuple[Path, Path, Path]:
    root = project_root()
    raw = root / "nba" / "data" / "raw"
    proc = root / "nba" / "data" / "processed"
    mdir = root / "nba" / "models"
    raw.mkdir(parents=True, exist_ok=True)
    proc.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    return raw, proc, mdir
