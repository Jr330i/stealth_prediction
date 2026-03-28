"""Write per-match JSON under data/raw/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def raw_match_path(raw_dir: Path, row: Mapping[str, Any]) -> Path:
    eid = row.get("sofascore_event_id") or "unknown"
    league = row.get("league_id") or "unknown"
    return raw_dir / f"{eid}_{league}.json"


def write_raw_match_json(row: Mapping[str, Any], raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_match_path(raw_dir, row)
    payload = dict(row)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def relative_to_project(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return str(path)
