"""
Serve the predictions dashboard and JSON API.

  cd /path/to/stealth_prediction && .venv/bin/uvicorn web.server:app --reload --port 8765

Refresh data (requires network):

  python predict_upcoming.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from scraper.paths import project_root

root = project_root()
web_dir = Path(__file__).resolve().parent

app = FastAPI(title="Corner predictions")
app.mount("/static", StaticFiles(directory=web_dir / "static"), name="static")
nba_web = web_dir / "nba"
app.mount("/nba/static", StaticFiles(directory=nba_web / "static"), name="nba_static")


def _betting_config() -> dict[str, Any]:
    with (root / "config" / "settings.yaml").open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    m = cfg.get("modeling") or {}
    return {
        "min_edge": float(m.get("min_edge", 0.03)),
        "fractional_kelly": float(m.get("fractional_kelly", 0.25)),
        "single_bet_cap": float(m.get("single_bet_cap", 0.05)),
        "daily_portfolio_cap": float(m.get("daily_portfolio_cap", 0.18)),
    }


@app.get("/api/upcoming")
def api_upcoming() -> dict:
    bc = _betting_config()
    p = root / "reports" / "upcoming_predictions.json"
    if not p.is_file():
        return {
            "generated_at": None,
            "corners_ou_line": 9.5,
            "matches": [],
            "hint": "Run: python predict_upcoming.py",
            "betting_config": bc,
        }
    data = json.loads(p.read_text(encoding="utf-8"))
    data["betting_config"] = bc
    return data


@app.get("/")
def index() -> FileResponse:
    return FileResponse(web_dir / "index.html")


@app.get("/api/nba/predictions")
def api_nba_predictions() -> dict:
    p = root / "reports" / "nba_predictions.json"
    if not p.is_file():
        return {
            "meta": {"generated_at": None},
            "games": [],
            "hint": "Run: python -m nba.predict (after nba.ingest + nba.train)",
            "betting_config": _betting_config(),
        }
    data = json.loads(p.read_text(encoding="utf-8"))
    data["betting_config"] = _betting_config()
    return data


@app.get("/nba")
def nba_page() -> FileResponse:
    return FileResponse(nba_web / "index.html")


@app.get("/nba/problem-statement")
def nba_problem_statement_page() -> FileResponse:
    return FileResponse(nba_web / "problem-statement.html")


@app.get("/api/nba/problem-statement.md")
def api_nba_problem_statement_md() -> PlainTextResponse:
    p = root / "docs" / "NBA_PROBLEM_STATEMENT.md"
    if not p.is_file():
        return PlainTextResponse("Not found.", status_code=404)
    return PlainTextResponse(
        p.read_text(encoding="utf-8"),
        media_type="text/markdown; charset=utf-8",
    )
