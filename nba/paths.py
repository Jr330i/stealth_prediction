"""Paths for the NBA subproject (isolated from football code)."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def nba_dir() -> Path:
    return Path(__file__).resolve().parent
