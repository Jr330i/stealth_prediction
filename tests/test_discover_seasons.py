"""Unit tests for SofaScore season discovery (mocked HTTP)."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import yaml

from scraper.discover_seasons import seasons_for_yaml


def test_seasons_for_yaml_newest_first_truncates():
    api = [
        {"id": 100, "year": "25/26"},
        {"id": 99, "year": "24/25"},
        {"id": 98, "year": "23/24"},
    ]
    assert seasons_for_yaml(api, max_seasons=2) == [
        {"season_id": "100", "label": "25/26"},
        {"season_id": "99", "label": "24/25"},
    ]


def test_discover_leagues_yaml_writes_file(tmp_path: Path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    leagues_path = cfg / "leagues.yaml"
    leagues_path.write_text(
        yaml.dump(
            {
                "leagues": [
                    {
                        "id": "test_league",
                        "name": "Test",
                        "country_slug": "x",
                        "tournament_slug": "y",
                        "sofascore_tournament_id": "17",
                        "seasons": [],
                    }
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    settings_path = cfg / "settings.yaml"
    settings_path.write_text(
        yaml.dump(
            {"season_discovery": {"max_seasons": 2, "user_agent": "pytest"}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    fake = json.dumps(
        {
            "seasons": [
                {"id": 111, "year": "25/26"},
                {"id": 110, "year": "24/25"},
                {"id": 109, "year": "23/24"},
            ]
        }
    ).encode()

    import scraper.discover_seasons as ds

    def fake_load_settings(root=None):
        with (cfg / "settings.yaml").open(encoding="utf-8") as f:
            return yaml.safe_load(f)

    with patch.object(ds, "load_settings", fake_load_settings):
        with patch.object(ds, "project_root", return_value=tmp_path):
            with patch.object(ds, "urlopen", return_value=BytesIO(fake)):
                ds.discover_leagues_yaml(root=tmp_path, dry_run=False)

    with leagues_path.open(encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    seasons = doc["leagues"][0]["seasons"]
    assert seasons == [
        {"season_id": "110", "label": "24/25"},
        {"season_id": "111", "label": "25/26"},
    ]
