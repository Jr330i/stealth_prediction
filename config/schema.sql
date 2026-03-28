-- SQLite schema for optional historical match storage (RSD §3)
-- Apply with: python -m db.init_db

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sofascore_event_id TEXT NOT NULL UNIQUE,
    league_id TEXT NOT NULL,
    season_label TEXT,
    match_date TEXT NOT NULL,
    home_team TEXT NOT NULL,
    away_team TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    corners_home INTEGER,
    corners_away INTEGER,
    ht_corners_home INTEGER,
    ht_corners_away INTEGER,
    shots_on_target_home INTEGER,
    shots_on_target_away INTEGER,
    dangerous_attacks_home INTEGER,
    dangerous_attacks_away INTEGER,
    referee TEXT,
    raw_json_relpath TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_matches_league_date
    ON matches (league_id, match_date);
CREATE INDEX IF NOT EXISTS idx_matches_match_date ON matches (match_date);

CREATE TABLE IF NOT EXISTS team_aliases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_name TEXT NOT NULL,
    alias TEXT NOT NULL,
    league_id TEXT,
    UNIQUE (alias, league_id)
);

CREATE INDEX IF NOT EXISTS idx_team_aliases_canonical ON team_aliases (canonical_name);
