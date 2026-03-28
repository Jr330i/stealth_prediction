# Corner Probability Engine — handoff summary (SofaScore)

Paste this file (or the sections you need) into a new chat to continue.

## Goal
Predict **total match corners**, output calibrated **P(over line)** (Poisson on calibrated mean), optional **fractional Kelly** vs book odds. Scrape **SofaScore** with **sync Playwright + playwright-stealth**, delays 8–15s, max 40 matches/run.

## Repo layout (high level)
```
config/settings.yaml, config/leagues.yaml, config/schema.sql
db/init_db.py, db/matches_repo.py
scraper/          session_manager, scraper, data_cleaner, pipeline, backfill, raw_io, config_io
feature_engineering.py, train_model.py, generate_predictions.py
odds_features.py, odds_link.py          # mkt_* features + fuzzy link odds → event id
staking_engine.py, export_reports.py
run_pipeline.py                        # init-db | features | train | predict | export | scrape | backfill | daily
scripts/run_daily.sh
tests/
data/raw, data/processed, models, reports
```

## Commands (from project root, `.venv` active)
```bash
python -m db.init_db
python run_pipeline.py scrape premier_league [--season-id ID --season-label 24/25]
python run_pipeline.py backfill premier_league    # loops leagues.yaml seasons[]
python run_pipeline.py features 'data/processed/*_valid.csv' [-o data/processed/features.csv] [--odds-csv ...]
python train_model.py [glob | --features-csv ...] [--odds-csv ...]
python generate_predictions.py data/processed/features.csv [-m models/corner_bundle.pkl] [--odds-csv ...]
python export_reports.py reports/predictions.json [--odds-csv ...] [--bankroll 1000]
python run_pipeline.py daily [--market-odds-csv X] [--export-odds-csv Y]   # features→predict→export; two odds files optional
pytest tests/
```

## Model (corners only)
- **Target:** `total_corners` = home + away corners.
- **Features:** rolling corner for/against (3/5/10) by venue, shots/corners & DA/corners, `league_prior_avg_total`, `league_prior_home_corner_diff`, optional **`mkt_*`** from book CSV.
- **Train:** baseline per row ≈ `league_prior_avg_total`; **XGBoost** on residual; **IsotonicRegression** on validation totals. Bundle: `models/corner_bundle.pkl` (`num_feature_columns`, `league_dummy_columns`, `odds_feature_fill`, …).
- **Predict:** `expected_total_*`, `p_over_{ou_line}` (Poisson SF), plus `prediction_target: total_match_corners`, `corners_ou_line` in JSON.

## Odds (two roles)
1. **`--market-odds-csv` / `MARKET_ODDS_CSV`:** merge into **features + predict** as `mkt_p_implied_over`, `mkt_decimal_odds_over`, `mkt_log_decimal_odds_over`.
2. **`--export-odds-csv` / `ODDS_CSV`:** merge in **export only** for Kelly (`p_implied_over`, `decimal_odds_over`).
3. **Auto-link:** `odds_link.py` — odds CSV can omit `sofascore_event_id` if it has `league_id`, `home_team`, `away_team`, date; fuzzy match (RapidFuzz) to **feature frame** or **predictions** DataFrame. Tuning: `config/settings.yaml` → `odds_link.score_cutoff`, `day_window`. Dates: `format=mixed` (ISO-safe).

## Config highlights (`config/settings.yaml`)
- `scraper.*`, `paths.*`, `data_cleaner.fuzzy_score_cutoff`, `backfill.sleep_between_sessions_seconds`
- `modeling`: Kelly, caps, `ou_line`, `model_path`, `xgb.*`, `correlation_same_day_penalty`
- `odds_link`

## Leagues
`config/leagues.yaml`: `country_slug`, `tournament_slug`, `sofascore_tournament_id`, optional `seasons: [{season_id, label}]` (IDs from SofaScore URL `…/season/<id>`).

## Gaps / next work
- Populate **real data** (scrape/backfill many runs); **retrain** when history grows.
- **Stable odds feed** → CSV with same schema; map or rely on **auto-link**.
- Harden **scraper selectors** if SofaScore DOM changes.
- Stricter **walk-forward CV** and corner-specific **metrics** (optional).
- `leagues.yaml` **season_id** values must be verified on the live site.

## Tech
Python 3.12+, Playwright + playwright-stealth (sync `Stealth().use_sync(sync_playwright())`), pandas, XGBoost, sklearn, scipy, RapidFuzz, PyYAML, openpyxl, SQLite optional.
