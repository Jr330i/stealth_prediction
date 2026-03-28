#!/usr/bin/env bash
# Optional season refresh → backfill one league → features → train → predict → export.
#
# Usage:
#   ./scripts/ingest_and_retrain.sh                  # league: premier_league
#   ./scripts/ingest_and_retrain.sh la_liga
#
# Env:
#   RUN_DISCOVER_SEASONS=1   — refresh config/leagues.yaml season ids from API first
#   SKIP_BACKFILL=1        — skip browser backfill; only retrain from existing *_valid.csv
#   MAX_MATCHES_PER_SEASON   — cap per season (default 40)
#   BANKROLL                 — passed to export (default 1000)
#
# Multi-league (sequential; long): run once per league, e.g.
#   for L in premier_league la_liga serie_a; do ./scripts/ingest_and_retrain.sh "$L"; done
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
PY="${ROOT}/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

LEAGUE_ID="${1:-premier_league}"
MAX_MATCHES="${MAX_MATCHES_PER_SEASON:-40}"
export BANKROLL="${BANKROLL:-1000}"

if [[ "${RUN_DISCOVER_SEASONS:-0}" == "1" ]]; then
  echo "==> discover-seasons"
  "$PY" run_pipeline.py discover-seasons
fi

if [[ "${SKIP_BACKFILL:-0}" != "1" ]]; then
  echo "==> backfill $LEAGUE_ID (max $MAX_MATCHES matches per season, merges into *_valid.csv)"
  "$PY" run_pipeline.py backfill "$LEAGUE_ID" --max-matches "$MAX_MATCHES"
else
  echo "==> SKIP_BACKFILL=1 — using existing data/processed/*_valid.csv"
fi

echo "==> continue_pipeline: features, train, predict, export"
FEATURE_GLOB="${FEATURE_GLOB:-data/processed/*_valid.csv}"
FEATURE_OUT="${FEATURE_OUT:-data/processed/features.csv}"

"$PY" run_pipeline.py features "$FEATURE_GLOB" -o "$FEATURE_OUT"
"$PY" run_pipeline.py train --features-csv "$FEATURE_OUT"
"$PY" run_pipeline.py predict "$FEATURE_OUT" -o reports/predictions.json
"$PY" run_pipeline.py export reports/predictions.json --bankroll "$BANKROLL"

echo "Done. League: $LEAGUE_ID | Model: models/corner_bundle.pkl | Reports: reports/"
