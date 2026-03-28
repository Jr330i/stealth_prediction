#!/usr/bin/env bash
# After scraping: features → train → predict → export (project root, .venv active).
#
# Env: FEATURE_GLOB, FEATURE_OUT, BANKROLL (defaults below).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
[[ -x "$PY" ]] || PY="python3"

FEATURE_GLOB="${FEATURE_GLOB:-data/processed/*_valid.csv}"
FEATURE_OUT="${FEATURE_OUT:-data/processed/features.csv}"
BANKROLL="${BANKROLL:-1000}"

echo "==> features"
"$PY" run_pipeline.py features "$FEATURE_GLOB" -o "$FEATURE_OUT"

echo "==> train"
"$PY" run_pipeline.py train --features-csv "$FEATURE_OUT"

echo "==> predict"
"$PY" run_pipeline.py predict "$FEATURE_OUT" -o reports/predictions.json

echo "==> export"
"$PY" run_pipeline.py export reports/predictions.json --bankroll "$BANKROLL"

echo "Done. Model: models/corner_bundle.pkl | Predictions: reports/predictions.json"
