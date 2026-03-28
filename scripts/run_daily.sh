#!/usr/bin/env bash
# Daily: features → predictions → reports via run_pipeline.py daily
# Cron example: 10 3 * * * /path/to/stealth_prediction/scripts/run_daily.sh
#
# Env:
#   MARKET_ODDS_CSV — optional; feeds feature_engineering + generate_predictions (mkt_* columns)
#   ODDS_CSV        — optional; feeds export_reports only (staking vs implied). Use both for different files.
#   If only MARKET_ODDS_CSV is set, export also uses it for stakes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then PY="python3"; fi

FEATURE_GLOB="${FEATURE_GLOB:-data/processed/*_valid.csv}"
FEATURE_OUT="${FEATURE_OUT:-data/processed/features.csv}"
BANKROLL="${BANKROLL:-1000}"

DAILY_ARGS=(--glob "$FEATURE_GLOB" --features-out "$FEATURE_OUT" --bankroll "$BANKROLL")
if [[ -n "${MARKET_ODDS_CSV:-}" && -f "${ROOT}/${MARKET_ODDS_CSV}" ]]; then
  DAILY_ARGS+=(--market-odds-csv "$MARKET_ODDS_CSV")
fi
if [[ -n "${ODDS_CSV:-}" && -f "${ROOT}/${ODDS_CSV}" ]]; then
  DAILY_ARGS+=(--export-odds-csv "$ODDS_CSV")
fi

"$PY" "${ROOT}/run_pipeline.py" daily "${DAILY_ARGS[@]}"
