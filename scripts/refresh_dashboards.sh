#!/usr/bin/env bash
# Update the JSON files used by the local web UI (football corners + NBA scores).
# Needs network. The FastAPI server does not need restarting — it reads files on each request.
#
# Typical schedule: run once per day (morning or before you bet).
#
#   Cron example (03:10 daily, project venv):
#     10 3 * * * /home/you/projects/stealth_prediction/scripts/refresh_dashboards.sh >>/tmp/refresh_dashboards.log 2>&1
#
# Optional:
#   NBA_FULL=1 — also run nba.ingest + nba.train (slow ~1–2 min + 30 team API calls).
#                Use a few times per week so rolling stats stay current; not required every day.
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${ROOT}/.venv/bin/python"
if [[ ! -x "$PY" ]]; then PY="python3"; fi

echo "[refresh_dashboards] $(date -Iseconds) football predict_upcoming…"
"$PY" "${ROOT}/predict_upcoming.py"

if [[ "${NBA_FULL:-}" == "1" ]]; then
  echo "[refresh_dashboards] NBA ingest + train…"
  "$PY" -m nba.ingest
  "$PY" -m nba.train
fi

echo "[refresh_dashboards] NBA predict…"
"$PY" -m nba.predict

echo "[refresh_dashboards] done. Open http://127.0.0.1:8765/ and /nba"
