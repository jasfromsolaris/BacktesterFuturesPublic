#!/usr/bin/env bash
# Run BananaAlgo Backtester as a production application
# Usage: ./run_production.sh  or  bash run_production.sh

set -e
cd "$(dirname "$0")"

# Production defaults (override with env vars)
export ENVIRONMENT="${ENVIRONMENT:-production}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
# Use 1 worker: app relies on in-memory state (progress, last backtest) shared per process
export WORKERS="${WORKERS:-1}"
# Supabase configuration
export SUPABASE_URL="${SUPABASE_URL:-https://gvxjvbxrblhmheewweqk.supabase.co}"
export SUPABASE_ANON_KEY="${SUPABASE_ANON_KEY:-sb_publishable_MGAChMAH7l_2zC-XsYHnuA_2lUXgBhO}"

echo "Starting production server on ${HOST}:${PORT}"
exec gunicorn app:app \
  --workers "${WORKERS}" \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind "${HOST}:${PORT}" \
  --timeout 300 \
  --graceful-timeout 30 \
  --access-logfile - \
  --error-logfile -
