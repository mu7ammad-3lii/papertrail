#!/usr/bin/env bash
# Autonomous post-close daily/weekly paper-trading research loop (virtual only).
#
# Runs: settle virtual ledger -> fixed-pool scan + 25 audited 1-day calls -> queue
# daily virtual trades -> weekly calls/cohort on week-end sessions -> resolve outcomes ->
# write deterministic daily/weekly Markdown/JSON/PDF reports.
#
# Scheduled Mon-Fri after the US close (see README "Paper-trading research loop").
# Output is appended to data/logs/paper_loop.log. Extra arguments pass through
# (e.g. --offline --db data/demo.sqlite for a scratch smoke test; the CLI refuses
# stub/offline runs against the live data/copilot.sqlite database).
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/logs
LOG=data/logs/paper_loop.log
{
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) paper loop start ==="
  .venv/bin/python -m copilot.predict.loop --mode run "$@" 2>&1
  rc=$?
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) paper loop exit=$rc ==="
  exit "$rc"
} | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
