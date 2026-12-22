#!/usr/bin/env bash
# Daily outcome resolver for the live prediction log.
#
# Runs ``resolve_pending`` (which also writes deterministic post-mortems via
# ``review_pending_outcomes``) and prints the refreshed scorecards. Safe to run
# repeatedly: already-resolved predictions are skipped, and horizons whose
# exit session has no price bar yet are retried on the next run.
#
# Scheduled Mon-Fri after the US close via Windows Task Scheduler
# (see README "Prediction loop"). Output is appended to data/logs/resolver.log.
# Extra arguments are passed through, e.g. ``--offline`` or ``--db PATH``.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/logs
LOG=data/logs/resolver.log
{
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) resolve start ==="
  .venv/bin/python -m copilot.predict.runner --mode resolve "$@" 2>&1
  rc=$?
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) resolve exit=$rc ==="
} | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
