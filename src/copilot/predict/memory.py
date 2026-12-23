"""As-of-safe memory: what the model is allowed to remember at prediction time.

A memory digest is built from **prior resolved outcomes only**. A case is eligible only if
both the prediction's entry session and the outcome's exit session are strictly earlier than
the new prediction's ``as_of_session`` — so no outcome that was still open (or in the future)
can ever leak into a prompt. This is the look-ahead guard.

Resolved cases are materialized as immutable cards in the indexed ``memory_cases`` table
(derived from the append-only prediction/outcome/review logs) so retrieval reads one
as-of slice instead of re-scanning every raw table for each ticker.

The digest contains:

* series-wide reliability (hit rate, mean confidence, calibration gap, Brier skill, bins)
  plus the sample-size gate status from :mod:`copilot.predict.calibration`;
* ticker-specific stats and the most recent resolved cases with their deterministic
  post-mortem (failure mode, blamed claims, note);
* a deterministic ``guidance`` sentence the prompt instructs the model to respect.

The LLM may use this context to temper confidence. It may not copy past directions, and
memory never changes the frozen prediction record: only ``calibrated_confidence`` does that,
and only once the gate allows it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from copilot.config import BENCHMARK_TICKER, get_settings
from copilot.predict.attribution import (
    failure_mode_counts,
    memory_case_from_resolved,
    review_pending_outcomes,
)
from copilot.predict.calibration import (
    N_MEMORY_RETRIEVAL,
    reliability_report_rows,
)
from copilot.predict.contract import HORIZON_PRIMARY_DAYS, PRIMARY_SERIES
from copilot.schemas.predictions import FailureMode, MemoryCase
from copilot.storage import CopilotStore, DuplicateRecordError


def _failure_mode_order() -> tuple[str, ...]:
    return tuple(mode.value for mode in FailureMode)


#: How many resolved cases are included in the digest.
DEFAULT_MEMORY_CASES = 5


def _case_dict(case: MemoryCase) -> dict[str, Any]:
    return {
        "session": case.as_of_session.isoformat(),
        "exit_session": case.exit_session.isoformat(),
        "ticker": case.ticker,
        "call": case.direction,
        "confidence": round(float(case.confidence), 3),
        "realized": case.realized_label,
        "return_pct": round(case.return_frac * 100.0, 2),
        "deadband_pct": round(case.deadband * 100.0, 2),
        "hit": case.hit,
        "failure_mode": case.failure_mode,
        "blamed_claims": list(case.blamed_claims),
        "note": case.note,
    }


def _stats(cases: Sequence[MemoryCase]) -> dict[str, Any]:
    n = len(cases)
    if n == 0:
        return {
            "n": 0,
            "hit_rate": None,
            "mean_confidence": None,
            "calibration_gap": None,
        }
    hits = sum(1 for case in cases if case.hit) / n
    mean_conf = sum(float(case.confidence) for case in cases) / n
    return {
        "n": n,
        "hit_rate": round(hits, 4),
        "mean_confidence": round(mean_conf, 4),
        "calibration_gap": round(hits - mean_conf, 4),
    }


def _mode_counts(cases: Sequence[MemoryCase]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        counts[case.failure_mode] = counts.get(case.failure_mode, 0) + 1
    return {mode: counts[mode] for mode in _failure_mode_order() if mode in counts}


def sync_memory_cases(
    store: CopilotStore,
    *,
    series: str | None = None,
    horizon_days: int | None = None,
) -> int:
    """Materialize missing case cards from reviewed resolved outcomes. Idempotent.

    Only outcomes that already have a deterministic post-mortem are materialized: a
    benchmark-free fallback card could not later be replaced because ``memory_cases`` is
    append-only, and deferred historical reviews must not freeze future outcomes early.
    Stub/demo predictions never enter the case store. Returns the number of cases created.
    """
    existing = store.list_memory_case_keys()
    predictions = {p.prediction_id: p for p in store.list_predictions(series=series)}
    reviews = {
        (r.prediction_id, r.horizon_days): r
        for r in store.list_outcome_reviews(series=series)
    }
    created = 0
    for outcome in store.list_outcomes(horizon_days=horizon_days):
        key = (outcome.prediction_id, outcome.horizon_days)
        if key in existing:
            continue
        prediction = predictions.get(outcome.prediction_id)
        if prediction is None:
            continue
        if series is not None and prediction.series != series:
            continue
        if horizon_days is not None and outcome.horizon_days != horizon_days:
            continue
        if prediction.model_slug == "stub":
            continue
        review = reviews.get(key)
        if review is None:
            continue
        case = memory_case_from_resolved(prediction, outcome, review)
        try:
            store.save_memory_case(case)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            continue
        existing.add(key)
        created += 1
    return created


def _guidance(digest: dict[str, Any]) -> str:
    series_stats = digest["series_stats"]
    ticker_stats = digest["ticker_stats"]
    n = series_stats["n"]
    if n == 0:
        return (
            "No resolved history available yet. Do not claim memory or adjust confidence; "
            "prediction stands on the current evidence only."
        )
    if n < N_MEMORY_RETRIEVAL:
        return (
            f"Only {n} resolved series call(s) — below the {N_MEMORY_RETRIEVAL} needed to rely on "
            "memory. Treat this summary as background, do not copy past directions, and do not "
            "adjust confidence from it."
        )
    parts: list[str] = [
        f"Series track record: {series_stats['hit_rate']:.0%} hit rate vs "
        f"{series_stats['mean_confidence']:.0%} mean confidence over {n} resolved calls."
    ]
    gap = series_stats["calibration_gap"]
    if gap is not None and gap <= -0.05:
        parts.append(
            f"Confidence has run {abs(gap) * 100:.0f} pts hot: lower confidence for this call."
        )
    elif gap is not None and gap >= 0.05:
        parts.append("Confidence has run conservative; avoid inflating it on that basis alone.")
    if ticker_stats["n"] >= 10 and ticker_stats["hit_rate"] is not None:
        parts.append(
            f"On this ticker {ticker_stats['hit_rate']:.0%} of {ticker_stats['n']} calls were right "
            f"(mean confidence {ticker_stats['mean_confidence']:.0%})."
        )
    parts.append("Use memory to temper confidence only; never copy a past direction.")
    return " ".join(parts)


def build_memory_digest(
    store: CopilotStore,
    *,
    ticker: str | None,
    series: str = PRIMARY_SERIES,
    as_of_session: date,
    horizon_days: int = HORIZON_PRIMARY_DAYS,
    k: int = DEFAULT_MEMORY_CASES,
) -> dict[str, Any]:
    """Build the as-of-safe memory digest for one ticker/series/session.

    Reads one indexed slice from ``memory_cases``: same series and horizon, prediction
    entered strictly before ``as_of_session`` and outcome exited strictly before it. Stub
    calls are excluded. When ``ticker`` is ``None`` the digest is series-wide only.
    """
    cases = store.list_memory_cases(
        series=series,
        horizon_days=horizon_days,
        as_of_session=as_of_session,
    )
    report = reliability_report_rows(
        [(case.direction, case.confidence, case.realized_label) for case in cases]
    )
    wanted = ticker.upper() if ticker else None
    # With a ticker: recent cases and stats for that ticker. Without one (discovery scans are
    # cross-ticker): fall back to the series-wide recent cases and failure modes.
    focus = [case for case in cases if wanted is None or case.ticker.upper() == wanted]
    recent = focus[-k:] if k > 0 else []
    ticker_stats = _stats(focus)
    ticker_stats["failure_mode_counts"] = _mode_counts(focus)

    digest: dict[str, Any] = {
        "ticker": wanted,
        "series": series,
        "as_of_session": as_of_session.isoformat(),
        "horizon_days": horizon_days,
        "available": bool(cases),
        "n_resolved": report["n"],
        "status": report["status"],
        "status_note": report["status_note"],
        "next_threshold": report["next_threshold"],
        "series_stats": {
            "n": report["n"],
            "hit_rate": report["accuracy"],
            "mean_confidence": report["mean_confidence"],
            "calibration_gap": report["calibration_gap"],
            "brier": report["brier"],
            "brier_skill": report["brier_skill"],
            "ece": report["ece"],
            "bins": report["bins"],
            "failure_mode_counts": _mode_counts(cases),
        },
        "ticker_stats": ticker_stats,
        "recent_cases": [_case_dict(case) for case in recent],
    }
    digest["guidance"] = _guidance(digest)
    return digest


def memory_is_empty(digest: dict[str, Any] | None) -> bool:
    """True when the digest carries no resolved history worth injecting into a prompt."""
    return not digest or not digest.get("available")


def digest_for_new_prediction(
    store: CopilotStore,
    *,
    ticker: str,
    series: str,
    as_of_session: date,
    horizon_days: int = HORIZON_PRIMARY_DAYS,
) -> dict[str, Any]:
    """Convenience wrapper used by runners: digest + gate-checked calibration in one call."""
    digest = build_memory_digest(
        store,
        ticker=ticker,
        series=series,
        as_of_session=as_of_session,
        horizon_days=horizon_days,
    )
    return digest


def backfill(store: CopilotStore, *, benchmark_prices: pd.DataFrame | None = None) -> dict[str, Any]:
    """Create missing outcome reviews, materialize memory cases, then summarise the store."""
    cases_before = len(store.list_memory_case_keys())
    newly = review_pending_outcomes(store, benchmark_prices=benchmark_prices)
    sync_memory_cases(store)
    reviews = store.list_outcome_reviews()
    cases = store.list_memory_cases()
    return {
        "reviews_created": len(newly),
        "reviews_total": len(reviews),
        "memory_cases_created": len(cases) - cases_before,
        "memory_cases_total": len(cases),
        "failure_mode_counts": failure_mode_counts(reviews),
    }


def _benchmark_prices(settings: Any, *, offline: bool) -> pd.DataFrame | None:
    from copilot.ingest.market_data import CSVProvider, YFinanceProvider

    try:
        if offline:
            return CSVProvider(settings.fixtures_dir / "prices").get_prices(BENCHMARK_TICKER)
        return YFinanceProvider(settings=settings).get_prices(BENCHMARK_TICKER)
    except Exception:  # noqa: BLE001 — benchmark is optional context for post-mortems
        return None


def main(argv: Sequence[str] | None = None) -> int:
    """Maintenance CLI: backfill deterministic post-mortems and print a memory digest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backfill-reviews", action="store_true", help="review resolved outcomes")
    parser.add_argument("--show", default=None, help="print the weekly memory digest for a ticker")
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="digest as-of date")
    parser.add_argument("--offline", action="store_true", help="read fixture/cached prices only")
    parser.add_argument("--db", type=Path, default=None, help="SQLite path (default: settings)")
    args = parser.parse_args(argv)
    if not args.backfill_reviews and not args.show:
        parser.print_help()
        return 2
    settings = get_settings()
    store = CopilotStore(args.db or settings.db_path)
    if args.backfill_reviews:
        result = backfill(store, benchmark_prices=_benchmark_prices(settings, offline=args.offline))
        print(json.dumps(result, indent=2))
    if args.show:
        digest = build_memory_digest(
            store,
            ticker=args.show,
            series=PRIMARY_SERIES,
            as_of_session=args.as_of or datetime.now(UTC).date(),
        )
        print(json.dumps(digest, indent=2))
    return 0


__all__ = [
    "DEFAULT_MEMORY_CASES",
    "backfill",
    "build_memory_digest",
    "digest_for_new_prediction",
    "main",
    "memory_is_empty",
    "sync_memory_cases",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
