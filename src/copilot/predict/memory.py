"""As-of-safe memory: what the model is allowed to remember at prediction time.

A memory digest is built from **prior resolved outcomes only**. A case is eligible only if
both the prediction's entry session and the outcome's exit session are strictly earlier than
the new prediction's ``as_of_session`` — so no outcome that was still open (or in the future)
can ever leak into a prompt. This is the look-ahead guard.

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
from copilot.predict.attribution import classify_failure, failure_mode_counts, review_pending_outcomes
from copilot.predict.calibration import (
    N_MEMORY_RETRIEVAL,
    reliability_report,
    resolved_pairs,
)
from copilot.predict.contract import HORIZON_PRIMARY_DAYS, PRIMARY_SERIES
from copilot.schemas.predictions import FailureMode, Outcome, Prediction
from copilot.storage import CopilotStore


def _failure_mode_order() -> tuple[str, ...]:
    return tuple(mode.value for mode in FailureMode)

#: How many resolved cases are included in the digest.
DEFAULT_MEMORY_CASES = 5


def _case_dict(prediction: Prediction, outcome: Outcome, review: Any | None) -> dict[str, Any]:
    failure_mode = (
        review.failure_mode
        if review is not None
        else classify_failure(prediction, outcome).value
    )
    return {
        "session": prediction.as_of_session.isoformat(),
        "exit_session": outcome.exit_session.isoformat(),
        "ticker": prediction.ticker,
        "call": prediction.direction.value,
        "confidence": round(float(prediction.confidence), 3),
        "realized": outcome.label.value,
        "return_pct": round(outcome.return_frac * 100.0, 2),
        "deadband_pct": round(outcome.deadband * 100.0, 2),
        "hit": prediction.direction == outcome.label,
        "failure_mode": failure_mode,
        "blamed_claims": list(review.blamed_claims) if review is not None else [],
        "note": review.note if review is not None else "",
    }


def _stats(pairs: Sequence[tuple[Prediction, Outcome]]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {
            "n": 0,
            "hit_rate": None,
            "mean_confidence": None,
            "calibration_gap": None,
        }
    hits = sum(1 for p, o in pairs if p.direction == o.label) / n
    mean_conf = sum(float(p.confidence) for p, _ in pairs) / n
    return {
        "n": n,
        "hit_rate": round(hits, 4),
        "mean_confidence": round(mean_conf, 4),
        "calibration_gap": round(hits - mean_conf, 4),
    }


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

    Only resolved outcomes with ``exit_session < as_of_session`` are included. When
    ``ticker`` is ``None`` the digest is series-wide only.
    """
    predictions = store.list_predictions(series=series)
    outcomes = store.list_outcomes(horizon_days=horizon_days)
    reviews = {
        (r.prediction_id, r.horizon_days): r
        for r in store.list_outcome_reviews(series=series)
    }
    pairs = resolved_pairs(
        predictions,
        outcomes,
        series=series,
        horizon_days=horizon_days,
        as_of_session=as_of_session,
    )
    report = reliability_report(pairs)
    wanted = ticker.upper() if ticker else None
    pairs_sorted = sorted(pairs, key=lambda pair: (pair[1].exit_session, pair[0].prediction_id))

    def _mode_counts(subset: Sequence[tuple[Prediction, Outcome]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for p, o in subset:
            review = reviews.get((p.prediction_id, horizon_days))
            mode = review.failure_mode if review is not None else classify_failure(p, o).value
            counts[mode] = counts.get(mode, 0) + 1
        return {mode: counts[mode] for mode in _failure_mode_order() if mode in counts}

    # With a ticker: recent cases and stats for that ticker. Without one (discovery scans are
    # cross-ticker): fall back to the series-wide recent cases and failure modes.
    focus = (
        [pair for pair in pairs_sorted if pair[0].ticker.upper() == wanted]
        if wanted is not None
        else pairs_sorted
    )
    recent = focus[-k:] if k > 0 else []
    cases = [
        _case_dict(p, o, reviews.get((p.prediction_id, horizon_days))) for p, o in recent
    ]
    ticker_stats = _stats(focus)
    ticker_stats["failure_mode_counts"] = _mode_counts(focus)

    digest: dict[str, Any] = {
        "ticker": wanted,
        "series": series,
        "as_of_session": as_of_session.isoformat(),
        "horizon_days": horizon_days,
        "available": bool(pairs),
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
            "failure_mode_counts": _mode_counts(pairs_sorted),
        },
        "ticker_stats": ticker_stats,
        "recent_cases": cases,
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
    """Create missing outcome reviews, then summarise the memory store."""
    newly = review_pending_outcomes(store, benchmark_prices=benchmark_prices)
    reviews = store.list_outcome_reviews()
    return {
        "reviews_created": len(newly),
        "reviews_total": len(reviews),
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
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
