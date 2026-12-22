"""Deterministic outcome post-mortems: did the call work, and if not, how did it fail?

No LLM is involved. Every :class:`~copilot.schemas.predictions.OutcomeReview` is derived
from frozen fields (direction, confidence, deadband, event triggers, cited evidence) plus
the benchmark return over the same entry -> exit window. The same inputs always produce the
same review, so the memory store is reproducible and auditable.

Failure modes (see :class:`~copilot.schemas.predictions.FailureMode`):

* ``none`` — the call matched the realised label.
* ``overconfident_direction`` — called up/down, realised flat inside the deadband.
* ``missed_move`` — called flat, realised a move beyond the deadband.
* ``wrong_direction`` — called up/down, realised the opposite move.
* ``regime_shift`` — wrong direction while the benchmark moved the same way and explains at
  least half of the realised move (market-wide move rather than a stock-specific miss).
* ``event_shock`` — wrong direction on an event-triggered call (trigger news ids blamed).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime

import pandas as pd

from copilot.schemas.predictions import Direction, FailureMode, Outcome, OutcomeReview, Prediction
from copilot.storage import CopilotStore, DuplicateRecordError

#: Benchmark move must be at least this fraction of the realised move to count as regime shift.
REGIME_SHIFT_EXPLAINED_FRACTION = 0.5
#: At most this many cited evidence ids are blamed on a stock-specific miss.
MAX_BLAMED_CLAIMS = 5


def benchmark_return_between(
    benchmark_prices: pd.DataFrame | None, entry_session: date, exit_session: date
) -> float | None:
    """Simple close-to-close benchmark return from ``entry_session`` to ``exit_session``.

    Returns ``None`` when the benchmark history is missing or either session is absent.
    """
    if benchmark_prices is None or len(benchmark_prices) == 0 or "close" not in benchmark_prices.columns:
        return None
    close = benchmark_prices["close"].astype(float).sort_index()
    try:
        entry = float(close.loc[pd.Timestamp(entry_session)])
        exit_ = float(close.loc[pd.Timestamp(exit_session)])
    except KeyError:
        return None
    if not (entry > 0.0 and exit_ > 0.0):
        return None
    return exit_ / entry - 1.0


def classify_failure(
    prediction: Prediction,
    outcome: Outcome,
    *,
    benchmark_return: float | None = None,
) -> FailureMode:
    """Map a resolved prediction + outcome to exactly one deterministic failure mode."""
    if prediction.direction == outcome.label:
        return FailureMode.NONE
    if outcome.label == Direction.FLAT:
        return FailureMode.OVERCONFIDENT_DIRECTION
    if prediction.direction == Direction.FLAT:
        return FailureMode.MISSED_MOVE
    if prediction.trigger_news_ids:
        return FailureMode.EVENT_SHOCK
    if (
        benchmark_return is not None
        and outcome.return_frac != 0.0
        and benchmark_return * outcome.return_frac > 0.0
        and abs(benchmark_return) >= REGIME_SHIFT_EXPLAINED_FRACTION * abs(outcome.return_frac)
    ):
        return FailureMode.REGIME_SHIFT
    return FailureMode.WRONG_DIRECTION


def _blamed_claims(prediction: Prediction, failure_mode: FailureMode) -> list[str]:
    if failure_mode in (FailureMode.NONE, FailureMode.REGIME_SHIFT):
        return []
    if failure_mode == FailureMode.EVENT_SHOCK:
        return list(dict.fromkeys(prediction.trigger_news_ids))[:MAX_BLAMED_CLAIMS]
    return list(dict.fromkeys(prediction.evidence_ids))[:MAX_BLAMED_CLAIMS]


def _note(
    prediction: Prediction,
    outcome: Outcome,
    failure_mode: FailureMode,
    benchmark_return: float | None,
) -> str:
    called = prediction.direction.value
    realised = outcome.label.value
    pct = f"{outcome.return_frac * 100:+.2f}%"
    band = f"{outcome.deadband * 100:.2f}%"
    bench = (
        f"; benchmark {benchmark_return * 100:+.2f}%" if benchmark_return is not None else ""
    )
    if failure_mode == FailureMode.NONE:
        return f"Hit: called {called} with {prediction.confidence:.0%} confidence; realised {realised} ({pct}){bench}."
    if failure_mode == FailureMode.OVERCONFIDENT_DIRECTION:
        return (
            f"Miss: called {called} with {prediction.confidence:.0%} confidence, but realised flat "
            f"({pct}) stayed inside the ±{band} deadband{bench}."
        )
    if failure_mode == FailureMode.MISSED_MOVE:
        return (
            f"Miss: called flat, but realised {realised} ({pct}) moved beyond the ±{band} deadband{bench}."
        )
    if failure_mode == FailureMode.REGIME_SHIFT:
        return (
            f"Miss: called {called}, realised {realised} ({pct}); the benchmark moved the same way{bench}."
        )
    if failure_mode == FailureMode.EVENT_SHOCK:
        return (
            f"Miss: called {called} on event trigger(s) {', '.join(prediction.trigger_news_ids[:3])}; "
            f"realised {realised} ({pct}){bench}."
        )
    return f"Miss: called {called} with {prediction.confidence:.0%} confidence; realised {realised} ({pct}){bench}."


def review_outcome(
    prediction: Prediction,
    outcome: Outcome,
    *,
    benchmark_prices: pd.DataFrame | None = None,
    reviewed_at: datetime | None = None,
) -> OutcomeReview:
    """Build the deterministic post-mortem for one resolved prediction/outcome pair."""
    benchmark_return = benchmark_return_between(
        benchmark_prices, outcome.entry_session, outcome.exit_session
    )
    failure_mode = classify_failure(prediction, outcome, benchmark_return=benchmark_return)
    hit = prediction.direction == outcome.label
    return OutcomeReview(
        prediction_id=prediction.prediction_id,
        horizon_days=outcome.horizon_days,
        ticker=prediction.ticker,
        series=prediction.series,
        as_of_session=outcome.entry_session,
        exit_session=outcome.exit_session,
        direction=prediction.direction.value,
        confidence=prediction.confidence,
        realized_label=outcome.label.value,
        return_frac=outcome.return_frac,
        deadband=outcome.deadband,
        deadband_breach=outcome.label != Direction.FLAT,
        hit=hit,
        failure_mode=failure_mode.value,
        benchmark_return=benchmark_return,
        excess_return=(
            outcome.return_frac - benchmark_return if benchmark_return is not None else None
        ),
        blamed_claims=_blamed_claims(prediction, failure_mode),
        note=_note(prediction, outcome, failure_mode, benchmark_return),
        reviewed_at=reviewed_at or datetime.now(UTC),
    )


def review_pending_outcomes(
    store: CopilotStore,
    *,
    benchmark_prices: pd.DataFrame | None = None,
    reviewed_at: datetime | None = None,
    as_of_session: date | None = None,
) -> list[OutcomeReview]:
    """Create post-mortems for every resolved outcome that does not have one yet. Idempotent.

    When ``as_of_session`` is provided only outcomes whose ``exit_session`` is on/before it
    are reviewed, keeping historical research replays free of look-ahead.
    """
    existing = {(r.prediction_id, r.horizon_days) for r in store.list_outcome_reviews()}
    predictions = {p.prediction_id: p for p in store.list_predictions()}
    newly: list[OutcomeReview] = []
    for outcome in store.list_outcomes():
        if as_of_session is not None and outcome.exit_session > as_of_session:
            continue
        key = (outcome.prediction_id, outcome.horizon_days)
        if key in existing:
            continue
        prediction = predictions.get(outcome.prediction_id)
        if prediction is None:
            continue
        review = review_outcome(
            prediction,
            outcome,
            benchmark_prices=benchmark_prices,
            reviewed_at=reviewed_at,
        )
        try:
            store.save_outcome_review(review)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            continue
        existing.add(key)
        newly.append(review)
    return newly


def failure_mode_counts(reviews: Sequence[OutcomeReview]) -> dict[str, int]:
    """Count reviews by failure mode, in stable enum order, omitting zero counts."""
    counts: dict[str, int] = {}
    for mode in FailureMode:
        n = sum(1 for r in reviews if r.failure_mode == mode.value)
        if n:
            counts[mode.value] = n
    return counts


__all__ = [
    "MAX_BLAMED_CLAIMS",
    "REGIME_SHIFT_EXPLAINED_FRACTION",
    "benchmark_return_between",
    "classify_failure",
    "failure_mode_counts",
    "review_outcome",
    "review_pending_outcomes",
]
