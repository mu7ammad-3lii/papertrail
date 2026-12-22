"""Scorecard computation for recorded predictions: accuracy, Brier, log loss, calibration, baselines, CIs.

Everything here is deterministic (fixed bootstrap seed) and works on the *frozen* records:
the deadband stored in each Outcome/prediction is used, never recomputed.

Metrics for an outcome label ``y`` in ``{up, flat, down}`` and a prediction
``(direction d, confidence c)``:

* **Forecast distribution** ``p``: ``p[d] = c`` and the remaining ``1 - c`` is split equally
  between the two other classes. This is the minimal proper distribution implied by a
  single-class confidence call; it is used for the 3-class Brier score and log loss.
* **accuracy** — fraction of resolved calls where ``d == y``.
* **signed_accuracy** — accuracy restricted to outcomes whose realised label is directional
  (``up``/``down``). A ``flat`` prediction on a directional outcome counts as a miss.
* **brier** — mean of ``sum_k (p_k - 1[y == k])^2`` over the three classes. 0 is perfect,
  2 is worst, a uniform forecast scores 2/3.
* **log_loss** — mean of ``-ln(clip(p[y], 1e-6, 1))``. A uniform forecast scores ln(3).
* **95% CI** — date-clustered bootstrap: prediction dates are the clusters (the 10 names on
  one date are correlated), resampled with replacement ``bootstrap_resamples`` times; the
  interval is the percentile interval of the replicate accuracies. With fewer than two
  distinct dates no interval is reported.
* **baselines** on the identical resolved sample: ``always_up``, ``always_down``,
  ``always_flat``, ``momentum_20d`` (sign of the trailing 20-session return measured at the
  entry session, classified with the same frozen deadband; only when prices are supplied),
  and ``class_prior_random`` (expected accuracy ``sum_c freq(c)^2`` of a random draw from the
  sample's realised class distribution — an in-sample descriptive reference).

A scorecard validates the *harness*, not alpha: with 10 names ~43 primary calls/month means
months of data are needed before any accuracy claim is statistically meaningful.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from copilot.predict.contract import (
    DAILY_SERIES,
    DISCOVERY_SERIES,
    EVENT_SERIES,
    HORIZON_DAILY_DAYS,
    HORIZON_PRIMARY_DAYS,
    HORIZON_SECONDARY_DAYS,
    PRIMARY_SERIES,
    RESEARCH_ONLY_DISCLAIMER,
    classify_return,
)
from copilot.schemas.predictions import CalibrationBin, Direction, Outcome, Prediction, Scorecard

BOOTSTRAP_SEED = 20260101
BOOTSTRAP_RESAMPLES = 2000
DEFAULT_CONFIDENCE_LEVEL = 0.95
CALIBRATION_BINS = 5
LOG_LOSS_EPS = 1e-6
MOMENTUM_LOOKBACK = 20
MIN_BOOTSTRAP_CLUSTERS = 2

_CLASSES: tuple[Direction, ...] = (Direction.UP, Direction.FLAT, Direction.DOWN)


# --------------------------------------------------------------------------- #
# Proper scoring rules for a single call
# --------------------------------------------------------------------------- #
def implied_distribution(direction: Direction | str, confidence: float) -> dict[Direction, float]:
    """Chosen class gets ``confidence``; the remaining probability is split equally."""
    chosen = Direction(direction)
    c = float(min(1.0, max(0.0, confidence)))
    other = (1.0 - c) / 2.0
    return {k: (c if k == chosen else other) for k in _CLASSES}


def brier_score(direction: Direction | str, confidence: float, actual: Direction | str) -> float:
    """3-class Brier score for one call (0 best, 2 worst, 2/3 = uniform forecast)."""
    probs = implied_distribution(direction, confidence)
    y = Direction(actual)
    return float(sum((probs[k] - (1.0 if k == y else 0.0)) ** 2 for k in _CLASSES))


def log_loss_score(direction: Direction | str, confidence: float, actual: Direction | str) -> float:
    """3-class log loss (natural log) for one call; a uniform forecast scores ln(3)."""
    probs = implied_distribution(direction, confidence)
    p_true = min(1.0, max(LOG_LOSS_EPS, probs[Direction(actual)]))
    return float(-math.log(p_true))


# --------------------------------------------------------------------------- #
# Confidence interval (clustered bootstrap by prediction date)
# --------------------------------------------------------------------------- #
def cluster_bootstrap_ci(
    observations: Sequence[tuple[object, float]],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap CI for a mean, resampling *clusters* (prediction dates).

    ``observations`` is a sequence of ``(cluster_key, value)`` pairs. Returns
    ``(low, high)`` or ``(None, None)`` when fewer than two clusters exist.
    """
    clusters: dict[object, list[float]] = {}
    for key, value in observations:
        clusters.setdefault(key, []).append(float(value))
    if len(clusters) < MIN_BOOTSTRAP_CLUSTERS:
        return None, None

    keys = list(clusters)
    sums = np.array([sum(clusters[k]) for k in keys], dtype=float)
    counts = np.array([len(clusters[k]) for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    n = len(keys)
    draws = rng.integers(0, n, size=(resamples, n))
    replicate_acc = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(replicate_acc, [alpha, 1.0 - alpha])
    return float(low), float(high)


def calibration_bins(
    confidences: Sequence[float], hits: Sequence[float], *, n_bins: int = CALIBRATION_BINS
) -> list[CalibrationBin]:
    """Reliability bins over confidence: ``[low, high)`` except the last bin, which is closed.

    Only non-empty bins are returned, in ascending order.
    """
    if len(confidences) != len(hits):
        raise ValueError("confidences and hits must have the same length")
    edges = [i / n_bins for i in range(n_bins + 1)]
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for conf, hit in zip(confidences, hits, strict=True):
        c = float(conf)
        idx = int(c * n_bins)
        idx = min(max(idx, 0), n_bins - 1)  # confidence == 1.0 falls into the last bin
        buckets[idx].append((c, float(hit)))
    out: list[CalibrationBin] = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        out.append(
            CalibrationBin(
                bin_low=edges[i],
                bin_high=edges[i + 1],
                n=len(bucket),
                mean_confidence=float(np.mean([b[0] for b in bucket])),
                accuracy=float(np.mean([b[1] for b in bucket])),
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def momentum_baseline_label(
    prices: pd.DataFrame | None,
    as_of_session: object,
    deadband: float,
    *,
    lookback: int = MOMENTUM_LOOKBACK,
) -> Direction | None:
    """Classify the trailing ``lookback``-session return at ``as_of_session`` with ``deadband``.

    Uses only closes dated ``<= as_of_session``. Returns ``None`` when there is not enough
    history (fewer than ``lookback`` earlier sessions) or prices are missing.
    """
    if prices is None or len(prices) == 0 or "close" not in prices.columns:
        return None
    close = prices["close"].astype(float).sort_index()
    close = close.loc[close.index <= pd.Timestamp(str(as_of_session))]
    if len(close) == 0:
        return None
    pos = len(close) - 1
    if pos < lookback:
        return None
    entry = float(close.iloc[pos])
    base = float(close.iloc[pos - lookback])
    if not (math.isfinite(entry) and math.isfinite(base)) or base <= 0.0:
        return None
    return classify_return(entry / base - 1.0, deadband)


# --------------------------------------------------------------------------- #
# Scorecard
# --------------------------------------------------------------------------- #
def _empty_scorecard(series: str, horizon_days: int, n_predictions: int, reason: str) -> Scorecard:
    from copilot.predict.calibration import (
        N_CALIBRATION_MIN,
        calibration_status,
        calibration_status_note,
    )

    return Scorecard(
        series=series,
        horizon_days=horizon_days,
        n_predictions=n_predictions,
        n_resolved=0,
        coverage=0.0,
        calibration_status=calibration_status(0),
        calibration_status_note=calibration_status_note(0),
        n_required_for_calibration=N_CALIBRATION_MIN,
        note=f"{reason} {RESEARCH_ONLY_DISCLAIMER}",
    )


def compute_scorecard(
    predictions: Sequence[Prediction],
    outcomes: Sequence[Outcome],
    *,
    series: str,
    horizon_days: int,
    prices_by_ticker: Mapping[str, pd.DataFrame] | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    momentum_lookback: int = MOMENTUM_LOOKBACK,
) -> Scorecard:
    """Build the scorecard for one ``(series, horizon_days)`` slice.

    ``prices_by_ticker`` (optional) enables the ``momentum_20d`` baseline; omit it to leave
    that baseline out. All other baselines only need the resolved records.
    """
    series_preds = [p for p in predictions if p.series == series]
    n_predictions = len(series_preds)
    outcome_map = {(o.prediction_id, o.horizon_days): o for o in outcomes if o.horizon_days == horizon_days}
    resolved: list[tuple[Prediction, Outcome]] = []
    for p in series_preds:
        matched = outcome_map.get((p.prediction_id, horizon_days))
        if matched is not None:
            resolved.append((p, matched))
    n_resolved = len(resolved)
    if n_resolved == 0:
        reason = (
            "No predictions recorded for this slice yet."
            if n_predictions == 0
            else "No resolved outcomes for this slice yet (horizon still open or not yet resolved)."
        )
        return _empty_scorecard(series, horizon_days, n_predictions, reason)

    hits = [1.0 if p.direction == o.label else 0.0 for p, o in resolved]
    confidences = [float(p.confidence) for p, _ in resolved]
    accuracy = float(np.mean(hits))
    mean_confidence = float(np.mean(confidences))
    brier = float(np.mean([brier_score(p.direction, p.confidence, o.label) for p, o in resolved]))
    log_loss = float(np.mean([log_loss_score(p.direction, p.confidence, o.label) for p, o in resolved]))

    directional = [
        (p, o, hit) for (p, o), hit in zip(resolved, hits, strict=True) if o.label != Direction.FLAT
    ]
    signed_accuracy = float(np.mean([hit for _, _, hit in directional])) if directional else None

    ci_low, ci_high = cluster_bootstrap_ci(
        [(p.as_of_session, hit) for (p, _), hit in zip(resolved, hits, strict=True)],
        resamples=bootstrap_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
    n_dates = len({p.as_of_session for p, _ in resolved})

    class_counts = {c.value: sum(1 for _, o in resolved if o.label == c) for c in _CLASSES}
    predicted_class_counts = {c.value: sum(1 for p, _ in resolved if p.direction == c) for c in _CLASSES}

    baselines: dict[str, float] = {
        "always_up": float(np.mean([1.0 if o.label == Direction.UP else 0.0 for _, o in resolved])),
        "always_down": float(np.mean([1.0 if o.label == Direction.DOWN else 0.0 for _, o in resolved])),
        "always_flat": float(np.mean([1.0 if o.label == Direction.FLAT else 0.0 for _, o in resolved])),
    }
    if prices_by_ticker is not None:
        momentum_hits: list[float] = []
        for p, o in resolved:
            implied = momentum_baseline_label(
                prices_by_ticker.get(p.ticker.upper()),
                p.as_of_session,
                o.deadband,
                lookback=momentum_lookback,
            )
            if implied is not None:
                momentum_hits.append(1.0 if implied == o.label else 0.0)
        if momentum_hits:
            baselines["momentum_20d"] = float(np.mean(momentum_hits))
    baselines["class_prior_random"] = float(sum((n / n_resolved) ** 2 for n in class_counts.values()))

    by_ticker: dict[str, float] = {}
    for ticker in sorted({p.ticker for p, _ in resolved}):
        ticker_hits = [hit for (p, _), hit in zip(resolved, hits, strict=True) if p.ticker == ticker]
        by_ticker[ticker] = float(np.mean(ticker_hits))

    from copilot.predict.calibration import (
        N_CALIBRATION_MIN,
        UNIFORM_BRIER,
        calibration_status,
        calibration_status_note,
    )

    bins = calibration_bins(confidences, hits)
    ece = float(
        sum((b.n / n_resolved) * abs((b.accuracy or 0.0) - (b.mean_confidence or 0.0)) for b in bins)
    )
    brier_skill = float(1.0 - brier / UNIFORM_BRIER)

    note = (
        f"Harness validation only. {RESEARCH_ONLY_DISCLAIMER} "
        f"N={n_resolved} resolved of {n_predictions} recorded; 95% CI is a date-clustered bootstrap "
        f"over {n_dates} unique prediction date(s). With ~43 primary calls per month, months of data "
        f"are needed before any accuracy claim is statistically meaningful."
    )
    return Scorecard(
        series=series,
        horizon_days=horizon_days,
        n_predictions=n_predictions,
        n_resolved=n_resolved,
        coverage=float(n_resolved / n_predictions) if n_predictions else 0.0,
        accuracy=accuracy,
        signed_accuracy=signed_accuracy,
        brier=brier,
        log_loss=log_loss,
        mean_confidence=mean_confidence,
        ci_low=ci_low,
        ci_high=ci_high,
        n_dates=n_dates,
        class_counts=class_counts,
        predicted_class_counts=predicted_class_counts,
        baselines=baselines,
        calibration=bins,
        by_ticker=by_ticker,
        note=note,
        brier_skill=brier_skill,
        ece=ece,
        calibration_status=calibration_status(n_resolved),
        calibration_status_note=calibration_status_note(n_resolved),
        n_required_for_calibration=N_CALIBRATION_MIN,
    )


def scorecards(
    predictions: Sequence[Prediction],
    outcomes: Sequence[Outcome],
    *,
    prices_by_ticker: Mapping[str, pd.DataFrame] | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[Scorecard]:
    """All six reportable slices: primary 5d/1d, event 5d/1d, discovery 5d, daily 1d.

    Discovery calls are only scored at the primary 5-trading-day horizon and the autonomous
    daily loop series at 1 trading day; when ``prices_by_ticker`` is supplied the
    ``momentum_20d`` baseline is computed for every slice on the identical resolved sample.
    """
    slices = (
        (PRIMARY_SERIES, HORIZON_PRIMARY_DAYS),
        (PRIMARY_SERIES, HORIZON_SECONDARY_DAYS),
        (EVENT_SERIES, HORIZON_PRIMARY_DAYS),
        (EVENT_SERIES, HORIZON_SECONDARY_DAYS),
        (DISCOVERY_SERIES, HORIZON_PRIMARY_DAYS),
        (DAILY_SERIES, HORIZON_DAILY_DAYS),
    )
    return [
        compute_scorecard(
            predictions,
            outcomes,
            series=series,
            horizon_days=horizon_days,
            prices_by_ticker=prices_by_ticker,
            bootstrap_resamples=bootstrap_resamples,
            seed=seed,
        )
        for series, horizon_days in slices
    ]


def _fmt_opt(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def format_scorecard(sc: Scorecard) -> str:
    """Compact multi-line text rendering of a scorecard (CLI / Streamlit)."""
    lines: list[str] = []
    head = f"{sc.series} | horizon {sc.horizon_days}d | resolved {sc.n_resolved}/{sc.n_predictions} (coverage {sc.coverage:.1%})"
    lines.append(head)
    if sc.n_resolved == 0:
        lines.append(f"  {sc.note}")
        return "\n".join(lines)
    ci = (
        f"[{_fmt_opt(sc.ci_low)}, {_fmt_opt(sc.ci_high)}]"
        if sc.ci_low is not None and sc.ci_high is not None
        else "n/a (<2 date clusters)"
    )
    lines.append(
        f"  accuracy {_fmt_opt(sc.accuracy)} | signed {_fmt_opt(sc.signed_accuracy)} | "
        f"brier {_fmt_opt(sc.brier)} | brier_skill {_fmt_opt(sc.brier_skill)} | "
        f"ece {_fmt_opt(sc.ece)} | logloss {_fmt_opt(sc.log_loss)} | "
        f"mean_conf {_fmt_opt(sc.mean_confidence)} | 95% CI {ci} (clusters={sc.n_dates})"
    )
    if sc.calibration_status:
        lines.append(f"  gate: {sc.calibration_status} — {sc.calibration_status_note}")
    if sc.class_counts:
        actual = " ".join(f"{k}={v}" for k, v in sc.class_counts.items())
        called = " ".join(f"{k}={v}" for k, v in sc.predicted_class_counts.items())
        lines.append(f"  realised: {actual} | predicted: {called}")
    if sc.baselines:
        base = " ".join(f"{k}={v:.3f}" for k, v in sc.baselines.items())
        lines.append(f"  baselines: {base}")
    if sc.calibration:
        bins = " | ".join(
            f"{b.bin_low:.1f}-{b.bin_high:.1f}: n={b.n} conf={_fmt_opt(b.mean_confidence, '.2f')} "
            f"acc={_fmt_opt(b.accuracy, '.2f')}"
            for b in sc.calibration
        )
        lines.append(f"  calibration: {bins}")
    lines.append(f"  note: {sc.note}")
    return "\n".join(lines)


def format_scorecards(cards: Sequence[Scorecard]) -> str:
    return "\n".join(format_scorecard(c) for c in cards)


__all__ = [
    "BOOTSTRAP_RESAMPLES",
    "BOOTSTRAP_SEED",
    "CALIBRATION_BINS",
    "DEFAULT_CONFIDENCE_LEVEL",
    "MOMENTUM_LOOKBACK",
    "brier_score",
    "calibration_bins",
    "cluster_bootstrap_ci",
    "compute_scorecard",
    "format_scorecard",
    "format_scorecards",
    "implied_distribution",
    "log_loss_score",
    "momentum_baseline_label",
    "scorecards",
]
