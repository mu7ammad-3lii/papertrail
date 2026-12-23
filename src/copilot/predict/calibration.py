"""Sample-size gates, reliability reporting, and gated confidence recalibration.

The thresholds come from the binomial power calculation for detecting an edge over a 50%
base rate (one-sided alpha=0.05, 80% power)::

    n ~= (1.645 + 0.842)^2 * p(1-p) / (p - p0)^2

* 60% vs 50% (10 pts)  -> ~150 resolved calls
* 55% vs 50% (5 pts)   -> ~610 resolved calls
* 53% vs 50% (3 pts)   -> ~1,700 resolved calls

To stop the system from fitting noise, a single ladder gates every use of the past:

===========  ===========  =====================================================
resolved N   status       what is allowed
===========  ===========  =====================================================
< 30         insufficient journal only; do not display a win rate
30-99        descriptive  show the scorecard with a wide CI; no retrieval
100-199      retrieval    similar resolved cases may be shown to the model
200-499      provisional  shrinkage calibration of confidence is active
>= 500       validated    binned calibration; skill over base rate may be claimed
===========  ===========  =====================================================

Everything here is deterministic and as-of safe: callers only pass outcomes whose
``exit_session`` is strictly before the new prediction's ``as_of_session``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from copilot.predict.contract import HORIZON_PRIMARY_DAYS
from copilot.predict.scoring import calibration_bins
from copilot.schemas.predictions import Outcome, Prediction
from copilot.storage import CopilotStore

#: Below this many resolved calls a win rate is not displayed as evidence.
N_DISPLAY_FLOOR = 30
#: Resolved calls needed before past cases may be retrieved into a prompt.
N_MEMORY_RETRIEVAL = 100
#: Resolved calls needed before confidence may be recalibrated.
N_CALIBRATION_MIN = 200
#: Resolved calls needed before a skill claim over base rate is defensible (~5pt edge).
N_SKILL_CLAIM = 500

#: Uniform 3-class forecast Brier score: sum_k (1/3 - 1[k=y])^2 = 2/3.
UNIFORM_BRIER = 2.0 / 3.0

#: Threshold ladder in ascending order with the status *reached* at that count.
#: Below the first rung (``N_DISPLAY_FLOOR``) the status is ``insufficient``.
STATUS_LADDER: tuple[tuple[int, str], ...] = (
    (N_DISPLAY_FLOOR, "descriptive"),
    (N_MEMORY_RETRIEVAL, "retrieval"),
    (N_CALIBRATION_MIN, "provisional"),
    (N_SKILL_CLAIM, "validated"),
)

_STATUS_NOTES: dict[str, str] = {
    "insufficient": (
        "Journal only: {n} resolved call(s); {gap} more needed before a win rate is shown "
        "(display floor {floor})."
    ),
    "descriptive": (
        "Descriptive only ({n} resolved): win rate is shown with a wide CI; memory retrieval "
        "starts at {retrieval} and confidence calibration at {calibration}."
    ),
    "retrieval": (
        "Memory retrieval enabled ({n} resolved): similar resolved cases may be shown to the "
        "model; confidence is still not recalibrated (calibration at {calibration})."
    ),
    "provisional": (
        "Provisional ({n} resolved): shrinkage calibration is active; a skill claim over base "
        "rate still needs {skill} resolved calls."
    ),
    "validated": (
        "Validated sample size ({n} resolved): binned calibration is active; skill over base "
        "rate may be claimed with the reported confidence interval."
    ),
}


def calibration_status(n_resolved: int) -> str:
    """Return the sample-size gate status for ``n_resolved`` calls."""
    n = max(0, int(n_resolved))
    status = "insufficient"
    for threshold, name in STATUS_LADDER:
        if n >= threshold:
            status = name
    return status


def calibration_status_note(n_resolved: int) -> str:
    """Human-readable explanation of the current gate and what unlocks next."""
    n = max(0, int(n_resolved))
    status = calibration_status(n)
    next_threshold: int | None = None
    for threshold, _ in STATUS_LADDER:
        if n < threshold:
            next_threshold = threshold
            break
    gap = (next_threshold - n) if next_threshold is not None else 0
    template = _STATUS_NOTES[status]
    note = template.format(
        n=n,
        gap=max(gap, 0),
        floor=N_DISPLAY_FLOOR,
        retrieval=N_MEMORY_RETRIEVAL,
        calibration=N_CALIBRATION_MIN,
        skill=N_SKILL_CLAIM,
    )
    if gap > 0 and status != "insufficient":
        note = f"{note} Next gate in {gap} resolved call(s)."
    return note


def next_threshold(n_resolved: int) -> int | None:
    """Next sample-size threshold above ``n_resolved`` (or ``None`` when all are passed)."""
    n = max(0, int(n_resolved))
    for threshold, _ in STATUS_LADDER:
        if n < threshold:
            return threshold
    return None


def resolved_pairs(
    predictions: Sequence[Prediction],
    outcomes: Sequence[Outcome],
    *,
    series: str,
    horizon_days: int = HORIZON_PRIMARY_DAYS,
    as_of_session: date | None = None,
    include_stub: bool = False,
) -> list[tuple[Prediction, Outcome]]:
    """Pair predictions with their outcome for one slice.

    When ``as_of_session`` is given, only predictions entered *strictly before* that session
    whose outcomes resolved strictly before it are kept (no look-ahead into the future).
    Stub/demo calls are excluded by default so the track record only reflects real model
    output; pass ``include_stub=True`` for harness validation views.
    """
    outcome_map = {
        (o.prediction_id, o.horizon_days): o
        for o in outcomes
        if o.horizon_days == horizon_days
    }
    pairs: list[tuple[Prediction, Outcome]] = []
    for p in predictions:
        if p.series != series:
            continue
        if not include_stub and p.model_slug == "stub":
            continue
        o = outcome_map.get((p.prediction_id, horizon_days))
        if o is None:
            continue
        if as_of_session is not None:
            if p.as_of_session >= as_of_session:
                continue
            if o.exit_session >= as_of_session:
                continue
        pairs.append((p, o))
    return pairs


def _label_str(value: object) -> str:
    return str(value.value) if hasattr(value, "value") else str(value)


def reliability_report_rows(
    rows: Sequence[tuple[str, float, str]],
) -> dict[str, Any]:
    """Reliability summary from lightweight ``(direction, confidence, realized_label)`` rows."""
    from copilot.predict.scoring import brier_score  # local import avoids a cycle at import time

    n = len(rows)
    status = calibration_status(n)
    report: dict[str, Any] = {
        "n": n,
        "status": status,
        "status_note": calibration_status_note(n),
        "next_threshold": next_threshold(n),
        "n_required_for_calibration": N_CALIBRATION_MIN,
        "accuracy": None,
        "mean_confidence": None,
        "calibration_gap": None,
        "brier": None,
        "brier_uniform": UNIFORM_BRIER,
        "brier_skill": None,
        "ece": None,
        "bins": [],
    }
    if n == 0:
        return report

    hits = [1.0 if d == label else 0.0 for d, _, label in rows]
    confidences = [float(conf) for _, conf, _ in rows]
    accuracy = sum(hits) / n
    mean_confidence = sum(confidences) / n
    brier = sum(brier_score(d, conf, label) for d, conf, label in rows) / n
    bins = calibration_bins(confidences, hits)
    ece = sum((b.n / n) * abs((b.accuracy or 0.0) - (b.mean_confidence or 0.0)) for b in bins)

    report.update(
        {
            "accuracy": accuracy,
            "mean_confidence": mean_confidence,
            "calibration_gap": accuracy - mean_confidence,
            "brier": brier,
            "brier_skill": 1.0 - brier / UNIFORM_BRIER,
            "ece": ece,
            "bins": [b.model_dump(mode="json") for b in bins],
        }
    )
    return report


def reliability_report(pairs: Sequence[tuple[Prediction, Outcome]]) -> dict[str, Any]:
    """Reliability/calibration summary for one slice of resolved ``(prediction, outcome)`` pairs."""
    rows = [
        (_label_str(p.direction), float(p.confidence), _label_str(o.label)) for p, o in pairs
    ]
    return reliability_report_rows(rows)


def _binned_map(raw: float, bins: Sequence[Mapping[str, Any]]) -> float:
    """Piecewise-linear, monotone recalibration map fitted on resolved reliability bins."""
    import numpy as np

    points: list[tuple[float, float]] = []
    for b in bins:
        count = int(b.get("n") or 0)
        mc = b.get("mean_confidence")
        acc = b.get("accuracy")
        if count >= 10 and mc is not None and acc is not None:
            points.append((float(mc), float(acc)))
    if len(points) < 2:
        return raw
    points.sort(key=lambda pt: pt[0])
    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    if xs[0] > 0.05:
        xs.insert(0, 0.05)
        ys.insert(0, ys[0])
    if xs[-1] < 0.95:
        xs.append(0.95)
        ys.append(ys[-1])
    mapped = float(np.interp(raw, xs, ys))
    # Enforce monotonicity so higher raw confidence never maps to lower calibrated confidence.
    monotone: list[float] = []
    running = 0.0
    for y in ys:
        running = max(running, y)
        monotone.append(running)
    mapped = float(np.interp(raw, xs, monotone))
    return min(0.98, max(0.02, mapped))


def calibrated_confidence(raw_confidence: float, report: Mapping[str, Any]) -> float | None:
    """Recalibrate ``raw_confidence`` from *prior* resolved outcomes only.

    Returns ``None`` while the gate has fewer than :data:`N_CALIBRATION_MIN` resolved calls.
    Between 200 and 499 resolved calls, confidence is shrunk toward the empirical accuracy
    (weight ``n / 500``). At 500+ resolved calls a binned piecewise-linear map is applied.
    """
    n = int(report.get("n") or 0)
    if n < N_CALIBRATION_MIN:
        return None
    raw = min(1.0, max(0.0, float(raw_confidence)))
    accuracy = report.get("accuracy")
    if accuracy is None:
        return None
    if n < N_SKILL_CLAIM:
        weight = n / float(N_SKILL_CLAIM)
        shrunk = weight * raw + (1.0 - weight) * float(accuracy)
        return round(min(0.98, max(0.02, shrunk)), 4)
    bins = report.get("bins") or []
    return round(_binned_map(raw, bins), 4)


def calibrated_confidence_for(
    store: CopilotStore,
    *,
    series: str,
    raw_confidence: float,
    as_of_session: date,
    horizon_days: int = HORIZON_PRIMARY_DAYS,
) -> float | None:
    """Gate-checked recalibration using only outcomes known before ``as_of_session``."""
    pairs = resolved_pairs(
        store.list_predictions(series=series),
        store.list_outcomes(horizon_days=horizon_days),
        series=series,
        horizon_days=horizon_days,
        as_of_session=as_of_session,
    )
    return calibrated_confidence(raw_confidence, reliability_report(pairs))


__all__ = [
    "N_CALIBRATION_MIN",
    "N_DISPLAY_FLOOR",
    "N_MEMORY_RETRIEVAL",
    "N_SKILL_CLAIM",
    "STATUS_LADDER",
    "UNIFORM_BRIER",
    "calibrated_confidence",
    "calibrated_confidence_for",
    "calibration_status",
    "calibration_status_note",
    "next_threshold",
    "reliability_report",
    "reliability_report_rows",
    "resolved_pairs",
]
