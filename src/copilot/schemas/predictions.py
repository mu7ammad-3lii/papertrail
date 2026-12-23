"""Prediction-log, outcome, and scorecard schemas (the news -> prediction -> eval loop)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Direction(StrEnum):
    UP = "up"
    FLAT = "flat"
    DOWN = "down"


class FailureMode(StrEnum):
    """Deterministic post-mortem label attached to every resolved outcome.

    ``NONE`` means the call matched the realised label. The other labels explain *how*
    a call missed, derived only from frozen records (direction, deadband, benchmark
    return, event trigger) so they are reproducible and auditable.
    """

    NONE = "none"
    OVERCONFIDENT_DIRECTION = "overconfident_direction"  # called up/down, realised flat
    MISSED_MOVE = "missed_move"  # called flat, realised a move beyond the deadband
    WRONG_DIRECTION = "wrong_direction"  # called up/down, realised the opposite move
    REGIME_SHIFT = "regime_shift"  # wrong direction while the benchmark made the same move
    EVENT_SHOCK = "event_shock"  # wrong direction on an event-triggered call


PredictionSeries = Literal["weekly_primary", "event", "discovery", "daily_primary"]


class Prediction(BaseModel):
    """Append-only research prediction record. Direction is a research label, never advice."""

    prediction_id: str
    ticker: str
    as_of_utc: datetime
    as_of_session: date = Field(description="Trading session whose close is the entry price")
    series: PredictionSeries = "weekly_primary"

    direction: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Deterministic recalibration of raw confidence from *prior resolved* outcomes only "
            "(as-of safe). None while the calibration gate has too few resolved calls."
        ),
    )
    deadband: float = Field(
        description="Flat threshold for the primary horizon as a return fraction, frozen at prediction time"
    )
    secondary_deadband: float | None = Field(
        default=None, description="Flat threshold for the secondary horizon, frozen at prediction time"
    )

    horizon_primary_days: int = 5
    horizon_secondary_days: int | None = 1

    #: News ids that triggered an event-series call (empty for weekly calls).
    trigger_news_ids: list[str] = Field(default_factory=list)

    rationale: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    payload_hash: str
    prompt_version: str = "v1"
    model_slug: str | None = None
    generation_id: str | None = None
    cost_usd: float | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class Outcome(BaseModel):
    prediction_id: str
    horizon_days: int
    entry_session: date
    exit_session: date
    entry_close: float
    exit_close: float
    return_frac: float = Field(description="Simple adjusted close-to-close return fraction")
    deadband: float
    label: Direction
    resolved_at: datetime = Field(default_factory=_utcnow)


class OutcomeReview(BaseModel):
    """Append-only deterministic post-mortem for one resolved ``(prediction, horizon)``.

    Answers "did it work, and if not, how did it fail?" without any LLM: the failure mode
    is derived from frozen prediction/outcome fields plus the benchmark return over the same
    window. ``blamed_claims`` lists the cited evidence ids (or trigger news ids) that were
    on the wrong side of the outcome.
    """

    prediction_id: str
    horizon_days: int
    ticker: str
    series: str
    as_of_session: date
    exit_session: date
    direction: str
    confidence: float
    realized_label: str
    return_frac: float
    deadband: float
    deadband_breach: bool
    hit: bool
    failure_mode: str
    benchmark_return: float | None = None
    excess_return: float | None = None
    blamed_claims: list[str] = Field(default_factory=list)
    note: str = ""
    reviewed_at: datetime = Field(default_factory=_utcnow)


#: Version stamped on persisted memory digest snapshots (``prediction_memory.schema_version``).
MEMORY_SCHEMA_VERSION = 1


class MemoryCase(BaseModel):
    """Frozen case-memory record derived from one resolved ``(prediction, outcome)``.

    Materialized from the append-only prediction/outcome/review tables so memory retrieval can
    use one indexed as-of SQL query instead of re-reading every raw table per ticker. Stub calls
    never enter the case store.
    """

    prediction_id: str
    horizon_days: int
    ticker: str
    series: str
    as_of_session: date
    entry_session: date
    exit_session: date
    direction: str
    confidence: float
    deadband: float
    realized_label: str
    return_frac: float
    benchmark_return: float | None = None
    excess_return: float | None = None
    deadband_breach: bool
    hit: bool
    failure_mode: str
    blamed_claims: list[str] = Field(default_factory=list)
    note: str = ""
    model_slug: str | None = None
    payload_hash: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class CalibrationBin(BaseModel):
    bin_low: float
    bin_high: float
    n: int
    mean_confidence: float | None = None
    accuracy: float | None = None


class Scorecard(BaseModel):
    series: str
    horizon_days: int

    n_predictions: int = 0
    n_resolved: int = 0
    coverage: float = 0.0

    accuracy: float | None = None
    signed_accuracy: float | None = Field(
        default=None,
        description=(
            "Accuracy on resolved calls whose realised label is directional (up/down); "
            "a flat prediction on those outcomes counts as a miss"
        ),
    )
    brier: float | None = Field(
        default=None,
        description=(
            "3-class Brier score of the implied forecast distribution (chosen class = confidence, "
            "remaining probability split equally between the other two classes). 0 best, 2 worst, 2/3 = uniform"
        ),
    )
    log_loss: float | None = Field(
        default=None,
        description="3-class log loss (natural log) of the same implied forecast distribution",
    )
    mean_confidence: float | None = None
    ci_low: float | None = Field(default=None, description="95% cluster-bootstrap CI lower bound on accuracy")
    ci_high: float | None = None
    n_dates: int = Field(
        default=0, description="Unique prediction dates (bootstrap clusters) among resolved calls"
    )

    brier_skill: float | None = Field(
        default=None,
        description="1 - brier / (2/3): skill over the uniform 3-class forecast; >0 beats uniform",
    )
    ece: float | None = Field(
        default=None, description="Expected calibration error over confidence bins (lower is better)"
    )
    calibration_status: str = Field(
        default="",
        description="Sample-size gate: insufficient | descriptive | retrieval | provisional | validated",
    )
    calibration_status_note: str = ""
    n_required_for_calibration: int = Field(
        default=200, description="Resolved calls needed before confidence may be recalibrated"
    )

    class_counts: dict[str, int] = Field(default_factory=dict, description="Realised outcome label counts")
    predicted_class_counts: dict[str, int] = Field(default_factory=dict)
    baselines: dict[str, float] = Field(default_factory=dict)
    calibration: list[CalibrationBin] = Field(default_factory=list)
    by_ticker: dict[str, float] = Field(default_factory=dict)
    note: str = ""
