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


PredictionSeries = Literal["weekly_primary", "event", "discovery"]


class Prediction(BaseModel):
    """Append-only research prediction record. Direction is a research label, never advice."""

    prediction_id: str
    ticker: str
    as_of_utc: datetime
    as_of_session: date = Field(description="Trading session whose close is the entry price")
    series: PredictionSeries = "weekly_primary"

    direction: Direction
    confidence: float = Field(ge=0.0, le=1.0)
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

    class_counts: dict[str, int] = Field(default_factory=dict, description="Realised outcome label counts")
    predicted_class_counts: dict[str, int] = Field(default_factory=dict)
    baselines: dict[str, float] = Field(default_factory=dict)
    calibration: list[CalibrationBin] = Field(default_factory=list)
    by_ticker: dict[str, float] = Field(default_factory=dict)
    note: str = ""
