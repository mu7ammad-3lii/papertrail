"""Market-data, technical, and risk summary schemas attached to an EvidencePacket.

The plan doc lists :class:`RiskReport` among Pydantic schemas; this module is the
concrete home for those models.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class TechnicalSummary(BaseModel):
    """Compact indicator snapshot for one timeframe (no raw price arrays)."""

    timeframe: Literal["daily", "weekly"]
    as_of_date: date
    close: float | None = None
    ema_9: float | None = None
    ema_20: float | None = None
    ema_50: float | None = None
    ema_200: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    bb_upper: float | None = None
    bb_mid: float | None = None
    bb_lower: float | None = None
    atr_14: float | None = None
    atr_pct: float | None = Field(default=None, description="ATR / close")
    swing_high: float | None = None
    swing_low: float | None = None
    trend: str | None = Field(default=None, description="up / down / mixed from EMA structure")
    notes: list[str] = Field(default_factory=list)


class TechnicalReport(BaseModel):
    ticker: str
    as_of_date: date
    daily: TechnicalSummary | None = None
    weekly: TechnicalSummary | None = None
    support: float | None = None
    resistance: float | None = None
    warnings: list[str] = Field(default_factory=list)


class RiskReport(BaseModel):
    ticker: str
    as_of_date: date
    price: float | None = None

    annualized_vol: float | None = None
    max_drawdown: float | None = None
    beta: float | None = None
    benchmark: str | None = None

    var_95_hist: float | None = Field(default=None, description="Positive loss fraction, 1-day 95%")
    var_99_hist: float | None = None
    var_95_param: float | None = None
    var_99_param: float | None = None

    atr_14: float | None = None
    stop_1_5x: float | None = Field(default=None, description="Long stop = price - 1.5 * ATR")
    stop_2x: float | None = None

    account_equity: float | None = None
    risk_budget: float | None = None
    risk_per_trade: float | None = None
    max_position_pct: float | None = None
    selected_stop: float | None = None
    stop_distance: float | None = None
    shares_by_risk: int | None = None
    shares_by_cap: int | None = None
    recommended_shares: int | None = None
    position_value: float | None = None
    position_pct: float | None = None
    risk_at_stop: float | None = None

    warnings: list[str] = Field(default_factory=list)
