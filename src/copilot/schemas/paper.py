"""Schemas for the autonomous paper-trading research loop (virtual ledger, no execution).

Everything in the ledger is append-only and deterministic:

* :class:`PoolScanRecord` — one pre-registered pool scan per session: the complete
  deterministic ranking, the top-N selected for audited LLM calls, and exclusion reasons.
* :class:`CallAttemptRecord` — one row per selected ticker (recorded, audit-rejected,
  contract-rejected, missing price, or error) so missing calls count as coverage misses
  instead of being silently backfilled.
* :class:`PaperOrder`, :class:`PaperFill`, :class:`PaperPosition`, :class:`PaperClose`,
  :class:`PaperSnapshot` — the virtual execution ledger. Orders are linked to
  ``prediction_id``; fills happen at the next session open with explicit slippage and
  commission; exits happen at the daily same-session close or the weekly fifth-session
  close. No broker or real order execution exists anywhere in this package.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Cohort = Literal["daily", "weekly"]
Side = Literal["long", "short"]
CallAttemptStatus = Literal[
    "recorded",
    "duplicate",
    "rejected_audit",
    "rejected_contract",
    "missing_price",
    "error",
    "skipped",
]


def _utcnow() -> datetime:
    return datetime.now(UTC)


class PoolScanRecord(BaseModel):
    """Frozen deterministic ranking of the pre-registered trading pool for one session."""

    scan_id: str
    as_of_session: date
    pool_name: str
    pool_size: int
    call_slots: int
    screened: int
    selected: list[str] = Field(default_factory=list)
    ranking: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)


class CallAttemptRecord(BaseModel):
    """Append-only outcome of one selected ticker's audited call attempt."""

    attempt_id: str
    as_of_session: date
    ticker: str
    series: str
    status: CallAttemptStatus
    prediction_id: str | None = None
    audit_passed: bool | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class PaperOrder(BaseModel):
    """Immutable virtual order intent created from one audited prediction."""

    order_id: str
    cohort: Cohort
    prediction_id: str
    ticker: str
    side: Side
    signal_session: date
    planned_entry_session: date
    planned_exit_session: date
    quantity: int
    ref_price: float
    reason: str = ""
    created_at: datetime = Field(default_factory=_utcnow)


class PaperOrderSkip(BaseModel):
    """Append-only reason a pending virtual order was never filled."""

    order_id: str
    reason: str
    recorded_at: datetime = Field(default_factory=_utcnow)


class PaperFill(BaseModel):
    """Virtual fill at a session open with slippage and commission included."""

    fill_id: str
    order_id: str
    cohort: Cohort
    prediction_id: str
    ticker: str
    side: Side
    session: date
    quantity: int
    price: float
    commission: float
    slippage_cost: float
    notional: float
    created_at: datetime = Field(default_factory=_utcnow)


class PaperPosition(BaseModel):
    """Immutable open-lot record written when a virtual fill occurs."""

    position_id: str
    order_id: str
    fill_id: str
    cohort: Cohort
    prediction_id: str
    ticker: str
    side: Side
    quantity: int
    entry_session: date
    entry_price: float
    entry_commission: float
    planned_exit_session: date
    opened_at: datetime = Field(default_factory=_utcnow)


class PaperClose(BaseModel):
    """Append-only virtual close of a position at the exit session close."""

    close_id: str
    position_id: str
    order_id: str
    prediction_id: str
    cohort: Cohort
    ticker: str
    side: Side
    quantity: int
    exit_session: date
    exit_price: float
    exit_commission: float
    exit_slippage_cost: float
    gross_pnl: float
    net_pnl: float
    return_pct: float
    created_at: datetime = Field(default_factory=_utcnow)


class PaperSnapshot(BaseModel):
    """End-of-session mark-to-market snapshot of one virtual cohort portfolio."""

    snapshot_id: str
    cohort: Cohort
    session: date
    cash: float
    positions_value: float
    nav: float
    gross_exposure: float
    net_exposure: float
    realized_pnl_cum: float
    unrealized_pnl: float
    drawdown: float
    costs_cum: float
    turnover_cum: float
    benchmark_close: float | None = None
    open_positions: int = 0
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)


__all__ = [
    "CallAttemptRecord",
    "CallAttemptStatus",
    "Cohort",
    "PaperClose",
    "PaperFill",
    "PaperOrder",
    "PaperOrderSkip",
    "PaperPosition",
    "PaperSnapshot",
    "PoolScanRecord",
    "Side",
]
