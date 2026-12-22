"""Prediction contract: horizons, frozen volatility-scaled deadbands, label rules, resolution.

The contract is fixed *before* any prediction is recorded (pre-registration):

* **Primary series** ``weekly_primary`` — one call per watchlist name per week after the
  fixed-cadence close (Friday session), primary horizon = 5 trading sessions. The same
  call is also scored at 1 trading session as a diagnostic (secondary horizon).
* **Event series** ``event`` — an extra call when a high-materiality disclosure lands
  (8-K items such as 2.02 results, 1.01, 2.01, 5.02, ...). Scored at the same horizons,
  tagged ``series="event"`` and kept out of the primary series.
* **Discovery series** ``discovery`` — one call per grounded exploratory trade idea from a
  discovery scan (``agents/explorer.py``). Scored at **5 trading days only** (no secondary
  horizon), kept separate from weekly/event calls, and compared with the ``momentum_20d``
  baseline on the scorecard.
* **Daily series** ``daily_primary`` — the autonomous paper-trading loop's fixed-pool call
  for one session: one call per selected ticker at the session close, **1 trading day**
  primary horizon and no secondary horizon, kept separate from the weekly/event/discovery
  series. Virtual fills/exits live in the paper ledger, not in this outcome log.
* **Labels** ``{up, flat, down}``: ``flat`` if ``|return| < max(floor, 0.25 * vol20 * sqrt(h))``
  where ``vol20`` is the sample stdev (ddof=1) of the trailing 20 daily simple returns up to
  and including the entry session and ``floor`` is 0.25% for 1 day and 0.75% for 5 days
  (other horizons use ``0.25% * sqrt(h)``). The deadband for each horizon is computed and
  **frozen** into the prediction record at prediction time.
* **Return** = simple close-to-close return of (split/dividend-adjusted) closes from the
  ``as_of_session`` close to the close ``h`` trading sessions later (the sessions actually
  present in the price series). Boundary: a return equal to ``+deadband`` is ``up``, equal
  to ``-deadband`` is ``down``; only strictly smaller magnitudes are ``flat``.
* **Confidence** in [0, 1] for the chosen class, taken from the audited CIO memo
  (``AgentMemo.directional_view`` / ``view_confidence``). The deterministic auditor must
  pass before a prediction may be recorded (enforced by the runner).
* **Wording guardrail**: a Prediction is a *directional expectation for research
  evaluation only* — never investment advice and never an execution instruction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, time

import pandas as pd

from copilot.agents.llm import PROMPT_VERSION, payload_hash
from copilot.schemas.agents import AgentMemo, EvidencePacket
from copilot.schemas.predictions import Direction, Outcome, Prediction, PredictionSeries

HORIZON_PRIMARY_DAYS = 5
HORIZON_SECONDARY_DAYS = 1
HORIZON_DAILY_DAYS = 1
PRIMARY_SERIES: PredictionSeries = "weekly_primary"
EVENT_SERIES: PredictionSeries = "event"
DISCOVERY_SERIES: PredictionSeries = "discovery"
DAILY_SERIES: PredictionSeries = "daily_primary"

#: Flat threshold = max(floor, VOL_MULTIPLIER * trailing 20d daily vol * sqrt(h)).
DEADBAND_VOL_MULTIPLIER = 0.25
DEADBAND_VOL_LOOKBACK = 20
DEADBAND_FLOORS: dict[int, float] = {1: 0.0025, 5: 0.0075}
DEFAULT_DEADBAND_FLOOR = 0.0025

#: Conservative US close in UTC: 20:00 UTC during EDT, 21:00 UTC during EST.
MARKET_CLOSE_UTC = time(20, 0)

#: Fixed weekday for the weekly cadence (Friday, Monday=0).
WEEKLY_CADENCE_WEEKDAY = 4

#: Wording guardrail stored alongside scorecards / records.
RESEARCH_ONLY_DISCLAIMER = (
    "Directional expectation for research evaluation only — not investment advice, "
    "not a recommendation, and not evidence of alpha."
)


class ResolutionError(ValueError):
    """Raised when a prediction cannot be resolved against the supplied price history."""


class PredictionContractError(ValueError):
    """Raised when an audited memo cannot be converted into a Prediction record."""


# --------------------------------------------------------------------------- #
# Deadband (frozen up front)
# --------------------------------------------------------------------------- #
def deadband_floor(horizon_days: int) -> float:
    """Minimum flat threshold (return fraction) for a horizon."""
    if horizon_days in DEADBAND_FLOORS:
        return DEADBAND_FLOORS[horizon_days]
    return DEFAULT_DEADBAND_FLOOR * math.sqrt(horizon_days)


def trailing_daily_vol(
    prices: pd.DataFrame | None,
    as_of_session: date,
    lookback: int = DEADBAND_VOL_LOOKBACK,
) -> float | None:
    """Sample stdev (ddof=1) of up to ``lookback`` daily simple returns ending at ``as_of_session``.

    Uses only bars dated ``<= as_of_session``. Returns ``None`` when fewer than 2
    returns are available or the value is not finite.
    """
    if prices is None or len(prices) == 0 or "close" not in prices.columns:
        return None
    close = prices["close"].astype(float).dropna()
    close = close.loc[close.index <= pd.Timestamp(as_of_session)]
    returns = close.pct_change().dropna().tail(lookback)
    if len(returns) < 2:
        return None
    vol = float(returns.std(ddof=1))
    return vol if math.isfinite(vol) else None


def compute_deadband(
    prices: pd.DataFrame | None,
    as_of_session: date,
    horizon_days: int,
    *,
    vol_lookback: int = DEADBAND_VOL_LOOKBACK,
) -> float:
    """Freeze the flat threshold: ``max(floor, 0.25 * vol20 * sqrt(h))`` rounded to 6 decimals."""
    floor = deadband_floor(horizon_days)
    vol = trailing_daily_vol(prices, as_of_session, vol_lookback)
    if vol is None:
        return round(floor, 6)
    return round(max(floor, DEADBAND_VOL_MULTIPLIER * vol * math.sqrt(horizon_days)), 6)


def compute_deadbands(
    prices: pd.DataFrame | None,
    as_of_session: date,
    *,
    horizon_primary_days: int = HORIZON_PRIMARY_DAYS,
    horizon_secondary_days: int | None = HORIZON_SECONDARY_DAYS,
) -> tuple[float, float | None]:
    """Return ``(primary_deadband, secondary_deadband)`` frozen at ``as_of_session``."""
    primary = compute_deadband(prices, as_of_session, horizon_primary_days)
    secondary = (
        compute_deadband(prices, as_of_session, horizon_secondary_days)
        if horizon_secondary_days is not None
        else None
    )
    return primary, secondary


def classify_return(return_frac: float, deadband: float) -> Direction:
    """Map a realised return to ``{up, flat, down}`` using the frozen deadband."""
    if return_frac > 0.0 and return_frac >= deadband:
        return Direction.UP
    if return_frac < 0.0 and return_frac <= -deadband:
        return Direction.DOWN
    return Direction.FLAT


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def latest_session(prices: pd.DataFrame, on_or_before: date) -> date | None:
    """Latest session date present in ``prices`` on or before ``on_or_before``."""
    if prices is None or len(prices) == 0:
        return None
    idx = prices.index[prices.index <= pd.Timestamp(on_or_before)]
    return idx[-1].date() if len(idx) else None


def sessions_until(prices: pd.DataFrame, on_or_before: date) -> list[date]:
    """All session dates present in ``prices`` on or before ``on_or_before`` (ascending)."""
    if prices is None or len(prices) == 0:
        return []
    idx = prices.index[prices.index <= pd.Timestamp(on_or_before)]
    return [ts.date() for ts in idx]


def most_recent_weekday(on_or_before: date, weekday: int = WEEKLY_CADENCE_WEEKDAY) -> date:
    """Most recent calendar date ``<= on_or_before`` falling on ``weekday`` (Mon=0)."""
    delta = (on_or_before.weekday() - weekday) % 7
    return date.fromordinal(on_or_before.toordinal() - delta)


def event_entry_session(published_at_utc: datetime, sessions: Sequence[date]) -> date | None:
    """First trading session whose close comes after the publication timestamp.

    A session on the publication date qualifies only when the item was published strictly
    before :data:`MARKET_CLOSE_UTC` (20:00 UTC — conservative for both EDT and EST closes);
    otherwise (or when published on a non-trading day) the first later session is used.
    Returns ``None`` when no session after the publication is in ``sessions``.
    """
    pub = (
        published_at_utc.replace(tzinfo=UTC)
        if published_at_utc.tzinfo is None
        else published_at_utc.astimezone(UTC)
    )
    pub_date = pub.date()
    for session in sorted(sessions):
        if session > pub_date:
            return session
        if session == pub_date and pub.time() < MARKET_CLOSE_UTC:
            return session
    return None


# --------------------------------------------------------------------------- #
# Prediction <-> outcome mapping
# --------------------------------------------------------------------------- #
def prediction_horizons(prediction: Prediction) -> list[tuple[int, float]]:
    """``(horizon_days, frozen deadband)`` pairs to score: primary first, then secondary."""
    out: list[tuple[int, float]] = [(prediction.horizon_primary_days, prediction.deadband)]
    secondary = prediction.horizon_secondary_days
    if secondary is not None and secondary != prediction.horizon_primary_days:
        sec_deadband = (
            prediction.secondary_deadband
            if prediction.secondary_deadband is not None
            else prediction.deadband
        )
        out.append((secondary, sec_deadband))
    return out


def resolve_prediction(
    prediction: Prediction,
    prices: pd.DataFrame,
    *,
    resolved_at: datetime | None = None,
) -> list[Outcome]:
    """Compute every horizon outcome whose exit session is already in ``prices``.

    Entry price = close on ``prediction.as_of_session``. Horizons whose exit session has not
    yet occurred (fewer than ``h`` sessions after entry in ``prices``) are skipped, so the
    function can be called repeatedly as time passes until all horizons are resolved.

    Raises:
        ResolutionError: if the entry session / price is missing from ``prices``.
    """
    if prices is None or len(prices) == 0 or "close" not in prices.columns:
        raise ResolutionError(f"{prediction.ticker}: empty price history for resolution")
    close = prices["close"].astype(float).sort_index()
    positions = close.index.get_indexer([pd.Timestamp(prediction.as_of_session)])
    if positions[0] < 0:
        raise ResolutionError(
            f"{prediction.ticker}: entry session {prediction.as_of_session} not present in price history"
        )
    entry_pos = int(positions[0])
    entry_close = float(close.iloc[entry_pos])
    if not math.isfinite(entry_close) or entry_close <= 0.0:
        raise ResolutionError(f"{prediction.ticker}: invalid entry close at {prediction.as_of_session}")

    when = resolved_at or datetime.now(UTC)
    outcomes: list[Outcome] = []
    for horizon, deadband in prediction_horizons(prediction):
        exit_pos = entry_pos + horizon
        if exit_pos >= len(close):
            continue
        exit_close = float(close.iloc[exit_pos])
        if not math.isfinite(exit_close) or exit_close <= 0.0:
            continue
        return_frac = exit_close / entry_close - 1.0
        outcomes.append(
            Outcome(
                prediction_id=prediction.prediction_id,
                horizon_days=horizon,
                entry_session=prediction.as_of_session,
                exit_session=close.index[exit_pos].date(),
                entry_close=entry_close,
                exit_close=exit_close,
                return_frac=return_frac,
                deadband=deadband,
                label=classify_return(return_frac, deadband),
                resolved_at=when,
            )
        )
    return outcomes


# --------------------------------------------------------------------------- #
# Audited memo -> Prediction record
# --------------------------------------------------------------------------- #
def prediction_from_memo(
    *,
    ticker: str,
    as_of_session: date,
    as_of_utc: datetime | None,
    memo: AgentMemo,
    packet: EvidencePacket,
    prices: pd.DataFrame,
    series: PredictionSeries = PRIMARY_SERIES,
    trigger_news_ids: Sequence[str] = (),
    horizon_primary_days: int = HORIZON_PRIMARY_DAYS,
    horizon_secondary_days: int | None = HORIZON_SECONDARY_DAYS,
    calibrated_confidence: float | None = None,
) -> Prediction:
    """Create a Prediction from an **audited** CIO memo and the deterministic packet.

    The deadbands are computed from ``prices`` up to ``as_of_session`` and frozen into the
    record. The caller (runner) is responsible for checking ``audit.passed`` first.
    """
    ticker = ticker.upper()
    if series not in (PRIMARY_SERIES, EVENT_SERIES, DAILY_SERIES):
        raise PredictionContractError(f"unknown prediction series {series!r}")
    if series == DAILY_SERIES and (
        horizon_primary_days != HORIZON_DAILY_DAYS or horizon_secondary_days is not None
    ):
        raise PredictionContractError("daily_primary predictions use a 1-day primary horizon only")
    if packet.ticker.upper() != ticker:
        raise PredictionContractError(f"packet ticker {packet.ticker!r} does not match {ticker!r}")
    if packet.as_of_date != as_of_session:
        raise PredictionContractError(
            f"packet as_of_date {packet.as_of_date} must equal the entry session {as_of_session}"
        )
    if memo.directional_view is None or memo.view_confidence is None:
        raise PredictionContractError("memo is missing directional_view / view_confidence")
    if series in (PRIMARY_SERIES, DAILY_SERIES) and trigger_news_ids:
        raise PredictionContractError(f"{series} predictions must not carry trigger_news_ids")

    direction = Direction(memo.directional_view)
    confidence = float(min(1.0, max(0.0, float(memo.view_confidence))))
    deadband, secondary_deadband = compute_deadbands(
        prices,
        as_of_session,
        horizon_primary_days=horizon_primary_days,
        horizon_secondary_days=horizon_secondary_days,
    )
    # Entry session must exist in the price history at prediction time.
    if prices is None or pd.Timestamp(as_of_session) not in prices.index:
        raise PredictionContractError(f"{ticker}: no price bar on entry session {as_of_session}")

    trigger_ids = sorted({str(i) for i in trigger_news_ids})
    evidence_ids = list(dict.fromkeys(str(c) for c in memo.citations))
    prompt_version = str(memo.model_meta.get("prompt_version") or PROMPT_VERSION)
    statement_hash: dict[str, str | None] | None = None
    if packet.statement is not None:
        st = packet.statement
        statement_hash = {
            "accession_no": st.accession_no,
            "period_end": st.period_end.isoformat(),
            "filed_date": st.filed_date.isoformat(),
            "form_type": st.form_type,
        }
    payload = {
        "ticker": ticker,
        "as_of_session": as_of_session.isoformat(),
        "series": series,
        "direction": direction.value,
        "confidence": confidence,
        "deadband": deadband,
        "secondary_deadband": secondary_deadband,
        "horizons": [horizon_primary_days, horizon_secondary_days],
        "metrics": packet.metrics,
        "metric_sources": packet.metric_sources,
        "news_ids": [n.id for n in packet.news],
        "statement": statement_hash,
        "citations": evidence_ids,
        "trigger_news_ids": trigger_ids,
        "prompt_version": prompt_version,
    }
    # Only included when the calibration gate produced a value, so event ids and payload
    # hashes are unchanged while the gate is closed (calibrated_confidence is None).
    if calibrated_confidence is not None:
        payload["calibrated_confidence"] = calibrated_confidence
    digest = payload_hash(payload)
    if series == PRIMARY_SERIES:
        prediction_id = weekly_prediction_id(ticker, as_of_session)
    elif series == DAILY_SERIES:
        prediction_id = daily_prediction_id(ticker, as_of_session)
    else:
        prediction_id = event_prediction_id(ticker, as_of_session, trigger_ids, digest=digest)

    meta = memo.model_meta or {}
    cost = meta.get("cost_usd")
    return Prediction(
        prediction_id=prediction_id,
        ticker=ticker,
        as_of_utc=as_of_utc or datetime.now(UTC),
        as_of_session=as_of_session,
        series=series,
        direction=direction,
        confidence=confidence,
        calibrated_confidence=calibrated_confidence,
        deadband=deadband,
        secondary_deadband=secondary_deadband,
        horizon_primary_days=horizon_primary_days,
        horizon_secondary_days=horizon_secondary_days,
        trigger_news_ids=trigger_ids,
        rationale=memo.thesis_summary.strip(),
        evidence_ids=evidence_ids,
        payload_hash=digest,
        prompt_version=prompt_version,
        model_slug=meta.get("model") or ("stub" if meta.get("stub") else None),
        generation_id=meta.get("generation_id"),
        cost_usd=float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None,
    )


def weekly_prediction_id(ticker: str, as_of_session: date) -> str:
    """Deterministic id for the weekly call of one ticker/session (idempotent re-runs)."""
    return f"pred-{ticker.upper()}-weekly-{as_of_session.isoformat()}"


def discovery_prediction_id(ticker: str, as_of_session: date) -> str:
    """Deterministic id for one ticker's ``series='discovery'`` call on an entry session."""
    return f"pred-{ticker.upper()}-discovery-{as_of_session.isoformat()}"


def daily_prediction_id(ticker: str, as_of_session: date) -> str:
    """Deterministic id for one ticker's ``series='daily_primary'`` call on a session."""
    return f"pred-{ticker.upper()}-daily-{as_of_session.isoformat()}"


def event_prediction_id(
    ticker: str, as_of_session: date, trigger_news_ids: Sequence[str], *, digest: str | None = None
) -> str:
    """Deterministic id for an event call: ticker + entry session + hash of the trigger set."""
    h = digest or payload_hash(sorted(str(i) for i in trigger_news_ids))
    return f"pred-{ticker.upper()}-event-{as_of_session.isoformat()}-{h[:8]}"


__all__ = [
    "DEADBAND_FLOORS",
    "DEADBAND_VOL_LOOKBACK",
    "DEADBAND_VOL_MULTIPLIER",
    "DEFAULT_DEADBAND_FLOOR",
    "DISCOVERY_SERIES",
    "DAILY_SERIES",
    "EVENT_SERIES",
    "HORIZON_DAILY_DAYS",
    "HORIZON_PRIMARY_DAYS",
    "HORIZON_SECONDARY_DAYS",
    "MARKET_CLOSE_UTC",
    "PRIMARY_SERIES",
    "RESEARCH_ONLY_DISCLAIMER",
    "WEEKLY_CADENCE_WEEKDAY",
    "PredictionContractError",
    "ResolutionError",
    "classify_return",
    "compute_deadband",
    "compute_deadbands",
    "daily_prediction_id",
    "deadband_floor",
    "discovery_prediction_id",
    "event_entry_session",
    "event_prediction_id",
    "latest_session",
    "most_recent_weekday",
    "prediction_horizons",
    "prediction_from_memo",
    "resolve_prediction",
    "sessions_until",
    "trailing_daily_vol",
    "weekly_prediction_id",
]
