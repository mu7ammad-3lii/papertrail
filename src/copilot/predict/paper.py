"""Virtual paper-trading ledger for the autonomous daily and weekly research cohorts.

This module is a deterministic simulator only. It never places a real order, never talks
to a broker and never emits advice: audited predictions become *virtual* buy (long) or
sell (short) order intents, fills are simulated at the next session open with explicit
slippage and commission, and positions close at the pre-registered exit session close.

Two independent cohorts each start with :data:`PAPER_STARTING_CASH`:

* ``daily`` — from ``series='daily_primary'`` calls (signal at session close, entry at
  next session open, exit at that same session's close). Up to
  :data:`DAILY_MAX_POSITIONS` highest-confidence non-flat calls per session.
* ``weekly`` — from ``series='weekly_primary'`` calls (signal at the last session of the
  week, entry at the next session open, exit at the fifth trading session after the
  signal, normally the next Friday close). Up to :data:`WEEKLY_MAX_POSITIONS`.

Every ledger row is append-only and keyed deterministically, so a re-run neither duplicates
fills/closes/snapshots nor backfills a missed entry session.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from copilot.config import BENCHMARK_TICKER
from copilot.predict.contract import DAILY_SERIES, PRIMARY_SERIES
from copilot.schemas.paper import (
    PaperClose,
    PaperFill,
    PaperOrder,
    PaperOrderSkip,
    PaperPosition,
    PaperSnapshot,
)
from copilot.schemas.predictions import Direction, Prediction
from copilot.storage import CopilotStore, DuplicateRecordError

PAPER_STARTING_CASH = 100_000.0
PAPER_POSITION_PCT = 0.045
PAPER_SLIPPAGE_BPS = 5.0
PAPER_COMMISSION_PER_SHARE = 0.005
PAPER_MIN_COMMISSION = 1.0
DAILY_MAX_POSITIONS = 10
WEEKLY_MAX_POSITIONS = 10
DAILY_COHORT = "daily"
WEEKLY_COHORT = "weekly"
COHORTS: tuple[str, ...] = (DAILY_COHORT, WEEKLY_COHORT)


# --------------------------------------------------------------------------- #
# Market calendar helpers (holiday-aware, deterministic)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _nyse_calendar() -> Any:
    import pandas_market_calendars as mcal

    return mcal.get_calendar("NYSE")


def trading_sessions(start: date, end: date) -> list[date]:
    """NYSE trading sessions in ``[start, end]`` inclusive (ascending)."""
    if end < start:
        return []
    cal = _nyse_calendar()
    idx = cal.valid_days(start_date=start, end_date=end)
    return [ts.date() for ts in idx]


def sessions_after(session: date, count: int) -> list[date]:
    """Next ``count`` NYSE sessions strictly after ``session`` (holiday-aware)."""
    if count <= 0:
        return []
    # Generous horizon: 5 sessions can span a holiday week plus weekends.
    end = session + timedelta(days=count * 3 + 20)
    dates = [d for d in trading_sessions(session + timedelta(days=1), end) if d > session]
    if len(dates) < count:
        raise ValueError(f"could not find {count} sessions after {session.isoformat()}")
    return dates[:count]


def next_session(session: date, steps: int = 1) -> date:
    """The ``steps``-th NYSE session after ``session``."""
    return sessions_after(session, steps)[-1]


def is_last_session_of_week(session: date) -> bool:
    """True when ``session`` is the final NYSE session in its Monday-Friday week."""
    week_start = session - timedelta(days=session.weekday())
    week_end = week_start + timedelta(days=4)
    week_dates = trading_sessions(week_start, week_end)
    return bool(week_dates) and week_dates[-1] == session


def latest_expected_session(as_of: date) -> date:
    """Latest NYSE session on or before ``as_of``."""
    dates = trading_sessions(as_of - timedelta(days=14), as_of)
    if not dates:
        raise ValueError(f"no NYSE session on or before {as_of.isoformat()}")
    return dates[-1]


def latest_completed_session(now_utc: datetime | None = None) -> date:
    """Latest NYSE session whose regular 16:00 ET close has passed.

    Unlike :func:`latest_expected_session` (a pure date helper), this is clock-aware so a
    catch-up run in the morning targets the previous completed session instead of the
    not-yet-closed current one. Uses America/New_York, so DST shifts are handled.
    """
    now = now_utc or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    eastern = now.astimezone(ZoneInfo("America/New_York"))
    anchor = eastern.date()
    if eastern.time() < time(16, 0):
        anchor -= timedelta(days=1)
    return latest_expected_session(anchor)


# --------------------------------------------------------------------------- #
# Deterministic ids & sizing
# --------------------------------------------------------------------------- #
def order_id_for(cohort: str, prediction_id: str) -> str:
    return f"ord-{cohort}-{prediction_id}"


def fill_id_for(order_id: str) -> str:
    return f"fill-{order_id}"


def position_id_for(order_id: str) -> str:
    return f"pos-{order_id}"


def close_id_for(position_id: str) -> str:
    return f"close-{position_id}"


def snapshot_id_for(cohort: str, session: date) -> str:
    return f"snap-{cohort}-{session.isoformat()}"


def commission_for(quantity: int) -> float:
    """Explicit per-share commission with a small minimum ticket."""
    return round(max(PAPER_MIN_COMMISSION, PAPER_COMMISSION_PER_SHARE * abs(int(quantity))), 2)


def _latest_nav(store: CopilotStore, cohort: str, up_to: date) -> float:
    snapshots = [
        s for s in store.list_paper_snapshots(cohort=cohort) if s.session <= up_to
    ]
    return float(snapshots[-1].nav) if snapshots else PAPER_STARTING_CASH


def _price_frame(market_provider: Any, ticker: str, as_of: date) -> pd.DataFrame | None:
    try:
        frame = market_provider.get_prices(ticker, as_of=as_of)
    except Exception:  # noqa: BLE001 — missing price is an explicit skip/warning
        return None
    if frame is None or len(frame) == 0:
        return None
    return frame


def _bar_value(frame: pd.DataFrame | None, session: date, column: str) -> float | None:
    if frame is None or column not in frame.columns:
        return None
    ts = pd.Timestamp(session)
    if ts not in frame.index:
        return None
    value = frame.loc[ts, column]
    if isinstance(value, pd.Series):
        value = value.iloc[-1]
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0.0 and out == out else None


def _close_at(frame: pd.DataFrame | None, session: date) -> float | None:
    return _bar_value(frame, session, "close")


# --------------------------------------------------------------------------- #
# Order creation from audited predictions
# --------------------------------------------------------------------------- #
def queue_paper_orders(
    store: CopilotStore,
    predictions: Sequence[Prediction],
    *,
    cohort: str,
    market_provider: Any,
    max_positions: int,
    now_utc: datetime | None = None,
) -> list[PaperOrder]:
    """Queue deterministic virtual orders from one signal session's predictions.

    ``predictions`` must already belong to the signal session and cohort series. Flat
    calls are not traded; the highest-confidence non-flat calls up to ``max_positions``
    become orders (ties broken by ticker). Existing orders are never duplicated.
    """
    if cohort not in COHORTS:
        raise ValueError(f"unknown paper cohort {cohort!r}")
    now = now_utc or datetime.now(UTC)
    slippage_bps = PAPER_SLIPPAGE_BPS
    eligible = [
        p for p in predictions if p.direction in (Direction.UP, Direction.DOWN)
    ]
    eligible.sort(key=lambda p: (-float(p.confidence), p.ticker.upper(), p.prediction_id))
    created: list[PaperOrder] = []
    for pred in eligible[: max(1, int(max_positions))]:
        order_id = order_id_for(cohort, pred.prediction_id)
        if store.get_paper_order(order_id) is not None:
            continue
        if store.get_paper_order_skip(order_id) is not None:
            continue
        frame = _price_frame(market_provider, pred.ticker, pred.as_of_session)
        ref_price = _close_at(frame, pred.as_of_session)
        if ref_price is None or ref_price <= 0.0:
            try:
                store.save_paper_order_skip(
                    PaperOrderSkip(
                        order_id=order_id,
                        reason="missing_signal_close",
                        recorded_at=now,
                    )
                )
            except DuplicateRecordError:  # pragma: no cover - concurrent writer
                pass
            continue
        equity = _latest_nav(store, cohort, pred.as_of_session)
        target_notional = equity * PAPER_POSITION_PCT
        quantity = int(target_notional // ref_price)
        if quantity <= 0:
            try:
                store.save_paper_order_skip(
                    PaperOrderSkip(
                        order_id=order_id,
                        reason="target_notional_below_one_share",
                        recorded_at=now,
                    )
                )
            except DuplicateRecordError:  # pragma: no cover
                pass
            continue
        horizon = 1 if cohort == DAILY_COHORT else 5
        planned_entry = next_session(pred.as_of_session, 1)
        planned_exit = planned_entry if cohort == DAILY_COHORT else next_session(pred.as_of_session, horizon)
        order = PaperOrder(
            order_id=order_id,
            cohort=cohort,  # type: ignore[arg-type]
            prediction_id=pred.prediction_id,
            ticker=pred.ticker.upper(),
            side="long" if pred.direction == Direction.UP else "short",
            signal_session=pred.as_of_session,
            planned_entry_session=planned_entry,
            planned_exit_session=planned_exit,
            quantity=quantity,
            ref_price=round(ref_price, 6),
            reason=(
                f"audited {pred.series} call {pred.direction.value} "
                f"conf={float(pred.confidence):.3f} signal_close={ref_price:.2f} "
                f"slippage={slippage_bps:.0f}bps commission=${commission_for(quantity):.2f}"
            ),
            created_at=now,
        )
        try:
            store.save_paper_order(order)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            continue
        created.append(order)
    return created


def queue_orders_for_session(
    store: CopilotStore,
    *,
    cohort: str,
    signal_session: date,
    market_provider: Any,
    max_positions: int,
    now_utc: datetime | None = None,
) -> list[PaperOrder]:
    """Queue orders from all recorded predictions of a cohort/series for one session.

    The weekly cohort only accepts signals on the final NYSE session of a week; other
    sessions are ignored so a mid-week ``weekly_primary`` call can never create a weekly
    virtual trade.
    """
    if cohort == WEEKLY_COHORT and not is_last_session_of_week(signal_session):
        return []
    series = DAILY_SERIES if cohort == DAILY_COHORT else PRIMARY_SERIES
    preds = [
        p
        for p in store.list_predictions(series=series)
        if p.as_of_session == signal_session
    ]
    return queue_paper_orders(
        store,
        preds,
        cohort=cohort,
        market_provider=market_provider,
        max_positions=max_positions,
        now_utc=now_utc,
    )


# --------------------------------------------------------------------------- #
# Session processing: fills, exits, mark-to-market snapshots
# --------------------------------------------------------------------------- #
def _skip_order(
    store: CopilotStore, order_id: str, reason: str, now: datetime
) -> bool:
    if store.get_paper_order_skip(order_id) is not None:
        return False
    try:
        store.save_paper_order_skip(
            PaperOrderSkip(order_id=order_id, reason=reason, recorded_at=now)
        )
    except DuplicateRecordError:  # pragma: no cover - concurrent writer
        return False
    return True


def _process_cohort(
    store: CopilotStore,
    *,
    cohort: str,
    session: date,
    market_provider: Any,
    now: datetime,
) -> dict[str, Any]:
    warnings: list[str] = []
    slippage = PAPER_SLIPPAGE_BPS / 10_000.0
    new_fills: list[PaperFill] = []
    new_closes: list[PaperClose] = []
    new_skips: list[PaperOrderSkip] = []

    def _add_skip(order_id: str, reason: str) -> None:
        if _skip_order(store, order_id, reason, now):
            new_skips.append(
                PaperOrderSkip(order_id=order_id, reason=reason, recorded_at=now)
            )

    # 1) Fill pending orders due at this session's open; expire missed entry sessions.
    fills = store.list_paper_fills(cohort=cohort)
    filled_order_ids = {f.order_id for f in fills}
    for order in store.list_paper_orders(cohort=cohort):
        if order.order_id in filled_order_ids or store.get_paper_order_skip(order.order_id):
            continue
        if order.planned_entry_session < session:
            _add_skip(order.order_id, "missed_entry_session")
            continue
        if order.planned_entry_session > session:
            continue
        frame = _price_frame(market_provider, order.ticker, session)
        raw_open = _bar_value(frame, session, "open")
        if raw_open is None:
            _add_skip(order.order_id, "missing_entry_open")
            continue
        if order.side == "long":
            fill_price = raw_open * (1.0 + slippage)
            slippage_cost = (fill_price - raw_open) * order.quantity
        else:
            fill_price = raw_open * (1.0 - slippage)
            slippage_cost = (raw_open - fill_price) * order.quantity
        commission = commission_for(order.quantity)
        fill = PaperFill(
            fill_id=fill_id_for(order.order_id),
            order_id=order.order_id,
            cohort=cohort,  # type: ignore[arg-type]
            prediction_id=order.prediction_id,
            ticker=order.ticker,
            side=order.side,
            session=session,
            quantity=order.quantity,
            price=round(fill_price, 6),
            commission=commission,
            slippage_cost=round(slippage_cost, 6),
            notional=round(fill_price * order.quantity, 6),
            created_at=now,
        )
        position = PaperPosition(
            position_id=position_id_for(order.order_id),
            order_id=order.order_id,
            fill_id=fill.fill_id,
            cohort=cohort,  # type: ignore[arg-type]
            prediction_id=order.prediction_id,
            ticker=order.ticker,
            side=order.side,
            quantity=order.quantity,
            entry_session=session,
            entry_price=fill.price,
            entry_commission=commission,
            planned_exit_session=order.planned_exit_session,
            opened_at=now,
        )
        try:
            store.save_paper_fill(fill)
            store.save_paper_position(position)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            continue
        new_fills.append(fill)

    # 2) Close positions whose planned exit session has arrived (or passed while down).
    closed_ids = {c.position_id for c in store.list_paper_closes(cohort=cohort)}
    positions = store.list_paper_positions(cohort=cohort)
    for position in positions:
        if position.position_id in closed_ids:
            continue
        if position.planned_exit_session > session:
            continue
        exit_session = position.planned_exit_session
        frame = _price_frame(market_provider, position.ticker, exit_session)
        raw_close = _close_at(frame, exit_session)
        if raw_close is None:
            warnings.append(
                f"{cohort} {position.ticker}: missing close on exit session {exit_session.isoformat()}; position left open"
            )
            continue
        if position.side == "long":
            exit_price = raw_close * (1.0 - slippage)
            exit_slippage = (raw_close - exit_price) * position.quantity
            gross_pnl = (exit_price - position.entry_price) * position.quantity
        else:
            exit_price = raw_close * (1.0 + slippage)
            exit_slippage = (exit_price - raw_close) * position.quantity
            gross_pnl = (position.entry_price - exit_price) * position.quantity
        exit_commission = commission_for(position.quantity)
        net_pnl = gross_pnl - position.entry_commission - exit_commission
        entry_notional = position.entry_price * position.quantity
        close = PaperClose(
            close_id=close_id_for(position.position_id),
            position_id=position.position_id,
            order_id=position.order_id,
            prediction_id=position.prediction_id,
            cohort=cohort,  # type: ignore[arg-type]
            ticker=position.ticker,
            side=position.side,
            quantity=position.quantity,
            exit_session=exit_session,
            exit_price=round(exit_price, 6),
            exit_commission=exit_commission,
            exit_slippage_cost=round(exit_slippage, 6),
            gross_pnl=round(gross_pnl, 6),
            net_pnl=round(net_pnl, 6),
            return_pct=round(net_pnl / entry_notional, 8) if entry_notional > 0 else 0.0,
            created_at=now,
        )
        try:
            store.save_paper_close(close)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            continue
        new_closes.append(close)

    # 3) Mark-to-market snapshot for this cohort at ``session``.
    existing_snapshot = store.get_paper_snapshot(cohort, session)
    if existing_snapshot is not None:
        return {
            "cohort": cohort,
            "session": session.isoformat(),
            "snapshot": existing_snapshot.model_dump(mode="json"),
            "fills_created": len(new_fills),
            "closes_created": len(new_closes),
            "skips_created": len(new_skips),
            "warnings": warnings,
        }

    fills_all = [
        f for f in store.list_paper_fills(cohort=cohort) if f.session <= session
    ]
    closes_all = [
        c for c in store.list_paper_closes(cohort=cohort) if c.exit_session <= session
    ]
    positions_all = [
        p for p in store.list_paper_positions(cohort=cohort) if p.entry_session <= session
    ]
    closed = {c.position_id: c for c in closes_all}

    cash = PAPER_STARTING_CASH
    for fill in fills_all:
        if fill.side == "long":
            cash -= fill.notional + fill.commission
        else:
            cash += fill.notional - fill.commission
    for close in closes_all:
        exit_notional = close.exit_price * close.quantity
        if close.side == "long":
            cash += exit_notional - close.exit_commission
        else:
            cash -= exit_notional + close.exit_commission

    open_positions = [p for p in positions_all if p.position_id not in closed]
    positions_value = 0.0
    gross_exposure = 0.0
    net_exposure = 0.0
    open_details: list[dict[str, Any]] = []
    for pos in open_positions:
        frame = _price_frame(market_provider, pos.ticker, session)
        mark = _close_at(frame, session) or pos.entry_price
        signed_mark = mark * pos.quantity * (1.0 if pos.side == "long" else -1.0)
        positions_value += signed_mark
        gross_exposure += abs(signed_mark)
        net_exposure += signed_mark
        if pos.side == "long":
            unreal = (mark - pos.entry_price) * pos.quantity
        else:
            unreal = (pos.entry_price - mark) * pos.quantity
        open_details.append(
            {
                "position_id": pos.position_id,
                "prediction_id": pos.prediction_id,
                "ticker": pos.ticker,
                "side": pos.side,
                "quantity": pos.quantity,
                "entry_session": pos.entry_session.isoformat(),
                "entry_price": pos.entry_price,
                "planned_exit_session": pos.planned_exit_session.isoformat(),
                "mark_session": session.isoformat(),
                "mark_price": round(mark, 6),
                "gross_unrealized_pnl": round(unreal, 6),
            }
        )
    nav = cash + positions_value
    realized_pnl_cum = sum(c.net_pnl for c in closes_all)
    unrealized_pnl = nav - PAPER_STARTING_CASH - realized_pnl_cum
    prior_snaps = [
        s
        for s in store.list_paper_snapshots(cohort=cohort)
        if s.session < session
    ]
    peak = max([PAPER_STARTING_CASH, *[s.nav for s in prior_snaps]])
    drawdown = min(0.0, nav / peak - 1.0) if peak > 0 else 0.0
    costs_cum = (
        sum(f.commission + f.slippage_cost for f in fills_all)
        + sum(c.exit_commission + c.exit_slippage_cost for c in closes_all)
    )
    turnover_cum = sum(f.notional for f in fills_all) + sum(
        c.exit_price * c.quantity for c in closes_all
    )

    cohort_order_ids = {o.order_id for o in store.list_paper_orders(cohort=cohort)}
    benchmark_frame = _price_frame(market_provider, BENCHMARK_TICKER, session)
    benchmark_close = _close_at(benchmark_frame, session)

    snapshot = PaperSnapshot(
        snapshot_id=snapshot_id_for(cohort, session),
        cohort=cohort,  # type: ignore[arg-type]
        session=session,
        cash=round(cash, 6),
        positions_value=round(positions_value, 6),
        nav=round(nav, 6),
        gross_exposure=round(gross_exposure, 6),
        net_exposure=round(net_exposure, 6),
        realized_pnl_cum=round(realized_pnl_cum, 6),
        unrealized_pnl=round(unrealized_pnl, 6),
        drawdown=round(drawdown, 8),
        costs_cum=round(costs_cum, 6),
        turnover_cum=round(turnover_cum, 6),
        benchmark_close=benchmark_close,
        open_positions=len(open_positions),
        details={
            "starting_cash": PAPER_STARTING_CASH,
            "position_pct": PAPER_POSITION_PCT,
            "slippage_bps": PAPER_SLIPPAGE_BPS,
            "commission_per_share": PAPER_COMMISSION_PER_SHARE,
            "min_commission": PAPER_MIN_COMMISSION,
            "fills_to_date": len(fills_all),
            "closes_to_date": len(closes_all),
            "open_positions": open_details,
            "fills_today": [f.model_dump(mode="json") for f in fills_all if f.session == session],
            "closes_today": [
                c.model_dump(mode="json") for c in closes_all if c.exit_session == session
            ],
            "skips_today": [
                {"order_id": s.order_id, "reason": s.reason}
                for s in store.list_paper_order_skips()
                if s.order_id in cohort_order_ids and s.recorded_at.date() == now.date()
            ],
        },
        created_at=now,
    )
    try:
        store.save_paper_snapshot(snapshot)
    except DuplicateRecordError:  # pragma: no cover - concurrent writer
        existing = store.get_paper_snapshot(cohort, session)
        if existing is not None:
            snapshot = existing
    return {
        "cohort": cohort,
        "session": session.isoformat(),
        "snapshot": snapshot.model_dump(mode="json"),
        "fills_created": len(new_fills),
        "closes_created": len(new_closes),
        "skips_created": len(new_skips),
        "warnings": warnings,
    }


def process_paper_session(
    store: CopilotStore,
    *,
    session: date,
    market_provider: Any,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Fill due orders, close due positions and snapshot both virtual cohorts at ``session``.

    Idempotent: re-running for the same session creates no duplicate fills, closes, skips or
    snapshots. The ledger is append-only; a missed entry session is recorded as a skip and
    never filled late.
    """
    now = now_utc or datetime.now(UTC)
    results = {
        cohort: _process_cohort(
            store,
            cohort=cohort,
            session=session,
            market_provider=market_provider,
            now=now,
        )
        for cohort in COHORTS
    }
    return {
        "session": session.isoformat(),
        "cohorts": results,
        "fills_created": sum(r["fills_created"] for r in results.values()),
        "closes_created": sum(r["closes_created"] for r in results.values()),
        "skips_created": sum(r["skips_created"] for r in results.values()),
        "warnings": [w for r in results.values() for w in r["warnings"]],
    }


# --------------------------------------------------------------------------- #
# Query helpers (UI / reports)
# --------------------------------------------------------------------------- #
def open_positions(store: CopilotStore, *, cohort: str | None = None) -> list[PaperPosition]:
    """Positions without a recorded close."""
    closed = {c.position_id for c in store.list_paper_closes(cohort=cohort)}
    return [p for p in store.list_paper_positions(cohort=cohort) if p.position_id not in closed]


def pending_orders(store: CopilotStore, *, cohort: str | None = None) -> list[PaperOrder]:
    """Orders without a fill or a recorded skip."""
    filled = {f.order_id for f in store.list_paper_fills(cohort=cohort)}
    skipped = {s.order_id for s in store.list_paper_order_skips()}
    return [
        o
        for o in store.list_paper_orders(cohort=cohort)
        if o.order_id not in filled and o.order_id not in skipped
    ]


def paper_summary(store: CopilotStore) -> dict[str, Any]:
    """Compact deterministic snapshot of both virtual cohorts for UIs."""
    out: dict[str, Any] = {
        "starting_cash": PAPER_STARTING_CASH,
        "position_pct": PAPER_POSITION_PCT,
        "slippage_bps": PAPER_SLIPPAGE_BPS,
        "commission_per_share": PAPER_COMMISSION_PER_SHARE,
        "min_commission": PAPER_MIN_COMMISSION,
        "cohorts": {},
    }
    for cohort in COHORTS:
        snapshots = store.list_paper_snapshots(cohort=cohort)
        latest = snapshots[-1] if snapshots else None
        closes = store.list_paper_closes(cohort=cohort)
        orders = store.list_paper_orders(cohort=cohort)
        skips = store.list_paper_order_skips()
        pos_open = open_positions(store, cohort=cohort)
        pend = pending_orders(store, cohort=cohort)
        benchmark_return = None
        if snapshots and latest is not None and latest.session:
            first = snapshots[0]
            if first.benchmark_close and latest.benchmark_close:
                benchmark_return = latest.benchmark_close / first.benchmark_close - 1.0
        out["cohorts"][cohort] = {
            "latest": latest.model_dump(mode="json") if latest else None,
            "snapshots": [s.model_dump(mode="json") for s in snapshots[-60:]],
            "nav": latest.nav if latest else PAPER_STARTING_CASH,
            "total_return": (
                latest.nav / PAPER_STARTING_CASH - 1.0 if latest else 0.0
            ),
            "benchmark_return": benchmark_return,
            "open_positions": len(pos_open),
            "pending_orders": len(pend),
            "orders": len(orders),
            "skips": len(
                [s for s in skips if s.order_id.startswith(f"ord-{cohort}-")]
            ),
            "closes": len(closes),
            "realized_pnl": latest.realized_pnl_cum if latest else 0.0,
            "unrealized_pnl": latest.unrealized_pnl if latest else 0.0,
            "costs_cum": latest.costs_cum if latest else 0.0,
            "turnover_cum": latest.turnover_cum if latest else 0.0,
            "drawdown": latest.drawdown if latest else 0.0,
        }
    return out


__all__ = [
    "COHORTS",
    "DAILY_COHORT",
    "DAILY_MAX_POSITIONS",
    "PAPER_COMMISSION_PER_SHARE",
    "PAPER_MIN_COMMISSION",
    "PAPER_POSITION_PCT",
    "PAPER_SLIPPAGE_BPS",
    "PAPER_STARTING_CASH",
    "WEEKLY_COHORT",
    "WEEKLY_MAX_POSITIONS",
    "close_id_for",
    "commission_for",
    "fill_id_for",
    "is_last_session_of_week",
    "latest_completed_session",
    "latest_expected_session",
    "next_session",
    "open_positions",
    "order_id_for",
    "paper_summary",
    "pending_orders",
    "position_id_for",
    "process_paper_session",
    "queue_orders_for_session",
    "queue_paper_orders",
    "sessions_after",
    "snapshot_id_for",
    "trading_sessions",
]
