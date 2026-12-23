"""Tests for the autonomous virtual paper-trading research loop, ledger and reports.

Everything here is paper-only: no broker, no order execution. Synthetic OHLC bars let
the ledger accounting be checked to the cent without network/fixture drift; fixture
providers exercise the audited daily scan and the end-to-end loop on scratch DBs.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from starlette.testclient import TestClient

from copilot.agents.llm import LLMClient, LLMError
from copilot.config import Settings
from copilot.engines.screener import (
    DAILY_TRADING_POOL,
    DAILY_TRADING_POOL_VERSION,
    EXTENDED_DISCOVERY_UNIVERSE,
)
from copilot.ingest.market_data import CSVProvider, MarketDataError
from copilot.predict import daily as daily_mod
from copilot.predict import loop as loop_mod
from copilot.predict.contract import (
    DAILY_SERIES,
    daily_prediction_id,
    prediction_from_memo,
)
from copilot.predict.daily import (
    DAILY_CALL_SLOTS,
    DAILY_MAX_POSITIONS,
    daily_call_attempt_id,
    is_llm_503_attempt,
    pool_scan_id,
    rank_pool,
    retry_daily_503_attempts,
    scan_daily_pool,
)
from copilot.predict.paper import (
    DAILY_COHORT,
    PAPER_POSITION_PCT,
    PAPER_SLIPPAGE_BPS,
    PAPER_STARTING_CASH,
    WEEKLY_COHORT,
    commission_for,
    is_last_session_of_week,
    latest_completed_session,
    latest_expected_session,
    next_session,
    paper_summary,
    process_paper_session,
    queue_orders_for_session,
    queue_paper_orders,
    sessions_after,
    trading_sessions,
)
from copilot.predict.reports import (
    build_daily_report,
    build_weekly_report,
    latest_completed_week_end,
    render_pdf_bytes,
    write_daily_report,
    write_weekly_report,
)
from copilot.predict.runner import default_providers
from copilot.schemas.paper import CallAttemptRecord, PoolScanRecord
from copilot.schemas.predictions import Direction, Prediction
from copilot.storage import CopilotStore
from copilot.ui import data as ui_data
from copilot.ui import web

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
NOW = datetime(2026, 12, 16, 23, 0, tzinfo=UTC)
FIXTURE_AS_OF = date(2026, 12, 11)
FIXTURE_SESSIONS = [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16), date(2026, 12, 17), date(2026, 12, 18)]


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #
class SyntheticMarket:
    """Minimal market provider with explicit open/close bars per session."""

    def __init__(self, bars: dict[str, dict[date, tuple[float, float]]]) -> None:
        self.bars = bars
        self.prefetch_calls = 0

    def prefetch(self, tickers, *, refresh: bool = False) -> None:
        del tickers, refresh
        self.prefetch_calls += 1

    def get_prices(self, ticker: str, as_of: date | None = None) -> pd.DataFrame:
        series = self.bars.get(ticker.upper())
        if not series:
            raise MarketDataError(f"no synthetic bars for {ticker}")
        rows = sorted(
            (session, o, c) for session, (o, c) in series.items() if as_of is None or session <= as_of
        )
        if not rows:
            raise MarketDataError(f"no synthetic bars for {ticker} up to {as_of}")
        frame = pd.DataFrame(
            {
                "open": [o for _, o, _ in rows],
                "high": [max(o, c) * 1.01 for _, o, c in rows],
                "low": [min(o, c) * 0.99 for _, o, c in rows],
                "close": [c for _, _, c in rows],
                "volume": [1_000_000] * len(rows),
            },
            index=pd.DatetimeIndex([pd.Timestamp(s) for s, _, _ in rows], name="date"),
        )
        return frame


def _pred(
    ticker: str,
    session: date,
    direction: Direction,
    *,
    series: str = DAILY_SERIES,
    confidence: float = 0.8,
    suffix: str = "",
) -> Prediction:
    if series == DAILY_SERIES:
        prediction_id = daily_prediction_id(ticker, session)
        horizons: dict[str, object] = {"horizon_primary_days": 1, "horizon_secondary_days": None}
    else:
        prediction_id = f"pred-{ticker.upper()}-weekly-{session.isoformat()}"
        horizons = {"horizon_primary_days": 5, "horizon_secondary_days": 1}
    return Prediction(
        prediction_id=prediction_id + suffix,
        ticker=ticker.upper(),
        as_of_utc=NOW,
        as_of_session=session,
        series=series,  # type: ignore[arg-type]
        direction=direction,
        confidence=confidence,
        deadband=0.02,
        payload_hash=f"hash-{ticker}-{session}-{suffix}",
        **horizons,  # type: ignore[arg-type]
    )


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def test_nyse_calendar_helpers_are_holiday_aware() -> None:
    # 2026-12-25 (Friday) is a Christmas holiday: Thu 12-24 is the week's last session.
    assert is_last_session_of_week(date(2026, 12, 24))
    assert not is_last_session_of_week(date(2026, 12, 23))
    assert is_last_session_of_week(date(2026, 12, 18))
    assert not is_last_session_of_week(date(2026, 12, 17))
    # Christmas + weekend skipped.
    assert next_session(date(2026, 12, 24)) == date(2026, 12, 28)
    assert sessions_after(date(2026, 12, 18), 5) == [
        date(2026, 12, 21),
        date(2026, 12, 22),
        date(2026, 12, 23),
        date(2026, 12, 24),
        date(2026, 12, 28),
    ]
    assert trading_sessions(date(2026, 12, 21), date(2026, 12, 27)) == [
        date(2026, 12, 21),
        date(2026, 12, 22),
        date(2026, 12, 23),
        date(2026, 12, 24),
    ]
    # Weekend anchor resolves to the previous completed session.
    assert latest_expected_session(date(2026, 12, 20)) == date(2026, 12, 18)
    assert latest_expected_session(date(2026, 12, 25)) == date(2026, 12, 24)


def test_latest_completed_session_is_clock_and_dst_aware() -> None:
    # Winter (EST): 16:50 ET = 21:50 UTC; 03:50 ET next morning = 08:50 UTC.
    assert latest_completed_session(datetime(2026, 12, 22, 21, 50, tzinfo=UTC)) == date(2026, 12, 22)
    assert latest_completed_session(datetime(2026, 12, 23, 8, 50, tzinfo=UTC)) == date(2026, 12, 22)
    assert latest_completed_session(datetime(2026, 12, 23, 20, 59, tzinfo=UTC)) == date(2026, 12, 22)
    assert latest_completed_session(datetime(2026, 12, 23, 21, 5, tzinfo=UTC)) == date(2026, 12, 23)
    # Summer (EDT): 16:30 ET = 20:30 UTC; before the 16:00 ET close is still the prior session.
    assert latest_completed_session(datetime(2026, 7, 15, 20, 30, tzinfo=UTC)) == date(2026, 7, 15)
    assert latest_completed_session(datetime(2026, 7, 15, 19, 30, tzinfo=UTC)) == date(2026, 7, 14)
    # Weekend resolves to Friday's completed session.
    assert latest_completed_session(datetime(2026, 12, 20, 15, 0, tzinfo=UTC)) == date(2026, 12, 18)


# --------------------------------------------------------------------------- #
# Fixed pool & deterministic ranking
# --------------------------------------------------------------------------- #
def test_fixed_pool_is_preregistered_and_matches_extended_universe() -> None:
    assert DAILY_TRADING_POOL == EXTENDED_DISCOVERY_UNIVERSE
    assert len(DAILY_TRADING_POOL) == 161
    assert len(set(DAILY_TRADING_POOL)) == 161
    assert DAILY_TRADING_POOL_VERSION == "us-large-cap-161-v1"
    assert DAILY_CALL_SLOTS == 25 and DAILY_MAX_POSITIONS == 10


def test_rank_pool_is_deterministic_and_logs_every_exclusion() -> None:
    prices = CSVProvider(FIXTURES / "prices")
    pool = ("AAPL", "MSFT", "NVDA", "aapl", "ZZZZ")
    ranking, selected, screened, warnings = rank_pool(
        pool, market_provider=prices, as_of=FIXTURE_AS_OF, call_slots=2
    )
    ranking2, selected2, screened2, warnings2 = rank_pool(
        pool, market_provider=prices, as_of=FIXTURE_AS_OF, call_slots=2
    )
    assert (ranking, selected, screened, warnings) == (ranking2, selected2, screened2, warnings2)
    # Duplicate/case variants collapse into one pool name; no benchmark warning for SPY.
    assert {row["ticker"] for row in ranking} == {"AAPL", "MSFT", "NVDA", "ZZZZ"}
    assert len(selected) == 2 and screened == 3
    assert warnings == []
    # Ranking is by frozen conviction rule (-abs(score), -score, ticker).
    ranked = [row for row in ranking if row["rank"] is not None]
    keys = [(-abs(row["score"]), -row["score"], row["ticker"]) for row in ranked]
    assert keys == sorted(keys)
    assert [row["ticker"] for row in ranked if row["selected"]] == selected
    assert all(row["selected"] == (row["rank"] <= 2) for row in ranked)
    assert all(row["exclusion_reason"] == "rank_beyond_call_slots" for row in ranked[2:])
    excluded = [row for row in ranking if row["rank"] is None]
    assert excluded == [
        {
            "ticker": "ZZZZ",
            "rank": None,
            "selected": False,
            "exclusion_reason": "prices_unavailable: MarketDataError",
            "reasons": [],
        }
    ]
    # Ellipsis: requests with fewer names than slots select all available names.
    _, one_selected, one_screened, _ = rank_pool(
        ("NVDA", "ZZZZ"), market_provider=prices, as_of=FIXTURE_AS_OF, call_slots=25
    )
    assert one_selected == ["NVDA"] and one_screened == 1


# --------------------------------------------------------------------------- #
# Virtual order sizing / queue
# --------------------------------------------------------------------------- #
def test_queue_orders_selects_highest_confidence_non_flat_and_sizes_positions(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "paper.sqlite")
    session = date(2026, 12, 14)
    market = SyntheticMarket(
        {
            ticker: {session: (50.0, 50.0), FIXTURE_SESSIONS[1]: (50.0, 50.0)}
            for ticker in ("AAA", "BBB", "CCC", "DDD", "EEE")
        }
    )
    preds = [
        _pred("AAA", session, Direction.UP, confidence=0.61),
        _pred("BBB", session, Direction.DOWN, confidence=0.92),
        _pred("CCC", session, Direction.FLAT, confidence=0.99),
        _pred("DDD", session, Direction.UP, confidence=0.75),
        _pred("EEE", session, Direction.UP, confidence=0.75),  # ties DDD -> ticker order
    ]
    for pred in preds:
        store.save_prediction(pred)
    orders = queue_paper_orders(
        store, preds, cohort=DAILY_COHORT, market_provider=market, max_positions=2, now_utc=NOW
    )
    assert [(o.ticker, o.side) for o in orders] == [("BBB", "short"), ("DDD", "long")]
    for order in orders:
        assert order.quantity == int(PAPER_STARTING_CASH * PAPER_POSITION_PCT // 50.0) == 90
        assert order.planned_entry_session == date(2026, 12, 15)
        assert order.planned_exit_session == date(2026, 12, 15)
        assert order.ref_price == 50.0
        assert "conf=" in order.reason and "slippage=5bps" in order.reason
        assert order.order_id == f"ord-daily-{order.prediction_id}"
    # Idempotent re-queue: existing orders are never duplicated.
    assert queue_paper_orders(
        store, preds, cohort=DAILY_COHORT, market_provider=market, max_positions=2, now_utc=NOW
    ) == []
    assert len(store.list_paper_orders(cohort=DAILY_COHORT)) == 2
    # Flat-only and missing-close signals do not create orders.
    flat = _pred("CCC", session, Direction.FLAT, confidence=0.9)
    assert queue_paper_orders(
        store, [flat], cohort=DAILY_COHORT, market_provider=market, max_positions=5, now_utc=NOW
    ) == []
    missing = SyntheticMarket({"XXX": {FIXTURE_SESSIONS[1]: (10.0, 10.0)}})
    assert queue_paper_orders(
        store,
        [_pred("XXX", session, Direction.UP)],
        cohort=DAILY_COHORT,
        market_provider=missing,
        max_positions=5,
        now_utc=NOW,
    ) == []
    skips = store.list_paper_order_skips()
    assert len(skips) == 1 and skips[0].reason == "missing_signal_close"


def test_queue_orders_for_session_filters_by_series_and_week_end(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "filter.sqlite")
    monday = date(2026, 12, 14)
    friday = date(2026, 12, 18)
    market = SyntheticMarket(
        {
            ticker: {
                monday: (10.0, 10.0),
                friday: (10.0, 10.0),
                date(2026, 12, 21): (10.0, 10.0),
            }
            for ticker in ("AAA", "BBB")
        }
    )
    # Daily-series call on Friday must not leak into the weekly cohort.
    daily_friday = _pred("AAA", friday, Direction.UP)
    weekly_friday = _pred("BBB", friday, Direction.UP, series="weekly_primary")
    daily_monday = _pred("AAA", monday, Direction.UP)
    for pred in (daily_friday, weekly_friday, daily_monday):
        store.save_prediction(pred)

    weekly_orders = queue_orders_for_session(
        store,
        cohort=WEEKLY_COHORT,
        signal_session=friday,
        market_provider=market,
        max_positions=5,
        now_utc=NOW,
    )
    assert [(o.ticker, o.prediction_id) for o in weekly_orders] == [("BBB", weekly_friday.prediction_id)]
    # Mid-week weekly signals are ignored entirely.
    assert queue_orders_for_session(
        store,
        cohort=WEEKLY_COHORT,
        signal_session=date(2026, 12, 17),
        market_provider=market,
        max_positions=5,
        now_utc=NOW,
    ) == []
    daily_orders = queue_orders_for_session(
        store,
        cohort=DAILY_COHORT,
        signal_session=monday,
        market_provider=market,
        max_positions=5,
        now_utc=NOW,
    )
    assert [o.ticker for o in daily_orders] == ["AAA"]
    assert store.get_paper_order("ord-weekly-pred-AAA-daily-2026-12-18") is None


# --------------------------------------------------------------------------- #
# Ledger accounting
# --------------------------------------------------------------------------- #
def test_daily_fill_close_nav_and_costs_accounting(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "ledger.sqlite")
    signal = date(2026, 12, 14)
    entry = date(2026, 12, 15)
    market = SyntheticMarket(
        {
            "AAA": {signal: (100.0, 100.0), entry: (102.0, 104.0)},
            "BBB": {signal: (50.0, 50.0), entry: (50.0, 49.0)},
            "SPY": {signal: (600.0, 600.0), entry: (602.0, 606.0)},
        }
    )
    preds = [
        _pred("AAA", signal, Direction.UP, confidence=0.8),
        _pred("BBB", signal, Direction.DOWN, confidence=0.7),
    ]
    for pred in preds:
        store.save_prediction(pred)
    orders = queue_paper_orders(
        store, preds, cohort=DAILY_COHORT, market_provider=market, max_positions=5, now_utc=NOW
    )
    assert len(orders) == 2

    settled = process_paper_session(store, session=entry, market_provider=market, now_utc=NOW)
    assert settled["fills_created"] == 2 and settled["closes_created"] == 2
    snap = store.get_paper_snapshot(DAILY_COHORT, entry)
    assert snap is not None

    slip = PAPER_SLIPPAGE_BPS / 10_000.0
    aaa_qty, bbb_qty = 45, 90
    aaa_entry = 102.0 * (1 + slip)
    aaa_exit = 104.0 * (1 - slip)
    bbb_entry = 50.0 * (1 - slip)
    bbb_exit = 49.0 * (1 + slip)
    aaa_comm, bbb_comm = commission_for(aaa_qty), commission_for(bbb_qty)
    assert aaa_comm == bbb_comm == 1.0  # minimum commission floor
    aaa_gross = (aaa_exit - aaa_entry) * aaa_qty
    bbb_gross = (bbb_entry - bbb_exit) * bbb_qty
    aaa_net = aaa_gross - 2 * aaa_comm
    bbb_net = bbb_gross - 2 * bbb_comm

    fills = {f.ticker: f for f in store.list_paper_fills(cohort=DAILY_COHORT)}
    assert fills["AAA"].price == pytest.approx(aaa_entry, rel=1e-6)
    assert fills["AAA"].notional == pytest.approx(aaa_entry * aaa_qty, rel=1e-6)
    assert fills["AAA"].slippage_cost == pytest.approx((aaa_entry - 102.0) * aaa_qty, rel=1e-5)
    assert fills["BBB"].price == pytest.approx(bbb_entry, rel=1e-6)
    assert fills["BBB"].slippage_cost == pytest.approx((50.0 - bbb_entry) * bbb_qty, rel=1e-5)

    closes = {c.ticker: c for c in store.list_paper_closes(cohort=DAILY_COHORT)}
    assert closes["AAA"].net_pnl == pytest.approx(aaa_net, abs=1e-5)
    assert closes["BBB"].net_pnl == pytest.approx(bbb_net, abs=1e-5)
    assert closes["AAA"].return_pct == pytest.approx(aaa_net / (aaa_entry * aaa_qty), abs=1e-6)

    # NAV = starting cash + sum of net realized P&L (no open positions after same-day exit).
    assert snap.open_positions == 0 and snap.positions_value == pytest.approx(0.0)
    assert snap.realized_pnl_cum == pytest.approx(aaa_net + bbb_net, abs=1e-4)
    assert snap.nav == pytest.approx(PAPER_STARTING_CASH + aaa_net + bbb_net, abs=1e-4)
    assert snap.unrealized_pnl == pytest.approx(0.0, abs=1e-4)
    expected_costs = (
        fills["AAA"].commission
        + fills["AAA"].slippage_cost
        + fills["BBB"].commission
        + fills["BBB"].slippage_cost
        + closes["AAA"].exit_commission
        + closes["AAA"].exit_slippage_cost
        + closes["BBB"].exit_commission
        + closes["BBB"].exit_slippage_cost
    )
    assert snap.costs_cum == pytest.approx(expected_costs, abs=1e-4)
    assert snap.turnover_cum > 0 and snap.drawdown <= 0.0
    assert snap.benchmark_close == 606.0

    # Idempotent re-run creates no duplicate fills/closes/snapshots.
    again = process_paper_session(store, session=entry, market_provider=market, now_utc=NOW)
    assert again["fills_created"] == 0 and again["closes_created"] == 0
    assert len(store.list_paper_fills(cohort=DAILY_COHORT)) == 2
    assert len(store.list_paper_closes(cohort=DAILY_COHORT)) == 2
    assert len(store.list_paper_snapshots(cohort=DAILY_COHORT)) == 1


def test_weekly_cohort_timing_and_mark_to_market(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "weekly.sqlite")
    friday = date(2026, 12, 11)
    monday = date(2026, 12, 14)
    week_exit = date(2026, 12, 18)
    market = SyntheticMarket(
        {
            "AAA": {
                friday: (100.0, 100.0),
                monday: (101.0, 105.0),
                week_exit: (106.0, 110.0),
            },
            "SPY": {
                friday: (600.0, 600.0),
                monday: (601.0, 603.0),
                week_exit: (604.0, 610.0),
            },
        }
    )
    pred = _pred("AAA", friday, Direction.UP, series="weekly_primary", confidence=0.9)
    store.save_prediction(pred)
    orders = queue_orders_for_session(
        store,
        cohort=WEEKLY_COHORT,
        signal_session=friday,
        market_provider=market,
        max_positions=10,
        now_utc=NOW,
    )
    assert len(orders) == 1
    order = orders[0]
    assert order.planned_entry_session == monday
    assert order.planned_exit_session == week_exit
    assert order.quantity == 45

    settled_entry = process_paper_session(store, session=monday, market_provider=market, now_utc=NOW)
    assert settled_entry["fills_created"] == 1 and settled_entry["closes_created"] == 0
    snap = store.get_paper_snapshot(WEEKLY_COHORT, monday)
    assert snap is not None and snap.open_positions == 1
    slip = PAPER_SLIPPAGE_BPS / 10_000.0
    entry_price = 101.0 * (1 + slip)
    # Unrealized P&L at Monday close (entry commission already incurred; close mark only).
    assert snap.unrealized_pnl == pytest.approx(
        (105.0 - entry_price) * 45 - commission_for(45), abs=1e-4
    )
    assert snap.gross_exposure == pytest.approx(105.0 * 45, abs=1e-4)
    assert snap.nav == pytest.approx(PAPER_STARTING_CASH + snap.unrealized_pnl, abs=1e-3)
    assert store.list_paper_closes(cohort=WEEKLY_COHORT) == []

    settled_exit = process_paper_session(store, session=week_exit, market_provider=market, now_utc=NOW)
    assert settled_exit["fills_created"] == 0 and settled_exit["closes_created"] == 1
    final = store.get_paper_snapshot(WEEKLY_COHORT, week_exit)
    assert final is not None and final.open_positions == 0
    exit_price = 110.0 * (1 - slip)
    gross = (exit_price - entry_price) * 45
    net = gross - 2 * commission_for(45)
    assert final.realized_pnl_cum == pytest.approx(net, abs=1e-4)
    assert final.nav == pytest.approx(PAPER_STARTING_CASH + net, abs=1e-4)
    assert final.benchmark_close == 610.0
    summary = paper_summary(store)
    weekly = summary["cohorts"]["weekly"]
    assert weekly["open_positions"] == 0 and weekly["pending_orders"] == 0
    assert weekly["orders"] == 1 and weekly["closes"] == 1
    assert len(store.list_paper_fills(cohort=WEEKLY_COHORT)) == 1
    assert summary["cohorts"]["daily"]["orders"] == 0
    assert summary["cohorts"]["daily"]["closes"] == 0


def test_missed_entry_session_is_skipped_never_filled_late(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "skip.sqlite")
    signal = date(2026, 12, 14)
    entry = date(2026, 12, 15)
    later = date(2026, 12, 16)
    market = SyntheticMarket(
        {
            "AAA": {signal: (100.0, 100.0), entry: (100.0, 100.0), later: (100.0, 100.0)},
            "SPY": {signal: (600.0, 600.0), later: (600.0, 600.0)},
        }
    )
    pred = _pred("AAA", signal, Direction.UP)
    store.save_prediction(pred)
    queue_paper_orders(
        store, [pred], cohort=DAILY_COHORT, market_provider=market, max_positions=5, now_utc=NOW
    )
    settled = process_paper_session(store, session=later, market_provider=market, now_utc=NOW)
    assert settled["fills_created"] == 0 and settled["skips_created"] == 1
    assert store.list_paper_fills() == []
    skips = store.list_paper_order_skips()
    assert len(skips) == 1 and skips[0].reason == "missed_entry_session"


# --------------------------------------------------------------------------- #
# Audited daily scan
# --------------------------------------------------------------------------- #
def test_daily_scan_records_audited_one_day_calls_idempotently(tmp_path: Path) -> None:
    settings = Settings(data_dir=FIXTURES.parent, db_path=tmp_path / "scratch.sqlite")
    store = CopilotStore(settings.db_path)
    providers = default_providers(offline=True, tickers=["NVDA", "MSFT", "AAPL"], settings=settings)
    llm = LLMClient(settings, stub=True)
    scan, attempts = scan_daily_pool(
        store,
        session=FIXTURE_AS_OF,
        providers=providers,
        llm=llm,
        settings=settings,
        now_utc=NOW,
        pool=("NVDA", "MSFT", "AAPL"),
        call_slots=2,
    )
    assert scan.scan_id == pool_scan_id(FIXTURE_AS_OF)
    assert scan.pool_name == DAILY_TRADING_POOL_VERSION
    assert scan.pool_size == 3 and scan.call_slots == 2 and scan.screened == 3
    assert len(scan.selected) == 2
    assert {row["ticker"] for row in scan.ranking} == {"NVDA", "MSFT", "AAPL"}
    assert len(attempts) == 2
    assert all(a.attempt_id == daily_call_attempt_id(FIXTURE_AS_OF, a.ticker) for a in attempts)
    assert {a.status for a in attempts} == {"recorded"}
    preds = store.list_predictions(series=DAILY_SERIES)
    assert len(preds) == 2
    for pred in preds:
        assert pred.prediction_id == daily_prediction_id(pred.ticker, FIXTURE_AS_OF)
        assert pred.series == "daily_primary"
        assert pred.horizon_primary_days == 1 and pred.horizon_secondary_days is None
        assert pred.trigger_news_ids == []
        assert pred.deadband > 0.0
        assert pred.ticker in scan.selected
        assert pred.model_slug == "stub"
    # Call-attempt log covers the scan and status maps to the saved call.
    attempt_by_ticker = {a.ticker: a for a in attempts}
    for pred in preds:
        assert attempt_by_ticker[pred.ticker].prediction_id == pred.prediction_id
        assert attempt_by_ticker[pred.ticker].audit_passed is True
    # Idempotent re-scan: no duplicate scan, attempts, research runs or predictions.
    scan2, attempts2 = scan_daily_pool(
        store,
        session=FIXTURE_AS_OF,
        providers=providers,
        llm=llm,
        settings=settings,
        now_utc=NOW,
        pool=("NVDA", "MSFT", "AAPL"),
        call_slots=2,
    )
    assert scan2.scan_id == scan.scan_id
    assert {a.attempt_id for a in attempts2} == {a.attempt_id for a in attempts}
    assert {a.status for a in attempts2} == {"recorded"}
    assert len(store.list_predictions(series=DAILY_SERIES)) == 2
    assert len(store.list_pool_scans()) == 1
    assert len(store.list_research_runs()) == 2


def test_retry_503_rescans_only_transient_llm_503_with_minute_spacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=FIXTURES.parent, db_path=tmp_path / "scratch.sqlite")
    store = CopilotStore(settings.db_path)
    providers = default_providers(offline=True, tickers=["NVDA", "MSFT", "AAPL"], settings=settings)
    llm = LLMClient(settings, stub=True)
    real_research = daily_mod.run_research
    failing = {"NVDA", "MSFT"}

    def flaky_run_research(ticker, session, **kwargs):
        if ticker in failing:
            raise LLMError(
                "Google request failed for gemini-3.5-flash-lite: "
                "InternalServerError: Error code: 503"
            )
        return real_research(ticker, session, **kwargs)

    monkeypatch.setattr(daily_mod, "run_research", flaky_run_research)
    scan, attempts = scan_daily_pool(
        store,
        session=FIXTURE_AS_OF,
        providers=providers,
        llm=llm,
        settings=settings,
        now_utc=NOW,
        pool=("NVDA", "MSFT", "AAPL"),
        call_slots=3,
    )
    assert set(scan.selected) == {"NVDA", "MSFT", "AAPL"}
    by_ticker = {a.ticker: a for a in attempts}
    assert by_ticker["AAPL"].status == "recorded"
    for ticker in ("NVDA", "MSFT"):
        assert by_ticker[ticker].status == "error"
        assert is_llm_503_attempt(by_ticker[ticker]) is True

    # The transient outage clears before the post-scan rescan pass.
    failing.clear()
    sleeps: list[float] = []
    updated = retry_daily_503_attempts(
        store,
        session=FIXTURE_AS_OF,
        providers=providers,
        llm=llm,
        now_utc=NOW,
        delay_seconds=60,
        sleep_fn=sleeps.append,
    )
    assert sleeps == [60.0]  # one-minute gap between the two 503 retries
    assert {a.ticker for a in updated} == {"NVDA", "MSFT"}
    assert all(a.status == "recorded" and a.prediction_id for a in updated)
    assert all(store.get_call_attempt(a.attempt_id).status == "recorded" for a in updated)
    assert len(store.list_predictions(series=DAILY_SERIES)) == 3
    # Second rescan finds no remaining 503 rows and does nothing.
    assert (
        retry_daily_503_attempts(
            store,
            session=FIXTURE_AS_OF,
            providers=providers,
            llm=llm,
            now_utc=NOW,
            sleep_fn=lambda _: pytest.fail("no retry should sleep"),
        )
        == []
    )


def test_retry_503_leaves_audit_rejections_and_other_errors_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_dir=FIXTURES.parent, db_path=tmp_path / "scratch.sqlite")
    store = CopilotStore(settings.db_path)
    providers = default_providers(offline=True, tickers=["NVDA", "MSFT", "AAPL"], settings=settings)
    llm = LLMClient(settings, stub=True)
    store.save_pool_scan(
        PoolScanRecord(
            scan_id=pool_scan_id(FIXTURE_AS_OF),
            as_of_session=FIXTURE_AS_OF,
            pool_name=DAILY_TRADING_POOL_VERSION,
            pool_size=3,
            call_slots=3,
            screened=3,
            selected=["NVDA", "MSFT", "AAPL"],
            ranking=[],
            warnings=[],
            created_at=NOW,
        )
    )
    rows = {
        "NVDA": ("rejected_audit", "1 ungrounded number(s) in prose: 14"),
        "MSFT": ("error", "LLMError: rate limit persisted for all keys"),
        "AAPL": (
            "error",
            "LLMError: Google request failed for gemini-3.5-flash-lite: "
            "InternalServerError: Error code: 503",
        ),
    }
    for ticker, (status, error) in rows.items():
        store.save_call_attempt(
            CallAttemptRecord(
                attempt_id=daily_call_attempt_id(FIXTURE_AS_OF, ticker),
                as_of_session=FIXTURE_AS_OF,
                ticker=ticker,
                series=DAILY_SERIES,
                status=status,  # type: ignore[arg-type]
                error=error,
                created_at=NOW,
            )
        )
    sleeps: list[float] = []
    updated = retry_daily_503_attempts(
        store,
        session=FIXTURE_AS_OF,
        providers=providers,
        llm=llm,
        now_utc=NOW,
        delay_seconds=60,
        sleep_fn=sleeps.append,
    )
    assert sleeps == []
    assert [a.ticker for a in updated] == ["AAPL"]
    assert updated[0].status == "recorded"
    assert store.get_call_attempt(daily_call_attempt_id(FIXTURE_AS_OF, "NVDA")).status == "rejected_audit"
    assert store.get_call_attempt(daily_call_attempt_id(FIXTURE_AS_OF, "MSFT")).status == "error"
    # A recorded row is immutable through the error-replacement helper.
    assert store.replace_error_call_attempt(updated[0]) is False
    assert store.get_call_attempt(daily_call_attempt_id(FIXTURE_AS_OF, "AAPL")).status == "recorded"


def test_daily_loop_retries_503_attempts_after_initial_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, store, providers, llm = _loop_env(tmp_path)
    monkeypatch.setattr(loop_mod, "DEFAULT_WATCHLIST", ("NVDA", "MSFT"))
    real_research = daily_mod.run_research
    first_attempt = {"NVDA", "MSFT", "AAPL"}

    def flaky_run_research(ticker, session, **kwargs):
        if ticker in first_attempt:
            first_attempt.discard(ticker)
            raise LLMError("Google request failed: InternalServerError: Error code: 503")
        return real_research(ticker, session, **kwargs)

    monkeypatch.setattr(daily_mod, "run_research", flaky_run_research)
    summary = loop_mod.run_daily_loop(
        store,
        as_of=date(2026, 12, 16),
        providers=providers,
        llm=llm,
        settings=settings,
        offline=True,
        now_utc=NOW,
        pool=("NVDA", "MSFT", "AAPL"),
        write_reports=False,
        retry_503_delay_seconds=0,
    )
    assert summary["attempt_counts"] == {"recorded": 3}
    assert summary["retry_503_attempted"] == 3
    assert summary["retry_503_recovered"] == 3
    assert len(store.list_predictions(series=DAILY_SERIES)) == 3


def test_daily_contract_rejects_non_one_day_horizon() -> None:
    from copilot.predict.contract import PredictionContractError

    settings = Settings(data_dir=FIXTURES.parent, db_path=Path(":memory:"))
    providers = default_providers(offline=True, tickers=["NVDA"], settings=settings)
    # Build a real packet + stub memo through the same code path the runner uses, then
    # call prediction_from_memo with the wrong daily horizon.
    from copilot.graph import build_research_graph, run_research

    llm = LLMClient(settings, stub=True)
    graph = build_research_graph(
        llm,
        statement_provider=providers.statement,
        market_provider=providers.market,
        news_provider=providers.news,
        debate_enabled=False,
    )
    result = run_research("NVDA", FIXTURE_AS_OF, graph=graph)
    prices = providers.market.get_prices("NVDA", as_of=FIXTURE_AS_OF)
    with pytest.raises(PredictionContractError, match="1-day primary horizon only"):
        prediction_from_memo(
            ticker="NVDA",
            as_of_session=FIXTURE_AS_OF,
            as_of_utc=NOW,
            memo=result.memo,
            packet=result.packet,
            prices=prices,
            series=DAILY_SERIES,
            horizon_primary_days=5,
            horizon_secondary_days=None,
        )
    with pytest.raises(PredictionContractError, match="1-day primary horizon only"):
        prediction_from_memo(
            ticker="NVDA",
            as_of_session=FIXTURE_AS_OF,
            as_of_utc=NOW,
            memo=result.memo,
            packet=result.packet,
            prices=prices,
            series=DAILY_SERIES,
            horizon_primary_days=1,
            horizon_secondary_days=1,
        )


# --------------------------------------------------------------------------- #
# End-to-end loop, safety guard, reports
# --------------------------------------------------------------------------- #
def _loop_env(tmp_path: Path) -> tuple[Settings, CopilotStore, object, LLMClient]:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    report_root = Settings(data_dir=ROOT / "data")
    # Live database path is tmp_path/data/copilot.sqlite; the loop runs on a scratch DB.
    settings = Settings(data_dir=data_dir, db_path=data_dir / "copilot.sqlite")
    store = CopilotStore(tmp_path / "scratch.sqlite")
    providers = default_providers(offline=True, tickers=["NVDA", "MSFT", "AAPL"], settings=report_root)
    llm = LLMClient(report_root, stub=True)
    return settings, store, providers, llm


def test_loop_refuses_offline_or_stub_against_live_database(tmp_path: Path) -> None:
    settings, _, providers, llm = _loop_env(tmp_path)
    live_store = CopilotStore(settings.db_path)
    with pytest.raises(loop_mod.LoopSafetyError):
        loop_mod.run_daily_loop(
            live_store,
            as_of=FIXTURE_AS_OF,
            providers=providers,
            llm=llm,
            settings=settings,
            offline=True,
            now_utc=NOW,
            pool=("NVDA", "MSFT"),
        )
    with pytest.raises(loop_mod.LoopSafetyError):
        loop_mod.run_daily_loop(
            live_store,
            as_of=FIXTURE_AS_OF,
            providers=providers,
            llm=llm,
            settings=settings,
            stub_llm=True,
            now_utc=NOW,
            pool=("NVDA", "MSFT"),
        )
    assert live_store.list_predictions() == []
    assert live_store.list_pool_scans() == []


def test_assert_session_data_ready_fails_loudly_when_benchmark_bar_missing(tmp_path: Path) -> None:
    settings, _, providers, _ = _loop_env(tmp_path)
    # Fixture SPY ends 2026-12-18: asking for the next session must raise, not silently record.
    with pytest.raises(RuntimeError, match="market data not ready"):
        loop_mod.assert_session_data_ready(providers, date(2026, 12, 21))
    loop_mod.assert_session_data_ready(providers, date(2026, 12, 18))
    empty = type("P", (), {"market": SyntheticMarket({"SPY": {date(2026, 12, 18): (1.0, 1.0)}})})()
    with pytest.raises(RuntimeError, match="market data not ready"):
        loop_mod.assert_session_data_ready(empty, date(2026, 12, 21))


def test_daily_loop_runs_end_to_end_idempotently_and_writes_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, store, providers, llm = _loop_env(tmp_path)
    monkeypatch.setattr(loop_mod, "DEFAULT_WATCHLIST", ("NVDA", "MSFT"))
    reports_dir = tmp_path / "reports"
    pool = ("NVDA", "MSFT", "AAPL")

    first = loop_mod.run_daily_loop(
        store,
        as_of=date(2026, 12, 16),
        providers=providers,
        llm=llm,
        settings=settings,
        offline=True,
        now_utc=NOW,
        pool=pool,
        report_dir=reports_dir,
    )
    assert first["session"] == "2026-12-16" and first["paper_only"] is True
    assert first["pool_size"] == 3 and first["call_slots"] == DAILY_CALL_SLOTS
    assert len(first["selected"]) == 3
    assert first["daily_orders_created"] >= 1
    assert first["weekly_ran"] is False
    assert store.list_predictions(series=DAILY_SERIES) and all(
        p.as_of_session == date(2026, 12, 16) and p.horizon_primary_days == 1
        for p in store.list_predictions(series=DAILY_SERIES)
    )
    assert len(store.list_pool_scans()) == 1
    assert Path(first["reports"]["daily"]["markdown"]).is_file()
    assert Path(first["reports"]["daily"]["json"]).is_file()
    assert Path(first["reports"]["daily"]["pdf"]).is_file()
    assert store.get_paper_snapshot(DAILY_COHORT, date(2026, 12, 16)) is not None
    # Orders queue for the next session; nothing fills on signal day.
    queued = store.list_paper_orders(cohort=DAILY_COHORT)
    assert queued and all(o.planned_entry_session == date(2026, 12, 17) for o in queued)
    assert store.list_paper_fills(cohort=DAILY_COHORT) == []

    # Re-running the same session is fully idempotent.
    counts = (
        len(store.list_predictions()),
        len(store.list_research_runs()),
        len(store.list_pool_scans()),
        len(store.list_call_attempts()),
        len(store.list_paper_orders()),
        len(store.list_paper_snapshots()),
    )
    second = loop_mod.run_daily_loop(
        store,
        as_of=date(2026, 12, 16),
        providers=providers,
        llm=llm,
        settings=settings,
        offline=True,
        now_utc=NOW,
        pool=pool,
        report_dir=reports_dir,
    )
    assert second["scan_id"] == first["scan_id"]
    assert second["attempt_counts"] == {"recorded": 3}
    assert second["daily_orders_created"] == 0
    assert counts == (
        len(store.list_predictions()),
        len(store.list_research_runs()),
        len(store.list_pool_scans()),
        len(store.list_call_attempts()),
        len(store.list_paper_orders()),
        len(store.list_paper_snapshots()),
    )

    # Next session settles fills/closes at that day's open/close.
    third = loop_mod.run_daily_loop(
        store,
        as_of=date(2026, 12, 17),
        providers=providers,
        llm=llm,
        settings=settings,
        offline=True,
        now_utc=NOW,
        pool=pool,
        report_dir=reports_dir,
    )
    assert third["paper_session"]["fills_created"] >= 1
    assert third["paper_session"]["closes_created"] >= 1
    snap = store.get_paper_snapshot(DAILY_COHORT, date(2026, 12, 17))
    assert snap is not None and snap.open_positions == 0
    assert snap.nav != 100_000.0  # realized virtual P&L net of modeled costs

    # Friday session also runs the weekly cohort and writes the weekly report.
    fourth = loop_mod.run_daily_loop(
        store,
        as_of=date(2026, 12, 18),
        providers=providers,
        llm=llm,
        settings=settings,
        offline=True,
        now_utc=NOW,
        pool=pool,
        report_dir=reports_dir,
    )
    assert fourth["weekly_ran"] is True
    weekly_preds = store.list_predictions(series="weekly_primary")
    assert len(weekly_preds) == 2 and all(p.as_of_session == date(2026, 12, 18) for p in weekly_preds)
    assert all(p.horizon_primary_days == 5 and p.horizon_secondary_days == 1 for p in weekly_preds)
    weekly_orders = store.list_paper_orders(cohort=WEEKLY_COHORT)
    assert all(
        o.planned_entry_session == date(2026, 12, 21)
        and o.planned_exit_session == date(2026, 12, 28)
        for o in weekly_orders
    )
    assert "weekly" in fourth["reports"]
    for key in ("json", "markdown", "pdf"):
        assert Path(fourth["reports"]["weekly"][key]).is_file()

    # Resolved daily outcomes exist for calls whose exit session has arrived.
    daily_outcomes = [
        o for o in store.list_outcomes() if o.prediction_id.startswith("pred-") and o.horizon_days == 1
    ]
    assert daily_outcomes
    assert not [o for o in daily_outcomes if o.exit_session > date(2026, 12, 18)]

    daily_json = json.loads(Path(fourth["reports"]["daily"]["json"]).read_text(encoding="utf-8"))
    assert daily_json["report_type"] == "daily" and daily_json["session"] == "2026-12-18"
    assert daily_json["paper_only"] is True and "not investment advice" in daily_json["disclaimer"]
    assert "pool_scan" in daily_json and "calls" in daily_json and "paper" in daily_json
    assert "gates" in daily_json and "honest_claims" in daily_json and "resolved" in daily_json
    assert daily_json["files"]["pdf"].endswith("daily_2026-12-18.pdf")
    weekly_json = json.loads(Path(fourth["reports"]["weekly"]["json"]).read_text(encoding="utf-8"))
    assert weekly_json["report_type"] == "weekly" and weekly_json["week_end"] == "2026-12-18"
    assert set(weekly_json["calibration"]) >= {
        "weekly_primary_5d",
        "weekly_primary_1d",
        "event_5d",
        "event_1d",
        "discovery_5d",
        "daily_primary_1d",
    }
    assert set(weekly_json["performance"]) == {"daily", "weekly"}
    assert weekly_json["lessons"]["version"] == "lessons-v1"
    assert weekly_json["gates"]["n_calibration_min"] == 200
    assert weekly_json["gates"]["n_skill_claim"] == 500
    assert weekly_json["gates"]["overall_status"] in {"insufficient", "provisional"}
    assert set(weekly_json["failure_modes"]) == {"this_week", "all_time"}
    assert weekly_json["honest_claims"]
    # PDF bundle: valid header/EOF, deterministic renderer.
    pdf = Path(fourth["reports"]["daily"]["pdf"]).read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert render_pdf_bytes("# Hello\n\nWorld") == render_pdf_bytes("# Hello\n\nWorld")
    md = Path(fourth["reports"]["weekly"]["markdown"]).read_text(encoding="utf-8")
    assert "Weekly Paper-Trading Research Report" in md and "Calibration" in md
    assert "not investment advice" in md.lower()


def test_reports_respect_session_cutoffs_without_lookahead(tmp_path: Path) -> None:
    settings, store, _, _ = _loop_env(tmp_path)
    early = _pred("NVDA", date(2026, 12, 14), Direction.UP, confidence=0.62)
    late = _pred("MSFT", date(2026, 12, 16), Direction.DOWN, confidence=0.71)
    for pred in (early, late):
        store.save_prediction(pred)
    market = CSVProvider(FIXTURES / "prices")
    report = build_daily_report(
        store, session=date(2026, 12, 14), market_provider=market, now_utc=NOW
    )
    assert report["session"] == "2026-12-14"
    assert {row["prediction_id"] for row in report["calls"]} == {early.prediction_id}
    # The later call is invisible to an earlier report.
    assert all("2026-12-16" not in json.dumps(row) for row in report["calls"])
    # Weekly report ending 2026-12-18 includes both, but a week ending 2026-12-11 includes neither.
    weekly_early = build_weekly_report(
        store, week_end=date(2026, 12, 11), market_provider=market, now_utc=NOW
    )
    assert weekly_early["calibration"]["daily_primary_1d"]["n_predictions"] == 0
    weekly_late = build_weekly_report(
        store, week_end=date(2026, 12, 18), market_provider=market, now_utc=NOW
    )
    assert weekly_late["calibration"]["daily_primary_1d"]["n_predictions"] == 2
    assert weekly_late["calibration"]["daily_primary_1d"]["n_resolved"] == 0


# --------------------------------------------------------------------------- #
# UI / API integration
# --------------------------------------------------------------------------- #
def test_load_paper_data_missing_and_populated(tmp_path: Path) -> None:
    missing = tmp_path / "missing.sqlite"
    empty = ui_data.load_paper_data(missing, settings=Settings(data_dir=tmp_path))
    assert empty["exists"] is False and empty["summary"] is None and empty["scans"] == []
    assert not missing.exists()

    settings = Settings(data_dir=tmp_path, db_path=tmp_path / "paper.sqlite")
    store = CopilotStore(settings.db_path)
    session = date(2026, 12, 14)
    market = SyntheticMarket(
        {"AAA": {session: (10.0, 10.0), date(2026, 12, 15): (10.0, 10.0)}, "SPY": {session: (100.0, 100.0)}}
    )
    pred = _pred("AAA", session, Direction.UP)
    store.save_prediction(pred)
    queue_paper_orders(store, [pred], cohort=DAILY_COHORT, market_provider=market, max_positions=5, now_utc=NOW)
    process_paper_session(store, session=date(2026, 12, 15), market_provider=market, now_utc=NOW)
    reports_dir = tmp_path / "reports"
    write_daily_report(
        store, session=session, market_provider=market, output_dir=reports_dir, settings=settings, now_utc=NOW
    )
    # Non-bundle JSON in the reports directory (e.g. the golden replay report) is ignored.
    (reports_dir / "golden_eval.json").write_text("{}", encoding="utf-8")
    write_weekly_report(
        store, week_end=date(2026, 12, 18), market_provider=market, output_dir=reports_dir, settings=settings, now_utc=NOW
    )
    payload = ui_data.load_paper_data(settings.db_path, settings=settings)
    assert payload["exists"] is True
    assert payload["summary"]["cohorts"]["daily"]["orders"] == 1
    assert payload["summary"]["cohorts"]["daily"]["closes"] == 1
    assert payload["orders"][0]["ticker"] == "AAA"
    assert len(payload["fills"]) == 1 and len(payload["closes"]) == 1
    assert payload["positions"][0]["ticker"] == "AAA"
    assert {r["name"] for r in payload["reports"]} == {"daily_2026-12-14", "weekly_2026-12-18"}
    daily_report = next(r for r in payload["reports"] if r["name"] == "daily_2026-12-14")
    assert set(daily_report["files"]) == {"md", "json", "pdf"}
    assert daily_report["kind"] == "daily"


def test_paper_and_report_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(data_dir=tmp_path, db_path=tmp_path / "copilot.sqlite")
    store = CopilotStore(settings.db_path)
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "daily_2026-12-14.md").write_text("# Daily\n", encoding="utf-8")
    (reports_dir / "secret.txt").write_text("no", encoding="utf-8")
    market = SyntheticMarket(
        {
            "AAA": {date(2026, 12, 14): (10.0, 10.0), date(2026, 12, 15): (10.0, 10.0)},
            "SPY": {date(2026, 12, 14): (100.0, 100.0)},
        }
    )
    pred = _pred("AAA", date(2026, 12, 14), Direction.UP)
    store.save_prediction(pred)
    queue_paper_orders(store, [pred], cohort=DAILY_COHORT, market_provider=market, max_positions=5, now_utc=NOW)
    process_paper_session(store, session=date(2026, 12, 15), market_provider=market, now_utc=NOW)
    monkeypatch.setattr(web, "get_settings", lambda: settings)
    client = TestClient(web.create_app())

    resp = client.get("/api/paper")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["exists"] is True
    assert payload["summary"]["cohorts"]["daily"]["orders"] == 1
    assert len(payload["fills"]) == 1
    assert payload["reports"][0]["name"] == "daily_2026-12-14"

    md = client.get("/api/report", params={"name": "daily_2026-12-14.md"})
    assert md.status_code == 200 and md.text == "# Daily\n"
    assert md.headers["content-type"].startswith("text/markdown")
    assert client.get("/api/report", params={"name": "../copilot.sqlite"}).status_code == 400
    assert client.get("/api/report", params={"name": "secret.txt"}).status_code == 400
    assert client.get("/api/report", params={"name": "missing.md"}).status_code == 404


def test_pdf_renderer_handles_unicode_and_pagination() -> None:
    text = "# Report\n\n" + ("Line of text with unicode — café ✓\n" * 120)
    pdf = render_pdf_bytes(text)
    assert pdf.startswith(b"%PDF-1.4")
    assert pdf.rstrip().endswith(b"%%EOF")
    assert b"/Type /Page" in pdf and pdf.count(b"/Type /Page") >= 2
    assert math.isfinite(len(pdf))
    assert latest_completed_week_end(date(2026, 12, 16)) == date(2026, 12, 11)
