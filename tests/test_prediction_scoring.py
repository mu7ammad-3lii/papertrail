"""Tests for the prediction contract, SQLite store, scoring/baselines, runner and CLI."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from copilot.agents.llm import LLMClient
from copilot.config import Settings
from copilot.ingest.market_data import CSVProvider
from copilot.predict.contract import (
    DEADBAND_VOL_LOOKBACK,
    DISCOVERY_SERIES,
    EVENT_SERIES,
    HORIZON_PRIMARY_DAYS,
    HORIZON_SECONDARY_DAYS,
    PRIMARY_SERIES,
    PredictionContractError,
    ResolutionError,
    classify_return,
    compute_deadband,
    compute_deadbands,
    deadband_floor,
    event_entry_session,
    event_prediction_id,
    latest_session,
    most_recent_weekday,
    prediction_from_memo,
    prediction_horizons,
    resolve_prediction,
    trailing_daily_vol,
    weekly_prediction_id,
)
from copilot.predict.runner import (
    default_providers,
    main,
    resolve_pending,
    run_events,
    run_weekly,
    scorecards_from_store,
)
from copilot.predict.scoring import (
    brier_score,
    calibration_bins,
    cluster_bootstrap_ci,
    compute_scorecard,
    format_scorecard,
    implied_distribution,
    log_loss_score,
    momentum_baseline_label,
    scorecards,
)
from copilot.schemas.agents import AgentMemo, AuditResult, EvidencePacket
from copilot.schemas.predictions import Direction, Outcome, Prediction
from copilot.storage import CopilotStore, DuplicateRecordError, ResearchRunRecord, StorageError

ROOT = Path(__file__).resolve().parents[1]
FIX_PRICES = ROOT / "data" / "fixtures" / "prices"
SETTINGS = Settings(data_dir=ROOT / "data")
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)


# --------------------------------------------------------------------------- #
# Synthetic helpers
# --------------------------------------------------------------------------- #
def make_prices(closes: list[float], start: str = "2026-01-05") -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c * 1.01 for c in closes],
            "low": [c * 0.99 for c in closes],
            "close": closes,
            "volume": [1_000.0] * len(closes),
        },
        index=idx,
    )


def make_prediction(
    prediction_id: str,
    *,
    ticker: str = "AAA",
    as_of_session: date = date(2026, 1, 5),
    direction: Direction = Direction.UP,
    confidence: float = 0.7,
    deadband: float = 0.01,
    secondary_deadband: float | None = 0.005,
    series: str = PRIMARY_SERIES,
    trigger_news_ids: list[str] | None = None,
) -> Prediction:
    return Prediction(
        prediction_id=prediction_id,
        ticker=ticker,
        as_of_utc=datetime(2026, 1, 5, 22, 0, tzinfo=UTC),
        as_of_session=as_of_session,
        series=series,  # type: ignore[arg-type]
        direction=direction,
        confidence=confidence,
        deadband=deadband,
        secondary_deadband=secondary_deadband,
        horizon_primary_days=HORIZON_PRIMARY_DAYS,
        horizon_secondary_days=HORIZON_SECONDARY_DAYS,
        trigger_news_ids=trigger_news_ids or [],
        rationale="research evaluation only",
        evidence_ids=["ratio.net_margin"],
        payload_hash="a" * 64,
    )


def make_outcome(
    prediction: Prediction,
    horizon_days: int,
    label: Direction,
    *,
    return_frac: float = 0.02,
    deadband: float | None = None,
    entry_session: date | None = None,
    exit_session: date | None = None,
) -> Outcome:
    return Outcome(
        prediction_id=prediction.prediction_id,
        horizon_days=horizon_days,
        entry_session=entry_session or prediction.as_of_session,
        exit_session=exit_session or prediction.as_of_session + timedelta(days=horizon_days),
        entry_close=100.0,
        exit_close=100.0 * (1.0 + return_frac),
        return_frac=return_frac,
        deadband=deadband if deadband is not None else prediction.deadband,
        label=label,
    )


def make_packet_and_memo(
    *,
    ticker: str = "NVDA",
    as_of: date = date(2026, 1, 5),
    view: Direction | None = Direction.UP,
    confidence: float | None = 0.72,
) -> tuple[EvidencePacket, AgentMemo]:
    packet = EvidencePacket(
        ticker=ticker,
        as_of_date=as_of,
        metrics={"ratio.net_margin": 0.55, "fund.revenue": 1.0e11, "risk.annualized_vol": 0.4},
        metric_sources={"ratio.net_margin": "test"},
    )
    memo = AgentMemo(
        ticker=ticker,
        as_of_date=as_of,
        thesis_summary="NVDA research snapshot (directional research evaluation only, not investment advice).",
        citations=["ratio.net_margin", "fund.revenue"],
        claims=[],
        directional_view=view,
        view_confidence=confidence,
        model_meta={
            "model": "vendor/strong",
            "generation_id": "gen-1",
            "cost_usd": 0.0123,
            "prompt_version": "v1",
        },
    )
    return packet, memo


# --------------------------------------------------------------------------- #
# Contract: deadbands and labels
# --------------------------------------------------------------------------- #
def test_deadband_floors_vol_scaling_and_freeze_semantics() -> None:
    assert deadband_floor(1) == 0.0025
    assert deadband_floor(5) == 0.0075
    assert deadband_floor(2) == pytest.approx(0.0025 * math.sqrt(2))

    # Constant 1% daily growth -> zero return variance -> floor only.
    steady = make_prices([100.0 * (1.01**i) for i in range(21)])
    as_of = steady.index[-1].date()
    assert trailing_daily_vol(steady, as_of) == pytest.approx(0.0, abs=1e-12)
    assert compute_deadband(steady, as_of, 1) == 0.0025
    assert compute_deadband(steady, as_of, 5) == 0.0075
    assert compute_deadband(steady, as_of, 10) == round(0.0025 * math.sqrt(10), 6)

    # Alternating +2% / -2% returns -> vol = 0.02 * sqrt(20/19); deadband = 0.25 * vol * sqrt(h).
    returns = [0.02, -0.02] * 10
    closes = [100.0]
    for r in returns:
        closes.append(closes[-1] * (1.0 + r))
    noisy = make_prices(closes)
    as_of_n = noisy.index[-1].date()
    expected_vol = float(np.std(returns, ddof=1))
    assert trailing_daily_vol(noisy, as_of_n) == pytest.approx(expected_vol, rel=1e-9)
    assert trailing_daily_vol(noisy, as_of_n, lookback=DEADBAND_VOL_LOOKBACK) == pytest.approx(
        expected_vol, rel=1e-9
    )
    db1 = compute_deadband(noisy, as_of_n, 1)
    db5 = compute_deadband(noisy, as_of_n, 5)
    assert db1 == round(max(0.0025, 0.25 * expected_vol), 6)
    assert db5 == round(max(0.0075, 0.25 * expected_vol * math.sqrt(5)), 6)
    assert db5 > db1  # volatility-scaled and horizon-scaled
    assert compute_deadbands(noisy, as_of_n) == (db5, db1)
    assert compute_deadbands(noisy, as_of_n, horizon_secondary_days=None) == (db5, None)

    # The deadband only uses bars <= as_of_session: later wild moves cannot change it.
    later = pd.concat(
        [
            noisy,
            make_prices([500.0, 10.0, 900.0], start=str(as_of_n + timedelta(days=1))),
        ]
    )
    assert compute_deadband(later, as_of_n, 5) == db5
    assert compute_deadband(later, as_of_n, 1) == db1

    # Too little history -> floor only; missing prices -> floor only.
    tiny = make_prices([100.0, 101.0])
    assert trailing_daily_vol(tiny, tiny.index[-1].date()) is None
    assert compute_deadband(tiny, tiny.index[-1].date(), 5) == 0.0075
    assert compute_deadband(None, date(2026, 1, 5), 5) == 0.0075

    # Volatility below the floor threshold -> floor wins.
    calm_returns = [0.001, -0.001] * 10
    calm_closes = [100.0]
    for r in calm_returns:
        calm_closes.append(calm_closes[-1] * (1.0 + r))
    calm = make_prices(calm_closes)
    assert compute_deadband(calm, calm.index[-1].date(), 5) == 0.0075
    assert compute_deadband(calm, calm.index[-1].date(), 1) == 0.0025


def test_classify_return_is_strict_about_the_flat_band() -> None:
    assert classify_return(0.01, 0.01) is Direction.UP  # boundary is inclusive
    assert classify_return(0.009999, 0.01) is Direction.FLAT
    assert classify_return(-0.01, 0.01) is Direction.DOWN
    assert classify_return(-0.009999, 0.01) is Direction.FLAT
    assert classify_return(0.0, 0.01) is Direction.FLAT
    assert classify_return(0.05, 0.01) is Direction.UP
    assert classify_return(-0.05, 0.01) is Direction.DOWN


# --------------------------------------------------------------------------- #
# Contract: resolution
# --------------------------------------------------------------------------- #
def test_resolve_prediction_returns_horizon_outcomes_with_frozen_deadbands() -> None:
    closes = [100.0, 101.0, 102.0, 103.0, 104.0, 110.0, 109.0, 108.0, 107.0, 106.0]
    prices = make_prices(closes)
    start = prices.index[0].date()
    pred = make_prediction(
        "p1", as_of_session=start, direction=Direction.UP, deadband=0.02, secondary_deadband=0.015
    )
    when = datetime(2026, 2, 1, tzinfo=UTC)
    outcomes = resolve_prediction(pred, prices, resolved_at=when)
    assert [o.horizon_days for o in outcomes] == [5, 1]  # primary first, then secondary
    h5, h1 = outcomes
    assert h5.entry_session == start and h5.entry_close == 100.0
    assert h5.exit_close == 110.0 and h5.return_frac == pytest.approx(0.10)
    assert h5.exit_session == prices.index[5].date()
    assert h5.deadband == 0.02 and h5.label is Direction.UP
    assert h1.exit_close == 101.0 and h1.return_frac == pytest.approx(0.01)
    assert h1.exit_session == prices.index[1].date()
    assert h1.deadband == 0.015 and h1.label is Direction.FLAT  # 1% < 1.5% frozen band
    assert h5.resolved_at == when and h1.resolved_at == when
    assert all(o.prediction_id == "p1" for o in outcomes)

    # Partial resolution: from session index 5 only the 1-day horizon is closed; +5 is not yet available.
    pred_mid = make_prediction(
        "p2", as_of_session=prices.index[5].date(), deadband=0.015, secondary_deadband=0.01
    )
    mid_outcomes = resolve_prediction(pred_mid, prices)
    assert [o.horizon_days for o in mid_outcomes] == [1]
    assert mid_outcomes[0].exit_close == 109.0
    assert mid_outcomes[0].return_frac == pytest.approx(109.0 / 110.0 - 1.0)
    assert mid_outcomes[0].label is Direction.FLAT  # -0.909% within 1% band

    # Negative move beyond the band -> down.
    pred_down = make_prediction(
        "p3", as_of_session=prices.index[5].date(), deadband=0.015, secondary_deadband=0.005
    )
    down = resolve_prediction(pred_down, prices)[0]
    assert down.label is Direction.DOWN

    # No future bars at all -> no outcomes yet (not an error).
    pred_last = make_prediction("p4", as_of_session=prices.index[-1].date())
    assert resolve_prediction(pred_last, prices) == []

    # Secondary deadband falls back to the primary one when not frozen separately.
    pred_fallback = make_prediction("p5", as_of_session=start, deadband=0.02, secondary_deadband=None)
    fallback = {o.horizon_days: o for o in resolve_prediction(pred_fallback, prices)}
    assert fallback[1].deadband == 0.02 and fallback[1].label is Direction.FLAT  # 1% < 2%

    # Missing entry session -> explicit error.
    with pytest.raises(ResolutionError, match="entry session"):
        resolve_prediction(make_prediction("p6", as_of_session=date(2026, 1, 3)), prices)
    with pytest.raises(ResolutionError):
        resolve_prediction(pred, pd.DataFrame(columns=["close"]))


def test_prediction_horizons_lists_primary_and_secondary_only_when_distinct() -> None:
    pred = make_prediction("p1", deadband=0.02, secondary_deadband=0.01)
    assert prediction_horizons(pred) == [(5, 0.02), (1, 0.01)]
    same = make_prediction("p2", deadband=0.02, secondary_deadband=None)
    assert prediction_horizons(same) == [(5, 0.02), (1, 0.02)]


# --------------------------------------------------------------------------- #
# Contract: sessions & event entry rule
# --------------------------------------------------------------------------- #
def test_event_entry_session_uses_first_close_after_publication() -> None:
    sessions = [
        date(2026, 11, 16),
        date(2026, 11, 17),
        date(2026, 11, 18),
        date(2026, 11, 19),
        date(2026, 11, 20),
    ]
    # After the (conservative) 20:00 UTC close -> next session.
    assert event_entry_session(datetime(2026, 11, 17, 21, 5, tzinfo=UTC), sessions) == date(2026, 11, 18)
    # Published during the session -> same session's close.
    assert event_entry_session(datetime(2026, 11, 17, 14, 30, tzinfo=UTC), sessions) == date(2026, 11, 17)
    # Exactly at the cutoff is treated as after close.
    assert event_entry_session(datetime(2026, 11, 17, 20, 0, tzinfo=UTC), sessions) == date(2026, 11, 18)
    # Weekend publication -> next session (Monday).
    assert event_entry_session(datetime(2026, 11, 14, 15, 0, tzinfo=UTC), sessions) == date(2026, 11, 16)
    # Timezone-aware non-UTC input is converted to UTC first (19:00 EST = 00:00 UTC next day).
    est = datetime(2026, 11, 17, 19, 0, tzinfo=timezone_offset(-5))
    assert event_entry_session(est, sessions) == date(2026, 11, 18)
    # Naive datetimes are treated as UTC.
    assert event_entry_session(datetime(2026, 11, 17, 10, 0), sessions) == date(2026, 11, 17)
    # Published after the last available session close -> no entry session yet.
    assert event_entry_session(datetime(2026, 11, 20, 21, 0, tzinfo=UTC), sessions) is None
    assert event_entry_session(datetime(2026, 11, 21, 12, 0, tzinfo=UTC), sessions) is None


def timezone_offset(hours: int):
    from datetime import timezone

    return timezone(timedelta(hours=hours))


def test_latest_session_and_weekly_cadence_helpers() -> None:
    prices = make_prices([100.0] * 10, start="2026-01-05")  # Mon 2026-01-05 .. Fri 2026-01-16
    assert latest_session(prices, date(2026, 1, 16)) == date(2026, 1, 16)
    assert latest_session(prices, date(2026, 1, 18)) == date(2026, 1, 16)  # Sunday -> Friday
    assert latest_session(prices, date(2026, 1, 12)) == date(2026, 1, 12)
    assert latest_session(prices, date(2026, 1, 4)) is None
    # 2026-12-20 is a Sunday -> most recent Friday is 2026-12-18.
    assert date(2026, 12, 20).weekday() == 6
    assert most_recent_weekday(date(2026, 12, 20)) == date(2026, 12, 18)
    assert most_recent_weekday(date(2026, 12, 18)) == date(2026, 12, 18)
    assert most_recent_weekday(date(2026, 12, 14)) == date(2026, 12, 11)  # Monday -> previous Friday


# --------------------------------------------------------------------------- #
# Contract: prediction_from_memo
# --------------------------------------------------------------------------- #
def test_prediction_from_memo_freezes_deadbands_ids_and_metadata() -> None:
    returns = [0.02, -0.02] * 10
    closes = [100.0]
    for r in returns:
        closes.append(closes[-1] * (1.0 + r))
    prices = make_prices(closes)
    as_of = prices.index[-1].date()
    packet, memo = make_packet_and_memo(as_of=as_of, view=Direction.UP, confidence=0.72)

    pred = prediction_from_memo(
        ticker="NVDA",
        as_of_session=as_of,
        as_of_utc=NOW,
        memo=memo,
        packet=packet,
        prices=prices,
    )
    exp_db5, exp_db1 = compute_deadbands(prices, as_of)
    assert (
        pred.prediction_id == weekly_prediction_id("NVDA", as_of) == f"pred-NVDA-weekly-{as_of.isoformat()}"
    )
    assert pred.ticker == "NVDA" and pred.series == PRIMARY_SERIES and pred.as_of_session == as_of
    assert pred.direction is Direction.UP and pred.confidence == 0.72
    assert pred.deadband == exp_db5 and pred.secondary_deadband == exp_db1
    assert pred.horizon_primary_days == 5 and pred.horizon_secondary_days == 1
    assert pred.trigger_news_ids == []
    assert pred.evidence_ids == ["ratio.net_margin", "fund.revenue"]
    assert pred.as_of_utc == NOW
    assert pred.model_slug == "vendor/strong" and pred.generation_id == "gen-1"
    assert pred.cost_usd == pytest.approx(0.0123) and pred.prompt_version == "v1"
    assert len(pred.payload_hash) == 64
    assert "not investment advice" in pred.rationale

    # Deterministic payload hash: same inputs -> same hash; changed confidence -> different hash.
    again = prediction_from_memo(
        ticker="NVDA", as_of_session=as_of, as_of_utc=NOW, memo=memo, packet=packet, prices=prices
    )
    assert again.payload_hash == pred.payload_hash
    packet2, memo2 = make_packet_and_memo(as_of=as_of, view=Direction.UP, confidence=0.9)
    changed = prediction_from_memo(
        ticker="NVDA", as_of_session=as_of, as_of_utc=NOW, memo=memo2, packet=packet2, prices=prices
    )
    assert changed.payload_hash != pred.payload_hash and changed.confidence == 0.9

    # Event series: deterministic id from ticker + entry session + trigger set, ids sorted/deduped.
    event = prediction_from_memo(
        ticker="NVDA",
        as_of_session=as_of,
        as_of_utc=NOW,
        memo=memo,
        packet=packet,
        prices=prices,
        series=EVENT_SERIES,
        trigger_news_ids=["news.b", "news.a", "news.b"],
    )
    assert event.series == EVENT_SERIES and event.trigger_news_ids == ["news.a", "news.b"]
    assert event.prediction_id.startswith(f"pred-NVDA-event-{as_of.isoformat()}-")
    assert len(event.prediction_id.rsplit("-", 1)[1]) == 8
    assert event.payload_hash != pred.payload_hash
    assert event.prediction_id == event_prediction_id(
        "NVDA", as_of, ["news.a", "news.b"], digest=event.payload_hash
    )


def test_prediction_from_memo_rejects_incomplete_or_mismatched_inputs() -> None:
    prices = make_prices([100.0] * 25)
    as_of = prices.index[-1].date()

    packet, memo = make_packet_and_memo(as_of=as_of, view=None, confidence=None)
    with pytest.raises(PredictionContractError, match="directional_view"):
        prediction_from_memo(
            ticker="NVDA", as_of_session=as_of, as_of_utc=NOW, memo=memo, packet=packet, prices=prices
        )

    packet, memo = make_packet_and_memo(as_of=as_of)
    with pytest.raises(PredictionContractError, match="must equal the entry session"):
        prediction_from_memo(
            ticker="NVDA",
            as_of_session=date(2026, 2, 2),
            as_of_utc=NOW,
            memo=memo,
            packet=packet,
            prices=prices,
        )
    with pytest.raises(PredictionContractError, match="packet ticker"):
        prediction_from_memo(
            ticker="MSFT", as_of_session=as_of, as_of_utc=NOW, memo=memo, packet=packet, prices=prices
        )
    with pytest.raises(PredictionContractError, match="trigger_news_ids"):
        prediction_from_memo(
            ticker="NVDA",
            as_of_session=as_of,
            as_of_utc=NOW,
            memo=memo,
            packet=packet,
            prices=prices,
            trigger_news_ids=["news.a"],
        )
    with pytest.raises(PredictionContractError, match="unknown prediction series"):
        prediction_from_memo(
            ticker="NVDA",
            as_of_session=as_of,
            as_of_utc=NOW,
            memo=memo,
            packet=packet,
            prices=prices,
            series="weekly",
        )
    # No price bar on the entry session.
    packet_np, memo_np = make_packet_and_memo(as_of=date(2026, 3, 1))
    with pytest.raises(PredictionContractError, match="no price bar"):
        prediction_from_memo(
            ticker="NVDA",
            as_of_session=date(2026, 3, 1),
            as_of_utc=NOW,
            memo=memo_np,
            packet=packet_np,
            prices=prices,
        )


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def test_store_predictions_outcomes_and_research_runs_round_trip(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "copilot.sqlite")
    pred = make_prediction(
        "pred-AAA-weekly-2026-01-05",
        direction=Direction.DOWN,
        confidence=0.61,
        deadband=0.012345,
        secondary_deadband=0.004321,
        trigger_news_ids=[],
    )
    store.save_prediction(pred)
    assert not hasattr(store, "update_prediction") and not hasattr(store, "delete_prediction")
    with pytest.raises(DuplicateRecordError):
        store.save_prediction(pred)

    # Reopen from disk: identical record.
    reopened = CopilotStore(tmp_path / "copilot.sqlite")
    loaded = reopened.get_prediction(pred.prediction_id)
    assert loaded is not None
    assert loaded.model_dump() == pred.model_dump()
    assert reopened.list_predictions() == [loaded]
    assert reopened.list_predictions(series=PRIMARY_SERIES) == [loaded]
    assert reopened.list_predictions(series=EVENT_SERIES) == []
    assert reopened.list_predictions(ticker="AAA") == [loaded]
    assert reopened.list_predictions(ticker="BBB") == []
    assert reopened.count_predictions() == 1 and reopened.count_predictions(series=EVENT_SERIES) == 0

    event = make_prediction(
        "pred-AAA-event-2026-01-06-deadbeef",
        as_of_session=date(2026, 1, 6),
        series=EVENT_SERIES,
        trigger_news_ids=["news.edgar.1"],
    )
    reopened.save_prediction(event)
    assert reopened.count_predictions() == 2
    assert [p.prediction_id for p in reopened.list_predictions(series=EVENT_SERIES)] == [event.prediction_id]

    # Outcomes: need an existing parent prediction; duplicates rejected; horizons filter works.
    outcome_parent = reopened.get_prediction(event.prediction_id)
    assert outcome_parent is not None
    outcome = make_outcome(outcome_parent, 5, Direction.UP)
    reopened.save_outcome(outcome)
    with pytest.raises(DuplicateRecordError):
        reopened.save_outcome(outcome)
    assert reopened.get_outcome(event.prediction_id, 5) == outcome
    assert reopened.get_outcome(event.prediction_id, 1) is None
    assert reopened.list_outcomes(horizon_days=5) == [outcome]
    assert reopened.list_outcomes(horizon_days=1) == []
    orphan = make_outcome(pred, 5, Direction.UP)
    orphan.prediction_id = "does-not-exist"
    with pytest.raises(StorageError, match="unknown prediction"):
        reopened.save_outcome(orphan)

    # Research-run snapshots round trip (including worker analyses / debate payloads).
    packet, memo = make_packet_and_memo(as_of=date(2026, 1, 5))
    audit = AuditResult(passed=True, pass_rate=1.0, total_checked=3, n_supported=3, metadata_ok=True)
    run = ResearchRunRecord(
        run_id="run-1",
        ticker="NVDA",
        as_of_session=date(2026, 1, 5),
        series=PRIMARY_SERIES,
        prediction_id=pred.prediction_id,
        status="recorded",
        created_at=NOW,
        audit_passed=True,
        audit_pass_rate=1.0,
        audit_attempts=1,
        model_slug="vendor/strong",
        generation_id="gen-1",
        cost_usd=0.01,
        packet=packet,
        memo=memo,
        audit=audit,
        worker_analyses={"fundamental": {"worker": "fundamental", "summary": "ok"}},
        bull_argument={"side": "bull", "points": ["p"], "rebuttals": []},
    )
    reopened.save_research_run(run)
    with pytest.raises(DuplicateRecordError):
        reopened.save_research_run(run)
    runs = reopened.list_research_runs()
    assert len(runs) == 1
    assert runs[0].model_dump() == run.model_dump()
    assert reopened.list_research_runs(ticker="MSFT") == []


# --------------------------------------------------------------------------- #
# Scoring primitives
# --------------------------------------------------------------------------- #
def test_implied_distribution_brier_and_log_loss() -> None:
    dist = implied_distribution(Direction.UP, 0.7)
    assert dist[Direction.UP] == pytest.approx(0.7)
    assert dist[Direction.FLAT] == pytest.approx(0.15) and dist[Direction.DOWN] == pytest.approx(0.15)
    assert sum(dist.values()) == pytest.approx(1.0)

    # Correct confident call: (0.3)^2 + 2*(0.15)^2 = 0.135.
    assert brier_score(Direction.UP, 0.7, Direction.UP) == pytest.approx(0.135)
    # Wrong confident call: (0.7)^2 + (0.15)^2 + (0.85)^2 = 1.235.
    assert brier_score(Direction.UP, 0.7, Direction.DOWN) == pytest.approx(1.235)
    # Uniform forecast scores 2/3 regardless of the outcome.
    for actual in Direction:
        assert brier_score(Direction.UP, 1.0 / 3.0, actual) == pytest.approx(2.0 / 3.0)
    # Perfect and worst cases.
    assert brier_score(Direction.FLAT, 1.0, Direction.FLAT) == 0.0
    assert brier_score(Direction.UP, 1.0, Direction.DOWN) == pytest.approx(2.0)

    assert log_loss_score(Direction.UP, 0.7, Direction.UP) == pytest.approx(-math.log(0.7))
    assert log_loss_score(Direction.UP, 0.7, Direction.FLAT) == pytest.approx(-math.log(0.15))
    for actual in Direction:
        assert log_loss_score(Direction.UP, 1.0 / 3.0, actual) == pytest.approx(math.log(3.0))
    assert log_loss_score(Direction.UP, 1.0, Direction.DOWN) == pytest.approx(-math.log(1e-6))
    assert math.isfinite(log_loss_score(Direction.UP, 0.0, Direction.UP))


def test_calibration_bins_are_half_open_with_closed_last_bin() -> None:
    confidences = [0.05, 0.2, 0.55, 0.6, 0.95, 1.0]
    hits = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    bins = calibration_bins(confidences, hits)
    assert [(b.bin_low, b.bin_high, b.n) for b in bins] == [
        (0.0, 0.2, 1),
        (0.2, 0.4, 1),
        (0.4, 0.6, 1),
        (0.6, 0.8, 1),
        (0.8, 1.0, 2),
    ]
    assert bins[0].mean_confidence == pytest.approx(0.05) and bins[0].accuracy == 0.0
    assert bins[1].mean_confidence == pytest.approx(0.2) and bins[1].accuracy == 1.0
    assert bins[4].mean_confidence == pytest.approx(0.975) and bins[4].accuracy == 1.0
    assert sum(b.n for b in bins) == len(confidences)
    assert calibration_bins([0.5], [1.0])[0].bin_low == 0.4  # empty bins omitted
    with pytest.raises(ValueError):
        calibration_bins([0.5], [1.0, 0.0])


def test_cluster_bootstrap_ci_resamples_dates_and_is_deterministic() -> None:
    # One date (cluster) -> no interval.
    assert cluster_bootstrap_ci([("d1", 1.0), ("d1", 0.0)]) == (None, None)
    assert cluster_bootstrap_ci([]) == (None, None)

    # Two clusters: date A = 2/2 hits, date B = 0/2 hits. Cluster resampling puts 25% mass each
    # on 1.0 and 0.0 and 50% on 0.5, so the 95% percentile interval is [0.0, 1.0].
    obs = [("A", 1.0), ("A", 1.0), ("B", 0.0), ("B", 0.0)]
    low, high = cluster_bootstrap_ci(obs, resamples=500, seed=7)
    assert (low, high) == (0.0, 1.0)
    assert cluster_bootstrap_ci(obs, resamples=500, seed=7) == (low, high)  # deterministic

    # Perfectly consistent clusters -> degenerate interval at 1.0.
    same = [("A", 1.0), ("B", 1.0), ("C", 1.0)]
    assert cluster_bootstrap_ci(same, resamples=200, seed=7) == (1.0, 1.0)

    # A raw-observation bootstrap would be narrower than the date-clustered one when dates
    # are the correlated unit: verify the CI is a valid probability interval.
    mixed = [("A", 1.0), ("A", 1.0), ("B", 0.0), ("B", 1.0), ("C", 0.0), ("C", 0.0)]
    lo, hi = cluster_bootstrap_ci(mixed, resamples=1000, seed=11)
    assert lo is not None and hi is not None and 0.0 <= lo <= hi <= 1.0


# --------------------------------------------------------------------------- #
# Scorecards, baselines
# --------------------------------------------------------------------------- #
def _toy_log() -> tuple[list[Prediction], list[Outcome]]:
    """6 weekly predictions on 2 dates + 2 event predictions on separate dates."""
    d1, d2 = date(2026, 1, 5), date(2026, 1, 12)
    preds = [
        make_prediction("w1", ticker="AAA", as_of_session=d1, direction=Direction.UP, confidence=0.8),
        make_prediction("w2", ticker="BBB", as_of_session=d1, direction=Direction.DOWN, confidence=0.6),
        make_prediction("w3", ticker="CCC", as_of_session=d1, direction=Direction.FLAT, confidence=0.5),
        make_prediction("w4", ticker="AAA", as_of_session=d2, direction=Direction.UP, confidence=0.9),
        make_prediction("w5", ticker="BBB", as_of_session=d2, direction=Direction.UP, confidence=0.5),
        make_prediction("w6", ticker="DDD", as_of_session=d2, direction=Direction.DOWN, confidence=0.7),
        make_prediction(
            "e1",
            ticker="AAA",
            as_of_session=date(2026, 1, 14),
            direction=Direction.UP,
            confidence=0.65,
            series=EVENT_SERIES,
            trigger_news_ids=["news.1"],
        ),
        make_prediction(
            "e2",
            ticker="BBB",
            as_of_session=date(2026, 1, 14),
            direction=Direction.DOWN,
            confidence=0.55,
            series=EVENT_SERIES,
            trigger_news_ids=["news.2"],
        ),
    ]
    by_id = {p.prediction_id: p for p in preds}
    outcomes: list[Outcome] = []
    # 5-day outcomes for all six weekly calls.
    labels_5d = {
        "w1": Direction.UP,
        "w2": Direction.UP,
        "w3": Direction.FLAT,
        "w4": Direction.DOWN,
        "w5": Direction.UP,
        "w6": Direction.FLAT,
    }
    for pid, label in labels_5d.items():
        outcomes.append(
            make_outcome(
                by_id[pid],
                5,
                label,
                return_frac=0.03 if label is Direction.UP else -0.03 if label is Direction.DOWN else 0.0,
            )
        )
    # 1-day outcomes only for w1 (hit) and w2 (miss).
    outcomes.append(
        make_outcome(
            by_id["w1"], 1, Direction.UP, return_frac=0.02, deadband=by_id["w1"].secondary_deadband or 0.005
        )
    )
    outcomes.append(
        make_outcome(
            by_id["w2"], 1, Direction.UP, return_frac=0.02, deadband=by_id["w2"].secondary_deadband or 0.005
        )
    )
    # Event outcomes (kept out of the primary series).
    outcomes.append(make_outcome(by_id["e1"], 5, Direction.UP))
    outcomes.append(make_outcome(by_id["e2"], 5, Direction.DOWN))
    outcomes.append(make_outcome(by_id["e1"], 1, Direction.FLAT))
    return preds, outcomes


def test_compute_scorecard_metrics_baselines_calibration_and_ci() -> None:
    preds, outcomes = _toy_log()
    card = compute_scorecard(preds, outcomes, series=PRIMARY_SERIES, horizon_days=5)

    assert card.series == PRIMARY_SERIES and card.horizon_days == 5
    assert card.n_predictions == 6 and card.n_resolved == 6 and card.coverage == 1.0
    assert card.accuracy == pytest.approx(3 / 6)  # w1, w3, w5 hit
    # Directional outcomes: w1 (UP, hit), w2 (actual UP, called DOWN, miss), w4 (actual DOWN, miss), w5 (UP, hit).
    assert card.signed_accuracy == pytest.approx(2 / 4)
    assert card.n_dates == 2

    expected_brier = np.mean(
        [
            brier_score(Direction.UP, 0.8, Direction.UP),
            brier_score(Direction.DOWN, 0.6, Direction.UP),
            brier_score(Direction.FLAT, 0.5, Direction.FLAT),
            brier_score(Direction.UP, 0.9, Direction.DOWN),
            brier_score(Direction.UP, 0.5, Direction.UP),
            brier_score(Direction.DOWN, 0.7, Direction.FLAT),
        ]
    )
    expected_ll = np.mean(
        [
            log_loss_score(Direction.UP, 0.8, Direction.UP),
            log_loss_score(Direction.DOWN, 0.6, Direction.UP),
            log_loss_score(Direction.FLAT, 0.5, Direction.FLAT),
            log_loss_score(Direction.UP, 0.9, Direction.DOWN),
            log_loss_score(Direction.UP, 0.5, Direction.UP),
            log_loss_score(Direction.DOWN, 0.7, Direction.FLAT),
        ]
    )
    assert card.brier == pytest.approx(expected_brier)
    assert card.log_loss == pytest.approx(expected_ll)
    assert card.mean_confidence == pytest.approx(np.mean([0.8, 0.6, 0.5, 0.9, 0.5, 0.7]))

    # CI present (2 date clusters), valid ordering, deterministic.
    assert card.ci_low is not None and card.ci_high is not None
    assert 0.0 <= card.ci_low <= card.ci_high <= 1.0
    again = compute_scorecard(preds, outcomes, series=PRIMARY_SERIES, horizon_days=5)
    assert (again.ci_low, again.ci_high) == (card.ci_low, card.ci_high)

    # Class counts: realised {up:3, flat:2, down:1}; predicted {up:3, down:2, flat:1}.
    assert card.class_counts == {"up": 3, "flat": 2, "down": 1}
    assert card.predicted_class_counts == {"up": 3, "flat": 1, "down": 2}

    # Baselines on the identical sample; no prices supplied -> no momentum baseline.
    assert card.baselines["always_up"] == pytest.approx(3 / 6)
    assert card.baselines["always_flat"] == pytest.approx(2 / 6)
    assert card.baselines["always_down"] == pytest.approx(1 / 6)
    assert card.baselines["class_prior_random"] == pytest.approx((3 / 6) ** 2 + (2 / 6) ** 2 + (1 / 6) ** 2)
    assert "momentum_20d" not in card.baselines

    # Per-ticker accuracy.
    assert card.by_ticker == {"AAA": 0.5, "BBB": 0.5, "CCC": 1.0, "DDD": 0.0}

    # Reliability bins cover all six resolved calls.
    assert sum(b.n for b in card.calibration) == 6
    for b in card.calibration:
        assert 0.0 <= b.accuracy <= 1.0 and 0.0 <= b.mean_confidence <= 1.0  # type: ignore[operator]

    assert "Harness validation only" in card.note and "not investment advice" in card.note
    text = format_scorecard(card)
    assert "weekly_primary | horizon 5d | resolved 6/6 (coverage 100.0%)" in text
    assert "baselines:" in text and "calibration:" in text


def test_scorecard_partial_coverage_event_series_separation_and_empty_slices() -> None:
    preds, outcomes = _toy_log()

    # Secondary (1-day) diagnostic for the primary series: 2 of 6 resolved.
    card1 = compute_scorecard(preds, outcomes, series=PRIMARY_SERIES, horizon_days=1)
    assert card1.n_predictions == 6 and card1.n_resolved == 2 and card1.coverage == pytest.approx(2 / 6)
    assert card1.accuracy == pytest.approx(0.5)  # w1 hit, w2 miss
    assert card1.signed_accuracy == pytest.approx(0.5)  # both actual UP; w1 called UP (hit), w2 DOWN (miss)
    # Both secondary outcomes are on the same date cluster -> no CI.
    assert card1.ci_low is None and card1.ci_high is None and card1.n_dates == 1

    # Event series is scored separately and never leaks into the primary series.
    event_card = compute_scorecard(preds, outcomes, series=EVENT_SERIES, horizon_days=5)
    assert event_card.n_predictions == 2 and event_card.n_resolved == 2
    assert event_card.accuracy == pytest.approx(1.0)
    assert event_card.by_ticker == {"AAA": 1.0, "BBB": 1.0}
    assert compute_scorecard(preds, outcomes, series=EVENT_SERIES, horizon_days=1).n_resolved == 1

    # No predictions at all for a slice.
    no_preds = compute_scorecard([], [], series=PRIMARY_SERIES, horizon_days=5)
    assert no_preds.n_predictions == 0 and no_preds.accuracy is None and no_preds.coverage == 0.0
    assert "No predictions recorded" in no_preds.note
    # Predictions recorded but horizon still open.
    open_only = compute_scorecard(preds, [], series=PRIMARY_SERIES, horizon_days=5)
    assert open_only.n_predictions == 6 and open_only.n_resolved == 0 and open_only.accuracy is None
    assert "No resolved outcomes" in open_only.note
    assert "No resolved outcomes" in format_scorecard(open_only)
    assert "not investment advice" in format_scorecard(open_only)

    # The aggregate helper returns all six slices in a stable order.
    cards = scorecards(preds, outcomes)
    assert [(c.series, c.horizon_days, c.n_resolved) for c in cards] == [
        (PRIMARY_SERIES, 5, 6),
        (PRIMARY_SERIES, 1, 2),
        (EVENT_SERIES, 5, 2),
        (EVENT_SERIES, 1, 1),
        (DISCOVERY_SERIES, 5, 0),
        ("daily_primary", 1, 0),
    ]


def test_momentum_baseline_uses_only_trailing_data_and_frozen_deadband() -> None:
    # 25 sessions: flat at 100 for 4 sessions, then rising 1%/session.
    closes = [100.0, 100.0, 100.0, 100.0] + [100.0 * (1.01**i) for i in range(21)]
    prices = make_prices(closes)
    as_of = prices.index[20].date()  # 20 sessions after the first bar
    trailing_ret = closes[20] / closes[0] - 1.0
    assert trailing_ret > 0.05
    assert momentum_baseline_label(prices, as_of, deadband=0.01) is Direction.UP
    # A deadband larger than the trailing move -> flat.
    assert momentum_baseline_label(prices, as_of, deadband=trailing_ret + 0.001) is Direction.FLAT
    # Not enough history -> None.
    assert momentum_baseline_label(prices, prices.index[5].date(), deadband=0.01) is None
    assert momentum_baseline_label(None, as_of, deadband=0.01) is None

    # Data after the entry session must not influence the baseline (PIT): append a crash.
    crashed = pd.concat([prices, make_prices([1.0, 0.5, 0.1], start=str(as_of + timedelta(days=3)))])
    assert momentum_baseline_label(crashed, as_of, deadband=0.01) is Direction.UP

    # Down-trending prices -> DOWN.
    falling = make_prices([100.0 * (0.99**i) for i in range(25)])
    assert momentum_baseline_label(falling, falling.index[-1].date(), deadband=0.01) is Direction.DOWN

    # Momentum baseline in a full scorecard: predictions on AAA (actual UP, momentum UP -> hit)
    # and BBB (actual UP, momentum DOWN -> miss) -> 0.5.
    d = prices.index[-1].date()
    falling_last = falling.index[-1].date()
    p_a = make_prediction("m1", ticker="AAA", as_of_session=d, direction=Direction.UP, deadband=0.01)
    p_b = make_prediction(
        "m2", ticker="BBB", as_of_session=falling_last, direction=Direction.UP, deadband=0.01
    )
    outs = [
        make_outcome(p_a, 5, Direction.UP, deadband=0.01),
        make_outcome(p_b, 5, Direction.UP, deadband=0.01),
    ]
    card = compute_scorecard(
        [p_a, p_b],
        outs,
        series=PRIMARY_SERIES,
        horizon_days=5,
        prices_by_ticker={"AAA": prices, "BBB": falling},
    )
    assert card.baselines["momentum_20d"] == pytest.approx(0.5)
    # Missing ticker prices simply drop those observations from the momentum baseline.
    card_only_a = compute_scorecard(
        [p_a, p_b], outs, series=PRIMARY_SERIES, horizon_days=5, prices_by_ticker={"AAA": prices}
    )
    assert card_only_a.baselines["momentum_20d"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# Runner: weekly / event / resolve with offline fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture()
def offline_providers():
    return default_providers(offline=True, settings=SETTINGS)


def test_weekly_runner_records_freezes_contract_and_is_idempotent(tmp_path: Path, offline_providers) -> None:
    store = CopilotStore(tmp_path / "log.sqlite")
    llm = LLMClient(stub=True)
    as_of = date(2026, 11, 20)  # Friday with >= 5 later sessions in the price fixtures
    now = datetime(2026, 11, 21, 9, 0, tzinfo=UTC)

    rows = run_weekly(
        store,
        as_of=as_of,
        tickers=("NVDA",),
        llm=llm,
        providers=offline_providers,
        now_utc=now,
        settings=SETTINGS,
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["ticker"] == "NVDA" and row["status"] == "recorded"
    assert row["session"] == "2026-11-20" and row["prediction_id"] == "pred-NVDA-weekly-2026-11-20"
    assert row["audit_passed"] is True and row["audit_pass_rate"] == 1.0 and row["audit_attempts"] == 1
    assert row["direction"] in {"up", "flat", "down"} and 0.0 <= row["confidence"] <= 1.0
    assert row["error"] is None
    assert len(llm.calls) == 5  # 4 cheap workers + 1 strong CIO

    pred = store.get_prediction("pred-NVDA-weekly-2026-11-20")
    assert pred is not None
    assert pred.ticker == "NVDA" and pred.series == PRIMARY_SERIES and pred.as_of_session == as_of
    assert pred.direction.value == row["direction"] and pred.confidence == pytest.approx(row["confidence"])
    # Deadbands were frozen at prediction time from prices up to the entry session.
    prices = offline_providers.market.get_prices("NVDA", as_of=as_of)
    exp_primary, exp_secondary = compute_deadbands(prices, as_of)
    assert pred.deadband == exp_primary and pred.secondary_deadband == exp_secondary
    assert pred.horizon_primary_days == 5 and pred.horizon_secondary_days == 1
    assert pred.trigger_news_ids == []
    assert pred.evidence_ids and set(pred.evidence_ids) <= store.list_research_runs()[0].packet.citation_ids()
    assert pred.model_slug == "stub" and pred.generation_id and pred.generation_id.startswith("stub-")
    assert pred.cost_usd == 0.0 and pred.prompt_version == "v1" and len(pred.payload_hash) == 64
    assert pred.as_of_utc == now and pred.rationale
    assert "not investment advice" in pred.rationale.lower()

    # Run snapshot saved alongside the prediction.
    runs = store.list_research_runs()
    assert len(runs) == 1
    run = runs[0]
    assert run.ticker == "NVDA" and run.status == "recorded" and run.prediction_id == pred.prediction_id
    assert run.audit_passed and run.audit.pass_rate == 1.0 and run.packet.ticker == "NVDA"
    assert run.memo.audit_pass_rate == 1.0 and set(run.worker_analyses) == {
        "fundamental",
        "technical",
        "news",
        "risk",
    }
    # Point-in-time: the packet used by the run never sees data after the entry session.
    assert run.packet.statement is not None and run.packet.statement.filed_date <= as_of
    assert all(n.published_at.date() <= as_of for n in run.packet.news)

    # Idempotent: re-running the same session skips the ticker without any LLM call or new record.
    calls_before = len(llm.calls)
    rows2 = run_weekly(
        store,
        as_of=as_of,
        tickers=("NVDA",),
        llm=llm,
        providers=offline_providers,
        now_utc=now,
        settings=SETTINGS,
    )
    assert rows2[0]["status"] == "duplicate" and rows2[0]["prediction_id"] == pred.prediction_id
    assert len(llm.calls) == calls_before
    assert store.count_predictions() == 1 and len(store.list_research_runs()) == 1
    assert store.list_outcomes() == []  # nothing resolved until the resolve job runs


def test_weekly_runner_defaults_to_most_recent_friday_session(tmp_path: Path, offline_providers) -> None:
    store = CopilotStore(tmp_path / "log.sqlite")
    # Sunday 2026-12-20 -> most recent Friday 2026-12-18 (last session in the fixtures).
    rows = run_weekly(
        store,
        tickers=("MSFT",),
        llm=LLMClient(stub=True),
        providers=offline_providers,
        now_utc=NOW,
        settings=SETTINGS,
    )
    assert rows[0]["status"] == "recorded" and rows[0]["session"] == "2026-12-18"
    pred = store.get_prediction("pred-MSFT-weekly-2026-12-18")
    assert pred is not None
    # The fixture price history ends on the entry session, so no horizon has closed yet.
    assert (
        resolve_pending(store, market_provider=CSVProvider(FIX_PRICES), now_utc=NOW, settings=SETTINGS) == []
    )
    cards = scorecards_from_store(store, offline=True, settings=SETTINGS)
    primary_5 = cards[0]
    assert primary_5.series == PRIMARY_SERIES and primary_5.n_predictions == 1 and primary_5.n_resolved == 0
    assert primary_5.coverage == 0.0 and primary_5.accuracy is None


def test_weekly_runner_pins_adhoc_dates_to_friday_cycle_and_dedupes(
    tmp_path: Path, offline_providers
) -> None:
    store = CopilotStore(tmp_path / "cadence.sqlite")
    llm = LLMClient(stub=True)
    # A deep-analysis click on Monday 2026-11-23 must resolve to the Friday 2026-11-20
    # weekly cycle instead of recording a second weekly call for the same week.
    rows = run_weekly(
        store,
        as_of=date(2026, 11, 23),
        tickers=("NVDA",),
        llm=llm,
        providers=offline_providers,
        now_utc=datetime(2026, 11, 23, 15, 0, tzinfo=UTC),
        settings=SETTINGS,
    )
    assert rows[0]["status"] == "recorded"
    assert rows[0]["session"] == "2026-11-20"
    assert rows[0]["prediction_id"] == "pred-NVDA-weekly-2026-11-20"
    calls_before = len(llm.calls)
    assert store.get_prediction("pred-NVDA-weekly-2026-11-23") is None

    # Re-running on a later weekday in the same cycle returns the existing call (no LLM call).
    again = run_weekly(
        store,
        as_of=date(2026, 11, 24),
        tickers=("NVDA",),
        llm=llm,
        providers=offline_providers,
        now_utc=datetime(2026, 11, 24, 15, 0, tzinfo=UTC),
        settings=SETTINGS,
    )
    assert again[0]["status"] == "duplicate"
    assert again[0]["prediction_id"] == "pred-NVDA-weekly-2026-11-20"
    assert len(llm.calls) == calls_before
    assert store.count_predictions(series="weekly_primary") == 1


def test_weekly_runner_audit_gate_blocks_or_regenerates_flawed_memos(
    tmp_path: Path, offline_providers
) -> None:
    as_of = date(2026, 11, 20)
    # One allowed draft: planted flaws are returned and never recorded.
    store1 = CopilotStore(tmp_path / "one.sqlite")
    llm1 = LLMClient(stub=True, stub_flaw=True)
    rows = run_weekly(
        store1,
        as_of=as_of,
        tickers=("NVDA",),
        llm=llm1,
        providers=offline_providers,
        max_audit_attempts=1,
        settings=SETTINGS,
    )
    assert rows[0]["status"] == "rejected_audit" and rows[0]["prediction_id"] is None
    assert rows[0]["audit_passed"] is False and rows[0]["audit_attempts"] == 1
    assert "12.34%" in (rows[0]["error"] or "")
    assert store1.count_predictions() == 0 and store1.list_outcomes() == []
    run = store1.list_research_runs()[0]
    assert run.status == "rejected_audit" and run.audit_passed is False and run.prediction_id is None
    assert run.memo.ungrounded_numbers == ["12.34%"] and run.memo.audit_pass_rate is not None
    assert len(llm1.calls) == 5  # 4 workers + 1 rejected CIO draft

    # Default (2 drafts): the auditor feedback triggers a clean regenerated memo which is recorded.
    store2 = CopilotStore(tmp_path / "two.sqlite")
    llm2 = LLMClient(stub=True, stub_flaw=True)
    rows2 = run_weekly(
        store2, as_of=as_of, tickers=("NVDA",), llm=llm2, providers=offline_providers, settings=SETTINGS
    )
    assert rows2[0]["status"] == "recorded" and rows2[0]["audit_attempts"] == 2
    assert store2.get_prediction("pred-NVDA-weekly-2026-11-20") is not None
    run2 = store2.list_research_runs()[0]
    assert run2.audit_passed and run2.memo.model_meta.get("audit_feedback_applied") is True
    assert len(llm2.calls) == 6


def test_resolve_pending_fills_outcomes_and_scorecards_use_fixture_prices(
    tmp_path: Path, offline_providers
) -> None:
    store = CopilotStore(tmp_path / "log.sqlite")
    as_of = date(2026, 11, 20)
    rows = run_weekly(
        store,
        as_of=as_of,
        tickers=("NVDA",),
        llm=LLMClient(stub=True),
        providers=offline_providers,
        settings=SETTINGS,
    )
    assert rows[0]["status"] == "recorded"
    pred = store.get_prediction("pred-NVDA-weekly-2026-11-20")
    assert pred is not None

    market = CSVProvider(FIX_PRICES)
    newly = resolve_pending(store, market_provider=market, now_utc=NOW, settings=SETTINGS)
    assert sorted((o.prediction_id, o.horizon_days) for o in newly) == [
        ("pred-NVDA-weekly-2026-11-20", 1),
        ("pred-NVDA-weekly-2026-11-20", 5),
    ]
    prices = market.get_prices("NVDA")
    idx = prices.index
    entry_pos = idx.get_loc(pd.Timestamp(as_of))
    entry_close = float(prices["close"].iloc[entry_pos])
    for outcome in newly:
        exit_pos = entry_pos + outcome.horizon_days
        assert outcome.entry_session == as_of
        assert outcome.exit_session == idx[exit_pos].date()
        assert outcome.entry_close == pytest.approx(entry_close)
        assert outcome.exit_close == pytest.approx(float(prices["close"].iloc[exit_pos]))
        assert outcome.return_frac == pytest.approx(outcome.exit_close / outcome.entry_close - 1.0)
        expected_band = pred.deadband if outcome.horizon_days == 5 else pred.secondary_deadband
        assert outcome.deadband == expected_band
        assert outcome.label is classify_return(outcome.return_frac, outcome.deadband)
        assert outcome.resolved_at == NOW
        assert outcome.exit_session > as_of
    # The 1-day exit is the very next session; the 5-day exit is 5 sessions later.
    by_horizon = {o.horizon_days: o for o in newly}
    assert by_horizon[1].exit_session == idx[entry_pos + 1].date()
    assert by_horizon[5].exit_session == idx[entry_pos + 5].date()

    # Resolution is idempotent and stored.
    assert resolve_pending(store, market_provider=market, now_utc=NOW, settings=SETTINGS) == []
    assert len(store.list_outcomes()) == 2 and store.get_outcome(pred.prediction_id, 5) == by_horizon[5]

    cards = scorecards_from_store(store, offline=True, settings=SETTINGS)
    primary_5, primary_1, event_5, event_1, discovery_5, daily_1 = cards
    for card in (primary_5, primary_1):
        assert card.series == PRIMARY_SERIES and card.n_predictions == 1 and card.n_resolved == 1
        assert card.coverage == 1.0 and card.accuracy in (0.0, 1.0)
        assert "momentum_20d" in card.baselines and 0.0 <= card.baselines["momentum_20d"] <= 1.0
    # One resolved date per slice -> the clustered bootstrap cannot form an interval.
    assert primary_5.ci_low is None and primary_5.ci_high is None and primary_5.n_dates == 1
    assert event_5.n_predictions == 0 and event_5.n_resolved == 0
    assert event_1.n_predictions == 0 and event_1.n_resolved == 0
    assert discovery_5.series == DISCOVERY_SERIES and discovery_5.horizon_days == 5
    assert discovery_5.n_predictions == 0 and discovery_5.n_resolved == 0
    assert daily_1.series == "daily_primary" and daily_1.horizon_days == 1
    assert daily_1.n_predictions == 0 and daily_1.n_resolved == 0


def test_resolve_pending_skips_predictions_without_matching_price_session(
    tmp_path: Path, offline_providers
) -> None:
    store = CopilotStore(tmp_path / "log.sqlite")
    # Saturday entry session: not a trading session in the fixture prices -> skipped, no crash.
    saturday = date(2026, 11, 21)
    store.save_prediction(
        make_prediction("pred-NVDA-weekly-2026-11-21", ticker="NVDA", as_of_session=saturday)
    )
    assert (
        resolve_pending(store, market_provider=CSVProvider(FIX_PRICES), now_utc=NOW, settings=SETTINGS) == []
    )
    assert store.list_outcomes() == []
    # An entry session that exists but has fewer than 5 later bars resolves only what is closed.
    late = date(2026, 12, 17)
    store.save_prediction(make_prediction("pred-NVDA-weekly-2026-12-17", ticker="NVDA", as_of_session=late))
    newly = resolve_pending(store, market_provider=CSVProvider(FIX_PRICES), now_utc=NOW, settings=SETTINGS)
    assert [(o.prediction_id, o.horizon_days) for o in newly] == [("pred-NVDA-weekly-2026-12-17", 1)]


def test_event_runner_triggers_on_high_materiality_8k_and_keeps_series_separate(
    tmp_path: Path, offline_providers
) -> None:
    store = CopilotStore(tmp_path / "log.sqlite")
    llm = LLMClient(stub=True)
    as_of = date(2026, 11, 18)
    now = datetime(2026, 11, 18, 22, 0, tzinfo=UTC)

    rows = run_events(
        store,
        as_of=as_of,
        tickers=("NVDA", "MSFT"),
        llm=llm,
        providers=offline_providers,
        now_utc=now,
        lookback_days=5,
        settings=SETTINGS,
    )
    by_ticker = {r["ticker"]: r for r in rows}
    nvda = by_ticker["NVDA"]
    assert nvda["status"] == "recorded" and nvda["session"] == "2026-11-18"
    assert nvda["trigger_news_ids"] and all("0001045810-26-000088" in tid for tid in nvda["trigger_news_ids"])
    assert nvda["prediction_id"] is not None and nvda["prediction_id"].startswith(
        "pred-NVDA-event-2026-11-18-"
    )
    # No high-materiality disclosure for MSFT in this window -> no call, no LLM use for it.
    assert by_ticker["MSFT"]["status"] == "no_event" and by_ticker["MSFT"]["prediction_id"] is None
    assert len(llm.calls) == 5  # only the NVDA event graph run

    pred = store.get_prediction(nvda["prediction_id"])
    assert pred is not None
    assert pred.series == EVENT_SERIES and pred.as_of_session == as_of
    assert pred.trigger_news_ids == nvda["trigger_news_ids"]
    assert pred.deadband == compute_deadband(
        offline_providers.market.get_prices("NVDA", as_of=as_of), as_of, 5
    )
    # Event calls are kept out of the primary series entirely.
    assert store.list_predictions(series=EVENT_SERIES) == [pred]
    assert store.list_predictions(series=PRIMARY_SERIES) == []
    assert store.count_predictions(series=PRIMARY_SERIES) == 0
    run = store.list_research_runs()[0]
    assert run.series == EVENT_SERIES and run.prediction_id == pred.prediction_id and run.audit_passed
    # The event's news item is visible in the packet (published 2026-11-17 21:05 UTC <= entry session EOD).
    assert any("0001045810-26-000088" in n.id for n in run.packet.news)

    # Re-running: the disclosure was already consumed -> no new event call and no LLM calls.
    calls_before = len(llm.calls)
    rows2 = run_events(
        store,
        as_of=as_of,
        tickers=("NVDA",),
        llm=llm,
        providers=offline_providers,
        now_utc=now,
        lookback_days=5,
        settings=SETTINGS,
    )
    assert rows2[0]["status"] == "no_event"
    assert len(llm.calls) == calls_before and store.count_predictions(series=EVENT_SERIES) == 1

    # Resolve the event prediction: scored at 5d and 1d, separately from the (empty) weekly series.
    newly = resolve_pending(store, market_provider=CSVProvider(FIX_PRICES), now_utc=NOW, settings=SETTINGS)
    assert sorted(o.horizon_days for o in newly) == [1, 5]
    assert all(o.prediction_id == pred.prediction_id for o in newly)
    cards = scorecards_from_store(store, offline=True, settings=SETTINGS)
    event_5, event_1 = cards[2], cards[3]
    assert event_5.series == EVENT_SERIES and event_5.horizon_days == 5 and event_5.n_resolved == 1
    assert event_1.series == EVENT_SERIES and event_1.horizon_days == 1 and event_1.n_resolved == 1
    assert cards[0].n_predictions == 0 and cards[0].n_resolved == 0  # primary untouched


def test_event_runner_defers_when_entry_session_is_not_available_yet(
    tmp_path: Path, offline_providers
) -> None:
    store = CopilotStore(tmp_path / "log.sqlite")
    llm = LLMClient(stub=True)
    # NVDA's 8-K was published 2026-11-17 21:05 UTC (after the 20:00 UTC cutoff), so as of
    # 2026-11-17 no session close comes after it yet: the call must be deferred, not leaked.
    rows = run_events(
        store,
        as_of=date(2026, 11, 17),
        tickers=("NVDA",),
        llm=llm,
        providers=offline_providers,
        now_utc=datetime(2026, 11, 17, 23, 0, tzinfo=UTC),
        lookback_days=5,
        settings=SETTINGS,
    )
    assert rows[0]["status"] == "awaiting_session"
    assert rows[0]["prediction_id"] is None and rows[0]["session"] == "2026-11-17"
    assert rows[0]["trigger_news_ids"]
    assert len(llm.calls) == 0 and store.count_predictions() == 0 and store.list_research_runs() == []


def test_runner_cli_offline_end_to_end(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(ROOT)
    db = tmp_path / "cli.sqlite"

    rc = main(
        ["--mode", "weekly", "--offline", "--as-of", "2026-11-20", "--tickers", "NVDA", "--db", str(db)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "weekly primary calls" in out
    assert "NVDA" in out and "recorded" in out and "pred-NVDA-weekly-2026-11-20" in out
    assert "audit=100%/1 attempt(s)" in out

    # Event mode on the same DB: no fresh high-materiality events at this target date beyond what exists,
    # so use the event date window around the NVDA 8-K for MSFT (no event) to keep the DB unchanged.
    rc = main(["--mode", "event", "--offline", "--as-of", "2026-11-18", "--tickers", "MSFT", "--db", str(db)])
    assert rc == 0
    assert "no_event" in capsys.readouterr().out

    rc = main(["--mode", "resolve", "--offline", "--tickers", "NVDA", "--db", str(db)])
    assert rc == 0
    resolved_out = capsys.readouterr().out
    assert "resolved 2 new outcome(s)" in resolved_out
    assert "weekly_primary | horizon 5d | resolved 1/1 (coverage 100.0%)" in resolved_out
    assert "weekly_primary | horizon 1d | resolved 1/1 (coverage 100.0%)" in resolved_out
    assert "event | horizon 5d | resolved 0/0" in resolved_out
    assert "baselines:" in resolved_out and "momentum_20d=" in resolved_out
    assert "not investment advice" in resolved_out
    assert "calibration:" in resolved_out

    # Re-running resolve is a no-op.
    rc = main(["--mode", "resolve", "--offline", "--tickers", "NVDA", "--db", str(db)])
    assert rc == 0 and "resolved 0 new outcome(s)" in capsys.readouterr().out

    # The log persisted to SQLite with exactly one prediction and two outcomes.
    store = CopilotStore(db)
    assert store.count_predictions() == 1 and len(store.list_outcomes()) == 2
    assert [r.series for r in store.list_research_runs()] == [PRIMARY_SERIES]
