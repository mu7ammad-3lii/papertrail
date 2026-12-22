"""Tests for the memory/feedback loop: post-mortems, as-of retrieval, and calibration gates."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from copilot.agents.debate_and_cio import cio_payload
from copilot.predict.attribution import (
    benchmark_return_between,
    classify_failure,
    review_outcome,
    review_pending_outcomes,
)
from copilot.predict.calibration import (
    N_CALIBRATION_MIN,
    N_DISPLAY_FLOOR,
    N_MEMORY_RETRIEVAL,
    N_SKILL_CLAIM,
    calibrated_confidence,
    calibrated_confidence_for,
    calibration_status,
    calibration_status_note,
    next_threshold,
    reliability_report,
)
from copilot.predict.contract import (
    HORIZON_PRIMARY_DAYS,
    HORIZON_SECONDARY_DAYS,
    PRIMARY_SERIES,
    prediction_from_memo,
)
from copilot.predict.memory import build_memory_digest, memory_is_empty
from copilot.predict.scoring import compute_scorecard
from copilot.schemas.agents import AgentMemo, EvidencePacket
from copilot.schemas.predictions import Direction, FailureMode, Outcome, Prediction
from copilot.storage import CopilotStore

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
    series: str = PRIMARY_SERIES,
    trigger_news_ids: list[str] | None = None,
    evidence_ids: list[str] | None = None,
) -> Prediction:
    return Prediction(
        prediction_id=prediction_id,
        ticker=ticker,
        as_of_utc=datetime.combine(as_of_session, datetime.min.time(), tzinfo=UTC),
        as_of_session=as_of_session,
        series=series,  # type: ignore[arg-type]
        direction=direction,
        confidence=confidence,
        deadband=deadband,
        secondary_deadband=0.005,
        horizon_primary_days=HORIZON_PRIMARY_DAYS,
        horizon_secondary_days=HORIZON_SECONDARY_DAYS,
        trigger_news_ids=trigger_news_ids or [],
        rationale="research evaluation only",
        evidence_ids=evidence_ids or ["ratio.net_margin"],
        payload_hash="a" * 64,
    )


def make_outcome(
    prediction: Prediction,
    label: Direction,
    *,
    horizon_days: int = HORIZON_PRIMARY_DAYS,
    return_frac: float = 0.02,
    exit_session: date | None = None,
) -> Outcome:
    return Outcome(
        prediction_id=prediction.prediction_id,
        horizon_days=horizon_days,
        entry_session=prediction.as_of_session,
        exit_session=exit_session
        or prediction.as_of_session + timedelta(days=horizon_days),
        entry_close=100.0,
        exit_close=100.0 * (1.0 + return_frac),
        return_frac=return_frac,
        deadband=prediction.deadband,
        label=label,
    )


def _packet_and_memo(
    *, ticker: str = "NVDA", view: Direction = Direction.UP, confidence: float = 0.72
) -> tuple[EvidencePacket, AgentMemo]:
    packet = EvidencePacket(
        ticker=ticker,
        as_of_date=date(2026, 1, 5),
        metrics={"ratio.net_margin": 0.55, "risk.annualized_vol": 0.4},
        metric_sources={"ratio.net_margin": "test"},
    )
    memo = AgentMemo(
        ticker=ticker,
        as_of_date=packet.as_of_date,
        thesis_summary="test thesis",
        bull_case=["bull"],
        bear_case=["bear"],
        conflicts=[],
        risk_limits=["limit"],
        citations=["ratio.net_margin"],
        claims=[],
        directional_view=view,
        view_confidence=confidence,
    )
    return packet, memo


# --------------------------------------------------------------------------- #
# Layer 1: deterministic post-mortems
# --------------------------------------------------------------------------- #
def test_classify_failure_modes() -> None:
    up = make_prediction("p-none")
    assert classify_failure(up, make_outcome(up, Direction.UP)) == FailureMode.NONE
    assert (
        classify_failure(up, make_outcome(up, Direction.FLAT))
        == FailureMode.OVERCONFIDENT_DIRECTION
    )

    flat = make_prediction("p-flat", direction=Direction.FLAT)
    assert classify_failure(flat, make_outcome(flat, Direction.UP)) == FailureMode.MISSED_MOVE

    wrong = make_prediction("p-wrong")
    assert (
        classify_failure(wrong, make_outcome(wrong, Direction.DOWN, return_frac=-0.02))
        == FailureMode.WRONG_DIRECTION
    )

    event = make_prediction("p-event", trigger_news_ids=["news.abc"])
    assert (
        classify_failure(event, make_outcome(event, Direction.DOWN, return_frac=-0.02))
        == FailureMode.EVENT_SHOCK
    )

    # Benchmark moved the same way and explains >= half of the move -> regime shift.
    assert (
        classify_failure(
            up,
            make_outcome(up, Direction.DOWN, return_frac=-0.02),
            benchmark_return=-0.015,
        )
        == FailureMode.REGIME_SHIFT
    )
    # Benchmark move too small to explain the miss -> stock-specific wrong direction.
    assert (
        classify_failure(
            up,
            make_outcome(up, Direction.DOWN, return_frac=-0.02),
            benchmark_return=-0.005,
        )
        == FailureMode.WRONG_DIRECTION
    )


def test_benchmark_return_between_uses_exact_sessions() -> None:
    prices = make_prices([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0])
    entry = prices.index[0].date()
    exit_ = prices.index[5].date()
    assert benchmark_return_between(prices, entry, exit_) == pytest.approx(0.05)
    assert benchmark_return_between(prices, entry, date(2026, 1, 1)) is None
    assert benchmark_return_between(None, entry, exit_) is None


def test_review_outcome_blames_claims_and_explains_miss() -> None:
    event = make_prediction(
        "p-review",
        trigger_news_ids=["news.abc", "news.def"],
        evidence_ids=["ratio.net_margin"],
    )
    outcome = make_outcome(event, Direction.DOWN, return_frac=-0.03)
    review = review_outcome(event, outcome)

    assert review.hit is False
    assert review.failure_mode == FailureMode.EVENT_SHOCK.value
    assert review.blamed_claims == ["news.abc", "news.def"]
    assert review.deadband_breach is True
    assert "event trigger" in review.note

    hit = review_outcome(event, make_outcome(event, Direction.UP))
    assert hit.hit is True
    assert hit.failure_mode == FailureMode.NONE.value
    assert hit.blamed_claims == []
    assert hit.note.startswith("Hit:")


def test_review_pending_outcomes_is_idempotent_and_uses_benchmark(tmp_path) -> None:
    store = CopilotStore(tmp_path / "mem.sqlite")
    pred = make_prediction("p-store", as_of_session=date(2026, 1, 5))
    store.save_prediction(pred)
    store.save_outcome(
        make_outcome(pred, Direction.DOWN, return_frac=-0.02, exit_session=date(2026, 1, 12))
    )
    benchmark = make_prices([100.0, 100.0, 100.0, 100.0, 100.0, 99.0, 99.0])

    created = review_pending_outcomes(store, benchmark_prices=benchmark, reviewed_at=NOW)
    assert len(created) == 1
    review = created[0]
    assert review.benchmark_return == pytest.approx(-0.01)
    assert review.excess_return == pytest.approx(-0.01)
    assert review.failure_mode == FailureMode.REGIME_SHIFT.value

    # A second pass finds nothing new and never duplicates the append-only row.
    assert review_pending_outcomes(store, benchmark_prices=benchmark, reviewed_at=NOW) == []
    assert len(store.list_outcome_reviews()) == 1


# --------------------------------------------------------------------------- #
# Layer 3: calibration gates
# --------------------------------------------------------------------------- #
def test_calibration_status_ladder() -> None:
    assert calibration_status(0) == "insufficient"
    assert calibration_status(N_DISPLAY_FLOOR - 1) == "insufficient"
    assert calibration_status(N_DISPLAY_FLOOR) == "descriptive"
    assert calibration_status(N_MEMORY_RETRIEVAL - 1) == "descriptive"
    assert calibration_status(N_MEMORY_RETRIEVAL) == "retrieval"
    assert calibration_status(N_CALIBRATION_MIN - 1) == "retrieval"
    assert calibration_status(N_CALIBRATION_MIN) == "provisional"
    assert calibration_status(N_SKILL_CLAIM - 1) == "provisional"
    assert calibration_status(N_SKILL_CLAIM) == "validated"
    assert next_threshold(0) == N_DISPLAY_FLOOR
    assert next_threshold(N_DISPLAY_FLOOR) == N_MEMORY_RETRIEVAL
    assert next_threshold(N_SKILL_CLAIM) is None


def test_calibration_status_note_counts_down_to_next_gate() -> None:
    note = calibration_status_note(N_DISPLAY_FLOOR + 10)
    assert "Descriptive only" in note
    assert "Next gate in 60 resolved call(s)." in note
    assert "Journal only" in calibration_status_note(0)
    assert "Validated" in calibration_status_note(N_SKILL_CLAIM)


def _pairs(n: int, *, accuracy: float, confidence: float) -> list[tuple[Prediction, Outcome]]:
    """``n`` resolved pairs with a fixed confidence and a deterministic hit pattern."""
    hits = round(accuracy * n)
    pairs: list[tuple[Prediction, Outcome]] = []
    for i in range(n):
        pred = make_prediction(f"p-{i}", confidence=confidence)
        label = Direction.UP if i < hits else Direction.DOWN
        pairs.append((pred, make_outcome(pred, label)))
    return pairs


def test_reliability_report_reports_skill_and_ece() -> None:
    pairs = _pairs(100, accuracy=0.4, confidence=0.8)
    report = reliability_report(pairs)
    assert report["n"] == 100
    assert report["status"] == "retrieval"
    assert report["accuracy"] == pytest.approx(0.4)
    assert report["mean_confidence"] == pytest.approx(0.8)
    assert report["calibration_gap"] == pytest.approx(-0.4)
    assert report["ece"] == pytest.approx(0.4)
    assert report["brier_skill"] is not None and report["brier_skill"] < 0
    assert report["bins"]


def test_calibrated_confidence_is_gated_then_shrinks_then_bins() -> None:
    below = reliability_report(_pairs(N_CALIBRATION_MIN - 1, accuracy=0.5, confidence=0.9))
    assert calibrated_confidence(0.9, below) is None

    shrink = reliability_report(_pairs(N_CALIBRATION_MIN, accuracy=0.5, confidence=0.9))
    # weight = 200/500 = 0.4 -> 0.4 * 0.9 + 0.6 * 0.5 = 0.66
    assert calibrated_confidence(0.9, shrink) == pytest.approx(0.66, abs=1e-4)

    # 500 resolved with a clear overconfidence pattern: 0.6-confidence calls hit 50%,
    # 0.9-confidence calls hit 80%. The binned map pulls 0.9 down toward 0.8.
    low = _pairs(250, accuracy=0.5, confidence=0.6)
    high = _pairs(250, accuracy=0.8, confidence=0.9)
    binned = reliability_report([*low, *high])
    assert binned["status"] == "validated"
    cal_high = calibrated_confidence(0.9, binned)
    cal_low = calibrated_confidence(0.6, binned)
    assert cal_high is not None and cal_low is not None
    assert 0.7 <= cal_high < 0.9
    assert cal_high >= cal_low  # monotone: more raw confidence never maps lower


def test_stub_calls_never_enter_memory_or_calibration(tmp_path) -> None:
    store = CopilotStore(tmp_path / "stub.sqlite")
    for i in range(N_CALIBRATION_MIN):
        pred = make_prediction(f"s-{i}", as_of_session=date(2026, 1, 5)).model_copy(
            update={"model_slug": "stub"}
        )
        store.save_prediction(pred)
        store.save_outcome(
            make_outcome(pred, Direction.DOWN, exit_session=date(2026, 1, 12))
        )
    digest = build_memory_digest(store, ticker="AAA", as_of_session=date(2026, 2, 1))
    assert digest["n_resolved"] == 0
    assert memory_is_empty(digest) is True
    assert (
        calibrated_confidence_for(
            store, series=PRIMARY_SERIES, raw_confidence=0.9, as_of_session=date(2026, 2, 1)
        )
        is None
    )


def test_calibrated_confidence_for_ignores_future_outcomes(tmp_path) -> None:
    store = CopilotStore(tmp_path / "cal.sqlite")
    for i in range(N_CALIBRATION_MIN):
        pred = make_prediction(
            f"p-{i}", as_of_session=date(2026, 1, 5), confidence=0.9
        )
        store.save_prediction(pred)
        store.save_outcome(
            make_outcome(pred, Direction.DOWN, exit_session=date(2026, 1, 12))
        )

    # Everything resolved before 2026-02-01 -> the gate is open.
    opened = calibrated_confidence_for(
        store, series=PRIMARY_SERIES, raw_confidence=0.9, as_of_session=date(2026, 2, 1)
    )
    assert opened is not None

    # At 2026-01-06 none of those outcomes had resolved yet -> no look-ahead.
    closed = calibrated_confidence_for(
        store, series=PRIMARY_SERIES, raw_confidence=0.9, as_of_session=date(2026, 1, 6)
    )
    assert closed is None


# --------------------------------------------------------------------------- #
# Layer 2: as-of-safe retrieval
# --------------------------------------------------------------------------- #
def _seed_resolved(
    store: CopilotStore, *, ticker: str, as_of: date, label: Direction, pid: str
) -> None:
    pred = make_prediction(pid, ticker=ticker, as_of_session=as_of, confidence=0.8)
    store.save_prediction(pred)
    store.save_outcome(
        make_outcome(pred, label, return_frac=0.02 if label == Direction.UP else -0.02)
    )
    review_pending_outcomes(store, reviewed_at=NOW)


def test_memory_digest_is_as_of_safe(tmp_path) -> None:
    store = CopilotStore(tmp_path / "mem2.sqlite")
    _seed_resolved(
        store, ticker="AAA", as_of=date(2026, 1, 5), label=Direction.UP, pid="old"
    )
    _seed_resolved(
        store, ticker="AAA", as_of=date(2026, 1, 12), label=Direction.DOWN, pid="new"
    )

    # First outcome exits 2026-01-10; second exits 2026-01-17.
    early = build_memory_digest(
        store, ticker="AAA", as_of_session=date(2026, 1, 12)
    )
    assert early["n_resolved"] == 1
    assert [c["session"] for c in early["recent_cases"]] == ["2026-01-05"]
    assert early["ticker_stats"]["n"] == 1

    later = build_memory_digest(store, ticker="AAA", as_of_session=date(2026, 1, 20))
    assert later["n_resolved"] == 2
    assert [c["session"] for c in later["recent_cases"]] == ["2026-01-05", "2026-01-12"]
    assert later["series_stats"]["failure_mode_counts"]["none"] == 1
    assert later["series_stats"]["failure_mode_counts"]["wrong_direction"] == 1


def test_series_wide_digest_has_cases_and_failure_modes(tmp_path) -> None:
    store = CopilotStore(tmp_path / "mem3.sqlite")
    _seed_resolved(
        store, ticker="AAA", as_of=date(2026, 1, 5), label=Direction.UP, pid="a"
    )
    _seed_resolved(
        store, ticker="BBB", as_of=date(2026, 1, 5), label=Direction.FLAT, pid="b"
    )
    digest = build_memory_digest(store, ticker=None, as_of_session=date(2026, 1, 20))
    assert digest["ticker"] is None
    assert len(digest["recent_cases"]) == 2
    assert digest["ticker_stats"]["failure_mode_counts"] == {
        "none": 1,
        "overconfident_direction": 1,
    }
    assert memory_is_empty(digest) is False
    assert memory_is_empty(None) is True


def test_memory_guidance_warns_below_retrieval_threshold(tmp_path) -> None:
    store = CopilotStore(tmp_path / "mem4.sqlite")
    _seed_resolved(
        store, ticker="AAA", as_of=date(2026, 1, 5), label=Direction.UP, pid="only"
    )
    digest = build_memory_digest(store, ticker="AAA", as_of_session=date(2026, 1, 20))
    assert str(N_MEMORY_RETRIEVAL) in digest["guidance"]
    assert digest["status"] == "insufficient"


# --------------------------------------------------------------------------- #
# Wiring: prompts and frozen records
# --------------------------------------------------------------------------- #
def test_cio_payload_includes_memory_only_when_present() -> None:
    packet, _ = _packet_and_memo()
    base: dict[str, object] = {
        "ticker": packet.ticker,
        "packet": packet.model_dump(mode="json"),
        "worker_analyses": [],
        "audit_feedback": [],
    }
    assert "memory" not in cio_payload(base)

    digest = {"available": True, "n_resolved": 3, "guidance": "be humble"}
    with_memory = cio_payload({**base, "memory": digest})
    assert with_memory["memory"] == digest


def test_prediction_from_memo_keeps_hash_stable_until_calibrated() -> None:
    packet, memo = _packet_and_memo()
    prices = make_prices([100.0] * 30)
    kwargs = {
        "ticker": packet.ticker,
        "as_of_session": date(2026, 1, 5),
        "as_of_utc": NOW,
        "memo": memo,
        "packet": packet,
        "prices": prices,
    }
    raw = prediction_from_memo(**kwargs)
    assert raw.calibrated_confidence is None

    calibrated = prediction_from_memo(**kwargs, calibrated_confidence=0.61)
    assert calibrated.calibrated_confidence == pytest.approx(0.61)
    assert calibrated.payload_hash != raw.payload_hash
    # Direction, deadband and confidence are untouched by calibration.
    assert calibrated.direction == raw.direction
    assert calibrated.deadband == raw.deadband
    assert calibrated.confidence == raw.confidence


def test_scorecard_carries_gate_fields() -> None:
    pairs = _pairs(N_DISPLAY_FLOOR + 5, accuracy=0.5, confidence=0.7)
    predictions = [p for p, _ in pairs]
    outcomes = [o for _, o in pairs]
    card = compute_scorecard(predictions, outcomes, series=PRIMARY_SERIES, horizon_days=5)
    assert card.calibration_status == "descriptive"
    assert card.brier_skill is not None
    assert card.ece is not None
    assert card.n_required_for_calibration == N_CALIBRATION_MIN
    assert "Next gate" in card.calibration_status_note
