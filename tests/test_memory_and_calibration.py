"""Tests for the memory/feedback loop: post-mortems, as-of retrieval, and calibration gates."""

from __future__ import annotations

import sqlite3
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
    resolved_pairs,
)
from copilot.predict.contract import (
    HORIZON_PRIMARY_DAYS,
    HORIZON_SECONDARY_DAYS,
    PRIMARY_SERIES,
    prediction_from_memo,
)
from copilot.predict.memory import (
    build_memory_digest,
    memory_is_empty,
    sync_memory_cases,
)
from copilot.predict.scoring import compute_scorecard
from copilot.schemas.agents import AgentMemo, EvidencePacket
from copilot.schemas.predictions import (
    MEMORY_SCHEMA_VERSION,
    Direction,
    FailureMode,
    Outcome,
    Prediction,
)
from copilot.storage import CopilotStore, DuplicateRecordError, memory_digest_hash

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


# --------------------------------------------------------------------------- #
# Layer 4: indexed case memory + digest lineage
# --------------------------------------------------------------------------- #
def test_memory_cases_are_review_derived_and_append_only(tmp_path) -> None:
    db = tmp_path / "cases.sqlite"
    store = CopilotStore(db)
    pred = make_prediction("p-case", as_of_session=date(2026, 1, 5))
    store.save_prediction(pred)
    outcome = make_outcome(
        pred, Direction.DOWN, return_frac=-0.02, exit_session=date(2026, 1, 12)
    )
    store.save_outcome(outcome)

    # No case is frozen before its deterministic post-mortem exists.
    assert sync_memory_cases(store) == 0
    assert store.list_memory_cases() == []

    review_pending_outcomes(store, reviewed_at=NOW)
    cases = store.list_memory_cases()
    assert len(cases) == 1
    case = cases[0]
    review = store.get_outcome_review("p-case", HORIZON_PRIMARY_DAYS)
    assert review is not None
    assert (case.prediction_id, case.horizon_days) == ("p-case", HORIZON_PRIMARY_DAYS)
    assert case.ticker == "AAA" and case.series == PRIMARY_SERIES
    assert case.as_of_session == date(2026, 1, 5)
    assert case.entry_session == date(2026, 1, 5)
    assert case.exit_session == date(2026, 1, 12)
    assert case.direction == Direction.UP.value
    assert case.confidence == pytest.approx(0.7)
    assert case.realized_label == Direction.DOWN.value
    assert case.return_frac == pytest.approx(-0.02)
    assert case.hit is False and case.deadband_breach is True
    assert case.failure_mode == review.failure_mode == FailureMode.WRONG_DIRECTION.value
    assert case.blamed_claims == review.blamed_claims
    assert case.note == review.note

    # Idempotent sync never rewrites or duplicates an existing card.
    assert sync_memory_cases(store) == 0
    assert len(store.list_memory_cases()) == 1
    with pytest.raises(DuplicateRecordError):
        store.save_memory_case(case)

    conn = sqlite3.connect(db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE memory_cases SET note = 'tampered' WHERE prediction_id = 'p-case'")
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM memory_cases WHERE prediction_id = 'p-case'")
        conn.rollback()
    finally:
        conn.close()


def _save_resolved_card(
    store: CopilotStore,
    prediction_id: str,
    *,
    ticker: str,
    as_of_session: date,
    label: Direction,
    exit_session: date,
    direction: Direction = Direction.UP,
    confidence: float = 0.8,
    series: str = PRIMARY_SERIES,
    horizon_days: int = HORIZON_PRIMARY_DAYS,
    model_slug: str | None = None,
) -> Prediction:
    pred = make_prediction(
        prediction_id,
        ticker=ticker,
        as_of_session=as_of_session,
        direction=direction,
        confidence=confidence,
        series=series,
    )
    if model_slug is not None:
        pred = pred.model_copy(update={"model_slug": model_slug})
    store.save_prediction(pred)
    return_frac = 0.02 if label == Direction.UP else (-0.02 if label == Direction.DOWN else 0.0)
    store.save_outcome(
        make_outcome(
            pred,
            label,
            horizon_days=horizon_days,
            return_frac=return_frac,
            exit_session=exit_session,
        )
    )
    return pred


def test_memory_cases_are_strictly_as_of_scoped(tmp_path) -> None:
    store = CopilotStore(tmp_path / "pit-cases.sqlite")
    _save_resolved_card(
        store,
        "p-old",
        ticker="AAA",
        as_of_session=date(2026, 1, 5),
        label=Direction.UP,
        exit_session=date(2026, 1, 8),
    )
    _save_resolved_card(
        store,
        "p-exit-edge",
        ticker="AAA",
        as_of_session=date(2026, 1, 5),
        label=Direction.UP,
        exit_session=date(2026, 1, 12),
    )
    _save_resolved_card(
        store,
        "p-entry-edge",
        ticker="AAA",
        as_of_session=date(2026, 1, 12),
        label=Direction.UP,
        exit_session=date(2026, 1, 13),
    )
    _save_resolved_card(
        store,
        "p-future",
        ticker="BBB",
        as_of_session=date(2026, 1, 5),
        label=Direction.DOWN,
        exit_session=date(2026, 2, 1),
        direction=Direction.DOWN,
    )
    _save_resolved_card(
        store,
        "p-h1",
        ticker="AAA",
        as_of_session=date(2026, 1, 2),
        label=Direction.UP,
        exit_session=date(2026, 1, 9),
        horizon_days=HORIZON_SECONDARY_DAYS,
    )
    _save_resolved_card(
        store,
        "p-discovery",
        ticker="CCC",
        as_of_session=date(2026, 1, 2),
        label=Direction.UP,
        exit_session=date(2026, 1, 9),
        series="discovery",
    )
    _save_resolved_card(
        store,
        "p-stub",
        ticker="AAA",
        as_of_session=date(2026, 1, 2),
        label=Direction.UP,
        exit_session=date(2026, 1, 9),
        model_slug="stub",
    )
    review_pending_outcomes(store, reviewed_at=NOW)

    # Both the entry session and the exit session must be strictly before as_of_session.
    slice_1_12 = store.list_memory_cases(
        series=PRIMARY_SERIES,
        horizon_days=HORIZON_PRIMARY_DAYS,
        as_of_session=date(2026, 1, 12),
    )
    assert [case.prediction_id for case in slice_1_12] == ["p-old"]

    bbb = store.list_memory_cases(
        series=PRIMARY_SERIES,
        horizon_days=HORIZON_PRIMARY_DAYS,
        ticker="bbb",
        as_of_session=date(2026, 2, 2),
    )
    assert [case.prediction_id for case in bbb] == ["p-future"]

    h1 = store.list_memory_cases(
        series=PRIMARY_SERIES,
        horizon_days=HORIZON_SECONDARY_DAYS,
        as_of_session=date(2026, 2, 2),
    )
    assert [case.prediction_id for case in h1] == ["p-h1"]

    discovery = store.list_memory_cases(
        series="discovery",
        horizon_days=HORIZON_PRIMARY_DAYS,
        as_of_session=date(2026, 2, 2),
    )
    assert [case.prediction_id for case in discovery] == ["p-discovery"]

    aaa = store.list_memory_cases(
        series=PRIMARY_SERIES,
        horizon_days=HORIZON_PRIMARY_DAYS,
        ticker="AAA",
        as_of_session=date(2026, 2, 2),
    )
    assert [case.prediction_id for case in aaa] == ["p-old", "p-exit-edge", "p-entry-edge"]
    assert ("p-stub", HORIZON_PRIMARY_DAYS) not in store.list_memory_case_keys()


def test_memory_digest_reads_indexed_cases_and_matches_resolved_pairs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CopilotStore(tmp_path / "parity.sqlite")
    _save_resolved_card(
        store,
        "a1",
        ticker="AAA",
        as_of_session=date(2026, 1, 5),
        label=Direction.UP,
        exit_session=date(2026, 1, 8),
        confidence=0.8,
    )
    _save_resolved_card(
        store,
        "a2",
        ticker="AAA",
        as_of_session=date(2026, 1, 6),
        label=Direction.DOWN,
        exit_session=date(2026, 1, 9),
        confidence=0.6,
    )
    _save_resolved_card(
        store,
        "a3",
        ticker="AAA",
        as_of_session=date(2026, 1, 7),
        label=Direction.FLAT,
        exit_session=date(2026, 1, 13),
        confidence=0.7,
    )
    _save_resolved_card(
        store,
        "b1",
        ticker="BBB",
        as_of_session=date(2026, 1, 7),
        label=Direction.DOWN,
        exit_session=date(2026, 1, 9),
        direction=Direction.DOWN,
        confidence=0.9,
    )
    _save_resolved_card(
        store,
        "b2",
        ticker="BBB",
        as_of_session=date(2026, 1, 8),
        label=Direction.UP,
        exit_session=date(2026, 1, 12),
        direction=Direction.FLAT,
        confidence=0.4,
    )
    _save_resolved_card(
        store,
        "future",
        ticker="AAA",
        as_of_session=date(2026, 1, 19),
        label=Direction.UP,
        exit_session=date(2026, 1, 21),
        confidence=0.9,
    )
    _save_resolved_card(
        store,
        "stub",
        ticker="AAA",
        as_of_session=date(2026, 1, 5),
        label=Direction.UP,
        exit_session=date(2026, 1, 8),
        model_slug="stub",
    )
    review_pending_outcomes(store, reviewed_at=NOW)

    as_of = date(2026, 1, 20)
    predictions = store.list_predictions(series=PRIMARY_SERIES)
    outcomes = store.list_outcomes(horizon_days=HORIZON_PRIMARY_DAYS)
    reviews = {
        (r.prediction_id, r.horizon_days): r
        for r in store.list_outcome_reviews(series=PRIMARY_SERIES)
    }
    pairs = resolved_pairs(
        predictions,
        outcomes,
        series=PRIMARY_SERIES,
        horizon_days=HORIZON_PRIMARY_DAYS,
        as_of_session=as_of,
    )
    report = reliability_report(pairs)
    assert len(pairs) == 5

    def _raise(*args, **kwargs):
        raise AssertionError("digest must not rescan raw prediction/outcome/review tables")

    monkeypatch.setattr(store, "list_predictions", _raise)
    monkeypatch.setattr(store, "list_outcomes", _raise)
    monkeypatch.setattr(store, "list_outcome_reviews", _raise)

    digest = build_memory_digest(
        store,
        ticker="AAA",
        series=PRIMARY_SERIES,
        as_of_session=as_of,
        horizon_days=HORIZON_PRIMARY_DAYS,
        k=2,
    )
    assert digest["n_resolved"] == report["n"] == 5
    assert digest["status"] == report["status"]
    assert digest["series_stats"]["hit_rate"] == pytest.approx(report["accuracy"])
    assert digest["series_stats"]["mean_confidence"] == pytest.approx(report["mean_confidence"])
    assert digest["series_stats"]["calibration_gap"] == pytest.approx(report["calibration_gap"])
    assert digest["series_stats"]["brier"] == pytest.approx(report["brier"])
    assert digest["series_stats"]["bins"] == report["bins"]
    assert digest["series_stats"]["failure_mode_counts"] == {
        "none": 2,
        "overconfident_direction": 1,
        "missed_move": 1,
        "wrong_direction": 1,
    }

    def _expected_case(pred: Prediction, outcome: Outcome) -> dict[str, object]:
        review = reviews[(pred.prediction_id, HORIZON_PRIMARY_DAYS)]
        return {
            "session": pred.as_of_session.isoformat(),
            "exit_session": outcome.exit_session.isoformat(),
            "ticker": pred.ticker,
            "call": pred.direction.value,
            "confidence": round(float(pred.confidence), 3),
            "realized": outcome.label.value,
            "return_pct": round(outcome.return_frac * 100.0, 2),
            "deadband_pct": round(outcome.deadband * 100.0, 2),
            "hit": pred.direction == outcome.label,
            "failure_mode": review.failure_mode,
            "blamed_claims": list(review.blamed_claims),
            "note": review.note,
        }

    aaa_pairs = sorted(
        (pair for pair in pairs if pair[0].ticker == "AAA"),
        key=lambda pair: (pair[1].exit_session, pair[0].prediction_id),
    )
    assert len(aaa_pairs) == 3
    assert digest["recent_cases"] == [_expected_case(*pair) for pair in aaa_pairs[-2:]]
    aaa_hits = sum(1 for p, o in aaa_pairs if p.direction == o.label) / len(aaa_pairs)
    aaa_conf = sum(float(p.confidence) for p, _ in aaa_pairs) / len(aaa_pairs)
    assert digest["ticker_stats"]["n"] == 3
    assert digest["ticker_stats"]["hit_rate"] == round(aaa_hits, 4)
    assert digest["ticker_stats"]["mean_confidence"] == round(aaa_conf, 4)
    assert digest["ticker_stats"]["calibration_gap"] == round(aaa_hits - aaa_conf, 4)
    assert digest["ticker_stats"]["failure_mode_counts"] == {
        "none": 1,
        "overconfident_direction": 1,
        "wrong_direction": 1,
    }

    series_wide = build_memory_digest(
        store,
        ticker=None,
        series=PRIMARY_SERIES,
        as_of_session=as_of,
        horizon_days=HORIZON_PRIMARY_DAYS,
    )
    assert series_wide["ticker"] is None
    assert series_wide["ticker_stats"]["n"] == 5
    assert len(series_wide["recent_cases"]) == 5
    assert series_wide["recent_cases"] == [
        _expected_case(*pair)
        for pair in sorted(
            pairs, key=lambda pair: (pair[1].exit_session, pair[0].prediction_id)
        )
    ]


def test_prediction_memory_snapshot_stores_digest_hash_and_excludes_stubs(tmp_path) -> None:
    db = tmp_path / "lineage.sqlite"
    store = CopilotStore(db)
    digest = {"available": True, "n_resolved": 2, "guidance": "be humble"}
    store.save_prediction(make_prediction("p-mem"), memory_digest=digest)
    snap = store.get_prediction_memory("p-mem")
    assert snap is not None
    assert snap["schema_version"] == MEMORY_SCHEMA_VERSION
    assert snap["digest"] == digest
    assert snap["digest_hash"] == memory_digest_hash(digest)
    reordered = {"guidance": "be humble", "n_resolved": 2, "available": True}
    assert memory_digest_hash(reordered) == snap["digest_hash"]
    assert memory_digest_hash({**digest, "n_resolved": 3}) != snap["digest_hash"]
    # Lineage does not alter the frozen prediction payload hash.
    stored_pred = store.get_prediction("p-mem")
    assert stored_pred is not None and stored_pred.payload_hash == "a" * 64

    store.save_prediction(make_prediction("p-nomem"))
    assert store.get_prediction_memory("p-nomem") is None
    stub = make_prediction("p-stub").model_copy(update={"model_slug": "stub"})
    store.save_prediction(stub, memory_digest=digest)
    assert store.get_prediction_memory("p-stub") is None

    conn = sqlite3.connect(db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute(
                "UPDATE prediction_memory SET digest_hash = 'bad' WHERE prediction_id = 'p-mem'"
            )
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM prediction_memory WHERE prediction_id = 'p-mem'")
        conn.rollback()
    finally:
        conn.close()
