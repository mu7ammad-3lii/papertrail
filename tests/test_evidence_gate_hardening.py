"""P0 hardening: recomputed audit gates, atomic prediction+run writes, append-only triggers."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from copilot.agents.auditor import audit_memo
from copilot.agents.explorer import (
    DiscoveryAudit,
    DiscoveryReport,
    TradeIdea,
    verify_discovery_report,
)
from copilot.config import Settings
from copilot.engines.screener import FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE, screen_universe
from copilot.graph import ResearchResult
from copilot.ingest.market_data import CSVProvider
from copilot.predict.contract import (
    PRIMARY_SERIES,
    discovery_prediction_id,
)
from copilot.predict.discovery import backfill_discovery_predictions, persist_discovery_scan
from copilot.predict.runner import _audit_gate_and_save, default_providers
from copilot.schemas.agents import AgentMemo, AuditResult, EvidencePacket, NumericClaim
from copilot.schemas.paper import CallAttemptRecord
from copilot.schemas.predictions import Direction, Prediction
from copilot.storage import (
    CopilotStore,
    DiscoveryIdeaRecord,
    DuplicateRecordError,
    ResearchRunRecord,
    memory_digest_hash,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
SETTINGS = Settings(data_dir=ROOT / "data")
PRICES = CSVProvider(FIXTURES / "prices")
SESSION = date(2026, 11, 20)
NOW = datetime(2026, 11, 21, 9, 0, tzinfo=UTC)


def _packet_and_memo(
    *, ticker: str = "NVDA", thesis: str = "ratio.net_margin is 0.55"
) -> tuple[EvidencePacket, AgentMemo]:
    packet = EvidencePacket(
        ticker=ticker,
        as_of_date=SESSION,
        metrics={"ratio.net_margin": 0.55},
        metric_sources={"ratio.net_margin": "test"},
    )
    memo = AgentMemo(
        ticker=ticker,
        as_of_date=SESSION,
        thesis_summary=thesis,
        citations=["ratio.net_margin"],
        claims=[NumericClaim(metric_id="ratio.net_margin", claimed_value=0.55)],
        directional_view=Direction.UP,
        view_confidence=0.7,
        model_meta={"model": "stub", "stub": True, "cost_usd": 0.0},
    )
    return packet, memo


def _prediction(prediction_id: str = "pred-test") -> Prediction:
    return Prediction(
        prediction_id=prediction_id,
        ticker="NVDA",
        as_of_utc=NOW,
        as_of_session=SESSION,
        series=PRIMARY_SERIES,
        direction=Direction.UP,
        confidence=0.7,
        deadband=0.01,
        payload_hash="a" * 64,
    )


def _run_record(run_id: str, packet: EvidencePacket, memo: AgentMemo, audit: AuditResult) -> ResearchRunRecord:
    return ResearchRunRecord(
        run_id=run_id,
        ticker="NVDA",
        as_of_session=SESSION,
        series=PRIMARY_SERIES,
        status="recorded",
        created_at=NOW,
        audit_passed=audit.passed,
        audit_pass_rate=audit.pass_rate,
        packet=packet,
        memo=memo,
        audit=audit,
    )


def test_audit_gate_recomputes_forged_passed_flag_and_blocks_ungrounded_memo(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "gate.sqlite")
    providers = default_providers(offline=True, settings=SETTINGS)
    packet, memo = _packet_and_memo(thesis="ratio.net_margin is 0.55; expect 987.65% upside.")
    forged = AuditResult(passed=True, pass_rate=1.0, total_checked=2, n_supported=2, metadata_ok=True)
    result = ResearchResult(
        ticker="NVDA", as_of_date=SESSION, packet=packet, memo=memo, audit=forged
    )

    status, prediction, error = _audit_gate_and_save(
        store,
        result,
        series=PRIMARY_SERIES,
        session=SESSION,
        now=NOW,
        providers=providers,
    )

    assert status == "rejected_audit" and prediction is None
    assert error is not None and "987.65%" in error
    assert result.audit.passed is False  # replaced by the recomputed deterministic audit
    assert store.count_predictions() == 0
    run = store.list_research_runs()[0]
    assert run.status == "rejected_audit" and run.audit_passed is False
    assert run.audit.passed is False and run.audit.ungrounded_numbers == ["987.65%"]


def test_audit_gate_recomputes_forged_failed_flag_and_records_valid_memo(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "gate.sqlite")
    providers = default_providers(offline=True, settings=SETTINGS)
    packet, memo = _packet_and_memo()
    recomputed = audit_memo(memo, packet)
    assert recomputed.passed is True
    forged = AuditResult(passed=False, pass_rate=0.0)  # stale failure must not veto a valid memo
    result = ResearchResult(
        ticker="NVDA", as_of_date=SESSION, packet=packet, memo=memo, audit=forged
    )

    status, prediction, error = _audit_gate_and_save(
        store,
        result,
        series=PRIMARY_SERIES,
        session=SESSION,
        now=NOW,
        providers=providers,
    )

    assert status == "recorded" and error is None and prediction is not None
    assert result.audit.passed is True
    assert store.get_prediction(prediction.prediction_id) is not None
    run = store.list_research_runs()[0]
    assert run.status == "recorded" and run.prediction_id == prediction.prediction_id
    assert run.audit_passed is True and run.audit.passed is True


def test_audit_gate_persists_memory_digest_snapshot(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "gate-memory.sqlite")
    providers = default_providers(offline=True, settings=SETTINGS)
    packet, memo = _packet_and_memo()
    memo = memo.model_copy(update={"model_meta": {"model": "test-model", "cost_usd": 0.0}})
    result = ResearchResult(
        ticker="NVDA", as_of_date=SESSION, packet=packet, memo=memo, audit=audit_memo(memo, packet)
    )
    digest = {"available": False, "n_resolved": 0, "guidance": "no resolved history yet"}

    status, prediction, error = _audit_gate_and_save(
        store,
        result,
        series=PRIMARY_SERIES,
        session=SESSION,
        now=NOW,
        providers=providers,
        memory=digest,
    )

    assert status == "recorded" and error is None and prediction is not None
    snapshot = store.get_prediction_memory(prediction.prediction_id)
    assert snapshot is not None
    assert snapshot["digest"] == digest
    assert snapshot["digest_hash"] == memory_digest_hash(digest)


def test_save_prediction_with_research_run_rolls_back_on_snapshot_failure(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "atomic.sqlite")
    packet, memo = _packet_and_memo()
    audit = audit_memo(memo, packet)
    existing = _run_record("run-existing", packet, memo, audit)
    store.save_research_run(existing)

    prediction = _prediction("pred-rollback")
    failing_run = _run_record("run-existing", packet, memo, audit)  # duplicate run_id fails
    with pytest.raises(DuplicateRecordError):
        store.save_prediction_with_research_run(prediction, failing_run)

    # The prediction insert was in the same transaction and rolled back.
    assert store.get_prediction("pred-rollback") is None
    assert len(store.list_research_runs()) == 1

    good_run = _run_record("run-new", packet, memo, audit)
    status, persisted = store.save_prediction_with_research_run(prediction, good_run)
    assert status == "recorded" and persisted.status == "recorded"
    assert store.get_prediction("pred-rollback") is not None
    assert len(store.list_research_runs()) == 2

    # Re-appending an existing prediction is an idempotent duplicate plus a new audit snapshot.
    duplicate_run = _run_record("run-duplicate", packet, memo, audit)
    status2, persisted2 = store.save_prediction_with_research_run(prediction, duplicate_run)
    assert status2 == "duplicate" and persisted2.status == "duplicate"
    assert persisted2.prediction_id == "pred-rollback"
    assert len(store.list_research_runs()) == 3


def test_sqlite_triggers_make_append_only_tables_immutable(tmp_path: Path) -> None:
    db = tmp_path / "immutable.sqlite"
    store = CopilotStore(db)
    store.save_prediction(_prediction("pred-one"))
    conn = sqlite3.connect(db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE predictions SET ticker = 'BAD' WHERE prediction_id = 'pred-one'")
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM predictions WHERE prediction_id = 'pred-one'")
        conn.rollback()
        assert store.get_prediction("pred-one") is not None
    finally:
        conn.close()


def test_call_attempt_trigger_allows_only_error_replacement(tmp_path: Path) -> None:
    db = tmp_path / "attempts.sqlite"
    store = CopilotStore(db)
    for attempt_id, status in (("att-recorded", "recorded"), ("att-error", "error")):
        store.save_call_attempt(
            CallAttemptRecord(
                attempt_id=attempt_id,
                as_of_session=SESSION,
                ticker="NVDA",
                series="weekly_primary",
                status=status,  # type: ignore[arg-type]
                error="LLMError: 503" if status == "error" else None,
                created_at=NOW,
            )
        )
    conn = sqlite3.connect(db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE call_attempts SET status = 'error' WHERE attempt_id = 'att-recorded'")
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("UPDATE call_attempts SET ticker = 'MSFT' WHERE attempt_id = 'att-error'")
        conn.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            conn.execute("DELETE FROM call_attempts WHERE attempt_id = 'att-error'")
        conn.rollback()
    finally:
        conn.close()

    replacement = CallAttemptRecord(
        attempt_id="att-error",
        as_of_session=SESSION,
        ticker="NVDA",
        series="weekly_primary",
        status="recorded",
        prediction_id="pred-NVDA-weekly-2026-11-20",
        audit_passed=True,
        error=None,
        created_at=NOW,
    )
    assert store.replace_error_call_attempt(replacement) is True
    assert store.replace_error_call_attempt(replacement) is False
    assert store.get_call_attempt("att-error").status == "recorded"


def test_persist_discovery_recomputes_forged_audit_and_rejects_ungrounded_thesis(
    tmp_path: Path,
) -> None:
    store = CopilotStore(tmp_path / "discovery.sqlite")
    as_of = date(2026, 12, 11)
    candidates, _ = screen_universe(
        FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE,
        market_provider=PRICES,
        as_of=as_of,
        top_n=3,
    )
    cand = candidates[0]
    report = DiscoveryReport(
        as_of_date=as_of,
        universe_size=len(candidates),
        shortlist_count=len(candidates),
        ideas=[
            TradeIdea(
                ticker=cand.ticker,
                setup_type=cand.setup_tag,
                bias=Direction.UP,
                conviction=0.62,
                thesis="Momentum could deliver 987.65% upside.",
                entry_reference="tech.daily.close",
                invalidation_level="risk.stop_1_5x",
                risk_note="Illustrative sizing.",
                cited_metrics=["tech.daily.close"],
            )
        ],
        model_meta={"model": "stub", "stub": True},
    )
    forged = DiscoveryAudit(passed=True)
    assert verify_discovery_report(report, candidates).passed is False

    result = persist_discovery_scan(
        store,
        report,
        forged,
        candidates,
        market_provider=PRICES,
        scan_id="scan-forged",
    )

    assert result["predictions_recorded"] == 0
    assert result["predictions_rejected"] == 1
    row = result["prediction_rows"][0]
    assert row["status"] == "rejected_audit"
    assert "987.65%" in (row["error"] or "")
    assert store.get_prediction(discovery_prediction_id(cand.ticker, as_of)) is None
    idea = store.list_discovery_ideas(ticker=cand.ticker)[0]
    assert idea.audit_passed is False


def test_backfill_reaudits_legacy_idea_prose_before_creating_prediction(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "legacy.sqlite")
    as_of = date(2026, 12, 11)
    store.save_discovery_idea(
        DiscoveryIdeaRecord(
            idea_id="disc-NVDA-2026-12-11-stub-trend_continuation",
            scan_id="scan-legacy",
            as_of_date=as_of,
            ticker="NVDA",
            setup_type="trend_continuation",
            bias="up",
            conviction=0.61,
            thesis="Legacy scan expects 987.65% upside.",
            entry_reference="tech.daily.close",
            invalidation_level="risk.stop_1_5x",
            risk_note="Sizing note.",
            model_slug="stub",
            audit_passed=True,
            created_at=datetime(2026, 12, 11, 21, 30, tzinfo=UTC),
        )
    )

    result = backfill_discovery_predictions(store, market_provider=PRICES)

    assert result["recorded"] == 0 and result["rejected"] == 1
    row = result["rows"][0]
    assert row["status"] == "rejected_audit"
    assert "987.65%" in (row["error"] or "")
    assert store.get_prediction(discovery_prediction_id("NVDA", as_of)) is None
