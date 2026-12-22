"""Tests for scripts/split_demo_data.py: stub/demo rows move out of the live DB."""

from __future__ import annotations

import importlib.util
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType

import pytest

from copilot.agents.auditor import audit_memo
from copilot.schemas.agents import AgentMemo, EvidencePacket, NumericClaim
from copilot.schemas.predictions import (
    Direction,
    Outcome,
    OutcomeReview,
    Prediction,
)
from copilot.storage import CopilotStore, ResearchRunRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "split_demo_data.py"
SESSION = date(2026, 1, 5)
NOW = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("split_demo_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prediction(prediction_id: str, model_slug: str) -> Prediction:
    return Prediction(
        prediction_id=prediction_id,
        ticker="AAA",
        as_of_utc=NOW,
        as_of_session=SESSION,
        direction=Direction.UP,
        confidence=0.7,
        deadband=0.01,
        evidence_ids=["ratio.net_margin"],
        payload_hash="a" * 64,
        model_slug=model_slug,
    )


def _outcome(prediction_id: str) -> Outcome:
    return Outcome(
        prediction_id=prediction_id,
        horizon_days=5,
        entry_session=SESSION,
        exit_session=date(2026, 1, 12),
        entry_close=100.0,
        exit_close=102.0,
        return_frac=0.02,
        deadband=0.01,
        label=Direction.UP,
        resolved_at=NOW,
    )


def _review(prediction_id: str) -> OutcomeReview:
    return OutcomeReview(
        prediction_id=prediction_id,
        horizon_days=5,
        ticker="AAA",
        series="weekly_primary",
        as_of_session=SESSION,
        exit_session=date(2026, 1, 12),
        direction="up",
        confidence=0.7,
        realized_label="up",
        return_frac=0.02,
        deadband=0.01,
        deadband_breach=True,
        hit=True,
        failure_mode="none",
        reviewed_at=NOW,
    )


def _run(run_id: str, model_slug: str) -> ResearchRunRecord:
    packet = EvidencePacket(
        ticker="AAA",
        as_of_date=SESSION,
        metrics={"ratio.net_margin": 0.5},
        metric_sources={"ratio.net_margin": "test"},
    )
    memo = AgentMemo(
        ticker="AAA",
        as_of_date=SESSION,
        thesis_summary="ratio.net_margin is 0.5",
        bull_case=["bull"],
        bear_case=["bear"],
        conflicts=[],
        risk_limits=["limit"],
        citations=["ratio.net_margin"],
        claims=[NumericClaim(metric_id="ratio.net_margin", claimed_value=0.5)],
    )
    audit = audit_memo(memo, packet)
    return ResearchRunRecord(
        run_id=run_id,
        ticker="AAA",
        as_of_session=SESSION,
        series="weekly_primary",
        status="recorded",
        audit_passed=audit.passed,
        model_slug=model_slug,
        packet=packet,
        memo=memo,
        audit=audit,
    )


@pytest.fixture()
def seeded(tmp_path: Path) -> tuple[Path, Path, CopilotStore]:
    live = tmp_path / "live.sqlite"
    demo = tmp_path / "demo.sqlite"
    store = CopilotStore(live)
    for prediction_id, slug in (("pred-live", "gemini-3.5-flash-lite"), ("pred-stub", "stub")):
        store.save_prediction(_prediction(prediction_id, slug))
        store.save_outcome(_outcome(prediction_id))
        store.save_outcome_review(_review(prediction_id))
        store.save_research_run(_run(f"run-{prediction_id}", slug))
    return live, demo, store


def _rows(path: Path, table: str) -> list[tuple[object, ...]]:
    conn = sqlite3.connect(path)
    try:
        return list(conn.execute(f'SELECT * FROM "{table}"'))
    finally:
        conn.close()


def test_dry_run_reports_stub_rows_without_touching_dbs(
    seeded: tuple[Path, Path, CopilotStore], tmp_path: Path
) -> None:
    module = _load_script()
    live, demo, _ = seeded
    report = module.split(live, demo, apply=False, replace_demo=False)
    assert report["applied"] is False
    assert report["tables"]["predictions"] == {"rows": 1, "total": 2}  # type: ignore[index]
    assert report["tables"]["outcomes"] == {"rows": 1, "total": 2}  # type: ignore[index]
    assert report["tables"]["outcome_reviews"] == {"rows": 1, "total": 2}  # type: ignore[index]
    assert report["tables"]["research_runs"] == {"rows": 1, "total": 2}  # type: ignore[index]
    assert not demo.exists()
    assert len(_rows(live, "predictions")) == 2


def test_apply_moves_only_stub_rows_and_keeps_dbs_intact(
    seeded: tuple[Path, Path, CopilotStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "BACKUP_DIR", tmp_path / "backups")
    live, demo, _ = seeded
    report = module.split(live, demo, apply=True, replace_demo=False)

    assert report["applied"] is True
    assert Path(str(report["backup"])).is_file()
    assert report["live_remaining"] == {
        "predictions": 1,
        "outcomes": 1,
        "outcome_reviews": 1,
        "research_runs": 1,
        "research_reviews": 0,
        "valuation_scenarios": 0,
    }
    assert [r[0] for r in _rows(live, "predictions")] == ["pred-live"]
    assert [r[0] for r in _rows(live, "outcomes")] == ["pred-live"]
    assert [r[0] for r in _rows(live, "outcome_reviews")] == ["pred-live"]
    assert [r[0] for r in _rows(live, "research_runs")] == ["run-pred-live"]

    assert [r[0] for r in _rows(demo, "predictions")] == ["pred-stub"]
    assert [r[0] for r in _rows(demo, "outcomes")] == ["pred-stub"]
    assert [r[0] for r in _rows(demo, "outcome_reviews")] == ["pred-stub"]
    assert [r[0] for r in _rows(demo, "research_runs")] == ["run-pred-stub"]

    # The pre-split backup still has every row.
    backup = sqlite3.connect(str(report["backup"]))
    try:
        assert backup.execute("SELECT count(*) FROM predictions").fetchone()[0] == 2
    finally:
        backup.close()


def test_apply_refuses_to_overwrite_non_empty_demo_db(
    seeded: tuple[Path, Path, CopilotStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    monkeypatch.setattr(module, "BACKUP_DIR", tmp_path / "backups")
    live, demo, _ = seeded
    module.split(live, demo, apply=True, replace_demo=False)
    with pytest.raises(SystemExit, match="already contains demo rows"):
        module.split(live, demo, apply=True, replace_demo=False)
    # --replace-demo allows the (idempotent) re-run with no stub rows left.
    report = module.split(live, demo, apply=True, replace_demo=True)
    assert report["tables"]["predictions"] == {"rows": 0, "total": 1}  # type: ignore[index]
