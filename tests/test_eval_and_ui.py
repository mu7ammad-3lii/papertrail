"""Tests for the golden evaluation runner and the Streamlit dashboard's data helpers."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from copilot.agents.workers import ingest_and_build_packet
from copilot.config import Settings
from copilot.eval.golden_runner import (
    TARGET_AS_OF_COMPLETENESS,
    TARGET_CITATION_COMPLETENESS,
    TARGET_MEMO_AUDIT_PASS_RATE,
    TARGET_NUMERIC_GROUNDING,
    TARGET_PIT_PASS_RATE,
    TARGET_PLANTED_FLAW_DETECTION,
    TARGET_STATEMENT_PASS_RATE,
    GoldenScorecard,
    compare_fields,
    evaluate_flaw_stress,
    format_replay_log,
    format_scorecard,
    main,
    run_golden_eval,
)
from copilot.ingest.edgar import EdgarClient, EdgarProvider
from copilot.ingest.market_data import CSVProvider
from copilot.ingest.news import NewsAggregator, RSSClient
from copilot.predict.contract import compute_deadband
from copilot.schemas.agents import AgentMemo, AuditResult, EvidencePacket, NumericClaim
from copilot.storage import CopilotStore, ResearchRunRecord
from copilot.ui import data as ui_data

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "golden_cases.json"
FIXTURES = ROOT / "data" / "fixtures"
SETTINGS = Settings(data_dir=ROOT / "data")


# --------------------------------------------------------------------------- #
# Golden replay
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def golden_scorecard() -> GoldenScorecard:
    return run_golden_eval(CASES, FIXTURES)


def test_golden_eval_meets_all_targets_offline(golden_scorecard: GoldenScorecard) -> None:
    sc = golden_scorecard
    assert isinstance(sc, GoldenScorecard)
    assert sc.n_cases == 10 and len(sc.cases) == 10
    assert [c.ticker for c in sc.cases] == [
        "NVDA",
        "MSFT",
        "AAPL",
        "GOOGL",
        "AMZN",
        "JPM",
        "XOM",
        "JNJ",
        "WMT",
        "CAT",
    ]
    assert sc.targets == {
        "statement_pass_rate": TARGET_STATEMENT_PASS_RATE,
        "numeric_grounding_pass_rate": TARGET_NUMERIC_GROUNDING,
        "memo_audit_pass_rate": TARGET_MEMO_AUDIT_PASS_RATE,
        "citation_completeness": TARGET_CITATION_COMPLETENESS,
        "as_of_completeness": TARGET_AS_OF_COMPLETENESS,
        "pit_pass_rate": TARGET_PIT_PASS_RATE,
        "planted_flaw_detection_rate": TARGET_PLANTED_FLAW_DETECTION,
    }
    assert sc.targets_met is True and sc.targets_not_met == []

    # Statement extraction & identities: 10/10 exact matches.
    assert sc.n_statement_passed == 10 and sc.statement_pass_rate == 1.0
    assert sc.statement_field_accuracy == 1.0
    assert sc.identity_pass_rate == 1.0
    # Numeric grounding: auditor pass rate >= 99% (micro-averaged over all checks).
    assert sc.n_checks_total > 0 and sc.n_checks_total == sc.n_checks_supported
    assert sc.numeric_grounding_pass_rate is not None
    assert sc.numeric_grounding_pass_rate >= TARGET_NUMERIC_GROUNDING
    assert sc.n_memos_passed == 10 and sc.memo_audit_pass_rate == 1.0
    # Citation & as_of completeness: 100%.
    assert sc.n_memos_complete_citations == 10 and sc.citation_completeness == 1.0
    assert sc.n_memos_as_of_ok == 10 and sc.as_of_completeness == 1.0
    # Point-in-time replay (full as_of + earlier pit_case) passes every check.
    assert sc.n_pit_passed == 10 and sc.pit_pass_rate == 1.0
    # Auditor sensitivity: every planted flaw (wrong claim + fabricated 12.34%) is flagged.
    assert sc.planted_flaw_detection_rate == 1.0
    assert "not investment advice" in sc.note and "harness" in sc.note.lower()

    for case in sc.cases:
        st, me, pit, flaw = case.statement, case.memo, case.pit, case.flaw_stress
        assert st.passed, case.ticker
        assert (
            st.identities_passed and st.checks_matched and st.warnings_matched and st.missing_fields_matched
        )
        assert st.field_mismatches == st.tag_mismatches == st.ratio_mismatches == st.metadata_mismatches == []
        assert st.fields_matched == st.fields_total == 26
        assert st.tags_matched == st.tags_total and st.ratios_matched == st.ratios_total == 11
        assert st.accession_no == st.expected_accession_no and st.form_type == "10-K"
        assert me.ticker == case.ticker and me.passed and me.audit_passed
        assert me.pass_rate == 1.0 and me.total_checked == me.n_supported > 0
        assert me.ungrounded_numbers == [] and me.invalid_citations == [] and me.uncited_metrics == []
        assert (
            me.missing_citations is False and me.citation_complete and me.as_of_ok and me.as_of_issues == []
        )
        assert me.citations_total == me.citations_valid >= 1
        assert me.audit_attempts == 1
        assert me.direction in {"up", "flat", "down"} and me.confidence is not None
        assert 0.0 <= me.confidence <= 1.0
        assert pit.passed and all(check.passed for check in pit.checks)
        assert pit.pit_as_of is not None and pit.pit_as_of < case.as_of
        assert pit.pit_accession_no == pit.pit_expected_accession_no
        assert pit.pit_accession_no != st.accession_no  # earlier replay sees the prior-year filing
        assert pit.pit_revenue is not None and pit.pit_revenue == pytest.approx(pit.pit_expected_revenue)
        assert flaw is not None and flaw.detected and flaw.audit_passed is False
        assert "12.34%" in flaw.ungrounded_numbers and flaw.pass_rate < TARGET_NUMERIC_GROUNDING

    # Spot-check the pinned NVDA case and its earlier-date PIT replay.
    nvda = sc.cases[0]
    assert nvda.statement.accession_no == "0001045810-26-000021"
    assert nvda.statement.period_end == "2026-01-25" and nvda.statement.filed_date == "2026-02-25"
    assert nvda.pit.pit_as_of == date(2026, 2, 24)
    assert nvda.pit.pit_accession_no == "0001045810-25-000023"
    assert nvda.pit.pit_period_end == "2025-01-26" and nvda.pit.pit_filed_date == "2025-02-26"
    assert nvda.pit.pit_revenue == pytest.approx(130_497_000_000.0)
    # JPM (a bank) legitimately passes without several corporate line items.
    jpm = next(c for c in sc.cases if c.ticker == "JPM")
    assert jpm.statement.passed and jpm.statement.identities_passed
    assert jpm.statement.tags_total == 15 and jpm.pit.pit_accession_no == "0000019617-25-000270"

    # Replay log: every check present, all PASS, includes the no-look-ahead earlier replay.
    expected_lines = sum(len(c.pit.checks) for c in sc.cases) + sc.n_cases
    assert len(sc.replay_log) == expected_lines
    assert all(line.endswith("[PASS]") for line in sc.replay_log)
    assert not any("[FAIL]" in line for line in sc.replay_log)
    assert any(
        "NVDA pit pit_facts_filed_on_or_before_as_of" in line
        and "filed 2025-02-26 <= pit as_of 2026-02-24" in line
        for line in sc.replay_log
    )
    assert any(
        "NVDA full prices_truncated_at_as_of" in line and "last session 2026-12-18" in line
        for line in sc.replay_log
    )
    assert any("NVDA full news_published_on_or_before_as_of" in line for line in sc.replay_log)
    assert format_replay_log(sc) == "\n".join(sc.replay_log) + "\n"

    text = format_scorecard(sc)
    assert "Golden point-in-time replay scorecard" in text and "N=10" in text
    assert "ALL TARGETS MET" in text
    assert "Point-in-time replay log" in text and "TARGETS MISSED" not in text
    assert (
        "Statement extraction & identity checks" in text and "Numeric grounding (auditor pass rate)" in text
    )
    assert "Planted-flaw detection" in text and "flaw=DETECTED" in text
    assert "not investment advice" in text
    assert "NVDA  as_of=2026-12-20 | statement=PASS (26/26 fields, 23/23 tags, 11/11 ratios" in text


def test_compare_fields_reports_mismatches_with_prefix() -> None:
    class Row:
        a = 100.0
        b = None
        c = "x"

    assert compare_fields(Row(), {"a": 100.0, "b": None, "c": "x"}) == (3, 3, [])
    assert compare_fields(Row(), {"a": 100.0000001}) == (1, 1, [])  # within tolerance
    matched, total, mismatches = compare_fields(Row(), {"a": -5.0, "b": 0.0, "d": 1.0}, prefix="pit.")
    assert matched == 0 and total == 3
    assert mismatches[0] == "pit.a: expected -5.0, got 100.0"
    assert mismatches[1] == "pit.b: expected 0.0, got None"
    assert mismatches[2] == "pit.d: expected 1.0, got None"


def test_golden_eval_detects_tampered_expectations(tmp_path: Path) -> None:
    raw = json.loads(CASES.read_text(encoding="utf-8"))
    nvda = next(c for c in raw["cases"] if c["ticker"] == "NVDA")
    nvda["expected"]["revenue"] = float(nvda["expected"]["revenue"]) * 1.01
    nvda["expected_raw_tags"]["revenue"] = "BogusRevenueTag"
    tampered = tmp_path / "tampered_cases.json"
    tampered.write_text(json.dumps(raw), encoding="utf-8")

    sc = run_golden_eval(tampered, FIXTURES, tickers=("NVDA", "MSFT"), check_planted_flaws=False)
    assert sc.n_cases == 2
    assert sc.n_statement_passed == 1 and sc.statement_pass_rate == 0.5
    assert sc.targets_met is False and "statement_pass_rate" in sc.targets_not_met
    assert "planted_flaw_detection_rate" not in sc.targets
    assert sc.planted_flaw_detection_rate is None
    assert all(c.flaw_stress is None for c in sc.cases)

    bad = sc.cases[0]
    assert bad.ticker == "NVDA" and bad.statement.passed is False
    assert bad.statement.fields_matched == 25 and bad.statement.fields_total == 26
    assert any(m.startswith("revenue: expected") for m in bad.statement.field_mismatches)
    assert bad.statement.tags_matched == 22 and bad.statement.tags_total == 23
    assert bad.statement.tag_mismatches == ["revenue: expected tag 'BogusRevenueTag', got 'Revenues'"]
    # The memo/auditor/PIT evidence is independent of the golden expectation file.
    assert bad.memo.passed and bad.pit.passed
    good = sc.cases[1]
    assert good.ticker == "MSFT" and good.statement.passed and good.memo.passed
    text = format_scorecard(sc)
    assert "TARGETS MISSED: statement_pass_rate" in text
    assert "statement=FAIL" in text and "mismatch: revenue: expected" in text


def test_golden_cli_writes_report_and_returns_status(tmp_path: Path, capsys) -> None:
    out = tmp_path / "reports" / "golden_eval.json"
    log = tmp_path / "reports" / "pit_replay.log"
    rc = main(
        [
            "--cases",
            str(CASES),
            "--fixtures",
            str(FIXTURES),
            "--tickers",
            "NVDA,MSFT",
            "--out",
            str(out),
            "--replay-log",
            str(log),
        ]
    )
    assert rc == 0
    printed = capsys.readouterr().out
    assert "ALL TARGETS MET" in printed and "N=2" in printed
    assert "NVDA pit pit_as_of_precedes_later_filing" in printed
    assert "Statement extraction & identity checks" in printed and "Planted-flaw detection" in printed

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["n_cases"] == 2 and report["targets_met"] is True
    assert report["statement_pass_rate"] == 1.0 and report["pit_pass_rate"] == 1.0
    assert [c["ticker"] for c in report["cases"]] == ["NVDA", "MSFT"]
    assert report["cases"][0]["pit"]["pit_as_of"] == "2026-02-24"
    assert report["cases"][0]["pit"]["pit_accession_no"] == "0001045810-25-000023"
    assert report["replay_log"]
    log_text = log.read_text(encoding="utf-8")
    assert len(report["replay_log"]) == len(log_text.splitlines())
    assert "NVDA pit pit_facts_filed_on_or_before_as_of" in log_text
    assert "[PASS]" in log_text and "[FAIL]" not in log_text

    # Skip the planted-flaw stress run.
    rc = main(
        ["--cases", str(CASES), "--fixtures", str(FIXTURES), "--tickers", "MSFT", "--skip-auditor-stress"]
    )
    assert rc == 0
    skipped = capsys.readouterr().out
    assert "ALL TARGETS MET" in skipped and "(not run)" in skipped
    assert "Planted-flaw detection" in skipped

    # Bad input -> exit status 2 with a message on stderr.
    assert main(["--cases", str(tmp_path / "missing.json"), "--fixtures", str(FIXTURES)]) == 2
    assert "cases file not found" in capsys.readouterr().err
    assert main(["--cases", str(CASES), "--fixtures", str(tmp_path)]) == 2
    assert "fixtures directory must contain" in capsys.readouterr().err
    assert main(["--cases", str(CASES), "--fixtures", str(FIXTURES), "--tickers", "ZZZ"]) == 2
    assert "no golden cases selected" in capsys.readouterr().err

    # Tampered case -> exit status 1 (targets missed).
    raw = json.loads(CASES.read_text(encoding="utf-8"))
    raw["cases"][0]["expected"]["revenue"] = -1.0
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(raw), encoding="utf-8")
    rc = main(
        ["--cases", str(tampered), "--fixtures", str(FIXTURES), "--tickers", "NVDA", "--skip-auditor-stress"]
    )
    assert rc == 1
    assert "TARGETS MISSED: statement_pass_rate" in capsys.readouterr().out


def test_evaluate_flaw_stress_detection_logic() -> None:
    def result(audit: AuditResult):
        return type("R", (), {"ticker": "NVDA", "audit": audit})()

    good = AuditResult(passed=True, pass_rate=1.0, total_checked=5, n_supported=5, metadata_ok=True)
    assert evaluate_flaw_stress(result(good)).detected is False  # a clean memo is not a "detected flaw"
    planted = AuditResult(
        passed=False,
        pass_rate=0.8,
        total_checked=5,
        n_supported=4,
        ungrounded_numbers=["12.34%"],
        metadata_ok=True,
    )
    res = evaluate_flaw_stress(result(planted))
    assert res.detected is True and res.audit_passed is False and res.pass_rate == 0.8
    assert res.ungrounded_numbers == ["12.34%"]
    wrong_only = AuditResult(passed=False, pass_rate=0.4, total_checked=5, n_supported=2, metadata_ok=True)
    assert evaluate_flaw_stress(result(wrong_only)).detected is False  # must flag the planted token


# --------------------------------------------------------------------------- #
# Dashboard helpers
# --------------------------------------------------------------------------- #
def _fixture_packet(ticker: str, as_of: date) -> EvidencePacket:
    edgar = EdgarProvider(EdgarClient(offline=True, cache_dir=FIXTURES / "edgar"))
    market = CSVProvider(FIXTURES / "prices")
    news = NewsAggregator(edgar=edgar, rss_client=RSSClient(offline=True), rss_feeds=[])
    return ingest_and_build_packet(
        ticker,
        as_of,
        statement_provider=edgar,
        market_provider=market,
        news_provider=news,
        market_label="CSV fixture",
    )


def test_audit_flags_report_every_failure_category() -> None:
    packet = EvidencePacket(
        ticker="NVDA",
        as_of_date=date(2026, 12, 20),
        metrics={"ratio.net_margin": 0.5},
        metric_sources={"ratio.net_margin": "test"},
    )
    memo = AgentMemo(
        ticker="NVDA",
        as_of_date=date(2026, 12, 20),
        thesis_summary="bad draft",
        citations=["fake.id"],
    )
    audit = AuditResult(
        passed=False,
        pass_rate=0.5,
        total_checked=4,
        n_supported=2,
        failed_claims=[
            NumericClaim(
                metric_id="ratio.net_margin",
                claimed_value=0.99,
                unit="fraction",
                supported=False,
                matched_metric_id="ratio.net_margin",
                note="outside tolerance",
            )
        ],
        ungrounded_numbers=["12.34%"],
        invalid_citations=["fake.id"],
        uncited_metrics=["ratio.net_margin"],
        missing_citations=True,
        metadata_ok=False,
        warnings=["claim metric ids missing from citations: ratio.net_margin"],
    )
    run = ResearchRunRecord(
        run_id="run-bad",
        ticker="NVDA",
        as_of_session=date(2026, 12, 20),
        status="rejected_audit",
        audit_passed=False,
        audit_pass_rate=0.5,
        audit_attempts=1,
        packet=packet,
        memo=memo,
        audit=audit,
    )
    flags = ui_data.audit_flags(run)
    assert flags and all(set(row) == {"Severity", "Flag", "Detail"} for row in flags)
    by_flag = {row["Flag"]: row for row in flags}
    assert set(by_flag) == {
        "Memo failed deterministic audit",
        "Ungrounded number in prose",
        "Unsupported numeric claim",
        "Invalid citation",
        "Missing citations",
        "Uncited claim metric",
        "Metadata mismatch",
        "Audit warning",
    }
    for name in (
        "Memo failed deterministic audit",
        "Ungrounded number in prose",
        "Unsupported numeric claim",
        "Invalid citation",
        "Missing citations",
    ):
        assert by_flag[name]["Severity"] == "High"
    for name in ("Uncited claim metric", "Metadata mismatch", "Audit warning"):
        assert by_flag[name]["Severity"] == "Medium"
    assert "12.34%" in by_flag["Ungrounded number in prose"]["Detail"]
    assert "2 of 4 numeric checks unsupported" in by_flag["Memo failed deterministic audit"]["Detail"]
    claim_detail = by_flag["Unsupported numeric claim"]["Detail"]
    assert (
        "ratio.net_margin" in claim_detail and "0.99" in claim_detail and "outside tolerance" in claim_detail
    )
    assert "fake.id" in by_flag["Invalid citation"]["Detail"]

    clean = run.model_copy(
        update={
            "audit_passed": True,
            "memo": memo.model_copy(update={"citations": ["ratio.net_margin"]}),
            "audit": AuditResult(
                passed=True, pass_rate=1.0, total_checked=1, n_supported=1, metadata_ok=True
            ),
        }
    )
    assert ui_data.audit_flags(clean) == []


def test_evidence_panel_helpers_format_risk_technicals_and_fundamentals() -> None:
    assert ui_data.format_money_compact(215_938_000_000) == "$215.94B"
    assert ui_data.format_money_compact(-2_137_000_000) == "-$2.14B"
    assert ui_data.format_money_compact(12_345_678) == "$12.3M"
    assert ui_data.format_money_compact(950_000) == "$950.0K"
    assert ui_data.format_money_compact(123.4) == "$123.40"
    assert ui_data.format_money_compact(None) == "n/a"
    assert ui_data.format_metric_value(0.12345, "pct") == "12.35%"
    assert ui_data.format_metric_value(1.5, "num") == "1.50"
    assert ui_data.format_metric_value(1234.6, "int") == "1,235"
    assert ui_data.format_metric_value("up", "text") == "up"
    assert ui_data.format_metric_value(None, "pct") == "n/a"
    assert ui_data.format_metric_value(1234.5, "currency") == "1,234.50"

    packet = _fixture_packet("NVDA", date(2026, 12, 18))
    risk = ui_data.risk_rows(packet)
    assert risk and all(set(row) == {"Metric", "Value", "Source"} for row in risk)
    risk_by_label = {row["Metric"]: row["Value"] for row in risk}
    assert set(risk_by_label) >= {
        "Price",
        "Annualized volatility (trailing 252d)",
        "Maximum drawdown (trailing 252d)",
        "Beta vs benchmark",
        "Historical VaR 95% (1-day)",
        "Parametric VaR 99% (1-day)",
        "Stop 1.5x ATR",
        "Recommended shares (min of both)",
        "Position % of equity",
        "Risk at stop",
    }
    assert risk_by_label["Annualized volatility (trailing 252d)"].endswith("%")
    assert risk_by_label["Maximum drawdown (trailing 252d)"].endswith("%")
    assert risk_by_label["Recommended shares (min of both)"].replace(",", "").isdigit()
    assert risk_by_label["Beta vs benchmark"].replace(".", "").replace("-", "").isdigit()
    assert all(row["Source"] for row in risk)
    assert any("CSV fixture" in row["Source"] for row in risk)

    tech = ui_data.technical_rows(packet)
    tech_by_label = {row["Metric"]: row for row in tech}
    assert set(tech_by_label) >= {
        "Daily · Close",
        "Daily · RSI (14, Wilder)",
        "Daily · Trend (EMA structure)",
        "Weekly · Close",
        "Weekly · Trend (EMA structure)",
        "Support (recent swing lows)",
        "Resistance (recent swing highs)",
    }
    assert tech_by_label["Daily · Trend (EMA structure)"]["Value"] in {"up", "down", "mixed"}
    assert all(row["Metric"] and row["Value"] and row["Source"] for row in tech)

    fundamentals = ui_data.fundamental_rows(packet)
    fund_by_label = {row["Metric"]: row["Value"] for row in fundamentals}
    assert fund_by_label["Revenue"] == "$215.94B"
    assert fund_by_label["Net margin"].endswith("%") and fund_by_label["ROE"].endswith("%")
    assert fund_by_label["Current ratio"] == "3.91"
    assert all(row["Value"] != "n/a" for row in fundamentals)

    # A bank packet (JPM) has no current ratio / inventory etc. — rows are skipped, not shown as n/a.
    jpm = ui_data.fundamental_rows(_fixture_packet("JPM", date(2026, 12, 18)))
    jpm_labels = {row["Metric"] for row in jpm}
    assert "Revenue" in jpm_labels and "Current ratio" not in jpm_labels
    assert all(row["Value"] != "n/a" for row in jpm)

    # Without risk/technical metrics the panels are simply empty (rows are skipped, not shown as n/a).
    no_market_metrics = packet.model_copy(
        update={"metrics": {k: v for k, v in packet.metrics.items() if not k.startswith(("risk.", "tech."))}}
    )
    assert ui_data.risk_rows(no_market_metrics) == [] and ui_data.technical_rows(no_market_metrics) == []
    assert ui_data.fundamental_rows(no_market_metrics)


def test_demo_weekly_sessions_selects_fridays_with_closed_horizon() -> None:
    prices = pd.DataFrame({"close": [100.0] * 25}, index=pd.bdate_range("2026-01-05", periods=25))
    # Fridays in the range: Jan 9 (pos 4), 16 (9), 23 (14), 30 (19), Feb 6 (24).
    # With a 5-day horizon only Fridays up to Jan 30 (pos + 5 < 25) have a closed horizon.
    sessions = ui_data.demo_weekly_sessions(prices, n_weeks=4, horizon_days=5)
    assert [d.isoformat() for d in sessions] == ["2026-01-09", "2026-01-16", "2026-01-23", "2026-01-30"]
    assert [d.weekday() for d in sessions] == [4, 4, 4, 4]
    assert len(ui_data.demo_weekly_sessions(prices, n_weeks=2)) == 2
    assert ui_data.demo_weekly_sessions(prices, n_weeks=2)[-1].isoformat() == "2026-01-30"
    assert ui_data.demo_weekly_sessions(prices.iloc[:18], n_weeks=10) == [date(2026, 1, 9), date(2026, 1, 16)]
    assert ui_data.demo_weekly_sessions(pd.DataFrame(columns=["close"])) == []
    assert ui_data.demo_weekly_sessions(None) == []  # type: ignore[arg-type]


def test_offline_demo_populates_store_scorecards_dashboard_and_tables(tmp_path: Path) -> None:
    db = tmp_path / "demo.sqlite"
    store = CopilotStore(db)
    tickers = ("NVDA", "MSFT")
    result = ui_data.run_offline_demo(store, tickers=tickers, settings=SETTINGS)

    weekly_recorded = [r for r in result["weekly"] if r["status"] == "recorded"]
    assert len(weekly_recorded) == ui_data.DEMO_WEEKLY_COUNT * len(tickers) == 8
    assert all(r["audit_passed"] for r in weekly_recorded)
    assert sorted({r["session"] for r in weekly_recorded}) == [
        "2026-11-20",
        "2026-11-27",
        "2026-12-04",
        "2026-12-11",
    ]
    # One event batch on the latest high-materiality 8-K in the fixtures: NVDA Item 2.02 filed
    # 2026-11-17 21:20 UTC (after the close) -> entry session 2026-11-18. The 5.02 filings are
    # classified medium materiality and must not trigger a call.
    assert result["event_entry_session"] == "2026-11-18"
    event_recorded = [r for r in result["event"] if r["status"] == "recorded"]
    assert len(event_recorded) == 1 and event_recorded[0]["ticker"] == "NVDA"
    assert event_recorded[0]["prediction_id"].startswith("pred-NVDA-event-2026-11-18-")
    assert event_recorded[0]["trigger_news_ids"] == ["sec-8k-0001045810-26-000088"]
    assert store.count_predictions() == 9
    assert store.count_predictions(series="weekly_primary") == 8
    assert store.count_predictions(series="event") == 1
    assert result["n_predictions"] == 9 and result["n_resolved"] == 18
    assert len(store.list_outcomes()) == 18 and len(store.list_research_runs()) == 9

    # Event calls are kept separate and the event trigger/deadband are frozen in the record.
    event_pred = store.get_prediction(event_recorded[0]["prediction_id"])
    assert (
        event_pred is not None
        and event_pred.series == "event"
        and event_pred.as_of_session == date(2026, 11, 18)
    )
    event_prices = CSVProvider(FIXTURES / "prices").get_prices("NVDA", as_of=date(2026, 11, 18))
    assert event_pred.deadband == pytest.approx(compute_deadband(event_prices, date(2026, 11, 18), 5))

    # Idempotent: nothing new is recorded or resolved and no extra research runs are stored.
    calls_db = store.count_predictions()
    result2 = ui_data.run_offline_demo(store, tickers=tickers, settings=SETTINGS)
    assert all(r["status"] == "duplicate" for r in result2["weekly"])
    assert all(r["status"] in {"no_event", "duplicate"} for r in result2["event"])
    assert result2["n_predictions"] == calls_db == store.count_predictions()
    assert result2["n_resolved"] == 0 and len(store.list_research_runs()) == 9

    # Dashboard snapshot: all six scorecard slices, CIs over 4 weekly date clusters, baselines present.
    data = ui_data.load_dashboard(db, settings=SETTINGS)
    assert data.exists and data.db_path == db
    assert data.tickers == ["MSFT", "NVDA"]
    assert len(data.predictions) == 9 and len(data.outcomes) == 18 and len(data.runs) == 9
    primary_5, primary_1, event_5, event_1, discovery_5, daily_1 = data.scorecards
    assert discovery_5.series == "discovery" and discovery_5.horizon_days == 5
    assert discovery_5.n_predictions == 0 and discovery_5.n_resolved == 0
    assert daily_1.series == "daily_primary" and daily_1.horizon_days == 1
    assert daily_1.n_predictions == 0 and daily_1.n_resolved == 0
    for card, series, horizon, n in (
        (primary_5, "weekly_primary", 5, 8),
        (primary_1, "weekly_primary", 1, 8),
        (event_5, "event", 5, 1),
        (event_1, "event", 1, 1),
    ):
        assert card.series == series and card.horizon_days == horizon
        assert card.n_predictions == n and card.n_resolved == n and card.coverage == 1.0
        assert card.accuracy is not None and 0.0 <= card.accuracy <= 1.0
        assert card.brier is not None and 0.0 <= card.brier <= 2.0
        assert card.log_loss is not None and card.log_loss >= 0.0
        assert sum(b.n for b in card.calibration) == n
        assert set(card.baselines) == {
            "always_up",
            "always_down",
            "always_flat",
            "momentum_20d",
            "class_prior_random",
        }
        assert set(card.by_ticker) <= {"NVDA", "MSFT"} and len(card.by_ticker) >= 1
        assert "Harness validation only" in card.note and "not investment advice" in card.note
    # Primary 5d: 4 weekly sessions -> 4 clusters and a real 95% interval; 1d too (same 4 dates).
    assert primary_5.n_dates == 4 and primary_5.ci_low is not None and primary_5.ci_high is not None
    assert 0.0 <= primary_5.ci_low <= primary_5.accuracy <= primary_5.ci_high <= 1.0
    assert primary_1.n_dates == 4 and primary_1.ci_low is not None and primary_1.ci_high is not None
    # Single-date event slices cannot form a date-clustered interval.
    assert event_5.n_dates == 1 and event_5.ci_low is None and event_5.ci_high is None
    # Primary and event series stay separate.
    assert set(primary_5.by_ticker) == {"NVDA", "MSFT"} and set(event_5.by_ticker) == {"NVDA"}
    assert sum(primary_5.class_counts.values()) == 8

    # Latest run per ticker + audit flags are clean for the stub memo.
    nvda_run = ui_data.latest_run(data, "NVDA")
    msft_run = ui_data.latest_run(data, "MSFT")
    assert nvda_run is not None and msft_run is not None
    assert nvda_run.ticker == "NVDA" and msft_run.ticker == "MSFT"
    assert nvda_run.series == "event" and nvda_run.audit_passed and ui_data.audit_flags(nvda_run) == []
    assert msft_run.series == "weekly_primary" and ui_data.audit_flags(msft_run) == []
    assert ui_data.latest_run(data, "AAPL") is None
    assert ui_data.risk_rows(nvda_run.packet) and ui_data.technical_rows(nvda_run.packet)
    assert ui_data.fundamental_rows(nvda_run.packet)
    assert nvda_run.memo.directional_view is not None and nvda_run.memo.view_confidence is not None
    assert nvda_run.memo.model_meta.get("stub") is True

    # Ticker-filtered snapshot: runs only for that ticker, tickers list and log-wide scorecards intact.
    only_msft = ui_data.load_dashboard(db, ticker="MSFT", settings=SETTINGS)
    assert only_msft.tickers == ["MSFT", "NVDA"]
    assert len(only_msft.runs) == 4 and all(r.ticker == "MSFT" for r in only_msft.runs)
    assert len(only_msft.predictions) == len(data.predictions)
    assert [c.n_resolved for c in only_msft.scorecards] == [8, 8, 1, 1, 0, 0]
    assert ui_data.latest_run(only_msft, "MSFT") is not None

    # Prediction table joins predictions with resolved horizon outcomes.
    table = ui_data.prediction_table(data.predictions, data.outcomes)
    assert len(table) == 9
    assert list(table[0]) == [
        "Session",
        "Ticker",
        "Series",
        "Call",
        "Confidence",
        "Deadband (primary)",
        "5d outcome",
        "5d return",
        "1d outcome",
        "1d return",
        "Triggers",
        "Prediction ID",
    ]
    assert {row["Call"] for row in table} <= {"up", "flat", "down"}
    assert {row["5d outcome"] for row in table} <= {"up", "flat", "down"}
    assert {row["1d outcome"] for row in table} <= {"up", "flat", "down"}
    assert all(row["5d return"].endswith("%") and row["5d return"][0] in "+-" for row in table)
    assert all(row["Deadband (primary)"].endswith("%") for row in table)
    event_rows = [row for row in table if row["Series"] == "event"]
    assert len(event_rows) == 1 and event_rows[0]["Session"] == "2026-11-18"
    assert "0001045810-26-000088" in event_rows[0]["Triggers"]
    # Sessions are sorted newest first.
    assert [row["Session"] for row in table] == sorted((row["Session"] for row in table), reverse=True)

    # A pending horizon shows as "pending" until its outcome exists.
    partial = ui_data.prediction_table(data.predictions[:1], [])
    assert len(partial) == 1 and partial[0]["5d outcome"] == "pending" and partial[0]["5d return"] == ""
    assert partial[0]["1d outcome"] == "pending"

    # Missing database -> empty snapshot, and the UI never creates the file.
    missing = tmp_path / "does_not_exist.sqlite"
    empty = ui_data.load_dashboard(missing, settings=SETTINGS)
    assert empty.exists is False and empty.runs == [] and empty.predictions == [] and empty.scorecards == []
    assert empty.tickers == [] and ui_data.latest_run(empty, "NVDA") is None
    assert not missing.exists()


def test_streamlit_app_module_is_importable_without_running() -> None:
    import copilot.ui.app as app_mod

    # Importing the module must not execute any Streamlit command (main is guarded).
    assert callable(app_mod.main) and callable(app_mod.render_memo_tab)
    assert callable(app_mod.render_risk_tab) and callable(app_mod.render_scorecard_tab)
    assert callable(app_mod.render_history_tab)
    assert "not investment advice" in app_mod.DISCLAIMER
    assert "no order execution" in app_mod.DISCLAIMER


def test_streamlit_app_renders_demo_dashboard_without_exceptions(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(ROOT)
    db = tmp_path / "ui_demo.sqlite"
    store = CopilotStore(db)
    ui_data.run_offline_demo(store, tickers=("NVDA",), settings=SETTINGS)

    at = AppTest.from_file(str(ROOT / "src" / "copilot" / "ui" / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    # Sidebar exposes the database path and the offline-demo button.
    assert at.sidebar.text_input[0].label == "Database file"
    assert at.sidebar.button[0].label == "Load offline demo data"

    # Point the app at the demo database: all five dashboard tabs render without exceptions.
    at.sidebar.text_input[0].set_value(str(db)).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Today",
        "Predictions & quality",
        "Discovery",
        "Track record",
        "Paper loop",
        "Decision details",
        "DCF & scenarios",
        "Run history",
    ]
    assert at.tabs[1].subheader[0].value == "All predictions & engine quality"
    assert at.tabs[2].subheader[0].value == "Exploratory stock & trade discovery"
    assert at.tabs[4].subheader[0].value == "Virtual paper-trading research loop"
    assert at.tabs[7].subheader[0].value == "Research-run history"

    # Engine quality summary covers all runs and predictions without crashing.
    dash = ui_data.load_dashboard(db, ticker="NVDA", settings=SETTINGS)
    eq = ui_data.engine_quality_summary(dash.all_runs, dash.predictions, dash.outcomes)
    assert eq["n_runs"] == len(dash.all_runs) > 0
    assert eq["audit_pass_rate"] == 1.0
    assert eq["n_predictions"] == len(dash.predictions) > 0
    assert eq["by_ticker"]

    # AI-only filter strips deterministic stub runs and predictions cleanly.
    ai_only_dash = ui_data.filter_ai_only(dash, settings=SETTINGS)
    assert ai_only_dash.predictions == []
    assert ai_only_dash.outcomes == []
    assert ai_only_dash.runs == []
    assert ai_only_dash.all_runs == []
    # Every tab shows the research-only disclaimer somewhere.
    captions = " ".join(c.value for c in at.caption)
    assert "not investment advice" in captions and "no order execution" in captions

    # Empty database path -> guidance screen, no crash.
    at.sidebar.text_input[0].set_value(str(tmp_path / "missing.sqlite")).run()
    assert not at.exception
    assert any("No predictions recorded yet" in i.value for i in at.info)
