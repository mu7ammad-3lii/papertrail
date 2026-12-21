"""End-to-end tests for the research graph: offline fixtures + deterministic stub LLM."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from copilot.agents.llm import LLMClient
from copilot.agents.workers import build_evidence_packet, ingest_and_build_packet, worker_payload
from copilot.graph import build_research_graph, run_research
from copilot.ingest.edgar import EdgarClient, EdgarProvider
from copilot.ingest.market_data import CSVProvider
from copilot.ingest.news import NewsAggregator, RSSClient
from copilot.schemas.agents import AgentMemo, AuditResult, WorkerAnalysis

ROOT = Path(__file__).resolve().parents[1]
FIX_EDGAR = ROOT / "data" / "fixtures" / "edgar"
FIX_PRICES = ROOT / "data" / "fixtures" / "prices"
GOLDEN = json.loads((ROOT / "data" / "golden_cases.json").read_text(encoding="utf-8"))
NVDA_GOLDEN = GOLDEN["cases"][0]
AS_OF = date.fromisoformat(NVDA_GOLDEN["as_of"])


@pytest.fixture(scope="module")
def offline_edgar() -> EdgarProvider:
    return EdgarProvider(EdgarClient(offline=True, cache_dir=FIX_EDGAR))


@pytest.fixture(scope="module")
def market() -> CSVProvider:
    return CSVProvider(FIX_PRICES)


@pytest.fixture(scope="module")
def news(offline_edgar: EdgarProvider) -> NewsAggregator:
    return NewsAggregator(edgar=offline_edgar, rss_client=RSSClient(offline=True), rss_feeds=[])


def _run_kwargs(offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator) -> dict:
    return {
        "statement_provider": offline_edgar,
        "market_provider": market,
        "news_provider": news,
        "market_label": "CSV fixture",
    }


# --------------------------------------------------------------------------- #
# Evidence packet
# --------------------------------------------------------------------------- #
def test_ingest_and_build_evidence_packet_is_deterministic_and_point_in_time(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    packet = ingest_and_build_packet("NVDA", AS_OF, **_run_kwargs(offline_edgar, market, news))
    assert isinstance(packet, type(packet)) and packet.ticker == "NVDA"
    assert packet.as_of_date == AS_OF
    assert packet.statement is not None and packet.audit is not None and packet.ratios is not None

    # Statement comes from the pinned golden filing and never post-dates as_of.
    st = packet.statement
    assert st.period_end.isoformat() == NVDA_GOLDEN["period_end"]
    assert st.filed_date.isoformat() == NVDA_GOLDEN["filed_date"]
    assert st.accession_no == NVDA_GOLDEN["accession_no"]
    assert st.filed_date <= AS_OF
    assert packet.audit.identities_passed

    m = packet.metrics
    assert m["fund.revenue"] == pytest.approx(NVDA_GOLDEN["expected"]["revenue"])
    assert m["fund.net_income"] == pytest.approx(NVDA_GOLDEN["expected"]["net_income"])
    assert m["fund.period_end"] == NVDA_GOLDEN["period_end"]
    assert m["ratio.net_margin"] == pytest.approx(NVDA_GOLDEN["ratios"]["net_margin"])
    assert m["ratio.current_ratio"] == pytest.approx(NVDA_GOLDEN["ratios"]["current_ratio"])

    # Every metric carries provenance.
    assert set(packet.metrics) <= set(packet.metric_sources)
    assert "SEC EDGAR 10-K" in packet.metric_sources["fund.revenue"]
    assert NVDA_GOLDEN["accession_no"] in packet.metric_sources["fund.revenue"]
    assert "CSV fixture" in packet.metric_sources["tech.daily.close"]
    assert "CSV fixture" in packet.metric_sources["risk.annualized_vol"]

    # Missing fields are omitted from metrics, never guessed as None/NaN.
    for value in packet.metrics.values():
        assert value is not None
        if isinstance(value, float):
            assert pd.notna(value)

    # Multi-timeframe technicals + risk + news metrics are present.
    for key in (
        "tech.daily.rsi_14",
        "tech.daily.ema_200",
        "tech.weekly.rsi_14",
        "tech.support",
        "tech.resistance",
        "risk.annualized_vol",
        "risk.max_drawdown",
        "risk.beta",
        "risk.var_95_hist",
        "risk.var_99_param",
        "risk.stop_1_5x",
        "risk.stop_2x",
        "risk.recommended_shares",
        "news.count_90d",
        "news.high_materiality_count_90d",
        "news.latest_age_days",
    ):
        assert key in packet.metrics, key
    assert packet.metrics["news.high_materiality_count_90d"] >= 1
    assert packet.metrics["news.latest_age_days"] >= 0
    # News is strictly point-in-time.
    assert packet.news and all(n.published_at.date() <= AS_OF for n in packet.news)

    # Price truncation: latest bar is on/before as_of even though fixtures run to Friday 2026-12-18.
    assert "last session 2026-12-18" in packet.metric_sources["tech.daily.close"]

    # Deterministic: a second build from the same inputs yields identical metrics.
    again = ingest_and_build_packet("NVDA", AS_OF, **_run_kwargs(offline_edgar, market, news))
    assert again.metrics == packet.metrics
    assert again.metric_sources == packet.metric_sources


def test_build_evidence_packet_rejects_look_ahead_statement(
    offline_edgar: EdgarProvider, market: CSVProvider
) -> None:
    bundle = offline_edgar.get_bundle("NVDA", as_of=AS_OF)
    prices = market.get_prices("NVDA", as_of=AS_OF)
    with pytest.raises(ValueError, match="statement as_of_date"):
        build_evidence_packet(ticker="NVDA", as_of=date(2026, 12, 19), bundle=bundle, prices=prices)


def test_worker_payload_exposes_only_its_own_slice(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    packet = ingest_and_build_packet("NVDA", AS_OF, **_run_kwargs(offline_edgar, market, news))
    fund = worker_payload("fundamental", packet)
    tech = worker_payload("technical", packet)
    risk = worker_payload("risk", packet)
    news_payload = worker_payload("news", packet)

    assert fund["metrics"] and all(k.startswith(("fund.", "ratio.", "trend.")) for k in fund["metrics"])
    assert tech["metrics"] and all(k.startswith("tech.") for k in tech["metrics"])
    assert risk["metrics"] and all(k.startswith("risk.") for k in risk["metrics"])
    assert all(k.startswith("news.") for k in news_payload["metrics"])
    assert "news" not in fund and "news" not in tech and "news" not in risk
    assert len(news_payload["news"]) == len(packet.news)
    assert fund["statement_meta"]["accession_no"] == NVDA_GOLDEN["accession_no"]
    for payload in (fund, tech, risk, news_payload):
        assert payload["ticker"] == "NVDA" and payload["as_of"] == AS_OF.isoformat()
        assert payload["worker"] in {"fundamental", "technical", "news", "risk"}


# --------------------------------------------------------------------------- #
# Full graph runs (stub LLM)
# --------------------------------------------------------------------------- #
def test_full_research_run_with_stub_llm_passes_audit(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    llm = LLMClient(stub=True)
    result = run_research("NVDA", AS_OF, llm=llm, **_run_kwargs(offline_edgar, market, news))

    assert result.ticker == "NVDA" and result.as_of_date == AS_OF
    assert set(result.worker_analyses) == {"fundamental", "technical", "news", "risk"}
    assert all(isinstance(a, WorkerAnalysis) for a in result.worker_analyses.values())
    assert result.worker_analyses["fundamental"].observations

    # Deterministic auditor accepted the memo at 100% grounding on the first draft.
    assert isinstance(result.audit, AuditResult) and isinstance(result.memo, AgentMemo)
    assert result.audit.passed
    assert result.audit.pass_rate == 1.0
    assert result.audit_attempts == 1
    assert result.audit.total_checked == result.audit.n_supported > 0
    assert result.audit.failed_claims == [] and result.audit.ungrounded_numbers == []
    assert result.audit.invalid_citations == [] and not result.audit.missing_citations
    assert result.audit.metadata_ok
    assert result.memo.ticker == "NVDA" and result.memo.as_of_date == AS_OF
    assert result.memo.audit_pass_rate == 1.0
    assert result.memo.audit_warnings == []
    assert result.memo.claims
    assert set(result.memo.citations) <= result.packet.citation_ids()
    assert all(c.metric_id in result.packet.metrics for c in result.memo.claims)
    # No debate by default.
    assert result.bull_argument is None and result.bear_argument is None
    # Wording guardrail in the memo.
    assert (
        "not investment advice" in result.memo.thesis_summary.lower()
        or "research" in result.memo.thesis_summary.lower()
    )

    # Call log: 4 cheap workers + 1 strong CIO, all stub, with payload hashes and generation ids.
    assert len(llm.calls) == 5
    by_schema = [c.schema for c in llm.calls]
    assert by_schema.count("WorkerAnalysis") == 4 and by_schema.count("AgentMemo") == 1
    assert [c.role for c in llm.calls] == ["cheap", "cheap", "cheap", "cheap", "strong"] or sorted(
        c.role for c in llm.calls
    ) == ["cheap"] * 4 + ["strong"]
    for call in llm.calls:
        assert call.stub and call.model == "stub"
        assert call.prompt_version == "v1"
        assert call.payload_hash and len(call.payload_hash) == 64
        assert call.generation_id and call.generation_id.startswith("stub-")
        assert call.cost_usd == 0.0 and call.prompt_tokens == 0 and call.completion_tokens == 0
    assert llm.usage_log_path is None


def test_llm_client_logs_calls_to_jsonl_when_configured(
    tmp_path: Path, offline_edgar: EdgarProvider, market: CSVProvider
) -> None:
    log_path = tmp_path / "logs" / "llm_calls.jsonl"
    llm = LLMClient(stub=True, usage_log_path=log_path)
    run_research(
        "MSFT",
        AS_OF,
        llm=llm,
        statement_provider=offline_edgar,
        market_provider=market,
        news_provider=None,
    )
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    records = [json.loads(line) for line in lines]
    assert {r["schema"] for r in records} == {"WorkerAnalysis", "AgentMemo"}
    assert all(r["model"] == "stub" and r["prompt_version"] == "v1" for r in records)
    assert {r["role"] for r in records} == {"cheap", "strong"}
    # No news provider -> a data-gap warning is surfaced in the packet, not a failure.
    assert any(r["payload_hash"] for r in records)


def test_stub_flawed_memo_is_caught_and_regenerated_once(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    llm = LLMClient(stub=True, stub_flaw=True)
    result = run_research("NVDA", AS_OF, llm=llm, **_run_kwargs(offline_edgar, market, news))

    # First draft failed (planted wrong claim + fabricated 12.34%), regenerated with feedback, second passed.
    assert result.audit_attempts == 2
    assert result.audit.passed
    assert result.audit.pass_rate == 1.0
    assert result.audit.ungrounded_numbers == [] and result.audit.failed_claims == []
    assert result.memo.model_meta["audit_feedback_applied"] is True
    assert result.memo.model_meta["flawed"] is False
    assert result.memo.audit_pass_rate == 1.0
    # 4 workers + 2 CIO drafts.
    assert len(llm.calls) == 6
    assert sum(1 for c in llm.calls if c.schema == "AgentMemo") == 2


def test_exhausted_audit_attempts_returns_flagged_memo(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    llm = LLMClient(stub=True, stub_flaw=True)
    graph = build_research_graph(llm, max_audit_attempts=1, **_run_kwargs(offline_edgar, market, news))
    result = run_research("NVDA", AS_OF, graph=graph)

    assert result.audit_attempts == 1
    assert not result.audit.passed
    assert result.audit.ungrounded_numbers == ["12.34%"]
    assert len(result.audit.failed_claims) == 1
    assert 0.0 < result.audit.pass_rate < 0.99
    # The returned memo carries the audit annotations so callers/UI can surface the failure.
    assert result.memo.audit_pass_rate == result.audit.pass_rate
    assert result.memo.ungrounded_numbers == ["12.34%"]
    assert result.memo.audit_warnings == result.audit.warnings
    assert len(llm.calls) == 5


def test_debate_enabled_runs_bull_and_bear_before_cio(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    llm = LLMClient(stub=True)
    result = run_research(
        "NVDA", AS_OF, llm=llm, debate_enabled=True, **_run_kwargs(offline_edgar, market, news)
    )

    assert result.bull_argument is not None and result.bull_argument.side == "bull"
    assert result.bear_argument is not None and result.bear_argument.side == "bear"
    assert result.bull_argument.points and result.bear_argument.points
    assert result.audit.passed and result.audit_attempts == 1
    assert len(llm.calls) == 7
    assert sum(1 for c in llm.calls if c.schema == "DebateArgument") == 2
    assert sorted(c.role for c in llm.calls) == ["cheap"] * 6 + ["strong"]


def test_graph_accepts_prebuilt_packet_without_providers(
    offline_edgar: EdgarProvider, market: CSVProvider
) -> None:
    packet = ingest_and_build_packet(
        "JPM",
        AS_OF,
        statement_provider=offline_edgar,
        market_provider=market,
        market_label="CSV fixture",
    )
    # JPM is a bank: no gross profit / inventory / current ratio, yet the graph still runs and audits.
    assert "fund.gross_profit" not in packet.metrics
    assert "ratio.current_ratio" not in packet.metrics

    llm = LLMClient(stub=True)
    result = run_research(packet=packet, llm=llm)
    assert (
        result.ticker == "JPM" and result.packet.audit is not None and result.packet.audit.identities_passed
    )
    assert result.audit.passed and result.audit.pass_rate == 1.0
    assert len(llm.calls) == 5


def test_income_statement_only_ticker_still_produces_audited_memo(
    offline_edgar: EdgarProvider, market: CSVProvider
) -> None:
    """No price data -> technical/risk workers still run and the packet carries warnings."""
    # Build a packet from the statement only (prices=None) to exercise the no-market-data path.
    bundle = offline_edgar.get_bundle("NVDA", as_of=AS_OF)
    pkt = build_evidence_packet(ticker="NVDA", as_of=AS_OF, bundle=bundle, prices=None, news=[])
    assert "tech.daily.close" not in pkt.metrics and "risk.annualized_vol" not in pkt.metrics
    assert any("prices unavailable" in w for w in pkt.warnings)

    llm = LLMClient(stub=True)
    result = run_research(packet=pkt, llm=llm)
    assert result.audit.passed
    assert result.worker_analyses["technical"].summary
    assert result.worker_analyses["risk"].flags or result.worker_analyses["risk"].observations


def test_graph_input_validation() -> None:
    llm = LLMClient(stub=True)
    with pytest.raises(ValueError, match="max_audit_attempts"):
        build_research_graph(llm, max_audit_attempts=0)
    with pytest.raises(ValueError, match="ticker or packet"):
        run_research(llm=llm)


def test_earlier_as_of_uses_older_statement_and_truncated_prices(
    offline_edgar: EdgarProvider, market: CSVProvider, news: NewsAggregator
) -> None:
    early = date(2025, 6, 30)
    result = run_research("NVDA", early, llm=LLMClient(stub=True), **_run_kwargs(offline_edgar, market, news))
    st = result.packet.statement
    assert st is not None
    assert st.as_of_date == early
    assert st.filed_date <= early
    assert st.period_end < date.fromisoformat(NVDA_GOLDEN["period_end"])
    assert "last session 2025-06-30" in result.packet.metric_sources["tech.daily.close"]
    assert all(n.published_at.date() <= early for n in result.packet.news)
    assert result.audit.passed
