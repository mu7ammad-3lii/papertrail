"""Tests for the deterministic universe screener and exploratory discovery agent."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from copilot.agents.explorer import DiscoveryReport, TradeIdea, run_discovery, verify_discovery_report
from copilot.agents.llm import LLMClient
from copilot.config import DEFAULT_WATCHLIST
from copilot.engines.screener import (
    FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE,
    UNTRACKED_DISCOVERY_UNIVERSE,
    screen_universe,
)
from copilot.ingest.market_data import CSVProvider
from copilot.schemas.predictions import Direction

ROOT = Path(__file__).resolve().parents[1]
FIX_PRICES = ROOT / "data" / "fixtures" / "prices"
AS_OF = date(2026, 12, 18)


def test_screen_universe_is_deterministic_and_point_in_time() -> None:
    provider = CSVProvider(FIX_PRICES)
    candidates, warnings = screen_universe(
        [*DEFAULT_WATCHLIST, "MISSING_TICKER"],
        market_provider=provider,
        as_of=AS_OF,
        top_n=5,
    )
    assert len(candidates) == 5
    assert any("MISSING_TICKER" in w for w in warnings)
    # Sorted by descending |score|.
    assert [abs(c.score) for c in candidates] == sorted([abs(c.score) for c in candidates], reverse=True)
    for cand in candidates:
        assert cand.as_of_date == AS_OF
        assert cand.close > 0
        assert "tech.daily.close" in cand.metrics


def test_run_discovery_stub_passes_grounding_audit() -> None:
    provider = CSVProvider(FIX_PRICES)
    llm = LLMClient(stub=True)
    report, audit, candidates, warnings = run_discovery(
        FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE,
        market_provider=provider,
        as_of=AS_OF,
        llm=llm,
        top_n=6,
    )
    assert report.universe_size == len(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE)
    assert report.shortlist_count == 6
    assert len(report.ideas) > 0
    assert audit.passed is True
    assert audit.unknown_tickers == []
    assert audit.invalid_citations == []
    assert len(candidates) == 6
    assert warnings == []
    assert {c.ticker for c in candidates}.isdisjoint(DEFAULT_WATCHLIST)


def test_run_discovery_excludes_tracked_watchlist_and_extra_tickers() -> None:
    provider = CSVProvider(FIX_PRICES)
    # Watchlist names are skipped by default; an explicit exclude list also drops
    # names that already have a weekly call (e.g. AMD after deep analysis).
    report, audit, candidates, warnings = run_discovery(
        [*DEFAULT_WATCHLIST, "AMD", "AVGO"],
        market_provider=provider,
        as_of=AS_OF,
        llm=LLMClient(stub=True),
        top_n=5,
        exclude_tickers=("AMD",),
    )
    assert report.universe_size == 1  # only AVGO survives
    assert [c.ticker for c in candidates] == ["AVGO"]
    assert audit.passed is True and report.ideas and report.ideas[0].ticker == "AVGO"
    assert any("excluded already-tracked" in w and "NVDA" in w and "AMD" in w for w in warnings)

    # A universe made only of tracked names never calls the LLM and proposes nothing.
    llm = LLMClient(stub=True)
    empty_report, empty_audit, empty_candidates, empty_warnings = run_discovery(
        DEFAULT_WATCHLIST,
        market_provider=provider,
        as_of=AS_OF,
        llm=llm,
        top_n=5,
    )
    assert empty_report.universe_size == 0 and empty_report.ideas == []
    assert empty_candidates == [] and empty_report.shortlist_count == 0
    # No ideas proposed means nothing can be ungrounded: the audit only flags content.
    assert empty_audit.passed is True and empty_audit.unknown_tickers == []
    assert "No untracked tickers" in empty_report.market_regime_summary
    assert any("excluded already-tracked" in w for w in empty_warnings)
    assert llm.calls == []


def test_default_discovery_universe_stays_available_after_fixture_names_are_tracked() -> None:
    # The 12 fixture names all have weekly calls in the live DB today; the default
    # live universe must still hold a broad pool of genuinely untracked US large caps.
    broad = set(UNTRACKED_DISCOVERY_UNIVERSE)
    fixture = set(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE)
    assert len(UNTRACKED_DISCOVERY_UNIVERSE) == len(broad) >= 100
    assert fixture <= broad
    assert broad.isdisjoint(DEFAULT_WATCHLIST)
    assert fixture.isdisjoint(DEFAULT_WATCHLIST)
    assert len(broad - fixture - set(DEFAULT_WATCHLIST)) >= 100


def test_verify_discovery_report_flags_ungrounded_ticker_and_metric() -> None:
    provider = CSVProvider(FIX_PRICES)
    candidates, _ = screen_universe(["NVDA", "MSFT"], market_provider=provider, as_of=AS_OF, top_n=2)
    bad = DiscoveryReport(
        as_of_date=AS_OF,
        universe_size=2,
        shortlist_count=2,
        ideas=[
            TradeIdea(
                ticker="NVDA",
                setup_type="trend_continuation",
                bias=Direction.UP,
                conviction=0.7,
                thesis="Test",
                entry_reference="tech.daily.close",
                invalidation_level="risk.stop_1_5x",
                risk_note="Test",
                cited_metrics=["made.up.metric"],
            ),
            TradeIdea(
                ticker="FAKE",
                setup_type="breakout",
                bias=Direction.UP,
                conviction=0.6,
                thesis="Hallucinated ticker",
                entry_reference="tech.daily.close",
                invalidation_level="risk.stop_1_5x",
                risk_note="Test",
                cited_metrics=["tech.daily.close"],
            ),
        ],
    )
    audit = verify_discovery_report(bad, candidates)
    assert audit.passed is False
    assert audit.unknown_tickers == ["FAKE"]
    assert audit.invalid_citations == ["NVDA:made.up.metric"]


def test_discovery_ideas_persist_idempotently(tmp_path: Path) -> None:
    from copilot.storage import CopilotStore, DiscoveryIdeaRecord

    store = CopilotStore(tmp_path / "disc.sqlite")
    idea = DiscoveryIdeaRecord(
        idea_id="disc-NVDA-2026-12-18-stub-trend_continuation",
        scan_id="scan-1",
        as_of_date=AS_OF,
        ticker="NVDA",
        setup_type="trend_continuation",
        bias="up",
        conviction=0.72,
        entry_close=141.22,
        stop_1_5x=134.50,
        recommended_shares=50,
        thesis="Strong EMA alignment.",
        entry_reference="tech.daily.close",
        invalidation_level="risk.stop_1_5x",
        risk_note="Illustrative sizing.",
        model_slug="stub",
        audit_passed=True,
    )
    store.save_discovery_idea(idea)
    store.save_discovery_idea(idea)  # idempotent duplicate insert
    rows = store.list_discovery_ideas()
    assert len(rows) == 1
    assert rows[0].ticker == "NVDA"
    assert rows[0].entry_close == 141.22
    assert store.list_discovery_ideas(ticker="MSFT") == []

