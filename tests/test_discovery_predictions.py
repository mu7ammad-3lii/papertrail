"""Tests for persisting Discovery ideas as ``series='discovery'`` calls and 5-day scoring."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from copilot.agents.explorer import DiscoveryReport, TradeIdea, run_discovery, verify_discovery_report
from copilot.agents.llm import LLMClient
from copilot.config import DEFAULT_WATCHLIST, Settings
from copilot.engines.screener import FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE, screen_universe
from copilot.ingest.market_data import CSVProvider
from copilot.predict.contract import (
    DISCOVERY_SERIES,
    PredictionContractError,
    compute_deadband,
    discovery_prediction_id,
)
from copilot.predict.discovery import (
    backfill_discovery_predictions,
    discovery_excluded_tickers,
    persist_discovery_scan,
    prediction_from_discovery_idea,
    tracked_tickers,
)
from copilot.predict.runner import resolve_pending, scorecards_from_store
from copilot.predict.scoring import momentum_baseline_label
from copilot.schemas.predictions import Direction, Prediction
from copilot.storage import CopilotStore, DiscoveryIdeaRecord
from copilot.ui import data as ui_data
from copilot.ui import web

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
SETTINGS = Settings(data_dir=ROOT / "data")
PRICES = CSVProvider(FIXTURES / "prices")
AS_OF = date(2026, 12, 11)  # Friday: 5 later fixture sessions exist (exit = 2026-12-18)
SCORE_SETTINGS = {
    (DISCOVERY_SERIES, 5),
    ("weekly_primary", 5),
    ("weekly_primary", 1),
    ("event", 5),
    ("event", 1),
    ("daily_primary", 1),
}


def test_prediction_from_discovery_idea_freezes_5d_contract() -> None:
    candidates, _ = screen_universe(
        ["NVDA", "MSFT", "AAPL"], market_provider=PRICES, as_of=AS_OF, top_n=3
    )
    cand = candidates[0]
    idea = TradeIdea(
        ticker=cand.ticker,
        setup_type=cand.setup_tag,
        bias=Direction.UP,
        conviction=0.73,
        thesis="Grounded thesis.",
        entry_reference="tech.daily.close",
        invalidation_level="risk.stop_1_5x",
        risk_note="Illustrative sizing.",
        cited_metrics=["tech.daily.close", "tech.daily.close", "tech.daily.trend"],
    )
    prices = PRICES.get_prices(cand.ticker, as_of=AS_OF)
    pred = prediction_from_discovery_idea(
        idea,
        as_of_session=AS_OF,
        prices=prices,
        as_of_utc=datetime(2026, 12, 11, 21, tzinfo=UTC),
        model_slug="stub",
        generation_id="gen-1",
        scan_id="scan-1",
    )

    assert pred.series == DISCOVERY_SERIES == "discovery"
    assert pred.prediction_id == discovery_prediction_id(cand.ticker, AS_OF)
    assert pred.prediction_id == f"pred-{cand.ticker}-discovery-2026-12-11"
    assert pred.direction == Direction.UP and pred.confidence == 0.73
    assert pred.deadband == pytest.approx(compute_deadband(prices, AS_OF, 5))
    assert pred.horizon_primary_days == 5
    assert pred.horizon_secondary_days is None and pred.secondary_deadband is None
    assert pred.trigger_news_ids == []
    assert pred.evidence_ids == ["tech.daily.close", "tech.daily.trend"]  # deduped, order kept
    assert pred.rationale == f"{cand.setup_tag}: Grounded thesis."
    assert pred.model_slug == "stub" and pred.generation_id == "gen-1"
    assert pred.prompt_version.endswith("discovery")
    assert pred.payload_hash

    with pytest.raises(PredictionContractError):
        prediction_from_discovery_idea(
            idea, as_of_session=date(2026, 12, 12), prices=prices  # not a session in prices
        )


def test_persist_discovery_scan_queues_audited_ideas_and_is_idempotent(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "discovery.sqlite")
    report, audit, candidates, _ = run_discovery(
        FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE,
        market_provider=PRICES,
        as_of=AS_OF,
        llm=LLMClient(stub=True),
        top_n=5,
    )
    assert audit.passed and report.ideas
    assert {idea.ticker for idea in report.ideas}.isdisjoint(DEFAULT_WATCHLIST)

    result = persist_discovery_scan(
        store, report, audit, candidates, market_provider=PRICES, scan_id="scan-a"
    )
    assert result["ideas_saved"] == len(report.ideas)
    assert result["predictions_recorded"] == len(report.ideas)
    assert result["predictions_duplicate"] == 0 and result["predictions_rejected"] == 0

    preds = store.list_predictions(series="discovery")
    assert len(preds) == len(report.ideas)
    assert store.count_predictions(series="weekly_primary") == 0
    assert store.count_predictions(series="event") == 0
    assert len(store.list_discovery_ideas()) == len(report.ideas)

    by_ticker = {p.ticker: p for p in preds}
    for idea in report.ideas:
        pred = by_ticker[idea.ticker]
        assert pred.series == "discovery"
        assert pred.as_of_session == AS_OF
        assert pred.direction == Direction(idea.bias)
        assert pred.confidence == pytest.approx(idea.conviction)
        prices = PRICES.get_prices(idea.ticker, as_of=AS_OF)
        assert pred.deadband == pytest.approx(compute_deadband(prices, AS_OF, 5))
        assert pred.horizon_primary_days == 5 and pred.horizon_secondary_days is None
        assert pred.model_slug == "stub"
        assert pred.evidence_ids

    # Re-running the same scan/session is idempotent for predictions; the idea log ignores ids.
    again = persist_discovery_scan(
        store, report, audit, candidates, market_provider=PRICES, scan_id="scan-b"
    )
    assert again["predictions_recorded"] == 0
    assert again["predictions_duplicate"] == len(report.ideas)
    assert store.count_predictions(series="discovery") == len(report.ideas)
    assert len(store.list_discovery_ideas()) == len(report.ideas)

    # A failed grounding audit keeps the idea log entry but never records a prediction.
    bad = DiscoveryReport(
        as_of_date=AS_OF,
        universe_size=len(candidates),
        shortlist_count=len(candidates),
        ideas=[
            TradeIdea(
                ticker="FAKE",
                setup_type="breakout",
                bias=Direction.UP,
                conviction=0.6,
                thesis="Hallucinated ticker",
                entry_reference="tech.daily.close",
                invalidation_level="risk.stop_1_5x",
                risk_note="x",
                cited_metrics=["tech.daily.close"],
            )
        ],
    )
    bad_audit = verify_discovery_report(bad, candidates)
    assert bad_audit.passed is False
    rejected = persist_discovery_scan(
        store, bad, bad_audit, candidates, market_provider=PRICES, scan_id="scan-c"
    )
    assert rejected["predictions_recorded"] == 0 and rejected["predictions_rejected"] == 1
    assert rejected["prediction_rows"][0]["status"] == "rejected_audit"
    assert store.get_prediction(discovery_prediction_id("FAKE", AS_OF)) is None
    flagged = [r for r in store.list_discovery_ideas() if r.ticker == "FAKE"]
    assert len(flagged) == 1 and flagged[0].audit_passed is False


def test_discovery_predictions_resolve_in_5_sessions_and_score_against_momentum(
    tmp_path: Path,
) -> None:
    store = CopilotStore(tmp_path / "discovery_score.sqlite")
    report, audit, candidates, _ = run_discovery(
        FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE,
        market_provider=PRICES,
        as_of=AS_OF,
        llm=LLMClient(stub=True),
        top_n=6,
    )
    persist_discovery_scan(
        store, report, audit, candidates, market_provider=PRICES, scan_id="scan-score"
    )
    preds = store.list_predictions(series="discovery")
    assert len(preds) > 0

    newly = resolve_pending(
        store,
        market_provider=PRICES,
        settings=SETTINGS,
        now_utc=datetime(2026, 12, 19, tzinfo=UTC),
    )
    assert len(newly) == len(preds)
    assert all(o.horizon_days == 5 for o in newly)
    outcomes = store.list_outcomes()
    assert {o.prediction_id for o in outcomes} == {p.prediction_id for p in preds}
    assert {o.horizon_days for o in outcomes} == {5}
    outcomes_by_id = {o.prediction_id: o for o in outcomes}
    for pred in preds:
        outcome = outcomes_by_id[pred.prediction_id]
        assert outcome.entry_session == AS_OF
        assert outcome.exit_session == date(2026, 12, 18)
        assert outcome.deadband == pytest.approx(pred.deadband)
    # Resolution is idempotent once the 5-day outcome exists.
    assert resolve_pending(store, market_provider=PRICES, settings=SETTINGS) == []

    cards = scorecards_from_store(store, market_provider=PRICES, settings=SETTINGS, offline=True)
    assert len(cards) == 6
    by_slice = {(c.series, c.horizon_days): c for c in cards}
    assert set(by_slice) == SCORE_SETTINGS
    card = by_slice[(DISCOVERY_SERIES, 5)]
    assert card.n_predictions == card.n_resolved == len(preds)
    assert card.accuracy is not None and card.brier is not None and card.log_loss is not None
    assert card.coverage == 1.0
    assert "momentum_20d" in card.baselines
    assert "Harness validation only" in card.note and "not investment advice" in card.note

    expected_momentum_hits: list[float] = []
    expected_model_hits: list[float] = []
    for pred in preds:
        outcome = outcomes_by_id[pred.prediction_id]
        implied = momentum_baseline_label(
            PRICES.get_prices(pred.ticker), pred.as_of_session, outcome.deadband
        )
        assert implied is not None
        expected_momentum_hits.append(1.0 if implied == outcome.label else 0.0)
        expected_model_hits.append(1.0 if pred.direction == outcome.label else 0.0)
    assert card.accuracy == pytest.approx(sum(expected_model_hits) / len(preds))
    assert card.baselines["momentum_20d"] == pytest.approx(
        sum(expected_momentum_hits) / len(expected_momentum_hits)
    )
    assert by_slice[("weekly_primary", 5)].n_predictions == 0
    assert by_slice[("weekly_primary", 1)].n_predictions == 0
    assert by_slice[("event", 5)].n_predictions == 0
    assert by_slice[("event", 1)].n_predictions == 0

    # The dashboard data layer exposes the same discovery slice and keeps table columns stable.
    dash = ui_data.load_dashboard(store.db_path, settings=SETTINGS)
    ui_by_slice = {(c.series, c.horizon_days): c for c in dash.scorecards}
    ui_disc = ui_by_slice[(DISCOVERY_SERIES, 5)]
    assert set(ui_by_slice) == SCORE_SETTINGS
    assert ui_disc.n_predictions == ui_disc.n_resolved == len(preds)
    assert "momentum_20d" in ui_disc.baselines
    table = ui_data.prediction_table(dash.predictions, dash.outcomes)
    discovery_rows = [row for row in table if row["Series"] == "discovery"]
    assert len(discovery_rows) == len(preds)
    assert all(row["5d outcome"] in {"up", "flat", "down"} for row in discovery_rows)
    assert all(row["1d outcome"] == "" and row["1d return"] == "" for row in discovery_rows)
    assert list(discovery_rows[0]) == [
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


def test_backfill_queues_legacy_discovery_ideas_idempotently(tmp_path: Path) -> None:
    store = CopilotStore(tmp_path / "legacy.sqlite")
    for ticker, passed in (("NVDA", True), ("MSFT", False)):
        store.save_discovery_idea(
            DiscoveryIdeaRecord(
                idea_id=f"disc-{ticker}-2026-12-11-stub-trend_continuation",
                scan_id=f"scan-legacy-{ticker}",
                as_of_date=AS_OF,
                ticker=ticker,
                setup_type="trend_continuation",
                bias="up",
                conviction=0.61,
                thesis="Legacy scan thesis.",
                entry_reference="tech.daily.close",
                invalidation_level="risk.stop_1_5x",
                risk_note="Sizing note.",
                model_slug="gemini-3.5-flash-lite",
                audit_passed=passed,
                created_at=datetime(2026, 12, 11, 21, 30, tzinfo=UTC),
            )
        )

    result = backfill_discovery_predictions(store, market_provider=PRICES)
    assert result["recorded"] == 1 and result["duplicate"] == 0 and result["rejected"] == 1
    statuses = {row["ticker"]: row["status"] for row in result["rows"]}
    assert statuses == {"NVDA": "recorded", "MSFT": "rejected_audit"}

    pred = store.get_prediction(discovery_prediction_id("NVDA", AS_OF))
    assert pred is not None
    assert pred.series == "discovery" and pred.as_of_session == AS_OF
    assert pred.direction == Direction.UP and pred.confidence == 0.61
    assert pred.model_slug == "gemini-3.5-flash-lite"
    assert pred.horizon_primary_days == 5 and pred.horizon_secondary_days is None
    assert pred.deadband == pytest.approx(
        compute_deadband(PRICES.get_prices("NVDA", as_of=AS_OF), AS_OF, 5)
    )
    assert pred.evidence_ids == ["tech.daily.close", "risk.stop_1_5x"]
    assert pred.rationale == "trend_continuation: Legacy scan thesis."
    assert store.get_prediction(discovery_prediction_id("MSFT", AS_OF)) is None

    again = backfill_discovery_predictions(store, market_provider=PRICES)
    assert again["recorded"] == 0 and again["duplicate"] == 1 and again["rejected"] == 1
    assert len(store.list_predictions(series="discovery")) == 1


def test_hud_discover_endpoint_persists_only_untracked_predictions(tmp_path: Path, monkeypatch) -> None:
    db = tmp_path / "hud.sqlite"
    settings = Settings(data_dir=ROOT / "data", db_path=db)
    monkeypatch.setattr(web, "get_settings", lambda: settings)
    client = TestClient(web.create_app())

    # Legacy "watchlist" requests are redirected to untracked leaders, never the watchlist.
    resp = client.post("/api/discover", json={"universe": "watchlist", "offline": True, "top_n": 5})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["saved_count"] == len(payload["report"]["ideas"]) == 5
    assert payload["predictions_recorded"] == 5
    assert payload["predictions_duplicate"] == 0 and payload["predictions_rejected"] == 0
    assert len(payload["history"]) == 5
    idea_tickers = {idea["ticker"] for idea in payload["report"]["ideas"]}
    candidate_tickers = {c["ticker"] for c in payload["candidates"]}
    assert idea_tickers <= set(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE)
    assert candidate_tickers <= set(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE)
    assert idea_tickers.isdisjoint(DEFAULT_WATCHLIST) and candidate_tickers.isdisjoint(DEFAULT_WATCHLIST)

    store = CopilotStore(db)
    preds = store.list_predictions(series="discovery")
    assert len(preds) == 5

    # Discovery calls alone never add a ticker to the tracked stocks; Deep Analyze
    # (a weekly_primary call) is what promotes a discovery name into tracking.
    assert tracked_tickers(None) == tuple(DEFAULT_WATCHLIST)
    assert tracked_tickers(store) == tuple(DEFAULT_WATCHLIST)

    assert all(
        p.series == "discovery"
        and p.as_of_session == date(2026, 12, 18)
        and p.horizon_primary_days == 5
        and p.horizon_secondary_days is None
        and p.model_slug == "stub"
        and p.ticker not in DEFAULT_WATCHLIST
        for p in preds
    )

    # A second scan of the same session does not duplicate predictions.
    resp2 = client.post("/api/discover", json={"universe": "extended", "offline": True, "top_n": 5})
    payload2 = resp2.json()
    assert payload2["predictions_recorded"] == 0
    assert payload2["predictions_duplicate"] == 5
    assert len(store.list_predictions(series="discovery")) == 5

    # Custom scans skip watchlist names with a visible warning; tracked weekly names are skipped too.
    store.save_prediction(
        Prediction(
            prediction_id="pred-AMD-weekly-2026-12-18",
            ticker="AMD",
            as_of_utc=datetime(2026, 12, 18, 21, tzinfo=UTC),
            as_of_session=date(2026, 12, 18),
            series="weekly_primary",
            direction=Direction.UP,
            confidence=0.6,
            deadband=0.01,
            secondary_deadband=0.005,
            payload_hash="a" * 64,
            prompt_version="v1",
        )
    )
    assert "AMD" in discovery_excluded_tickers(store)
    assert set(DEFAULT_WATCHLIST) <= set(discovery_excluded_tickers(store))
    tracked_after = tracked_tickers(store)
    assert tracked_after[: len(DEFAULT_WATCHLIST)] == tuple(DEFAULT_WATCHLIST)
    assert tracked_after[len(DEFAULT_WATCHLIST) :] == ("AMD",)
    assert len(tracked_after) == len(set(tracked_after))
    resp3 = client.post(
        "/api/discover",
        json={"universe": "custom", "custom": "NVDA, MSFT, AMD, AVGO", "offline": True, "top_n": 5},
    )
    payload3 = resp3.json()
    assert {c["ticker"] for c in payload3["candidates"]} <= {"AVGO"}
    assert {idea["ticker"] for idea in payload3["report"]["ideas"]} <= {"AVGO"}
    assert any("NVDA" in w and "MSFT" in w and "AMD" in w for w in payload3["warnings"])

    dash = client.get("/api/dashboard?ticker=NVDA&ai_only=0").json()
    discovery_cards = [c for c in dash["scorecards"] if c["series"] == "discovery"]
    assert len(discovery_cards) == 1
    assert discovery_cards[0]["horizon_days"] == 5
    assert discovery_cards[0]["n_predictions"] == len(store.list_predictions(series="discovery"))
    assert discovery_cards[0]["n_resolved"] == 0
    assert any(row["Series"] == "discovery" for row in dash["predictions_table"])
    assert dash["primary_brier"] is None  # discovery calls never leak into weekly primary metrics
    assert "AMD" in dash["tracked_tickers"]
    amd_card = next(w for w in dash["watchlist"] if w["ticker"] == "AMD")
    assert amd_card["source"] == "discovery"
    nvda_card = next(w for w in dash["watchlist"] if w["ticker"] == "NVDA")
    assert nvda_card["source"] == "watchlist"
    assert dash["llm_budget"]["live_ready"] is False
    budget_resp = client.get("/api/llm_budget")
    assert budget_resp.status_code == 200
    assert budget_resp.json()["keys"] == []
