"""Tests for the standalone HUD web server: trimmed payloads, caching, ETags and SSE."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from copilot.agents.auditor import audit_memo
from copilot.agents.llm import llm_state_path
from copilot.config import Settings
from copilot.schemas.agents import AgentMemo, EvidencePacket, NumericClaim
from copilot.schemas.financials import AuditReport
from copilot.schemas.paper import CallAttemptRecord, PoolScanRecord
from copilot.schemas.predictions import Direction, Outcome, OutcomeReview, Prediction
from copilot.storage import CopilotStore, ResearchRunRecord
from copilot.ui import data as ui_data
from copilot.ui import web

SESSION = date(2026, 1, 5)
NOW = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
GOLDEN_KEYS = {
    "targets_met",
    "n_cases",
    "statement_pass_rate",
    "numeric_grounding_pass_rate",
    "pit_pass_rate",
}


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


def _run(
    run_id: str,
    model_slug: str,
    created_at: datetime,
    *,
    identity_ok: bool | None = True,
) -> ResearchRunRecord:
    audit_stmt = None
    if identity_ok is not None:
        passed = ["balance_sheet_identity", "cash_flow_identity"] if identity_ok else ["balance_sheet_identity"]
        audit_stmt = AuditReport(passed_checks=passed)
    packet = EvidencePacket(
        ticker="AAA",
        as_of_date=SESSION,
        metrics={"ratio.net_margin": 0.5},
        metric_sources={"ratio.net_margin": "test"},
        audit=audit_stmt,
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
        created_at=created_at,
        audit_passed=audit.passed,
        audit_pass_rate=audit.pass_rate,
        audit_attempts=1,
        model_slug=model_slug,
        cost_usd=None if model_slug == "stub" else 0.01,
        packet=packet,
        memo=memo,
        audit=audit,
    )


def _seed_store(settings: Settings) -> CopilotStore:
    store = CopilotStore(settings.db_path)
    for prediction_id, slug in (("pred-live", "gemini-3.5-flash-lite"), ("pred-stub", "stub")):
        store.save_prediction(_prediction(prediction_id, slug))
        store.save_outcome(_outcome(prediction_id))
        store.save_outcome_review(_review(prediction_id))
    store.save_research_run(_run("run-live-old", "gemini-3.5-flash-lite", NOW - timedelta(minutes=5), identity_ok=True))
    store.save_research_run(_run("run-live-new", "gemini-3.5-flash-lite", NOW, identity_ok=False))
    store.save_research_run(_run("run-stub", "stub", NOW + timedelta(minutes=5), identity_ok=None))
    reports = settings.data_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "golden_eval.json").write_text(
        json.dumps(
            {
                "targets_met": True,
                "n_cases": 3,
                "statement_pass_rate": 1.0,
                "numeric_grounding_pass_rate": 0.9,
                "pit_pass_rate": 0.8,
                "cases": [{"detail": "x" * 1000} for _ in range(30)],
                "log": "x" * 5000,
            }
        ),
        encoding="utf-8",
    )
    return store


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Settings, CopilotStore]:
    settings = Settings(_env_file=None, data_dir=tmp_path, db_path=tmp_path / "copilot.sqlite")
    store = _seed_store(settings)
    monkeypatch.setattr(web, "get_settings", lambda: settings)
    web._invalidate_caches()
    yield settings, store
    web._invalidate_caches()
    ui_data._PRICE_FRAME_CACHE.clear()


def _legacy_runs_payload(runs: list[ResearchRunRecord]) -> list[dict[str, object]]:
    return [
        {
            "run_id": r.run_id,
            "ticker": r.ticker,
            "as_of_session": r.as_of_session.isoformat(),
            "series": r.series or "",
            "status": r.status,
            "audit_passed": r.audit_passed,
            "pass_rate": r.audit.pass_rate,
            "attempts": r.audit_attempts,
            "model": r.model_slug or ("stub" if web._is_stub_run(r) else "unknown"),
            "prediction_id": r.prediction_id or "",
            "warnings": list(r.audit.warnings),
            "created_at": r.created_at.isoformat(timespec="seconds"),
        }
        for r in runs
    ]


# --------------------------------------------------------------------------- #
# Dashboard payload: trimming + legacy parity
# --------------------------------------------------------------------------- #
def test_dashboard_payload_matches_legacy_and_trims_golden_report(env: tuple[Settings, CopilotStore]) -> None:
    settings, _store = env
    client = TestClient(web.create_app())
    raw = ui_data.load_dashboard(settings.db_path, ticker="AAA", settings=settings)

    resp = client.get("/api/dashboard", params={"ticker": "AAA", "ai_only": "1"})
    assert resp.status_code == 200
    payload = resp.json()
    ai = ui_data.filter_ai_only(raw, settings=settings)
    assert payload["ai_only"] is True and payload["has_ai_data"] is True
    assert payload["engine_quality"] == ui_data.engine_quality_summary(
        ai.all_runs or ai.runs, ai.predictions, ai.outcomes
    )
    assert payload["runs"] == _legacy_runs_payload(ai.all_runs or ai.runs)
    legacy_latest = ui_data.latest_run(ai, "AAA")
    assert legacy_latest is not None
    assert payload["latest_run"] == web._serialize_run(legacy_latest)
    assert payload["latest_run"]["run_id"] == "run-live-new"
    assert payload["latest_prediction"]["prediction_id"] == "pred-live"
    assert {row["Prediction ID"] for row in payload["predictions_table"]} == {"pred-live"}
    assert payload["scorecards"] == [sc.model_dump(mode="json") for sc in ai.scorecards]
    assert payload["golden_report"] == {
        "targets_met": True,
        "n_cases": 3,
        "statement_pass_rate": 1.0,
        "numeric_grounding_pass_rate": 0.9,
        "pit_pass_rate": 0.8,
    }
    assert set(payload["golden_report"]) == GOLDEN_KEYS

    resp_all = client.get("/api/dashboard", params={"ticker": "AAA", "ai_only": "0"})
    assert resp_all.status_code == 200
    payload_all = resp_all.json()
    assert payload_all["ai_only"] is False
    assert payload_all["engine_quality"] == ui_data.engine_quality_summary(
        raw.all_runs or raw.runs, raw.predictions, raw.outcomes
    )
    assert payload_all["runs"] == _legacy_runs_payload(raw.all_runs or raw.runs)
    legacy_latest_all = ui_data.latest_run(raw, "AAA")
    assert legacy_latest_all is not None
    assert payload_all["latest_run"] == web._serialize_run(legacy_latest_all)
    assert payload_all["latest_run"]["run_id"] == "run-stub"
    assert {row["Prediction ID"] for row in payload_all["predictions_table"]} == {"pred-live", "pred-stub"}


def test_default_ai_only_follows_legacy_rule(
    env: tuple[Settings, CopilotStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(web.create_app())
    # Live predictions exist -> default ai_only is True (same formula the old endpoint used).
    resp = client.get("/api/dashboard", params={"ticker": "AAA"})
    assert resp.json()["ai_only"] is True
    assert {row["Prediction ID"] for row in resp.json()["predictions_table"]} == {"pred-live"}

    # Stub-only database -> default ai_only is False, stub run still visible.
    stub_dir = tmp_path / "stub_only"
    stub_dir.mkdir()
    stub_settings = Settings(_env_file=None, data_dir=stub_dir, db_path=stub_dir / "copilot.sqlite")
    stub_store = CopilotStore(stub_settings.db_path)
    stub_store.save_prediction(_prediction("pred-stub-only", "stub"))
    stub_store.save_research_run(_run("run-stub-only", "stub", NOW, identity_ok=None))
    monkeypatch.setattr(web, "get_settings", lambda: stub_settings)
    web._invalidate_caches()

    resp_stub = client.get("/api/dashboard", params={"ticker": "AAA"})
    payload = resp_stub.json()
    assert payload["ai_only"] is False
    assert payload["has_ai_data"] is False
    assert payload["latest_run"]["run_id"] == "run-stub-only"
    assert [r["run_id"] for r in payload["runs"]] == ["run-stub-only"]


# --------------------------------------------------------------------------- #
# ETag / 304 / gzip / cache invalidation
# --------------------------------------------------------------------------- #
def test_dashboard_etag_304_gzip_and_refresh_on_change(env: tuple[Settings, CopilotStore]) -> None:
    settings, store = env
    client = TestClient(web.create_app())
    first = client.get("/api/dashboard", params={"ticker": "AAA", "ai_only": "0"})
    assert first.status_code == 200
    assert first.headers["content-encoding"] == "gzip"
    assert first.headers["cache-control"] == "no-cache"
    assert first.headers["x-cache"] == "MISS"
    etag = first.headers["etag"]
    version = first.headers["x-data-version"]
    assert etag and version

    second = client.get("/api/dashboard", params={"ticker": "AAA", "ai_only": "0"})
    assert second.status_code == 200 and second.headers["etag"] == etag
    assert second.headers["x-cache"] == "HIT"

    not_modified = client.get(
        "/api/dashboard",
        params={"ticker": "AAA", "ai_only": "0"},
        headers={"If-None-Match": etag},
    )
    assert not_modified.status_code == 304
    assert not_modified.content == b""
    assert not_modified.headers["etag"] == etag

    # Any DB change invalidates the fingerprint-keyed cache and ETag.
    store.save_research_run(_run("run-extra", "gemini-3.5-flash-lite", NOW + timedelta(minutes=30)))
    changed = client.get(
        "/api/dashboard",
        params={"ticker": "AAA", "ai_only": "0"},
        headers={"If-None-Match": etag},
    )
    assert changed.status_code == 200
    assert changed.headers["etag"] != etag
    assert changed.headers["x-data-version"] != version
    assert changed.headers["x-cache"] == "MISS"
    assert changed.json()["runs"][0]["run_id"] == "run-extra"

    # Explicit invalidation (used after in-process writes) drops the warm entries.
    warm = client.get("/api/dashboard", params={"ticker": "AAA", "ai_only": "0"})
    assert warm.headers["x-cache"] == "HIT"
    assert web._BASE_CACHE and web._PAYLOAD_CACHE
    web._invalidate_caches()
    assert not web._BASE_CACHE and not web._PAYLOAD_CACHE
    cold = client.get("/api/dashboard", params={"ticker": "AAA", "ai_only": "0"})
    assert cold.headers["x-cache"] == "MISS" and cold.headers["etag"] == changed.headers["etag"]


# --------------------------------------------------------------------------- #
# /api/paper projection
# --------------------------------------------------------------------------- #
def test_paper_endpoint_trims_scan_ranking_and_call_attempts(env: tuple[Settings, CopilotStore]) -> None:
    _settings, store = env
    ranking = [{"ticker": f"T{i:03d}", "metrics": {"score": i, "detail": "x" * 40}} for i in range(60)]
    store.save_pool_scan(
        PoolScanRecord(
            scan_id="scan-1",
            as_of_session=SESSION,
            pool_name="daily_core",
            pool_size=500,
            call_slots=25,
            screened=60,
            selected=["AAA"],
            ranking=ranking,
            warnings=["note"],
            created_at=NOW,
        )
    )
    for i in range(35):
        store.save_call_attempt(
            CallAttemptRecord(
                attempt_id=f"att-{i:02d}",
                as_of_session=SESSION,
                ticker=f"T{i:02d}",
                series="daily_primary",
                status="recorded",
                audit_passed=True,
                created_at=NOW + timedelta(seconds=i),
            )
        )
    client = TestClient(web.create_app())

    slim = client.get("/api/paper")
    assert slim.status_code == 200
    assert slim.headers["content-encoding"] == "gzip" or len(slim.content) < 1024
    payload = slim.json()
    assert payload["exists"] is True
    assert len(payload["scans"]) == 1
    scan = payload["scans"][0]
    assert "ranking" not in scan
    assert scan["pool_name"] == "daily_core" and scan["selected"] == ["AAA"]
    attempts = payload["call_attempts"]
    assert len(attempts) == 30
    assert attempts[0]["ticker"] == "T05" and attempts[-1]["ticker"] == "T34"

    with_ranking = client.get("/api/paper", params={"include_ranking": "1"}).json()
    assert len(with_ranking["scans"][0]["ranking"]) == len(ranking)
    assert len(with_ranking["call_attempts"]) == 30

    full = client.get("/api/paper", params={"full": "1"}).json()
    assert len(full["call_attempts"]) == 35
    assert len(full["scans"][0]["ranking"]) == len(ranking)

    # Different query flags produce distinct payloads (and ETags).
    etags = {slim.headers["etag"]}
    for params in ({"include_ranking": "1"}, {"full": "1"}):
        resp = client.get("/api/paper", params=params)
        assert resp.headers["etag"] not in etags
        etags.add(resp.headers["etag"])
    warm = client.get("/api/paper")
    assert warm.headers["x-cache"] == "HIT" and warm.headers["etag"] == slim.headers["etag"]


# --------------------------------------------------------------------------- #
# Snapshot loader / summary parity
# --------------------------------------------------------------------------- #
def test_summary_loader_matches_full_run_records(env: tuple[Settings, CopilotStore]) -> None:
    _settings, store = env
    summaries = store.list_research_run_summaries()
    full = store.list_research_runs()
    assert [s["run_id"] for s in summaries] == [r.run_id for r in full]
    assert [s["run_id"] for s in summaries][0] == "run-stub"  # newest first
    for summary, run in zip(summaries, full, strict=True):
        assert summary["ticker"] == run.ticker
        assert summary["as_of_session"] == run.as_of_session.isoformat()
        assert summary["created_at"] == run.created_at.isoformat(timespec="seconds")
        assert summary["audit_passed"] is run.audit.passed
        assert summary["audit"]["passed"] is run.audit.passed
        assert summary["audit"]["pass_rate"] == run.audit.pass_rate
        assert summary["audit"]["missing_citations"] is run.audit.missing_citations
        assert summary["audit"]["invalid_citations"] is bool(run.audit.invalid_citations)
        assert summary["audit"]["metadata_ok"] is run.audit.metadata_ok
        assert summary["audit"]["warnings"] == list(run.audit.warnings)
        assert summary["is_stub"] is web._is_stub_run(run)
        expected_identities = run.packet.audit.identities_passed if run.packet.audit is not None else None
        assert summary["identities_passed"] is expected_identities
    by_id = {s["run_id"]: s["identities_passed"] for s in summaries}
    assert by_id == {"run-live-old": True, "run-live-new": False, "run-stub": None}

    assert store.get_research_run("run-live-new") == next(r for r in full if r.run_id == "run-live-new")
    assert store.get_research_run("missing-run") is None


def test_snapshot_loader_and_engine_quality_parity(env: tuple[Settings, CopilotStore]) -> None:
    settings, _store = env
    raw = ui_data.load_dashboard(settings.db_path, settings=settings)
    snap = ui_data.load_dashboard_snapshot(settings.db_path, settings=settings)
    assert snap.exists is True
    assert snap.run_summaries
    assert ui_data.runs_payload(snap.run_summaries) == _legacy_runs_payload(raw.all_runs or raw.runs)
    assert ui_data.engine_quality_from_summaries(snap.run_summaries, snap.predictions, snap.outcomes) == (
        ui_data.engine_quality_summary(raw.all_runs or raw.runs, raw.predictions, raw.outcomes)
    )
    assert ui_data.snapshot_scorecards(snap) == raw.scorecards

    ai = ui_data.ai_snapshot(snap)
    legacy_ai = ui_data.filter_ai_only(raw, settings=settings)
    assert ui_data.runs_payload(ai.run_summaries) == _legacy_runs_payload(legacy_ai.all_runs or legacy_ai.runs)
    assert ui_data.engine_quality_from_summaries(ai.run_summaries, ai.predictions, ai.outcomes) == (
        ui_data.engine_quality_summary(legacy_ai.all_runs or legacy_ai.runs, legacy_ai.predictions, legacy_ai.outcomes)
    )
    assert ui_data.snapshot_scorecards(ai) == legacy_ai.scorecards
    assert [p.prediction_id for p in ai.predictions] == [p.prediction_id for p in legacy_ai.predictions]
    assert [o.prediction_id for o in ai.outcomes] == [o.prediction_id for o in legacy_ai.outcomes]
    assert ai.outcome_reviews == legacy_ai.outcome_reviews


# --------------------------------------------------------------------------- #
# Price-frame cache
# --------------------------------------------------------------------------- #
def test_price_frame_cache_reuses_parse_and_prefers_newer_source(env: tuple[Settings, CopilotStore]) -> None:
    settings, _store = env
    fixture = settings.fixtures_dir / "prices" / "AAA.csv"
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-02,10,10,10,10,100\n"
        "2026-01-05,11,11,11,11,100\n",
        encoding="utf-8",
    )
    ui_data._PRICE_FRAME_CACHE.clear()

    frame, source = ui_data.price_frame("AAA", settings)
    assert frame is not None and source == "fixture"
    assert len(frame) == 2 and float(frame["close"].iloc[-1]) == 11.0
    cached_frame, cached_source = ui_data.price_frame("AAA", settings)
    assert cached_frame is frame and cached_source == "fixture"  # parsed once per (path, mtime, size)

    cache_csv = settings.cache_dir / "prices" / "AAA.csv"
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    cache_csv.write_text(
        "date,open,high,low,close,volume\n"
        "2026-01-02,10,10,10,10,100\n"
        "2026-01-05,11,11,11,11,100\n"
        "2026-01-06,12,12,12,12,100\n",
        encoding="utf-8",
    )
    newer, source = ui_data.price_frame("AAA", settings)
    assert newer is not None and source == "cache"
    assert newer is not frame and str(newer.index[-1].date()) == "2026-01-06"

    series = ui_data.price_series("AAA", settings, max_bars=2)
    assert series["ticker"] == "AAA" and series["source"] == "cache"
    assert series["sessions"] == ["2026-01-05", "2026-01-06"]
    assert series["closes"] == [11.0, 12.0]
    momentum = ui_data._momentum_prices(["AAA", "MISSING"], settings)
    assert momentum is not None and set(momentum) == {"AAA"}
    missing = ui_data.price_series("MISSING", settings)
    assert missing == {"ticker": "MISSING", "sessions": [], "closes": [], "source": "unavailable"}


# --------------------------------------------------------------------------- #
# SSE + misc routes
# --------------------------------------------------------------------------- #
def test_sse_stream_emits_hello_then_data_and_budget(
    env: tuple[Settings, CopilotStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, store = env
    monkeypatch.setattr(web, "_SSE_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(web, "_SSE_HEARTBEAT_INTERVAL", 60.0)

    class _FakeRequest:
        async def is_disconnected(self) -> bool:
            return False

    async def scenario() -> None:
        gen = web._event_stream(_FakeRequest(), settings)
        hello = await asyncio.wait_for(gen.__anext__(), 2)
        assert hello.startswith("event: hello\ndata: ")
        hello_data = json.loads(hello.split("data: ", 1)[1])
        assert hello_data["version"]

        store.save_research_run(_run("run-sse", "gemini-3.5-flash-lite", NOW + timedelta(minutes=20)))
        data_event = await asyncio.wait_for(gen.__anext__(), 2)
        assert data_event.startswith("event: data\ndata: ")
        data_payload = json.loads(data_event.split("data: ", 1)[1])
        assert data_payload["version"] != hello_data["version"]

        state_path = llm_state_path(settings)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text('{"version": 1, "provider": "google", "keys": []}', encoding="utf-8")
        budget_event = await asyncio.wait_for(gen.__anext__(), 2)
        assert budget_event.startswith("event: budget\ndata: ")
        budget_payload = json.loads(budget_event.split("data: ", 1)[1])
        assert "budget" in budget_payload and budget_payload["version"]
        await gen.aclose()

    asyncio.run(scenario())


def test_discovery_history_and_llm_budget_routes(env: tuple[Settings, CopilotStore]) -> None:
    _settings, _store = env
    client = TestClient(web.create_app())
    resp = client.get("/api/discovery_history", params={"ai_only": "1"})
    assert resp.status_code == 200
    assert resp.json() == {"ideas": []}
    assert resp.headers["cache-control"] == "no-cache"
    assert resp.headers["x-data-version"]
    etag = resp.headers["etag"]
    again = client.get("/api/discovery_history", params={"ai_only": "1"}, headers={"If-None-Match": etag})
    assert again.status_code == 304 and again.content == b""
    other = client.get("/api/discovery_history", params={"ai_only": "0"})
    assert other.status_code == 200 and other.headers["etag"] != etag
    assert other.headers["x-cache"] == "HIT"

    budget = client.get("/api/llm_budget")
    assert budget.status_code == 200
    assert budget.headers["cache-control"] == "no-store"
    assert "providers" in budget.json() or "budget" in budget.json() or isinstance(budget.json(), dict)


def test_index_favicon_and_events_route(env: tuple[Settings, CopilotStore]) -> None:
    client = TestClient(web.create_app())
    fav = client.get("/favicon.ico")
    assert fav.status_code == 204
    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    assert index.headers["cache-control"] == "no-cache"
    assert "/api/events" in {getattr(route, "path", "") for route in web.app.routes}

    class _FakeRequest:
        async def is_disconnected(self) -> bool:
            return False

    async def scenario() -> None:
        resp = await web.api_events(_FakeRequest())
        assert resp.media_type == "text/event-stream"
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"
        await resp.body_iterator.aclose()

    asyncio.run(scenario())
