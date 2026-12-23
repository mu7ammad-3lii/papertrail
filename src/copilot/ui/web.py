"""Standalone HUD-V4.2 web server (Starlette + Uvicorn, zero Streamlit chrome).

Run from the repository root (WSL)::

    python -m copilot.ui.web --port 8502

Serves the custom HTML/CSS/SVG HUD at ``/`` and exposes read/action JSON
endpoints backed directly by :class:`~copilot.storage.CopilotStore` and the
deterministic Python engines.

Performance notes
-----------------
* Research runs are listed from the slim SQLite summary columns; the full
  ``packet_json``/``memo_json`` payload is hydrated only for the selected ticker's
  latest run.
* Wire payloads omit data the HUD never reads (golden-report case log, paper scan
  ``ranking`` arrays) and are gzip-compressed with ETag revalidation.
* A fingerprint-versioned in-memory cache (DB + reports + key-pool + price cache)
  serves warm responses in microseconds; ``GET /api/events`` pushes a Server-Sent
  Event whenever those fingerprints change.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from copilot.agents.explorer import run_discovery
from copilot.agents.llm import LLMClient, llm_budget_status, llm_state_path
from copilot.config import DEFAULT_WATCHLIST, Settings, get_settings
from copilot.engines.screener import FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE, UNTRACKED_DISCOVERY_UNIVERSE
from copilot.engines.valuation import capital_metrics, discounted_cash_flow
from copilot.ingest.market_data import CSVProvider, YFinanceProvider
from copilot.predict.contract import DISCOVERY_SERIES, PRIMARY_SERIES
from copilot.predict.discovery import (
    discovery_excluded_tickers,
    persist_discovery_scan,
    tracked_tickers,
)
from copilot.predict.memory import build_memory_digest
from copilot.predict.runner import default_providers, run_weekly
from copilot.storage import CopilotStore, ResearchRunRecord
from copilot.ui import data as ui_data

STATIC_DIR = Path(__file__).parent / "static"

#: Polling cadence for the shared SSE watcher and keepalive heartbeat.
_SSE_POLL_INTERVAL = 1.0
_SSE_HEARTBEAT_INTERVAL = 15.0

#: Small lazy TTL-free caches (all keyed by file fingerprints, so correctness never
#: depends on them: a stale entry is simply unreachable after any watched file changes).
_CACHE_LOCK = threading.RLock()
_BASE_CACHE_MAX = 4
_PAYLOAD_CACHE_MAX = 64
_PAPER_CACHE_MAX = 8
_BUDGET_CACHE_MAX = 4
_BASE_CACHE: OrderedDict[tuple[Any, ...], _BaseSnapshot] = OrderedDict()
_PAYLOAD_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_PAPER_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_BUDGET_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def _lru_get(cache: OrderedDict[Any, Any], key: Any) -> Any:
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
    return value


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, maxsize: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > maxsize:
        cache.popitem(last=False)


def _invalidate_caches() -> None:
    """Drop snapshot/payload caches after an in-process write (fingerprints also change)."""
    with _CACHE_LOCK:
        _BASE_CACHE.clear()
        _PAYLOAD_CACHE.clear()
        _PAPER_CACHE.clear()
        _BUDGET_CACHE.clear()


# --------------------------------------------------------------------------- #
# Run serialization
# --------------------------------------------------------------------------- #
def _is_stub_run(run: ResearchRunRecord) -> bool:
    return run.model_slug == "stub" or bool((run.memo.model_meta or {}).get("stub"))


def _serialize_run(run: ResearchRunRecord) -> dict[str, Any]:
    packet = run.packet
    stmt = packet.statement
    audit_stmt = packet.audit
    metrics = packet.metrics
    return {
        "run_id": run.run_id,
        "ticker": run.ticker,
        "as_of_session": run.as_of_session.isoformat(),
        "series": run.series,
        "status": run.status,
        "created_at": run.created_at.isoformat(),
        "audit_passed": run.audit_passed,
        "audit_pass_rate": run.audit.pass_rate,
        "audit_attempts": run.audit_attempts,
        "n_supported": run.audit.n_supported,
        "total_checked": run.audit.total_checked,
        "citation_ok": not run.audit.missing_citations and not run.audit.invalid_citations,
        "metadata_ok": run.audit.metadata_ok,
        "model_slug": run.model_slug or ("stub" if _is_stub_run(run) else "unknown"),
        "prediction_id": run.prediction_id,
        "is_stub": _is_stub_run(run),
        "memo": {
            "thesis_summary": run.memo.thesis_summary,
            "bull_case": list(run.memo.bull_case),
            "bear_case": list(run.memo.bear_case),
            "conflicts": list(run.memo.conflicts),
            "risk_limits": list(run.memo.risk_limits),
            "citations": list(run.memo.citations),
            "directional_view": run.memo.directional_view.value if run.memo.directional_view else None,
            "view_confidence": run.memo.view_confidence,
            "claims": [
                {
                    "metric_id": c.metric_id or "",
                    "claimed_value": c.claimed_value,
                    "unit": c.unit or "",
                    "supported": c.supported,
                    "matched_metric_id": c.matched_metric_id or "",
                    "note": c.note or "",
                }
                for c in run.memo.claims
            ],
        },
        "audit_flags": ui_data.audit_flags(run),
        "telemetry": {
            "accounting_identities_passed": bool(audit_stmt.identities_passed) if audit_stmt else None,
            "balance_sheet_ok": ("balance_sheet_identity" in audit_stmt.passed_checks) if audit_stmt else None,
            "cash_flow_ok": ("cash_flow_identity" in audit_stmt.passed_checks) if audit_stmt else None,
            "free_cash_flow": stmt.free_cash_flow if stmt else None,
            "revenue": stmt.revenue if stmt else None,
            "gross_margin": metrics.get("ratio.gross_margin"),
            "operating_margin": metrics.get("ratio.operating_margin"),
            "net_margin": metrics.get("ratio.net_margin"),
            "roe": metrics.get("ratio.roe"),
            "revenue_growth_yoy": metrics.get("trend.revenue_growth_yoy"),
            "annualized_vol": metrics.get("risk.annualized_vol"),
            "max_drawdown": metrics.get("risk.max_drawdown"),
            "atr_14": metrics.get("risk.atr_14"),
            "beta": metrics.get("risk.beta"),
            "var_95_param": metrics.get("risk.var_95_param"),
            "recommended_shares": metrics.get("risk.recommended_shares"),
            "position_value": metrics.get("risk.position_value"),
            "stop_1_5x": metrics.get("risk.stop_1_5x"),
            "period_end": stmt.period_end.isoformat() if stmt else None,
            "filed_date": stmt.filed_date.isoformat() if stmt else None,
            "accession_no": stmt.accession_no if stmt else None,
        },
        "worker_states": {
            w: bool((run.worker_analyses or {}).get(w))
            for w in ("fundamental", "technical", "news", "risk")
        },
        "risk_rows": ui_data.risk_rows(packet),
        "technical_rows": ui_data.technical_rows(packet),
        "fundamental_rows": ui_data.fundamental_rows(packet),
        "news_count": len(packet.news),
        "metric_count": len(packet.metrics),
        "warnings": list(packet.warnings),
        "dcf_inputs": {
            "starting_fcf": stmt.free_cash_flow if stmt else None,
            "has_statement": stmt is not None,
        },
    }


def _load_price_series(ticker: str, settings: Settings, *, max_bars: int = 45) -> dict[str, Any]:
    """Load recent adjusted closes from the shared cached price frames."""
    return ui_data.price_series(ticker, settings, max_bars=max_bars)


def _golden_report(settings: Settings) -> dict[str, Any] | None:
    report_path = settings.data_dir / "reports" / "golden_eval.json"
    if not report_path.is_file():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _golden_summary(settings: Settings) -> dict[str, Any] | None:
    """Only the five scalars the HUD renders (the full report is 60 KB of unused cases/logs)."""
    report = _golden_report(settings)
    if not isinstance(report, dict):
        return None
    return {
        "targets_met": report.get("targets_met"),
        "n_cases": report.get("n_cases"),
        "statement_pass_rate": report.get("statement_pass_rate"),
        "numeric_grounding_pass_rate": report.get("numeric_grounding_pass_rate"),
        "pit_pass_rate": report.get("pit_pass_rate"),
    }


# --------------------------------------------------------------------------- #
# File fingerprints (stale-cache detection + SSE change detection)
# --------------------------------------------------------------------------- #
def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _dir_sig(path: Path) -> tuple[int, int, int] | None:
    """Directory signature: entry count + newest mtime + largest size (flat dirs)."""
    try:
        children = list(path.iterdir())
    except OSError:
        return None
    count = 0
    newest = 0
    largest = 0
    for child in children:
        try:
            st = child.stat()
        except OSError:
            continue
        count += 1
        newest = max(newest, st.st_mtime_ns)
        largest = max(largest, st.st_size)
    return (count, newest, largest)


def _raw_fingerprints(settings: Settings, db_path: str | None = None) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    chosen_db = Path(db_path or settings.db_path)
    db_str = str(chosen_db)
    data = (
        _stat_sig(chosen_db),
        _stat_sig(Path(db_str + "-journal")),
        _stat_sig(Path(db_str + "-wal")),
        _stat_sig(Path(db_str + "-shm")),
        _dir_sig(settings.data_dir / "reports"),
        _stat_sig(settings.data_dir / "reports" / "golden_eval.json"),
        _dir_sig(settings.fixtures_dir / "prices"),
        _dir_sig(settings.cache_dir / "prices"),
    )
    budget = (
        _stat_sig(llm_state_path(settings)),
        _stat_sig(settings.data_dir / "logs" / "llm_calls.jsonl"),
    )
    return data, budget


def _fingerprint_version(data_fp: tuple[Any, ...], budget_fp: tuple[Any, ...]) -> str:
    digest = hashlib.sha1(f"{data_fp!r}:{budget_fp!r}".encode()).hexdigest()
    return digest[:16]


@dataclass
class _Fingerprints:
    data: tuple[Any, ...]
    budget: tuple[Any, ...]
    version: str


def _fingerprints(settings: Settings, db_path: str | None = None) -> _Fingerprints:
    data_fp, budget_fp = _raw_fingerprints(settings, db_path)
    return _Fingerprints(data=data_fp, budget=budget_fp, version=_fingerprint_version(data_fp, budget_fp))


def _budget_keys_sig(settings: Settings) -> str:
    return hashlib.sha1("|".join(settings.active_llm_keys).encode("utf-8")).hexdigest()[:12]


def _budget_settings_sig(settings: Settings) -> tuple[Any, ...]:
    return (
        settings.active_llm_provider,
        settings.llm_stub_mode,
        settings.has_llm_key,
        _budget_keys_sig(settings),
        settings.gemini_model_cheap,
        settings.openrouter_model_cheap,
        settings.llm_rpm_limit,
        settings.llm_tpm_limit,
        settings.llm_rpd_limit,
    )


def _payload_settings_sig(settings: Settings) -> tuple[Any, ...]:
    return (
        settings.active_llm_provider,
        settings.llm_stub_mode,
        settings.has_llm_key,
        _budget_keys_sig(settings),
        settings.account_equity,
        settings.risk_per_trade,
        settings.max_position_pct,
        settings.gemini_model_cheap,
        settings.openrouter_model_cheap,
    )


# --------------------------------------------------------------------------- #
# Versioned snapshot + payload cache
# --------------------------------------------------------------------------- #
@dataclass
class _BaseSnapshot:
    """DB-derived dashboard ingredients for one data fingerprint (ticker-independent)."""

    db_path: str
    snapshot: ui_data.DashboardSnapshot
    store: CopilotStore | None
    default_ai_only: bool
    has_ai_data: bool
    summaries_all: list[dict[str, Any]]
    summaries_ai: list[dict[str, Any]]
    predictions_all: list[Any]
    predictions_ai: list[Any]
    scorecards_json_all: list[dict[str, Any]]
    scorecards_json_ai: list[dict[str, Any]]
    runs_all: list[dict[str, Any]]
    runs_ai: list[dict[str, Any]]
    eq_all: dict[str, Any]
    eq_ai: dict[str, Any]
    pred_table_all: list[dict[str, Any]]
    pred_table_ai: list[dict[str, Any]]
    tracked: list[str]
    golden_summary: dict[str, Any] | None
    discovery_history_all: list[dict[str, Any]]
    discovery_history_ai: list[dict[str, Any]]
    memory_cache: dict[tuple[str, str], dict[str, Any] | None] = field(default_factory=dict)
    latest_run_cache: dict[tuple[str, bool], ResearchRunRecord | None] = field(default_factory=dict)
    serialized_run_cache: dict[tuple[str, bool], dict[str, Any] | None] = field(default_factory=dict)
    watchlist_cache: dict[bool, list[dict[str, Any]]] = field(default_factory=dict)


def _base_key(resolved_db: str, settings: Settings, data_fp: tuple[Any, ...]) -> tuple[Any, ...]:
    return (
        resolved_db,
        data_fp,
        str(settings.data_dir),
        str(settings.fixtures_dir),
        str(settings.cache_dir),
    )


def _build_base(resolved_db: str, settings: Settings) -> _BaseSnapshot:
    snap = ui_data.load_dashboard_snapshot(resolved_db, settings=settings)
    store = CopilotStore(Path(resolved_db)) if snap.exists else None
    ai = ui_data.ai_snapshot(snap)
    summaries_all = snap.run_summaries
    summaries_ai = ai.run_summaries
    default_ai_only = any(p.model_slug and p.model_slug != "stub" for p in snap.predictions)
    has_ai_data = default_ai_only or any(not s.get("is_stub") for s in summaries_all)
    disc_all: list[dict[str, Any]] = []
    disc_ai: list[dict[str, Any]] = []
    if store is not None:
        idea_rows = store.list_discovery_ideas(limit=100)
        disc_all = [r.model_dump(mode="json") for r in idea_rows]
        disc_ai = [r.model_dump(mode="json") for r in idea_rows if r.model_slug and r.model_slug != "stub"]
    return _BaseSnapshot(
        db_path=resolved_db,
        snapshot=snap,
        store=store,
        default_ai_only=default_ai_only,
        has_ai_data=has_ai_data,
        summaries_all=summaries_all,
        summaries_ai=summaries_ai,
        predictions_all=snap.predictions,
        predictions_ai=ai.predictions,
        scorecards_json_all=[sc.model_dump(mode="json") for sc in ui_data.snapshot_scorecards(snap)],
        scorecards_json_ai=[sc.model_dump(mode="json") for sc in ui_data.snapshot_scorecards(ai)],
        runs_all=ui_data.runs_payload(summaries_all),
        runs_ai=ui_data.runs_payload(summaries_ai),
        eq_all=ui_data.engine_quality_from_summaries(summaries_all, snap.predictions, snap.outcomes),
        eq_ai=ui_data.engine_quality_from_summaries(summaries_ai, ai.predictions, ai.outcomes),
        pred_table_all=ui_data.prediction_table_payload(snap.predictions, snap.outcomes),
        pred_table_ai=ui_data.prediction_table_payload(ai.predictions, ai.outcomes),
        tracked=list(tracked_tickers(store)) if store is not None else list(DEFAULT_WATCHLIST),
        golden_summary=_golden_summary(settings),
        discovery_history_all=disc_all,
        discovery_history_ai=disc_ai,
    )


def _get_base_locked(resolved_db: str, settings: Settings, data_fp: tuple[Any, ...]) -> _BaseSnapshot:
    key = _base_key(resolved_db, settings, data_fp)
    base = _lru_get(_BASE_CACHE, key)
    if base is None:
        base = _build_base(resolved_db, settings)
        _lru_put(_BASE_CACHE, key, base, _BASE_CACHE_MAX)
    return base


def _base_for_request(settings: Settings, db_path: str | None = None) -> _BaseSnapshot:
    resolved = db_path or str(settings.db_path)
    fp = _fingerprints(settings, resolved)
    with _CACHE_LOCK:
        return _get_base_locked(resolved, settings, fp.data)


def _base_latest_run(base: _BaseSnapshot, ticker: str, ai_only: bool) -> ResearchRunRecord | None:
    key = (ticker.upper(), ai_only)
    if key not in base.latest_run_cache:
        record: ResearchRunRecord | None = None
        if base.store is not None:
            summaries = base.summaries_ai if ai_only else base.summaries_all
            run_id = next((s["run_id"] for s in summaries if s["ticker"] == ticker.upper()), None)
            if run_id:
                record = base.store.get_research_run(run_id)
        base.latest_run_cache[key] = record
    return base.latest_run_cache[key]


def _base_serialized_run(base: _BaseSnapshot, ticker: str, ai_only: bool) -> dict[str, Any] | None:
    key = (ticker.upper(), ai_only)
    if key not in base.serialized_run_cache:
        record = _base_latest_run(base, ticker, ai_only)
        base.serialized_run_cache[key] = _serialize_run(record) if record is not None else None
    return base.serialized_run_cache[key]


def _base_memory(base: _BaseSnapshot, ticker: str) -> dict[str, Any] | None:
    today = date.today()
    key = (ticker.upper(), today.isoformat())
    if key not in base.memory_cache:
        if base.store is None:
            base.memory_cache[key] = None
        else:
            base.memory_cache[key] = build_memory_digest(
                base.store,
                ticker=ticker.upper(),
                series=PRIMARY_SERIES,
                as_of_session=today,
            )
    return base.memory_cache[key]


def _base_watchlist(base: _BaseSnapshot, ai_only: bool, settings: Settings) -> list[dict[str, Any]]:
    cached = base.watchlist_cache.get(ai_only)
    if cached is not None:
        return cached
    preds = base.predictions_ai if ai_only else base.predictions_all
    base_watchlist = {t.upper() for t in DEFAULT_WATCHLIST}
    watchlist_items: list[dict[str, Any]] = []
    for sym in base.tracked:
        sym_preds = [p for p in preds if p.ticker == sym and p.series == "weekly_primary"]
        latest_p = max(sym_preds, key=lambda p: (p.as_of_session, p.created_at)) if sym_preds else None
        series = _load_price_series(sym, settings, max_bars=22)
        closes = series["closes"]
        last_close = closes[-1] if closes else None
        prev_close = closes[-2] if len(closes) >= 2 else last_close
        day_delta = ((last_close / prev_close) - 1.0) if (last_close and prev_close) else 0.0
        watchlist_items.append(
            {
                "ticker": sym,
                "source": "watchlist" if sym in base_watchlist else "discovery",
                "last_close": last_close,
                "day_delta": round(day_delta, 4),
                "spark": closes[-16:],
                "direction": latest_p.direction.value if latest_p else None,
                "confidence": round(latest_p.confidence, 2) if latest_p else None,
                "deadband": latest_p.deadband if latest_p else None,
                "as_of_session": latest_p.as_of_session.isoformat() if latest_p else None,
            }
        )
    base.watchlist_cache[ai_only] = watchlist_items
    return watchlist_items


def _budget_for_request(settings: Settings, budget_fp: tuple[Any, ...]) -> tuple[dict[str, Any], bool]:
    key = (budget_fp, _budget_settings_sig(settings))
    cached = _lru_get(_BUDGET_CACHE, key)
    if cached is not None:
        return cached, True
    payload = llm_budget_status(settings)
    _lru_put(_BUDGET_CACHE, key, payload, _BUDGET_CACHE_MAX)
    return payload, False


def _build_payload_from_base(
    base: _BaseSnapshot,
    ticker: str,
    *,
    ai_only: bool,
    settings: Settings,
    budget: dict[str, Any],
) -> dict[str, Any]:
    ticker = ticker.upper()
    preds = base.predictions_ai if ai_only else base.predictions_all
    scores = base.scorecards_json_ai if ai_only else base.scorecards_json_all
    runs = base.runs_ai if ai_only else base.runs_all
    eq = base.eq_ai if ai_only else base.eq_all
    predictions_table = base.pred_table_ai if ai_only else base.pred_table_all

    provider = settings.active_llm_provider
    has_key = settings.has_llm_key
    provider_model = settings.gemini_model_cheap if provider == "google" else settings.openrouter_model_cheap
    provider_name = "Google AI Studio" if provider == "google" else "OpenRouter"

    # Latest prediction for the selected ticker.
    ticker_preds = [p for p in preds if p.ticker == ticker and p.series == "weekly_primary"]
    latest_pred = max(ticker_preds, key=lambda p: (p.as_of_session, p.created_at)) if ticker_preds else None
    pred_dict = None
    if latest_pred is not None:
        pred_dict = {
            "prediction_id": latest_pred.prediction_id,
            "ticker": latest_pred.ticker,
            "as_of_session": latest_pred.as_of_session.isoformat(),
            "as_of_utc": latest_pred.as_of_utc.isoformat(),
            "series": latest_pred.series,
            "direction": latest_pred.direction.value,
            "confidence": latest_pred.confidence,
            "deadband": latest_pred.deadband,
            "horizon_primary_days": latest_pred.horizon_primary_days,
            "rationale": latest_pred.rationale,
            "model_slug": latest_pred.model_slug or "unknown",
        }

    primary_sc = next(
        (sc for sc in scores if sc.get("series") == "weekly_primary" and sc.get("horizon_days") == 5),
        None,
    )
    return {
        "ticker": ticker,
        "db_path": base.db_path,
        "ai_only": ai_only,
        "has_ai_data": base.has_ai_data,
        "system": {
            "provider": provider_name,
            "model": provider_model,
            "live_ready": bool(has_key and not settings.llm_stub_mode),
            "account_equity": settings.account_equity,
            "risk_per_trade": settings.risk_per_trade,
            "max_position_pct": settings.max_position_pct,
        },
        "llm_budget": budget,
        "discovery_universe": {
            "live": len(UNTRACKED_DISCOVERY_UNIVERSE),
            "fixture": len(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE),
        },
        "watchlist": _base_watchlist(base, ai_only, settings),
        "tracked_tickers": list(base.tracked),
        "latest_prediction": pred_dict,
        "latest_run": _base_serialized_run(base, ticker, ai_only),
        "prices": _load_price_series(ticker, settings, max_bars=45),
        "engine_quality": eq,
        "primary_brier": primary_sc.get("brier") if primary_sc else None,
        "predictions_table": predictions_table,
        "scorecards": scores,
        "memory": _base_memory(base, ticker),
        "golden_report": base.golden_summary,
        "runs": runs,
    }


def _dashboard_request(
    ticker: str,
    ai_only_raw: str | None,
    db_path: str | None,
    settings: Settings,
) -> tuple[dict[str, Any], str, bool]:
    """Return ``(payload, version, cache_hit)`` for one dashboard request."""
    resolved_db = db_path or str(settings.db_path)
    fp = _fingerprints(settings, resolved_db)
    base_key = _base_key(resolved_db, settings, fp.data)
    with _CACHE_LOCK:
        base = _lru_get(_BASE_CACHE, base_key)
        if base is None:
            base = _build_base(resolved_db, settings)
            _lru_put(_BASE_CACHE, base_key, base, _BASE_CACHE_MAX)
        if ai_only_raw is None:
            ai_only = base.default_ai_only
        else:
            ai_only = ai_only_raw.lower() in {"1", "true", "yes"}
        budget, _ = _budget_for_request(settings, fp.budget)
        payload_key = (
            base_key,
            fp.version,
            ticker.upper(),
            ai_only,
            date.today().isoformat(),
            _payload_settings_sig(settings),
        )
        cached = _lru_get(_PAYLOAD_CACHE, payload_key)
        if cached is not None:
            return cached, fp.version, True
        payload = _build_payload_from_base(base, ticker, ai_only=ai_only, settings=settings, budget=budget)
        _lru_put(_PAYLOAD_CACHE, payload_key, payload, _PAYLOAD_CACHE_MAX)
        return payload, fp.version, False


def _build_dashboard_payload(
    ticker: str,
    *,
    ai_only: bool,
    db_path: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    payload, _version, _hit = _dashboard_request(
        ticker, "1" if ai_only else "0", db_path, settings
    )
    return payload


def _dashboard_payload_for_request(
    ticker: str,
    ai_only_raw: str | None,
    db_path: str | None,
    settings: Settings,
) -> dict[str, Any]:
    payload, _version, _hit = _dashboard_request(ticker, ai_only_raw, db_path, settings)
    return payload


# --------------------------------------------------------------------------- #
# HTTP response helpers (ETag + gzip)
# --------------------------------------------------------------------------- #
def _etag(*parts: Any) -> str:
    digest = hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()[:24]
    return f'"{digest}"'


def _etag_matches(request: Request, etag: str) -> bool:
    header = request.headers.get("if-none-match")
    if not header:
        return False
    candidates = [part.strip() for part in header.split(",")]
    if "*" in candidates:
        return True
    bare = etag.removeprefix("W/").strip('"')
    for candidate in candidates:
        if candidate.removeprefix("W/").strip('"') == bare:
            return True
    return False


def _conditional_json(
    request: Request,
    payload: Any,
    *,
    etag: str,
    version: str,
    hit: bool | None = None,
) -> Response:
    headers: dict[str, str] = {
        "ETag": etag,
        "Cache-Control": "no-cache",
        "X-Data-Version": version,
    }
    if hit is not None:
        headers["X-Cache"] = "HIT" if hit else "MISS"
    if _etag_matches(request, etag):
        return Response(status_code=304, headers=headers)
    return JSONResponse(payload, headers=headers)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
async def index(request: Request) -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


async def favicon(request: Request) -> Response:
    return Response(status_code=204)


async def api_dashboard(request: Request) -> Response:
    settings = get_settings()
    ticker = request.query_params.get("ticker", DEFAULT_WATCHLIST[0]).upper()
    ai_only_raw = request.query_params.get("ai_only")
    db_path = request.query_params.get("db")
    payload, version, hit = await run_in_threadpool(
        _dashboard_request, ticker, ai_only_raw, db_path, settings
    )
    etag = _etag(
        "dashboard",
        version,
        ticker,
        payload["ai_only"],
        db_path or "",
        _payload_settings_sig(settings),
    )
    return _conditional_json(request, payload, etag=etag, version=version, hit=hit)


async def api_llm_budget(request: Request) -> JSONResponse:
    settings = get_settings()
    payload = await run_in_threadpool(llm_budget_status, settings)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


def _paper_request(
    settings: Settings,
    db_path: str | None,
    include_ranking: bool,
    full: bool,
) -> tuple[dict[str, Any], str, bool]:
    resolved = db_path or str(settings.db_path)
    fp = _fingerprints(settings, resolved)
    key = (resolved, fp.data, str(settings.data_dir), bool(include_ranking), bool(full))
    with _CACHE_LOCK:
        cached = _lru_get(_PAPER_CACHE, key)
        if cached is not None:
            return cached, fp.version, True
        raw = ui_data.load_paper_data(resolved, settings=settings)
        if full:
            payload = raw
        else:
            payload = dict(raw)
            scans = raw.get("scans", [])
            if include_ranking:
                payload["scans"] = list(scans)
            else:
                # Pool-scan ``ranking`` holds every screened name's full metrics dict
                # (~168 KB for one scan); the HUD renders only the summary columns.
                payload["scans"] = [
                    {k: v for k, v in scan.items() if k != "ranking"} for scan in scans
                ]
            payload["call_attempts"] = list(raw.get("call_attempts", []))[-30:]
        _lru_put(_PAPER_CACHE, key, payload, _PAPER_CACHE_MAX)
        return payload, fp.version, False


REPORT_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(?:md|json|pdf)$")


async def api_paper(request: Request) -> Response:
    settings = get_settings()
    db_path = request.query_params.get("db")
    full = request.query_params.get("full", "0").lower() in {"1", "true", "yes"}
    include_ranking = request.query_params.get("include_ranking", "0").lower() in {"1", "true", "yes"}
    payload, version, hit = await run_in_threadpool(
        _paper_request, settings, db_path, include_ranking, full
    )
    etag = _etag("paper", version, full, include_ranking, db_path or "")
    return _conditional_json(request, payload, etag=etag, version=version, hit=hit)


async def api_report(request: Request) -> Response:
    """Serve one deterministic report file from the configured reports directory."""
    name = request.query_params.get("name", "")
    if not REPORT_NAME_RE.match(name) or ".." in name:
        return JSONResponse({"error": "invalid report name"}, status_code=400)
    settings = get_settings()
    path = (settings.data_dir / "reports" / name).resolve()
    root = (settings.data_dir / "reports").resolve()
    if path.parent != root or not path.is_file():
        return JSONResponse({"error": "report not found"}, status_code=404)
    media = {
        ".md": "text/markdown; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".pdf": "application/pdf",
    }[path.suffix.lower()]
    return FileResponse(path, media_type=media, filename=name)


def _dcf_response(body: dict[str, Any], settings: Settings) -> JSONResponse:
    ticker = str(body.get("ticker", DEFAULT_WATCHLIST[0])).upper()
    growth = float(body.get("growth_rate", 0.08))
    discount = float(body.get("discount_rate", 0.10))
    terminal = float(body.get("terminal_growth_rate", 0.02))
    tax = float(body.get("tax_rate", 0.21))
    rf = float(body.get("risk_free_rate", 0.04))
    erp = float(body.get("equity_risk_premium", 0.05))
    debt_cost = float(body.get("pre_tax_cost_of_debt", 0.05))

    base = _base_for_request(settings)
    with _CACHE_LOCK:
        run = _base_latest_run(base, ticker, False)
    if run is None or run.packet.statement is None:
        return JSONResponse({"error": "No filed statement available for this ticker."}, status_code=400)
    stmt = run.packet.statement
    raw_beta = run.packet.metrics.get("risk.beta")
    beta = float(raw_beta) if isinstance(raw_beta, (int, float)) and not isinstance(raw_beta, bool) else None
    cap = capital_metrics(
        stmt,
        run.packet.prior_statement,
        tax_rate=tax,
        risk_free_rate=rf,
        equity_risk_premium=erp,
        pre_tax_cost_of_debt=debt_cost,
        beta=beta,
    )
    fcf = stmt.free_cash_flow
    if fcf is None or fcf <= 0:
        return JSONResponse({"error": "No positive free cash flow available for DCF."}, status_code=400)
    try:
        dcf = discounted_cash_flow(fcf, growth_rate=growth, discount_rate=discount, terminal_growth_rate=terminal)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    g_vals = sorted({round(max(-0.10, growth - 0.05), 4), round(growth, 4), round(min(0.25, growth + 0.05), 4)})
    d_vals = sorted({round(max(0.05, terminal + 0.01, discount - 0.02), 4), round(discount, 4), round(min(0.20, discount + 0.02), 4)})
    matrix = []
    for g in g_vals:
        row: dict[str, Any] = {"growth": g, "values": {}}
        for d in d_vals:
            res = discounted_cash_flow(fcf, growth_rate=g, discount_rate=d, terminal_growth_rate=terminal)
            row["values"][str(d)] = res.enterprise_value
        matrix.append(row)

    return JSONResponse(
        {
            "ticker": ticker,
            "starting_fcf": fcf,
            "period_end": stmt.period_end.isoformat(),
            "filed_date": stmt.filed_date.isoformat(),
            "accession_no": stmt.accession_no,
            "enterprise_value": dcf.enterprise_value,
            "pv_explicit": dcf.present_value_explicit,
            "pv_terminal": dcf.present_value_terminal,
            "roic": cap.roic,
            "cost_of_equity": cap.cost_of_equity,
            "illustrative_wacc": cap.illustrative_wacc,
            "beta": beta,
            "discount_grid": d_vals,
            "matrix": matrix,
        }
    )


async def api_dcf(request: Request) -> JSONResponse:
    settings = get_settings()
    body = await request.json()
    return await run_in_threadpool(_dcf_response, body, settings)


def _discover_response(body: dict[str, Any], settings: Settings) -> JSONResponse:
    universe = str(body.get("universe", "extended"))
    offline = bool(body.get("offline", True))
    top_n = max(3, min(20, int(body.get("top_n", 8))))
    custom = str(body.get("custom", ""))

    # Discovery never scans the tracked watchlist: legacy "watchlist" callers fall back
    # to the untracked leaders, and any weekly-tracked tickers are filtered out below.
    # Offline scans use the 12 fixture-backed names; live scans use the broad
    # pre-registered universe so Discovery keeps finding new names after earlier
    # ideas have been deep-analyzed into weekly calls.
    if universe == "custom":
        tickers = [t.strip().upper() for t in custom.split(",") if t.strip()]
    elif offline:
        tickers = list(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE)
    else:
        tickers = list(UNTRACKED_DISCOVERY_UNIVERSE)

    if offline:
        market: CSVProvider | YFinanceProvider = CSVProvider(settings.fixtures_dir / "prices")
        llm = LLMClient(settings=settings, stub=True)
        as_of = date(2026, 12, 18)
    else:
        market = YFinanceProvider(settings=settings, offline=False)
        llm = LLMClient(settings=settings, stub=False)
        as_of = date.today()

    store = CopilotStore(settings.db_path)
    tracked = discovery_excluded_tickers(store)
    memory = build_memory_digest(
        store, ticker=None, series=DISCOVERY_SERIES, as_of_session=as_of
    )
    report, audit, candidates, warnings = run_discovery(
        tickers,
        market_provider=market,
        as_of=as_of,
        llm=llm,
        top_n=top_n,
        exclude_tickers=tracked,
        memory=memory,
    )
    scan_id = f"scan-{as_of.isoformat()}-{uuid.uuid4().hex[:8]}"
    persisted = persist_discovery_scan(
        store,
        report,
        audit,
        candidates,
        market_provider=market,
        scan_id=scan_id,
        memory=memory,
    )
    history = [r.model_dump(mode="json") for r in store.list_discovery_ideas(limit=50)]
    _invalidate_caches()
    return JSONResponse(
        {
            "report": report.model_dump(mode="json"),
            "audit": audit.model_dump(mode="json"),
            "candidates": [c.model_dump(mode="json") for c in candidates],
            "warnings": warnings,
            "saved_count": persisted["ideas_saved"],
            "predictions_recorded": persisted["predictions_recorded"],
            "predictions_duplicate": persisted["predictions_duplicate"],
            "predictions_rejected": persisted["predictions_rejected"],
            "prediction_rows": persisted["prediction_rows"],
            "history": history,
        }
    )


async def api_discover(request: Request) -> JSONResponse:
    settings = get_settings()
    body = await request.json()
    return await run_in_threadpool(_discover_response, body, settings)


def _discovery_history_request(
    ai_only: bool, settings: Settings, db_path: str | None = None
) -> tuple[list[dict[str, Any]], str, bool]:
    resolved = db_path or str(settings.db_path)
    fp = _fingerprints(settings, resolved)
    if not Path(resolved).exists():
        return [], fp.version, False
    base_key = _base_key(resolved, settings, fp.data)
    with _CACHE_LOCK:
        existed = base_key in _BASE_CACHE
        base = _get_base_locked(resolved, settings, fp.data)
        ideas = base.discovery_history_ai if ai_only else base.discovery_history_all
        return list(ideas), fp.version, existed


def _discovery_history_response(ai_only: bool, settings: Settings) -> list[dict[str, Any]]:
    ideas, _version, _hit = _discovery_history_request(ai_only, settings)
    return ideas


async def api_discovery_history(request: Request) -> Response:
    settings = get_settings()
    ai_only = request.query_params.get("ai_only", "0").lower() in {"1", "true", "yes"}
    db_path = request.query_params.get("db")
    ideas, version, hit = await run_in_threadpool(
        _discovery_history_request, ai_only, settings, db_path
    )
    etag = _etag("discovery_history", version, ai_only, db_path or "")
    return _conditional_json(request, {"ideas": ideas}, etag=etag, version=version, hit=hit)


def _analyze_response(ticker: str, settings: Settings) -> JSONResponse:
    has_key = settings.has_llm_key
    if not has_key or settings.llm_stub_mode:
        return JSONResponse({"error": "No live API key configured in .env."}, status_code=400)
    try:
        providers = default_providers(offline=False, tickers=[ticker], settings=settings)
        rows = run_weekly(
            CopilotStore(settings.db_path),
            tickers=[ticker],
            providers=providers,
            offline=False,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001 — surface live errors
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    _invalidate_caches()
    return JSONResponse({"result": rows[0] if rows else {}})


async def api_analyze(request: Request) -> JSONResponse:
    settings = get_settings()
    body = await request.json()
    ticker = str(body.get("ticker", DEFAULT_WATCHLIST[0])).upper()
    return await run_in_threadpool(_analyze_response, ticker, settings)


def _demo_response(settings: Settings) -> JSONResponse:
    try:
        result = ui_data.run_offline_demo(CopilotStore(settings.db_path), settings=settings)
    except Exception as exc:  # noqa: BLE001 — surface demo errors
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)
    _invalidate_caches()
    return JSONResponse({"ok": True, "n_predictions": result["n_predictions"], "n_resolved": result["n_resolved"]})


async def api_demo(request: Request) -> JSONResponse:
    settings = get_settings()
    return await run_in_threadpool(_demo_response, settings)


# --------------------------------------------------------------------------- #
# Server-Sent Events
# --------------------------------------------------------------------------- #
def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"


async def _event_stream(request: Request, settings: Settings):
    data_fp, budget_fp = await run_in_threadpool(_raw_fingerprints, settings)
    version = _fingerprint_version(data_fp, budget_fp)
    yield _sse_event("hello", {"version": version})
    prev_data, prev_budget = data_fp, budget_fp
    last_beat = time.monotonic()
    while True:
        if await request.is_disconnected():
            break
        await asyncio.sleep(_SSE_POLL_INTERVAL)
        if await request.is_disconnected():
            break
        try:
            cur_data, cur_budget = await run_in_threadpool(_raw_fingerprints, settings)
        except Exception:  # noqa: BLE001 — keep the stream alive across transient stat errors
            continue
        if cur_data != prev_data:
            prev_data = cur_data
            version = _fingerprint_version(cur_data, cur_budget)
            yield _sse_event("data", {"version": version})
        if cur_budget != prev_budget:
            prev_budget = cur_budget
            version = _fingerprint_version(cur_data, cur_budget)
            budget = await run_in_threadpool(llm_budget_status, settings)
            yield _sse_event("budget", {"version": version, "budget": budget})
        now = time.monotonic()
        if now - last_beat >= _SSE_HEARTBEAT_INTERVAL:
            last_beat = now
            yield ": keepalive\n\n"


async def api_events(request: Request) -> StreamingResponse:
    settings = get_settings()
    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(
        _event_stream(request, settings),
        media_type="text/event-stream",
        headers=headers,
    )


def create_app() -> Starlette:
    routes = [
        Route("/", index, methods=["GET"]),
        Route("/favicon.ico", favicon, methods=["GET"]),
        Route("/api/dashboard", api_dashboard, methods=["GET"]),
        Route("/api/llm_budget", api_llm_budget, methods=["GET"]),
        Route("/api/paper", api_paper, methods=["GET"]),
        Route("/api/report", api_report, methods=["GET"]),
        Route("/api/dcf", api_dcf, methods=["POST"]),
        Route("/api/discover", api_discover, methods=["POST"]),
        Route("/api/discovery_history", api_discovery_history, methods=["GET"]),
        Route("/api/analyze", api_analyze, methods=["POST"]),
        Route("/api/demo", api_demo, methods=["POST"]),
        Route("/api/events", api_events, methods=["GET"]),
    ]
    middleware = [
        Middleware(
            GZipMiddleware,
            minimum_size=1024,
            exclude_content_types=("text/event-stream",),
        )
    ]
    return Starlette(debug=False, routes=routes, middleware=middleware)


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the HUD-V4.2 standalone web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
