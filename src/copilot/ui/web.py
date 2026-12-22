"""Standalone HUD-V4.2 web server (Starlette + Uvicorn, zero Streamlit chrome).

Run from the repository root (WSL)::

    python -m copilot.ui.web --port 8502

Serves the custom HTML/CSS/SVG HUD at ``/`` and exposes read/action JSON
endpoints backed directly by :class:`~copilot.storage.CopilotStore` and the
deterministic Python engines.
"""

from __future__ import annotations

import argparse
import json
import re
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from copilot.agents.explorer import run_discovery
from copilot.agents.llm import LLMClient, llm_budget_status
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
    """Load recent adjusted closes for sparklines and the trajectory chart."""
    frame = None
    source = "fixture"
    try:
        provider = CSVProvider(settings.fixtures_dir / "prices")
        frame = provider.get_prices(ticker)
    except Exception:  # noqa: BLE001 — fall back to yfinance cache
        frame = None

    try:
        yf = YFinanceProvider(settings=settings, offline=True)
        cached = yf.get_prices(ticker)
        if cached is not None and len(cached) > 0:
            if frame is None or cached.index[-1] >= frame.index[-1]:
                frame = cached
                source = "cache"
    except Exception:  # noqa: BLE001 — keep fixture fallback
        pass

    if frame is None or len(frame) == 0:
        return {"ticker": ticker, "sessions": [], "closes": [], "source": "unavailable"}

    tail = frame.tail(max_bars)
    return {
        "ticker": ticker,
        "sessions": [ts.date().isoformat() for ts in tail.index],
        "closes": [round(float(v), 2) for v in tail["close"]],
        "source": source,
    }


def _golden_report(settings: Settings) -> dict[str, Any] | None:
    report_path = settings.data_dir / "reports" / "golden_eval.json"
    if not report_path.is_file():
        return None
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _build_dashboard_payload(
    ticker: str,
    *,
    ai_only: bool,
    db_path: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    chosen_db = db_path or str(settings.db_path)
    ticker = ticker.upper()
    raw_data = ui_data.load_dashboard(chosen_db, ticker=ticker, settings=settings)

    has_ai_data = any(p.model_slug and p.model_slug != "stub" for p in raw_data.predictions) or any(
        not _is_stub_run(r) for r in (raw_data.all_runs or raw_data.runs)
    )
    data = ui_data.filter_ai_only(raw_data, settings=settings) if ai_only else raw_data
    all_runs = data.all_runs or data.runs
    eq = ui_data.engine_quality_summary(all_runs, data.predictions, data.outcomes)

    provider = settings.active_llm_provider
    has_key = settings.has_llm_key
    provider_model = settings.gemini_model_cheap if provider == "google" else settings.openrouter_model_cheap
    provider_name = "Google AI Studio" if provider == "google" else "OpenRouter"
    budget = llm_budget_status(settings)

    # Tracked stocks: the fixed watchlist plus any ticker added by Deep Analyze
    # (a weekly_primary call makes a Discovery name tracked automatically).
    store = CopilotStore(chosen_db) if raw_data.exists else None
    tracked = tracked_tickers(store)
    base_watchlist = {t.upper() for t in DEFAULT_WATCHLIST}

    # Watchlist summary strip (with sparklines + latest prediction status).
    watchlist_items: list[dict[str, Any]] = []
    for sym in tracked:
        sym_preds = [p for p in data.predictions if p.ticker == sym and p.series == "weekly_primary"]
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

    # Latest prediction for the selected ticker.
    ticker_preds = [p for p in data.predictions if p.ticker == ticker and p.series == "weekly_primary"]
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

    # Enriched predictions table.
    pred_by_id = {p.prediction_id: p for p in data.predictions}
    predictions_table = []
    for row in ui_data.prediction_table(data.predictions, data.outcomes):
        p_obj = pred_by_id.get(row["Prediction ID"])
        out5 = row.get("5d outcome", "pending")
        hit5 = "pending" if out5 == "pending" else ("hit" if out5 == row["Call"] else "miss")
        predictions_table.append(
            {
                **row,
                "5d hit": hit5,
                "Model": (p_obj.model_slug or "unknown") if p_obj else "unknown",
            }
        )

    latest_run_obj = ui_data.latest_run(data, ticker)
    scores_list = [sc.model_dump(mode="json") for sc in data.scorecards]
    primary_sc = next((sc for sc in data.scorecards if sc.series == "weekly_primary" and sc.horizon_days == 5), None)
    memory = (
        build_memory_digest(
            store or CopilotStore(chosen_db),
            ticker=ticker,
            series=PRIMARY_SERIES,
            as_of_session=date.today(),
        )
        if raw_data.exists
        else None
    )

    return {
        "ticker": ticker,
        "db_path": str(chosen_db),
        "ai_only": ai_only,
        "has_ai_data": has_ai_data,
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
        "watchlist": watchlist_items,
        "tracked_tickers": list(tracked),
        "latest_prediction": pred_dict,
        "latest_run": _serialize_run(latest_run_obj) if latest_run_obj else None,
        "prices": _load_price_series(ticker, settings, max_bars=45),
        "engine_quality": eq,
        "primary_brier": primary_sc.brier if primary_sc else None,
        "predictions_table": predictions_table,
        "scorecards": scores_list,
        "memory": memory,
        "golden_report": _golden_report(settings),
        "runs": [
            {
                "run_id": r.run_id,
                "ticker": r.ticker,
                "as_of_session": r.as_of_session.isoformat(),
                "series": r.series or "",
                "status": r.status,
                "audit_passed": r.audit_passed,
                "pass_rate": r.audit.pass_rate,
                "attempts": r.audit_attempts,
                "model": r.model_slug or ("stub" if _is_stub_run(r) else "unknown"),
                "prediction_id": r.prediction_id or "",
                "warnings": list(r.audit.warnings),
                "created_at": r.created_at.isoformat(timespec="seconds"),
            }
            for r in all_runs
        ],
    }


async def index(request: Request) -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


def _dashboard_payload_for_request(
    ticker: str,
    ai_only_raw: str | None,
    db_path: str | None,
    settings: Settings,
) -> dict[str, Any]:
    if ai_only_raw is None:
        raw_check = ui_data.load_dashboard(db_path or settings.db_path, ticker=ticker, settings=settings)
        ai_only = any(p.model_slug and p.model_slug != "stub" for p in raw_check.predictions)
    else:
        ai_only = ai_only_raw.lower() in {"1", "true", "yes"}
    return _build_dashboard_payload(ticker, ai_only=ai_only, db_path=db_path, settings=settings)


async def api_dashboard(request: Request) -> JSONResponse:
    settings = get_settings()
    ticker = request.query_params.get("ticker", DEFAULT_WATCHLIST[0]).upper()
    ai_only_raw = request.query_params.get("ai_only")
    db_path = request.query_params.get("db")
    payload = await run_in_threadpool(
        _dashboard_payload_for_request, ticker, ai_only_raw, db_path, settings
    )
    return JSONResponse(payload)


async def api_llm_budget(request: Request) -> JSONResponse:
    settings = get_settings()
    payload = await run_in_threadpool(llm_budget_status, settings)
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


REPORT_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(?:md|json|pdf)$")


async def api_paper(request: Request) -> JSONResponse:
    settings = get_settings()
    db_path = request.query_params.get("db")
    payload = await run_in_threadpool(
        ui_data.load_paper_data,
        db_path or settings.db_path,
        settings=settings,
    )
    return JSONResponse(payload, headers={"Cache-Control": "no-store"})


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

    data = ui_data.load_dashboard(settings.db_path, ticker=ticker, settings=settings)
    run = ui_data.latest_run(data, ticker)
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
    )
    history = [r.model_dump(mode="json") for r in store.list_discovery_ideas(limit=50)]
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


def _discovery_history_response(ai_only: bool, settings: Settings) -> list[dict[str, Any]]:
    store = CopilotStore(settings.db_path)
    rows = store.list_discovery_ideas(limit=100)
    if ai_only:
        rows = [r for r in rows if r.model_slug and r.model_slug != "stub"]
    return [r.model_dump(mode="json") for r in rows]


async def api_discovery_history(request: Request) -> JSONResponse:
    settings = get_settings()
    ai_only = request.query_params.get("ai_only", "0").lower() in {"1", "true", "yes"}
    ideas = await run_in_threadpool(_discovery_history_response, ai_only, settings)
    return JSONResponse({"ideas": ideas})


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
    return JSONResponse({"ok": True, "n_predictions": result["n_predictions"], "n_resolved": result["n_resolved"]})


async def api_demo(request: Request) -> JSONResponse:
    settings = get_settings()
    return await run_in_threadpool(_demo_response, settings)


def create_app() -> Starlette:
    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/dashboard", api_dashboard, methods=["GET"]),
        Route("/api/llm_budget", api_llm_budget, methods=["GET"]),
        Route("/api/paper", api_paper, methods=["GET"]),
        Route("/api/report", api_report, methods=["GET"]),
        Route("/api/dcf", api_dcf, methods=["POST"]),
        Route("/api/discover", api_discover, methods=["POST"]),
        Route("/api/discovery_history", api_discovery_history, methods=["GET"]),
        Route("/api/analyze", api_analyze, methods=["POST"]),
        Route("/api/demo", api_demo, methods=["POST"]),
    ]
    return Starlette(debug=False, routes=routes)


app = create_app()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the HUD-V4.2 standalone web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8502)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
