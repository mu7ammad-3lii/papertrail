"""Pure data helpers for the Streamlit dashboard (no Streamlit imports; unit-testable).

The UI is a thin rendering layer over :class:`~copilot.storage.CopilotStore` and the
deterministic engines. Everything here can be exercised from tests without a Streamlit
runtime: loading latest research runs, turning audit results into flag rows, formatting the
risk/technical/fundamental panels from an :class:`EvidencePacket`, joining predictions with
their outcomes, and running the fully offline demo (fixtures + stub LLM).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from copilot.config import DEFAULT_WATCHLIST, Settings, get_settings
from copilot.ingest.market_data import MarketDataError, normalize_prices
from copilot.predict.contract import event_entry_session
from copilot.predict.paper import paper_summary
from copilot.predict.runner import (
    Providers,
    default_providers,
    resolve_pending,
    run_events,
    run_weekly,
)
from copilot.predict.scoring import scorecards
from copilot.schemas.agents import EvidencePacket
from copilot.schemas.predictions import Outcome, OutcomeReview, Prediction, Scorecard
from copilot.storage import CopilotStore, ResearchRunRecord

#: Number of weekly cadence dates and horizon used by the offline demo.
DEMO_WEEKLY_COUNT = 4
DEMO_HORIZON_DAYS = 5
DEMO_EVENT_LOOKBACK_DAYS = 45
DEMO_EVENT_WINDOW_DAYS = 5


# --------------------------------------------------------------------------- #
# Dashboard loading
# --------------------------------------------------------------------------- #
@dataclass
class DashboardData:
    """Everything the dashboard renders for one snapshot of the SQLite store."""

    db_path: Path
    exists: bool
    runs: list[ResearchRunRecord] = field(default_factory=list)
    all_runs: list[ResearchRunRecord] = field(default_factory=list)
    tickers: list[str] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)
    scorecards: list[Scorecard] = field(default_factory=list)
    outcome_reviews: list[OutcomeReview] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Shared parsed price-frame cache
# --------------------------------------------------------------------------- #
#: Parsed CSV frames keyed by ``(resolved path, mtime_ns, size)``. The dashboard and
#: momentum baseline both read the same fixture/yfinance CSVs on every request; caching
#: the parsed frame avoids re-reading and re-normalizing dozens of files per payload.
_PRICE_FRAME_CACHE: OrderedDict[tuple[str, int, int], pd.DataFrame] = OrderedDict()
_PRICE_FRAME_LOCK = threading.Lock()
_PRICE_FRAME_CACHE_MAX = 512


def _cached_price_csv(path: Path) -> pd.DataFrame | None:
    """Return a normalized price frame for ``path`` or ``None`` when missing/invalid."""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _PRICE_FRAME_LOCK:
        cached = _PRICE_FRAME_CACHE.get(key)
        if cached is not None:
            _PRICE_FRAME_CACHE.move_to_end(key)
            return cached
    try:
        raw = pd.read_csv(path)
        date_col = next((c for c in raw.columns if str(c).lower() in {"date", "datetime", "timestamp"}), None)
        if date_col is None:
            return None
        raw[date_col] = pd.to_datetime(raw[date_col])
        frame = normalize_prices(raw.set_index(date_col))
    except (OSError, ValueError, KeyError, MarketDataError):
        return None
    with _PRICE_FRAME_LOCK:
        _PRICE_FRAME_CACHE[key] = frame
        _PRICE_FRAME_CACHE.move_to_end(key)
        while len(_PRICE_FRAME_CACHE) > _PRICE_FRAME_CACHE_MAX:
            _PRICE_FRAME_CACHE.popitem(last=False)
    return frame


def price_frame(ticker: str, settings: Settings | None = None) -> tuple[pd.DataFrame | None, str]:
    """Latest locally available price frame for ``ticker`` (fixture CSV or offline cache).

    Mirrors the previous provider logic: both sources are consulted and the frame with
    the most recent session wins; the returned source is ``fixture``, ``cache`` or
    ``unavailable``. Files are parsed once per ``(path, mtime, size)``.
    """
    settings = settings or get_settings()
    sym = ticker.upper()
    fixture = _cached_price_csv(settings.fixtures_dir / "prices" / f"{sym}.csv")
    cached = _cached_price_csv(settings.cache_dir / "prices" / f"{sym}.csv")
    frame: pd.DataFrame | None = None
    source = "unavailable"
    if fixture is not None and len(fixture):
        frame, source = fixture, "fixture"
    if cached is not None and len(cached) and (frame is None or cached.index[-1] >= frame.index[-1]):
        frame, source = cached, "cache"
    return frame, source


def price_series(ticker: str, settings: Settings | None = None, *, max_bars: int = 45) -> dict[str, Any]:
    """Recent adjusted closes for sparklines and the trajectory chart."""
    frame, source = price_frame(ticker, settings)
    if frame is None or len(frame) == 0:
        return {"ticker": ticker, "sessions": [], "closes": [], "source": "unavailable"}
    tail = frame.tail(max_bars)
    return {
        "ticker": ticker,
        "sessions": [ts.date().isoformat() for ts in tail.index],
        "closes": [round(float(v), 2) for v in tail["close"]],
        "source": source,
    }


def _momentum_prices(tickers: list[str], settings: Settings) -> dict[str, pd.DataFrame] | None:
    """Local CSV prices for the momentum baseline; ``None`` when no history is available.

    Prefers bundled fixture CSVs and falls back to the offline yfinance cache (which also
    lets extended-universe discovery tickers get a ``momentum_20d`` baseline).
    """
    if not tickers:
        return None
    out: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        frame, _source = price_frame(ticker, settings)
        if frame is not None and len(frame):
            out[ticker] = frame
    return out or None


def load_dashboard(
    db_path: Path | str,
    *,
    ticker: str | None = None,
    settings: Settings | None = None,
    run_limit: int = 500,
) -> DashboardData:
    """Load runs, predictions, outcomes and scorecards from ``db_path`` (read-only if absent).

    ``ticker`` filters the research runs shown in the memo/risk tabs; predictions and the
    scorecard always cover the full recorded log. The momentum baseline is computed only when
    local fixture prices exist for the resolved tickers (no network access from the UI).
    """
    settings = settings or get_settings()
    path = Path(db_path)
    if not path.exists():
        return DashboardData(db_path=path, exists=False)

    store = CopilotStore(path)
    all_runs = store.list_research_runs(limit=run_limit)
    tickers = sorted({r.ticker for r in all_runs})
    if ticker:
        wanted = ticker.upper()
        runs = [r for r in all_runs if r.ticker == wanted]
    else:
        runs = all_runs

    predictions = store.list_predictions()
    outcomes = store.list_outcomes()
    reviews = store.list_outcome_reviews()
    outcomes_by_pred: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        outcomes_by_pred.setdefault(outcome.prediction_id, []).append(outcome)
    resolved_tickers = sorted({p.ticker for p in predictions if p.prediction_id in outcomes_by_pred})
    prices_by_ticker = _momentum_prices(resolved_tickers, settings)
    cards = scorecards(predictions, outcomes, prices_by_ticker=prices_by_ticker)
    return DashboardData(
        db_path=path,
        exists=True,
        runs=runs,
        all_runs=all_runs,
        tickers=tickers,
        predictions=predictions,
        outcomes=outcomes,
        scorecards=cards,
        outcome_reviews=reviews,
    )


def _is_stub_run(run: ResearchRunRecord) -> bool:
    return run.model_slug == "stub" or bool((run.memo.model_meta or {}).get("stub"))


def filter_ai_only(
    data: DashboardData,
    settings: Settings | None = None,
    *,
    prices_by_ticker: Mapping[str, pd.DataFrame] | None = None,
) -> DashboardData:
    """Return a copy of ``data`` containing only non-stub AI runs, predictions, and outcomes."""
    if not data.exists:
        return data
    settings = settings or get_settings()
    ai_runs = [r for r in data.runs if not _is_stub_run(r)]
    ai_all_runs = [r for r in data.all_runs if not _is_stub_run(r)]
    ai_predictions = [p for p in data.predictions if p.model_slug and p.model_slug != "stub"]
    ai_pred_ids = {p.prediction_id for p in ai_predictions}
    ai_outcomes = [o for o in data.outcomes if o.prediction_id in ai_pred_ids]
    ai_reviews = [r for r in data.outcome_reviews if r.prediction_id in ai_pred_ids]

    if prices_by_ticker is None:
        outcomes_by_pred: dict[str, list[Outcome]] = {}
        for outcome in ai_outcomes:
            outcomes_by_pred.setdefault(outcome.prediction_id, []).append(outcome)
        resolved_tickers = sorted({p.ticker for p in ai_predictions if p.prediction_id in outcomes_by_pred})
        prices_by_ticker = _momentum_prices(resolved_tickers, settings)
    cards = scorecards(ai_predictions, ai_outcomes, prices_by_ticker=prices_by_ticker)

    return DashboardData(
        db_path=data.db_path,
        exists=data.exists,
        runs=ai_runs,
        all_runs=ai_all_runs,
        tickers=sorted({r.ticker for r in ai_all_runs}),
        predictions=ai_predictions,
        outcomes=ai_outcomes,
        scorecards=cards,
        outcome_reviews=ai_reviews,
    )


@dataclass
class DashboardSnapshot:
    """Web-server snapshot: slim run summaries + parsed predictions/outcomes + shared prices.

    Unlike :class:`DashboardData` this never hydrates the heavy ``packet_json``/``memo_json``
    research-run blobs for every row; the full run is fetched on demand for one ticker.
    """

    db_path: Path
    exists: bool
    run_summaries: list[dict[str, Any]] = field(default_factory=list)
    predictions: list[Prediction] = field(default_factory=list)
    outcomes: list[Outcome] = field(default_factory=list)
    outcome_reviews: list[OutcomeReview] = field(default_factory=list)
    prices_by_ticker: dict[str, pd.DataFrame] | None = None


def load_dashboard_snapshot(
    db_path: Path | str,
    *,
    settings: Settings | None = None,
    run_limit: int = 500,
) -> DashboardSnapshot:
    """Lightweight dashboard load: summary research runs + small tables + cached prices."""
    settings = settings or get_settings()
    path = Path(db_path)
    if not path.exists():
        return DashboardSnapshot(db_path=path, exists=False)
    store = CopilotStore(path)
    summaries = store.list_research_run_summaries(limit=run_limit)
    predictions = store.list_predictions()
    outcomes = store.list_outcomes()
    reviews = store.list_outcome_reviews()
    outcomes_by_pred: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        outcomes_by_pred.setdefault(outcome.prediction_id, []).append(outcome)
    resolved_tickers = sorted({p.ticker for p in predictions if p.prediction_id in outcomes_by_pred})
    prices_by_ticker = _momentum_prices(resolved_tickers, settings)
    return DashboardSnapshot(
        db_path=path,
        exists=True,
        run_summaries=summaries,
        predictions=predictions,
        outcomes=outcomes,
        outcome_reviews=reviews,
        prices_by_ticker=prices_by_ticker,
    )


def ai_snapshot(snapshot: DashboardSnapshot) -> DashboardSnapshot:
    """Filter a :class:`DashboardSnapshot` to non-stub AI runs/predictions/outcomes."""
    if not snapshot.exists:
        return snapshot
    ai_predictions = [p for p in snapshot.predictions if p.model_slug and p.model_slug != "stub"]
    ai_pred_ids = {p.prediction_id for p in ai_predictions}
    return DashboardSnapshot(
        db_path=snapshot.db_path,
        exists=True,
        run_summaries=[s for s in snapshot.run_summaries if not s.get("is_stub")],
        predictions=ai_predictions,
        outcomes=[o for o in snapshot.outcomes if o.prediction_id in ai_pred_ids],
        outcome_reviews=[r for r in snapshot.outcome_reviews if r.prediction_id in ai_pred_ids],
        prices_by_ticker=snapshot.prices_by_ticker,
    )


def snapshot_scorecards(snapshot: DashboardSnapshot) -> list[Scorecard]:
    """Scorecards for a snapshot, reusing its shared momentum price frames."""
    if not snapshot.exists:
        return []
    return scorecards(snapshot.predictions, snapshot.outcomes, prices_by_ticker=snapshot.prices_by_ticker)


def engine_quality_from_summaries(
    summaries: list[dict[str, Any]],
    predictions: list[Prediction],
    outcomes: list[Outcome],
) -> dict[str, Any]:
    """Same metrics as :func:`engine_quality_summary`, computed from slim run summaries."""
    n_runs = len(summaries)
    audit_pass_rate = sum(1 for r in summaries if r["audit"]["passed"]) / n_runs if n_runs else None
    mean_numeric_pass_rate = sum(r["audit"]["pass_rate"] for r in summaries) / n_runs if n_runs else None
    citation_complete_rate = (
        sum(1 for r in summaries if not r["audit"]["missing_citations"] and not r["audit"]["invalid_citations"])
        / n_runs
        if n_runs
        else None
    )
    metadata_ok_rate = sum(1 for r in summaries if r["audit"]["metadata_ok"]) / n_runs if n_runs else None
    first_pass_rate = (
        sum(
            1
            for r in summaries
            if r["audit"]["passed"] and (r["audit_attempts"] or 1) == 1
        )
        / n_runs
        if n_runs
        else None
    )
    identity_runs = [r for r in summaries if r.get("identities_passed") is not None]
    identity_pass_rate = (
        sum(1 for r in identity_runs if r["identities_passed"]) / len(identity_runs)
        if identity_runs
        else None
    )
    costs = [r["cost_usd"] for r in summaries if r.get("cost_usd") is not None]
    total_cost_usd = sum(costs) if costs else None

    primary_horizons = {p.prediction_id: p.horizon_primary_days for p in predictions}
    primary_outcomes = {
        o.prediction_id: o for o in outcomes if primary_horizons.get(o.prediction_id) == o.horizon_days
    }
    n_predictions = len(predictions)
    n_resolved_primary = len(primary_outcomes)
    n_pending_primary = max(0, n_predictions - n_resolved_primary)
    live_predictions = sum(1 for p in predictions if p.model_slug and p.model_slug != "stub")
    stub_predictions = sum(1 for p in predictions if p.model_slug == "stub")

    tickers = sorted({p.ticker for p in predictions} | {r["ticker"] for r in summaries})
    by_ticker: list[dict[str, Any]] = []
    for tkr in tickers:
        t_preds = [p for p in predictions if p.ticker == tkr]
        t_resolved = [(p, primary_outcomes[p.prediction_id]) for p in t_preds if p.prediction_id in primary_outcomes]
        t_acc = (
            sum(1 for p, o in t_resolved if p.direction == o.label) / len(t_resolved)
            if t_resolved
            else None
        )
        t_runs = [r for r in summaries if r["ticker"] == tkr]
        t_audit = sum(1 for r in t_runs if r["audit"]["passed"]) / len(t_runs) if t_runs else None
        t_num = sum(r["audit"]["pass_rate"] for r in t_runs) / len(t_runs) if t_runs else None
        t_id_runs = [r for r in t_runs if r.get("identities_passed") is not None]
        t_ident = (
            sum(1 for r in t_id_runs if r["identities_passed"]) / len(t_id_runs) if t_id_runs else None
        )
        by_ticker.append(
            {
                "Ticker": tkr,
                "Predictions": len(t_preds),
                "Resolved (5d)": len(t_resolved),
                "5d Accuracy": f"{t_acc:.1%}" if t_acc is not None else "n/a",
                "Research runs": len(t_runs),
                "Audit pass": f"{t_audit:.1%}" if t_audit is not None else "n/a",
                "Numeric grounding": f"{t_num:.1%}" if t_num is not None else "n/a",
                "Accounting identities": f"{t_ident:.1%}" if t_ident is not None else "n/a",
            }
        )

    return {
        "n_runs": n_runs,
        "audit_pass_rate": audit_pass_rate,
        "mean_numeric_pass_rate": mean_numeric_pass_rate,
        "citation_complete_rate": citation_complete_rate,
        "metadata_ok_rate": metadata_ok_rate,
        "first_pass_rate": first_pass_rate,
        "identity_pass_rate": identity_pass_rate,
        "total_cost_usd": total_cost_usd,
        "n_predictions": n_predictions,
        "n_resolved_primary": n_resolved_primary,
        "n_pending_primary": n_pending_primary,
        "live_predictions": live_predictions,
        "stub_predictions": stub_predictions,
        "by_ticker": by_ticker,
    }


def runs_payload(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run History rows for the HUD from slim research-run summaries."""
    return [
        {
            "run_id": s["run_id"],
            "ticker": s["ticker"],
            "as_of_session": s["as_of_session"],
            "series": s["series"] or "",
            "status": s["status"],
            "audit_passed": s["audit_passed"],
            "pass_rate": s["audit"]["pass_rate"],
            "attempts": s["audit_attempts"],
            "model": s["model_slug"] or ("stub" if s["is_stub"] else "unknown"),
            "prediction_id": s["prediction_id"] or "",
            "warnings": list(s["audit"]["warnings"]),
            "created_at": s["created_at"],
        }
        for s in summaries
    ]


def prediction_table_payload(
    predictions: list[Prediction], outcomes: list[Outcome]
) -> list[dict[str, Any]]:
    """Join predictions/outcomes and add the HUD-only ``5d hit`` and ``Model`` fields."""
    pred_by_id = {p.prediction_id: p for p in predictions}
    rows: list[dict[str, Any]] = []
    for row in prediction_table(predictions, outcomes):
        p_obj = pred_by_id.get(row["Prediction ID"])
        out5 = row.get("5d outcome", "pending")
        hit5 = "pending" if out5 == "pending" else ("hit" if out5 == row["Call"] else "miss")
        rows.append({**row, "5d hit": hit5, "Model": (p_obj.model_slug or "unknown") if p_obj else "unknown"})
    return rows


def latest_run(data: DashboardData, ticker: str) -> ResearchRunRecord | None:
    """Most recent research run for ``ticker`` in the snapshot (already newest-first)."""
    wanted = ticker.upper()
    for run in data.runs:
        if run.ticker == wanted:
            return run
    return None


def load_paper_data(
    db_path: Path | str,
    *,
    settings: Settings | None = None,
    report_dir: Path | str | None = None,
    report_limit: int = 20,
) -> dict[str, Any]:
    """Read-only snapshot of the virtual paper-trading loop for the HUD/Streamlit.

    Never creates or modifies the database: a missing file yields ``exists=False``.
    Reports are listed from the deterministic output directory (Markdown/JSON/PDF
    bundles written by ``copilot.predict.loop`` or ``copilot.predict.reports``).
    """
    settings = settings or get_settings()
    path = Path(db_path)
    out_dir = Path(report_dir) if report_dir is not None else settings.data_dir / "reports"
    reports: list[dict[str, Any]] = []
    if out_dir.is_dir():
        stems: dict[str, dict[str, Any]] = {}
        for child in sorted(out_dir.iterdir(), key=lambda p: p.name):
            if child.suffix.lower() not in {".md", ".json", ".pdf"} or not child.is_file():
                continue
            stem = child.stem
            if not (stem.startswith("daily_") or stem.startswith("weekly_")):
                continue
            bucket = stems.setdefault(stem, {"name": stem, "files": {}})
            bucket["files"][child.suffix.lower().lstrip(".")] = child.name
        for stem, bucket in stems.items():
            kind = "weekly" if stem.startswith("weekly_") else "daily"
            reports.append({"name": stem, "kind": kind, "files": bucket["files"]})
        reports.sort(key=lambda r: r["name"], reverse=True)
        reports = reports[:report_limit]

    if not path.exists():
        return {
            "exists": False,
            "db_path": str(path),
            "summary": None,
            "scans": [],
            "call_attempts": [],
            "orders": [],
            "skips": [],
            "fills": [],
            "closes": [],
            "positions": [],
            "report_dir": str(out_dir),
            "reports": reports,
        }

    store = CopilotStore(path)
    summary = paper_summary(store)
    scans = [
        {
            "scan_id": s.scan_id,
            "as_of_session": s.as_of_session.isoformat(),
            "pool_name": s.pool_name,
            "pool_size": s.pool_size,
            "call_slots": s.call_slots,
            "screened": s.screened,
            "selected": list(s.selected),
            "ranking": list(s.ranking),
            "warnings": list(s.warnings),
            "created_at": s.created_at.isoformat(),
        }
        for s in store.list_pool_scans(limit=10)
    ]
    attempts = [
        {
            "attempt_id": a.attempt_id,
            "ticker": a.ticker,
            "as_of_session": a.as_of_session.isoformat(),
            "series": a.series,
            "status": a.status,
            "audit_passed": a.audit_passed,
            "error": a.error,
            "prediction_id": a.prediction_id,
            "created_at": a.created_at.isoformat(),
        }
        for a in store.list_call_attempts(limit=300)
    ]
    orders = [
        {
            "order_id": o.order_id,
            "cohort": o.cohort,
            "prediction_id": o.prediction_id,
            "ticker": o.ticker,
            "side": o.side,
            "signal_session": o.signal_session.isoformat(),
            "planned_entry_session": o.planned_entry_session.isoformat(),
            "planned_exit_session": o.planned_exit_session.isoformat(),
            "quantity": o.quantity,
            "ref_price": o.ref_price,
            "reason": o.reason,
        }
        for o in store.list_paper_orders(limit=400)
    ]
    skips = [
        {"order_id": s.order_id, "reason": s.reason, "recorded_at": s.recorded_at.isoformat()}
        for s in store.list_paper_order_skips()
    ]
    fills = [
        {
            "fill_id": f.fill_id,
            "order_id": f.order_id,
            "cohort": f.cohort,
            "ticker": f.ticker,
            "side": f.side,
            "session": f.session.isoformat(),
            "quantity": f.quantity,
            "price": f.price,
            "notional": f.notional,
            "slippage_cost": f.slippage_cost,
            "commission": f.commission,
        }
        for f in store.list_paper_fills(limit=400)
    ]
    closes = [
        {
            "close_id": c.close_id,
            "position_id": c.position_id,
            "cohort": c.cohort,
            "ticker": c.ticker,
            "side": c.side,
            "exit_session": c.exit_session.isoformat(),
            "quantity": c.quantity,
            "exit_price": c.exit_price,
            "exit_commission": c.exit_commission,
            "exit_slippage_cost": c.exit_slippage_cost,
            "gross_pnl": c.gross_pnl,
            "net_pnl": c.net_pnl,
            "return_pct": c.return_pct,
        }
        for c in store.list_paper_closes(limit=400)
    ]
    positions = [
        {
            "position_id": p.position_id,
            "cohort": p.cohort,
            "ticker": p.ticker,
            "side": p.side,
            "entry_session": p.entry_session.isoformat(),
            "planned_exit_session": p.planned_exit_session.isoformat(),
            "quantity": p.quantity,
            "entry_price": p.entry_price,
            "entry_commission": p.entry_commission,
        }
        for p in store.list_paper_positions(limit=400)
    ]
    return {
        "exists": True,
        "db_path": str(path),
        "summary": summary,
        "scans": scans,
        "call_attempts": attempts,
        "orders": orders,
        "skips": skips,
        "fills": fills,
        "closes": closes,
        "positions": positions,
        "report_dir": str(out_dir),
        "reports": reports,
    }


# --------------------------------------------------------------------------- #
# Audit flags
# --------------------------------------------------------------------------- #
def audit_flags(run: ResearchRunRecord) -> list[dict[str, str]]:
    """Flatten an audited memo's problems into ``{Severity, Flag, Detail}`` rows.

    Returns an empty list when the deterministic auditor passed cleanly.
    """
    audit = run.audit
    rows: list[dict[str, str]] = []

    def add(severity: str, flag: str, detail: str) -> None:
        rows.append({"Severity": severity, "Flag": flag, "Detail": detail})

    if not audit.passed:
        unsupported = max(0, int(audit.total_checked) - int(audit.n_supported))
        add(
            "High",
            "Memo failed deterministic audit",
            f"{unsupported} of {audit.total_checked} numeric checks unsupported "
            f"(pass rate {audit.pass_rate:.1%})",
        )
    for number in audit.ungrounded_numbers:
        add("High", "Ungrounded number in prose", f"{number!r} does not match any EvidencePacket value")
    for claim in audit.failed_claims:
        unit = f" {claim.unit}" if claim.unit else ""
        note = f" — {claim.note}" if claim.note else ""
        add(
            "High",
            "Unsupported numeric claim",
            f"metric={claim.metric_id or 'unresolved'}; claimed {claim.claimed_value}{unit}"
            f" (matched={claim.matched_metric_id or 'none'}){note}",
        )
    for citation in audit.invalid_citations:
        add("High", "Invalid citation", f"{citation!r} is not an EvidencePacket metric or news id")
    if audit.missing_citations or not run.memo.citations:
        add("High", "Missing citations", "Memo cites no EvidencePacket metric or news ids")
    for metric_id in audit.uncited_metrics:
        add(
            "Medium",
            "Uncited claim metric",
            f"Claim references {metric_id!r} but it is absent from the memo citations",
        )
    if not audit.metadata_ok:
        add(
            "Medium",
            "Metadata mismatch",
            f"memo ticker/as_of_date ({run.memo.ticker}, {run.memo.as_of_date}) != packet "
            f"({run.packet.ticker}, {run.packet.as_of_date})",
        )
    for warning in audit.warnings:
        add("Medium", "Audit warning", warning)
    return rows


# --------------------------------------------------------------------------- #
# Formatters
# --------------------------------------------------------------------------- #
def format_money_compact(value: float | int | None) -> str:
    """Compact USD display, e.g. ``$215.94B``, ``$-2.14B``, ``$12.3M``."""
    if value is None:
        return "n/a"
    v = float(value)
    sign = "-" if v < 0 else ""
    a = abs(v)
    if a >= 1e12:
        return f"{sign}${a / 1e12:,.2f}T"
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.1f}M"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.1f}K"
    return f"{sign}${a:,.2f}"


def format_metric_value(value: Any, kind: str) -> str:
    """Format a metric for display. ``kind`` is one of pct/currency/compact/int/num/text."""
    if value is None:
        return "n/a"
    if kind == "text":
        return str(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    v = float(value)
    if kind == "pct":
        return f"{v * 100:.2f}%"
    if kind == "currency":
        return f"{v:,.2f}"
    if kind == "compact":
        return format_money_compact(v)
    if kind == "int":
        return f"{int(round(v)):,}"
    return f"{v:,.2f}"


# --------------------------------------------------------------------------- #
# Evidence-panel rows
# --------------------------------------------------------------------------- #
#: (label, metric suffix, display kind) for the risk panel.
RISK_ROW_SPEC: tuple[tuple[str, str, str], ...] = (
    ("Price", "price", "currency"),
    ("Annualized volatility (trailing 252d)", "annualized_vol", "pct"),
    ("Maximum drawdown (trailing 252d)", "max_drawdown", "pct"),
    ("Beta vs benchmark", "beta", "num"),
    ("Benchmark", "benchmark", "text"),
    ("Historical VaR 95% (1-day)", "var_95_hist", "pct"),
    ("Historical VaR 99% (1-day)", "var_99_hist", "pct"),
    ("Parametric VaR 95% (1-day)", "var_95_param", "pct"),
    ("Parametric VaR 99% (1-day)", "var_99_param", "pct"),
    ("ATR (14)", "atr_14", "currency"),
    ("Stop 1.5x ATR", "stop_1_5x", "currency"),
    ("Stop 2.0x ATR", "stop_2x", "currency"),
    ("Selected stop", "selected_stop", "currency"),
    ("Stop distance", "stop_distance", "currency"),
    ("Account equity", "account_equity", "currency"),
    ("Risk budget per trade", "risk_budget", "currency"),
    ("Risk per trade", "risk_per_trade", "pct"),
    ("Max position cap", "max_position_pct", "pct"),
    ("Shares by risk budget", "shares_by_risk", "int"),
    ("Shares by position cap", "shares_by_cap", "int"),
    ("Recommended shares (min of both)", "recommended_shares", "int"),
    ("Position value", "position_value", "currency"),
    ("Position % of equity", "position_pct", "pct"),
    ("Risk at stop", "risk_at_stop", "currency"),
)

#: (label, metric suffix, display kind) for the daily/weekly technical panel.
TECHNICAL_ROW_SPEC: tuple[tuple[str, str, str], ...] = (
    ("Close", "close", "currency"),
    ("EMA 9", "ema_9", "currency"),
    ("EMA 20", "ema_20", "currency"),
    ("EMA 50", "ema_50", "currency"),
    ("EMA 200", "ema_200", "currency"),
    ("RSI (14, Wilder)", "rsi_14", "num"),
    ("MACD", "macd", "num"),
    ("MACD signal", "macd_signal", "num"),
    ("MACD histogram", "macd_hist", "num"),
    ("Bollinger upper", "bb_upper", "currency"),
    ("Bollinger middle", "bb_mid", "currency"),
    ("Bollinger lower", "bb_lower", "currency"),
    ("ATR (14)", "atr_14", "currency"),
    ("ATR % of price", "atr_pct", "pct"),
    ("Swing high", "swing_high", "currency"),
    ("Swing low", "swing_low", "currency"),
    ("Trend (EMA structure)", "trend", "text"),
)

#: (label, metric suffix/ID, display kind) for the fundamental snapshot panel.
FUNDAMENTAL_ROW_SPEC: tuple[tuple[str, str, str], ...] = (
    ("Revenue", "fund.revenue", "compact"),
    ("Gross profit", "fund.gross_profit", "compact"),
    ("Operating income", "fund.operating_income", "compact"),
    ("EBITDA", "fund.ebitda", "compact"),
    ("Net income", "fund.net_income", "compact"),
    ("Operating cash flow", "fund.operating_cash_flow", "compact"),
    ("Capex (outflow)", "fund.capex", "compact"),
    ("Free cash flow", "fund.free_cash_flow", "compact"),
    ("Total assets", "fund.total_assets", "compact"),
    ("Total liabilities", "fund.total_liabilities", "compact"),
    ("Total equity (parent)", "fund.total_equity", "compact"),
    ("Total debt", "fund.total_debt", "compact"),
    ("Current ratio", "ratio.current_ratio", "num"),
    ("Quick ratio", "ratio.quick_ratio", "num"),
    ("Debt / equity", "ratio.debt_to_equity", "num"),
    ("Net debt / EBITDA", "ratio.net_debt_to_ebitda", "num"),
    ("Gross margin", "ratio.gross_margin", "pct"),
    ("Operating margin", "ratio.operating_margin", "pct"),
    ("Net margin", "ratio.net_margin", "pct"),
    ("ROE", "ratio.roe", "pct"),
    ("Cash conversion (OCF / NI)", "ratio.cash_conversion", "pct"),
)


def _rows_from_spec(
    packet: EvidencePacket, spec: tuple[tuple[str, str, str], ...], *, prefix: str = ""
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for label, metric_suffix, kind in spec:
        metric_id = f"{prefix}{metric_suffix}" if prefix else metric_suffix
        if metric_id not in packet.metrics:
            continue
        value = packet.metrics[metric_id]
        rows.append(
            {
                "Metric": label,
                "Value": format_metric_value(value, kind),
                "Source": packet.metric_sources.get(metric_id, "n/a"),
            }
        )
    return rows


def risk_rows(packet: EvidencePacket) -> list[dict[str, str]]:
    """Risk & position-sizing panel rows (metric, formatted value, provenance)."""
    return _rows_from_spec(packet, RISK_ROW_SPEC, prefix="risk.")


def technical_rows(packet: EvidencePacket) -> list[dict[str, str]]:
    """Multi-timeframe technical panel rows (daily rows, then weekly rows)."""
    rows = _rows_from_spec(packet, TECHNICAL_ROW_SPEC, prefix="tech.daily.")
    for row in rows:
        row["Metric"] = f"Daily · {row['Metric']}"
    weekly_labels = {
        "Close": "Close",
        "EMA 20": "EMA 20",
        "EMA 50": "EMA 50",
        "RSI (14, Wilder)": "RSI (14)",
        "Trend (EMA structure)": "Trend",
    }
    weekly_spec = tuple(
        (label, suffix, kind) for label, suffix, kind in TECHNICAL_ROW_SPEC if label in weekly_labels
    )
    for row in _rows_from_spec(packet, weekly_spec, prefix="tech.weekly."):
        row["Metric"] = f"Weekly · {row['Metric']}"
        rows.append(row)
    for label, metric_id, kind in (
        ("Support (recent swing lows)", "tech.support", "currency"),
        ("Resistance (recent swing highs)", "tech.resistance", "currency"),
    ):
        if metric_id in packet.metrics:
            rows.append(
                {
                    "Metric": label,
                    "Value": format_metric_value(packet.metrics[metric_id], kind),
                    "Source": packet.metric_sources.get(metric_id, "n/a"),
                }
            )
    return rows


def fundamental_rows(packet: EvidencePacket) -> list[dict[str, str]]:
    """Fundamental snapshot rows (canonical statement + deterministic ratios)."""
    return _rows_from_spec(packet, FUNDAMENTAL_ROW_SPEC)


# --------------------------------------------------------------------------- #
# Predictions table
# --------------------------------------------------------------------------- #
def prediction_table(predictions: list[Prediction], outcomes: list[Outcome]) -> list[dict[str, Any]]:
    """Join predictions with their resolved horizon outcomes (newest session first)."""
    by_pred: dict[str, dict[int, Outcome]] = {}
    for outcome in outcomes:
        by_pred.setdefault(outcome.prediction_id, {})[outcome.horizon_days] = outcome

    rows: list[dict[str, Any]] = []
    for pred in sorted(predictions, key=lambda p: (p.as_of_session, p.ticker, p.prediction_id), reverse=True):
        resolved = by_pred.get(pred.prediction_id, {})
        primary = resolved.get(pred.horizon_primary_days)
        secondary_h = pred.horizon_secondary_days
        secondary = resolved.get(secondary_h) if secondary_h is not None else None
        # Keep a stable secondary column label even for discovery calls (no 1d horizon).
        secondary_col_h = secondary_h if secondary_h is not None else 1
        rows.append(
            {
                "Session": pred.as_of_session.isoformat(),
                "Ticker": pred.ticker,
                "Series": pred.series,
                "Call": pred.direction.value,
                "Confidence": round(pred.confidence, 3),
                "Deadband (primary)": f"{pred.deadband * 100:.2f}%",
                f"{pred.horizon_primary_days}d outcome": primary.label.value if primary else "pending",
                f"{pred.horizon_primary_days}d return": (
                    f"{primary.return_frac * 100:+.2f}%" if primary else ""
                ),
                f"{secondary_col_h}d outcome": (
                    (secondary.label.value if secondary else "pending")
                    if secondary_h is not None
                    else ""
                ),
                f"{secondary_col_h}d return": (
                    (f"{secondary.return_frac * 100:+.2f}%" if secondary else "")
                    if secondary_h is not None
                    else ""
                ),
                "Triggers": ", ".join(pred.trigger_news_ids),
                "Prediction ID": pred.prediction_id,
            }
        )
    return rows


def engine_quality_summary(
    runs: list[ResearchRunRecord],
    predictions: list[Prediction],
    outcomes: list[Outcome],
) -> dict[str, Any]:
    """Compute deterministic engine-quality and prediction-coverage metrics across all runs."""
    n_runs = len(runs)
    audit_pass_rate = sum(1 for r in runs if r.audit.passed) / n_runs if n_runs else None
    mean_numeric_pass_rate = sum(r.audit.pass_rate for r in runs) / n_runs if n_runs else None
    citation_complete_rate = (
        sum(1 for r in runs if not r.audit.missing_citations and not r.audit.invalid_citations) / n_runs
        if n_runs
        else None
    )
    metadata_ok_rate = sum(1 for r in runs if r.audit.metadata_ok) / n_runs if n_runs else None
    first_pass_rate = (
        sum(1 for r in runs if r.audit.passed and (r.audit_attempts or 1) == 1) / n_runs
        if n_runs
        else None
    )
    identity_runs = [r for r in runs if r.packet.audit is not None]
    identity_pass_rate = (
        sum(1 for r in identity_runs if r.packet.audit and r.packet.audit.identities_passed) / len(identity_runs)
        if identity_runs
        else None
    )
    costs = [r.cost_usd for r in runs if r.cost_usd is not None]
    total_cost_usd = sum(costs) if costs else None

    primary_outcomes = {
        o.prediction_id: o
        for o in outcomes
        if any(p.prediction_id == o.prediction_id and p.horizon_primary_days == o.horizon_days for p in predictions)
    }
    n_predictions = len(predictions)
    n_resolved_primary = len(primary_outcomes)
    n_pending_primary = max(0, n_predictions - n_resolved_primary)
    live_predictions = sum(1 for p in predictions if p.model_slug and p.model_slug != "stub")
    stub_predictions = sum(1 for p in predictions if p.model_slug == "stub")

    tickers = sorted({p.ticker for p in predictions} | {r.ticker for r in runs})
    by_ticker: list[dict[str, Any]] = []
    for tkr in tickers:
        t_preds = [p for p in predictions if p.ticker == tkr]
        t_resolved = [(p, primary_outcomes[p.prediction_id]) for p in t_preds if p.prediction_id in primary_outcomes]
        t_acc = (
            sum(1 for p, o in t_resolved if p.direction == o.label) / len(t_resolved)
            if t_resolved
            else None
        )
        t_runs = [r for r in runs if r.ticker == tkr]
        t_audit = sum(1 for r in t_runs if r.audit.passed) / len(t_runs) if t_runs else None
        t_num = sum(r.audit.pass_rate for r in t_runs) / len(t_runs) if t_runs else None
        t_id_runs = [r for r in t_runs if r.packet.audit is not None]
        t_ident = (
            sum(1 for r in t_id_runs if r.packet.audit and r.packet.audit.identities_passed) / len(t_id_runs)
            if t_id_runs
            else None
        )
        by_ticker.append(
            {
                "Ticker": tkr,
                "Predictions": len(t_preds),
                "Resolved (5d)": len(t_resolved),
                "5d Accuracy": f"{t_acc:.1%}" if t_acc is not None else "n/a",
                "Research runs": len(t_runs),
                "Audit pass": f"{t_audit:.1%}" if t_audit is not None else "n/a",
                "Numeric grounding": f"{t_num:.1%}" if t_num is not None else "n/a",
                "Accounting identities": f"{t_ident:.1%}" if t_ident is not None else "n/a",
            }
        )

    return {
        "n_runs": n_runs,
        "audit_pass_rate": audit_pass_rate,
        "mean_numeric_pass_rate": mean_numeric_pass_rate,
        "citation_complete_rate": citation_complete_rate,
        "metadata_ok_rate": metadata_ok_rate,
        "first_pass_rate": first_pass_rate,
        "identity_pass_rate": identity_pass_rate,
        "total_cost_usd": total_cost_usd,
        "n_predictions": n_predictions,
        "n_resolved_primary": n_resolved_primary,
        "n_pending_primary": n_pending_primary,
        "live_predictions": live_predictions,
        "stub_predictions": stub_predictions,
        "by_ticker": by_ticker,
    }


# --------------------------------------------------------------------------- #
# Offline demo
# --------------------------------------------------------------------------- #
def demo_weekly_sessions(
    prices: pd.DataFrame, *, n_weeks: int = DEMO_WEEKLY_COUNT, horizon_days: int = DEMO_HORIZON_DAYS
) -> list[date]:
    """Most recent Friday sessions that have at least ``horizon_days`` later bars available.

    Used by the offline demo so every recorded call can actually be resolved against the
    bundled fixtures; later bars are only used for resolution, never for a call's evidence.
    """
    if prices is None or len(prices) == 0:
        return []
    idx = list(prices.index)
    eligible = [
        ts.date() for pos, ts in enumerate(idx) if ts.weekday() == 4 and pos + horizon_days < len(idx)
    ]
    return eligible[-n_weeks:]


def latest_event_entry(providers: Providers, tickers: list[str]) -> date | None:
    """Entry session of the most recent high-materiality disclosure in the fixtures."""
    sessions_prices = providers.market.get_prices("SPY")
    sessions = [ts.date() for ts in sessions_prices.index]
    if not sessions:
        return None
    end = sessions[-1]
    cutoff = datetime.combine(end, time(23, 59, 59), tzinfo=UTC)
    try:
        news = providers.news.get_news(
            tickers, as_of=cutoff, since=end - timedelta(days=DEMO_EVENT_LOOKBACK_DAYS), limit=500
        )
    except Exception:  # noqa: BLE001 — optional demo step
        return None
    highs = sorted((n for n in news if n.materiality == "high"), key=lambda n: n.published_at)
    for item in reversed(highs):
        entry = event_entry_session(item.published_at, sessions)
        if entry is None:
            continue
        pos = sessions.index(entry)
        if pos + 1 < len(sessions):  # at least one later session so resolution can begin
            return entry
    return None


def run_offline_demo(
    store: CopilotStore,
    *,
    tickers: tuple[str, ...] | list[str] = DEFAULT_WATCHLIST,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Populate ``store`` with a fully offline demo log (fixtures + stub LLM, no network).

    Records up to :data:`DEMO_WEEKLY_COUNT` weekly primary calls per ticker on recent Fridays
    whose 5-day horizon has closed in the fixtures, one event-triggered batch on the latest
    high-materiality 8-K, then resolves all closed horizons. Idempotent: existing prediction
    IDs are skipped without any LLM call.
    """
    settings = settings or get_settings()
    wanted = [t.upper() for t in tickers]
    providers = default_providers(offline=True, tickers=wanted, settings=settings)
    spy = providers.market.get_prices("SPY")
    weekly_rows: list[dict[str, Any]] = []
    for session in demo_weekly_sessions(spy):
        weekly_rows.extend(
            run_weekly(
                store,
                as_of=session,
                tickers=wanted,
                providers=providers,
                offline=True,
                settings=settings,
            )
        )
    event_rows: list[dict[str, Any]] = []
    event_entry = latest_event_entry(providers, wanted)
    if event_entry is not None:
        event_rows = run_events(
            store,
            as_of=event_entry,
            tickers=wanted,
            providers=providers,
            offline=True,
            lookback_days=DEMO_EVENT_WINDOW_DAYS,
            settings=settings,
        )
    resolved = resolve_pending(store, market_provider=providers.market, settings=settings)
    return {
        "db_path": str(store.db_path),
        "weekly": weekly_rows,
        "event": event_rows,
        "event_entry_session": event_entry.isoformat() if event_entry else None,
        "n_resolved": len(resolved),
        "n_predictions": store.count_predictions(),
    }


__all__ = [
    "DEMO_EVENT_LOOKBACK_DAYS",
    "DEMO_EVENT_WINDOW_DAYS",
    "DEMO_HORIZON_DAYS",
    "DEMO_WEEKLY_COUNT",
    "FUNDAMENTAL_ROW_SPEC",
    "RISK_ROW_SPEC",
    "TECHNICAL_ROW_SPEC",
    "DashboardData",
    "DashboardSnapshot",
    "ai_snapshot",
    "audit_flags",
    "demo_weekly_sessions",
    "engine_quality_from_summaries",
    "engine_quality_summary",
    "filter_ai_only",
    "format_metric_value",
    "format_money_compact",
    "fundamental_rows",
    "latest_event_entry",
    "latest_run",
    "load_dashboard",
    "load_dashboard_snapshot",
    "prediction_table",
    "prediction_table_payload",
    "price_frame",
    "price_series",
    "risk_rows",
    "run_offline_demo",
    "runs_payload",
    "snapshot_scorecards",
    "technical_rows",
]
