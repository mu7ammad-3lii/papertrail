"""Deterministic daily and weekly reports for the autonomous paper-trading loop.

Every number is computed in Python from the SQLite ledger and frozen prediction/outcome
records. No LLM is called: the optional narrative layer is intentionally absent here so the
report cannot drift from the audited numbers. Reports are emitted as Markdown, JSON and a
small pure-Python PDF (no reportlab/fpdf dependency) into ``data/reports`` (configurable).

Weekly report sections cover the calibration curve, Brier/log-loss/ECE with confidence
intervals and baselines, virtual P&L versus SPY, drawdown, turnover, cost drag, audit
statistics, failure modes, incidents, versioned deterministic lessons and honest claims
about what the sample can and cannot support.
"""

from __future__ import annotations

import json
import textwrap
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from copilot.config import BENCHMARK_TICKER, Settings, get_settings
from copilot.predict.calibration import (
    N_CALIBRATION_MIN,
    N_SKILL_CLAIM,
    calibration_status,
    calibration_status_note,
    next_threshold,
)
from copilot.predict.contract import (
    DAILY_SERIES,
    PRIMARY_SERIES,
    RESEARCH_ONLY_DISCLAIMER,
)
from copilot.predict.paper import (
    COHORTS,
    PAPER_STARTING_CASH,
    is_last_session_of_week,
    latest_expected_session,
    paper_summary,
    trading_sessions,
)
from copilot.predict.scoring import scorecards
from copilot.schemas.predictions import Outcome, OutcomeReview, Prediction, Scorecard
from copilot.storage import CopilotStore

LESSONS_VERSION = "lessons-v1"
PAPER_DISCLAIMER = (
    f"{RESEARCH_ONLY_DISCLAIMER} This is a virtual paper-trading simulation only: "
    "no real orders are placed, no broker is contacted, and nothing here is investment advice."
)
WEEKLY_CADENCE_TARGETS = (
    "At 25 audited calls/session: 2 weeks ~= 200-225 resolved calls (provisional gate), "
    "3 weeks ~= 250-300, and 500 validated-gate calls ~= 4-5 weeks."
)
HONEST_CLAIM_BASE = (
    "Two to three weeks of calls is a provisional harness-validation sample, not proven alpha."
)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _fmt_pct(value: float | None, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed else ""
    return f"{float(value) * 100:{sign}.{digits}f}%"


def _fmt_num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_money(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):,.2f}"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _scorecards_for(
    predictions: Sequence[Prediction],
    outcomes: Sequence[Outcome],
    *,
    market_provider: Any | None,
    cutoff: date,
) -> list[Scorecard]:
    """Scorecards using only records known by ``cutoff`` (no future outcomes)."""
    filtered_preds = [p for p in predictions if p.as_of_session <= cutoff]
    filtered_outcomes = [o for o in outcomes if o.exit_session <= cutoff]
    resolved_ids = {o.prediction_id for o in filtered_outcomes}
    tickers = sorted({p.ticker for p in filtered_preds if p.prediction_id in resolved_ids})
    prices: dict[str, Any] = {}
    if market_provider is not None:
        for ticker in tickers:
            try:
                prices[ticker] = market_provider.get_prices(ticker, as_of=cutoff)
            except TypeError:
                try:
                    prices[ticker] = market_provider.get_prices(ticker)
                except Exception:  # noqa: BLE001 — momentum baseline is optional
                    continue
            except Exception:  # noqa: BLE001 — momentum baseline is optional
                continue
    return scorecards(filtered_preds, filtered_outcomes, prices_by_ticker=prices or None)


def _scorecard_dict(card: Scorecard) -> dict[str, Any]:
    data = card.model_dump(mode="json")
    # Keep the JSON report compact while retaining all calibration fields.
    data["calibration_bins"] = data.pop("calibration", [])
    return data


def _gate_summary(cards: Sequence[Scorecard], predictions: Sequence[Prediction], outcomes: Sequence[Outcome]) -> dict[str, Any]:
    non_stub = [p for p in predictions if p.model_slug != "stub"]
    resolved_ids = {o.prediction_id for o in outcomes}
    total_resolved = sum(1 for p in predictions if p.prediction_id in resolved_ids)
    total_resolved_non_stub = sum(1 for p in non_stub if p.prediction_id in resolved_ids)
    return {
        "total_resolved_calls": total_resolved,
        "total_resolved_non_stub": total_resolved_non_stub,
        "overall_status": calibration_status(total_resolved),
        "overall_status_note": calibration_status_note(total_resolved),
        "overall_next_threshold": next_threshold(total_resolved),
        "n_calibration_min": N_CALIBRATION_MIN,
        "n_skill_claim": N_SKILL_CLAIM,
        "slices": [
            {
                "series": c.series,
                "horizon_days": c.horizon_days,
                "n_predictions": c.n_predictions,
                "n_resolved": c.n_resolved,
                "coverage": c.coverage,
                "accuracy": c.accuracy,
                "ci_low": c.ci_low,
                "ci_high": c.ci_high,
                "brier": c.brier,
                "log_loss": c.log_loss,
                "ece": c.ece,
                "status": c.calibration_status,
                "status_note": c.calibration_status_note,
                "next_threshold": next_threshold(c.n_resolved),
            }
            for c in cards
        ],
    }


def _paper_snapshot_at(store: CopilotStore, cohort: str, cutoff: date) -> Any | None:
    snaps = [s for s in store.list_paper_snapshots(cohort=cohort) if s.session <= cutoff]
    return snaps[-1] if snaps else None


def _filtered_paper_summary(store: CopilotStore, cutoff: date) -> dict[str, Any]:
    """Paper summary limited to rows whose session is on/before ``cutoff``."""
    raw = paper_summary(store)
    out: dict[str, Any] = {
        "starting_cash": raw["starting_cash"],
        "position_pct": raw["position_pct"],
        "slippage_bps": raw["slippage_bps"],
        "commission_per_share": raw["commission_per_share"],
        "min_commission": raw["min_commission"],
        "cohorts": {},
    }
    for cohort in COHORTS:
        cohort_info = dict(raw["cohorts"][cohort])
        snaps = [
            s.model_dump(mode="json")
            for s in store.list_paper_snapshots(cohort=cohort)
            if s.session <= cutoff
        ]
        latest = snaps[-1] if snaps else None
        closes = [
            c for c in store.list_paper_closes(cohort=cohort) if c.exit_session <= cutoff
        ]
        fills = [f for f in store.list_paper_fills(cohort=cohort) if f.session <= cutoff]
        orders = [
            o for o in store.list_paper_orders(cohort=cohort) if o.signal_session <= cutoff
        ]
        filled_ids = {f.order_id for f in fills}
        closed_pos_ids = {c.position_id for c in closes}
        open_pos = [
            p
            for p in store.list_paper_positions(cohort=cohort)
            if p.entry_session <= cutoff and p.position_id not in closed_pos_ids
        ]
        skipped = {
            s.order_id: s
            for s in store.list_paper_order_skips()
            if any(o.order_id == s.order_id for o in orders)
        }
        pending = [
            o for o in orders if o.order_id not in filled_ids and o.order_id not in skipped
        ]
        benchmark_return = None
        snapshots_until = [
            s for s in store.list_paper_snapshots(cohort=cohort) if s.session <= cutoff
        ]
        if snapshots_until:
            first, last = snapshots_until[0], snapshots_until[-1]
            if first.benchmark_close and last.benchmark_close:
                benchmark_return = last.benchmark_close / first.benchmark_close - 1.0
        if latest is not None:
            nav = float(latest["nav"])
            realized = float(latest["realized_pnl_cum"])
            unrealized = float(latest["unrealized_pnl"])
            costs = float(latest["costs_cum"])
            turnover = float(latest["turnover_cum"])
            drawdown = float(latest["drawdown"])
            latest_session = latest["session"]
        else:
            nav = PAPER_STARTING_CASH
            realized = unrealized = costs = turnover = drawdown = 0.0
            latest_session = None
        cohort_info.update(
            {
                "latest": latest,
                "latest_session": latest_session,
                "snapshots": snaps[-60:],
                "nav": nav,
                "total_return": (nav / PAPER_STARTING_CASH - 1.0) if latest else 0.0,
                "net_pnl": (nav - PAPER_STARTING_CASH) if latest else 0.0,
                "benchmark_return": benchmark_return,
                "excess_return": (
                    (nav / PAPER_STARTING_CASH - 1.0) - benchmark_return
                    if latest and benchmark_return is not None
                    else None
                ),
                "open_positions": len(open_pos),
                "pending_orders": len(pending),
                "orders": len(orders),
                "fills": len(fills),
                "skips": len(skipped),
                "closes": len(closes),
                "realized_pnl": realized,
                "unrealized_pnl": unrealized,
                "costs_cum": costs,
                "cost_drag": (costs / PAPER_STARTING_CASH) if latest else 0.0,
                "turnover_cum": turnover,
                "drawdown": drawdown,
                "open_positions_detail": [p.model_dump(mode="json") for p in open_pos],
            }
        )
        out["cohorts"][cohort] = cohort_info
    return out


def _predictions_by_id(predictions: Sequence[Prediction]) -> dict[str, Prediction]:
    return {p.prediction_id: p for p in predictions}


def _outcome_rows(
    outcomes: Sequence[Outcome],
    predictions: Sequence[Prediction],
    reviews: Sequence[OutcomeReview],
    *,
    exit_session: date | None = None,
    cutoff: date | None = None,
) -> list[dict[str, Any]]:
    pred_map = _predictions_by_id(predictions)
    review_map = {(r.prediction_id, r.horizon_days): r for r in reviews}
    rows: list[dict[str, Any]] = []
    for outcome in sorted(outcomes, key=lambda o: (o.exit_session, o.prediction_id, o.horizon_days)):
        if exit_session is not None and outcome.exit_session != exit_session:
            continue
        if cutoff is not None and outcome.exit_session > cutoff:
            continue
        pred = pred_map.get(outcome.prediction_id)
        if pred is None:
            continue
        review = review_map.get((outcome.prediction_id, outcome.horizon_days))
        rows.append(
            {
                "prediction_id": outcome.prediction_id,
                "ticker": pred.ticker,
                "series": pred.series,
                "direction": pred.direction.value,
                "confidence": pred.confidence,
                "horizon_days": outcome.horizon_days,
                "entry_session": outcome.entry_session.isoformat(),
                "exit_session": outcome.exit_session.isoformat(),
                "entry_close": outcome.entry_close,
                "exit_close": outcome.exit_close,
                "return_frac": outcome.return_frac,
                "deadband": outcome.deadband,
                "label": outcome.label.value,
                "hit": pred.direction == outcome.label,
                "failure_mode": review.failure_mode if review else None,
                "benchmark_return": review.benchmark_return if review else None,
                "note": review.note if review else "",
            }
        )
    return rows


def _call_rows(
    predictions: Sequence[Prediction],
    attempts: Sequence[Any],
    session: date,
) -> list[dict[str, Any]]:
    attempt_by_ticker = {a.ticker: a for a in attempts}
    pred_by_id = {p.prediction_id: p for p in predictions}
    tickers = sorted(set(attempt_by_ticker) | {p.ticker for p in predictions})
    rows: list[dict[str, Any]] = []
    for ticker in tickers:
        attempt = attempt_by_ticker.get(ticker)
        pred = pred_by_id.get(attempt.prediction_id) if attempt and attempt.prediction_id else None
        if pred is None:
            pred = next(
                (
                    p
                    for p in predictions
                    if p.ticker == ticker and p.as_of_session == session
                ),
                None,
            )
        rows.append(
            {
                "ticker": ticker,
                "attempt_id": attempt.attempt_id if attempt else None,
                "attempt_status": attempt.status if attempt else "unrecorded",
                "audit_passed": attempt.audit_passed if attempt else None,
                "error": attempt.error if attempt else None,
                "prediction_id": pred.prediction_id if pred else None,
                "series": pred.series if pred else DAILY_SERIES,
                "direction": pred.direction.value if pred else None,
                "confidence": pred.confidence if pred else None,
                "calibrated_confidence": pred.calibrated_confidence if pred else None,
                "deadband": pred.deadband if pred else None,
                "horizon_primary_days": pred.horizon_primary_days if pred else None,
                "rationale": pred.rationale if pred else "",
                "model_slug": pred.model_slug if pred else None,
            }
        )
    return rows


def _session_paper_activity(store: CopilotStore, session: date) -> dict[str, Any]:
    fills = [f for f in store.list_paper_fills() if f.session == session]
    closes = [c for c in store.list_paper_closes() if c.exit_session == session]
    orders = [o for o in store.list_paper_orders() if o.signal_session == session]
    order_map = {o.order_id: o for o in store.list_paper_orders()}
    session_order_ids = {
        o.order_id for o in orders
    } | {f.order_id for f in fills} | {c.order_id for c in closes}
    skips = [
        s
        for s in store.list_paper_order_skips()
        if s.order_id in session_order_ids
        or (s.order_id in order_map and order_map[s.order_id].planned_entry_session == session)
    ]
    snapshots = [s for s in store.list_paper_snapshots() if s.session == session]
    what_worked: list[dict[str, Any]] = []
    what_didnt: list[dict[str, Any]] = []
    for close in closes:
        row = {
            "ticker": close.ticker,
            "cohort": close.cohort,
            "side": close.side,
            "prediction_id": close.prediction_id,
            "entry_session": next(
                (
                    p.entry_session.isoformat()
                    for p in store.list_paper_positions(cohort=close.cohort)
                    if p.position_id == close.position_id
                ),
                None,
            ),
            "exit_session": close.exit_session.isoformat(),
            "return_pct": close.return_pct,
            "net_pnl": close.net_pnl,
        }
        (what_worked if close.net_pnl >= 0 else what_didnt).append(row)
    return {
        "fills": [f.model_dump(mode="json") for f in fills],
        "closes": [c.model_dump(mode="json") for c in closes],
        "orders_created": [o.model_dump(mode="json") for o in orders],
        "skips": [
            PaperSkipView(s.order_id, s.reason, s.recorded_at.isoformat()).as_dict()
            for s in skips
        ],
        "snapshots": [s.model_dump(mode="json") for s in snapshots],
        "what_worked": what_worked,
        "what_didnt": what_didnt,
    }


class PaperSkipView:
    """Small serialisable view of a skipped virtual order (no schema dependency)."""

    def __init__(self, order_id: str, reason: str, recorded_at: str) -> None:
        self.order_id = order_id
        self.reason = reason
        self.recorded_at = recorded_at

    def as_dict(self) -> dict[str, str]:
        return {
            "order_id": self.order_id,
            "reason": self.reason,
            "recorded_at": self.recorded_at,
        }


# --------------------------------------------------------------------------- #
# Daily report builder
# --------------------------------------------------------------------------- #
def build_daily_report(
    store: CopilotStore,
    *,
    session: date | None = None,
    as_of: date | None = None,
    market_provider: Any | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build the deterministic daily report payload for one trading session."""
    anchor = session or latest_expected_session(as_of or (now_utc or datetime.now(UTC)).date())
    now = now_utc or datetime.now(UTC)
    all_predictions = store.list_predictions()
    all_outcomes = store.list_outcomes()
    reviews = store.list_outcome_reviews()
    daily_predictions = [
        p
        for p in all_predictions
        if p.series == DAILY_SERIES and p.as_of_session == anchor
    ]
    attempts = store.list_call_attempts(as_of_session=anchor, series=DAILY_SERIES)
    scan = store.get_pool_scan(anchor)
    calls = _call_rows(daily_predictions, attempts, anchor)
    attempt_counts = dict(Counter(a.status for a in attempts))
    if scan is not None:
        selected = list(scan.selected)
        ranking = list(scan.ranking)
    else:
        selected = []
        ranking = []
    recorded_or_dup = sum(
        1 for a in attempts if a.status in {"recorded", "duplicate"}
    )
    call_slot_coverage = (
        recorded_or_dup / len(selected) if selected else None
    )
    selected_rows = [row for row in ranking if row.get("selected")]
    excluded_rows = [row for row in ranking if not row.get("selected")]
    resolved_rows = _outcome_rows(
        all_outcomes, all_predictions, reviews, exit_session=anchor
    )
    resolved_daily = [r for r in resolved_rows if r["series"] == DAILY_SERIES]
    resolved_hits = sum(1 for r in resolved_rows if r["hit"])
    cards = _scorecards_for(
        all_predictions, all_outcomes, market_provider=market_provider, cutoff=anchor
    )
    paper = _filtered_paper_summary(store, anchor)
    activity = _session_paper_activity(store, anchor)
    gates = _gate_summary(
        cards,
        [p for p in all_predictions if p.as_of_session <= anchor],
        [o for o in all_outcomes if o.exit_session <= anchor],
    )
    daily_slice = next(
        (c for c in cards if c.series == DAILY_SERIES and c.horizon_days == 1), None
    )
    honest_claims = [
        PAPER_DISCLAIMER,
        WEEKLY_CADENCE_TARGETS,
        HONEST_CLAIM_BASE,
        (
            f"Daily series: {daily_slice.n_resolved if daily_slice else 0} resolved call(s), "
            f"status={daily_slice.calibration_status if daily_slice else 'insufficient'}. "
            "No alpha claim is made."
        ),
    ]
    return {
        "report_type": "daily",
        "session": anchor.isoformat(),
        "generated_at": now.isoformat(),
        "paper_only": True,
        "disclaimer": PAPER_DISCLAIMER,
        "pool_scan": scan.model_dump(mode="json") if scan is not None else None,
        "selection": {
            "scan_present": scan is not None,
            "pool_name": scan.pool_name if scan else None,
            "pool_size": scan.pool_size if scan else None,
            "screened": scan.screened if scan else 0,
            "call_slots": scan.call_slots if scan else None,
            "selected": selected,
            "selected_ranked": selected_rows,
            "top_of_pool": ranking[: max(len(selected), 25)],
            "excluded_count": len(excluded_rows),
            "excluded_reasons": dict(
                Counter(
                    str(row.get("exclusion_reason") or "unknown") for row in excluded_rows
                )
            ),
            "warnings": list(scan.warnings) if scan else [],
        },
        "calls": calls,
        "call_attempt_counts": attempt_counts,
        "call_slot_coverage": call_slot_coverage,
        "call_slots_selected": len(selected),
        "resolved": resolved_rows,
        "resolved_summary": {
            "n": len(resolved_rows),
            "hits": resolved_hits,
            "misses": len(resolved_rows) - resolved_hits,
            "daily_series_n": len(resolved_daily),
        },
        "paper": {
            "summary": paper,
            "session_activity": activity,
        },
        "gates": gates,
        "scorecards": [_scorecard_dict(c) for c in cards],
        "honest_claims": honest_claims,
    }


def _daily_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    session = report["session"]
    lines.append(f"# Daily Paper-Trading Research Report — {session}")
    lines.append("")
    lines.append(f"> {report['disclaimer']}")
    lines.append("")
    lines.append("## 1. Pool scan & selection")
    scan = report.get("selection") or {}
    if not scan.get("scan_present"):
        lines.append("- No pool scan recorded for this session.")
    else:
        lines.append(
            f"- Pool **{scan['pool_name']}** ({scan['pool_size']} names); screened "
            f"**{scan['screened']}**; selected **{len(scan['selected'])}** of "
            f"{scan['call_slots']} call slots."
        )
        lines.append(f"- Selected: {', '.join(scan['selected']) or 'none'}")
        lines.append(
            f"- Excluded: {scan['excluded_count']} name(s); reasons: "
            + ", ".join(f"{k}={v}" for k, v in scan["excluded_reasons"].items())
        )
        if scan.get("warnings"):
            lines.append(f"- Scan warnings: {'; '.join(scan['warnings'])}")
        lines.append("")
        lines.append("### Top of frozen ranking")
        lines.append("")
        lines.append("| Rank | Ticker | Selected | Score | Setup | Close | Reason |")
        lines.append("|---:|---|:---:|---:|---|---:|---|")
        for row in (scan.get("top_of_pool") or [])[:25]:
            lines.append(
                f"| {row.get('rank', '')} | {row.get('ticker', '')} | "
                f"{'yes' if row.get('selected') else 'no'} | "
                f"{_fmt_num(row.get('score'), 3)} | {row.get('setup_tag', '')} | "
                f"{_fmt_money(row.get('close'))} | "
                f"{row.get('exclusion_reason') or ', '.join(row.get('reasons') or [])} |"
            )
    lines.append("")
    lines.append("## 2. Audited daily calls (1-day horizon)")
    calls = report.get("calls") or []
    counts = report.get("call_attempt_counts") or {}
    lines.append(
        "- Attempt outcomes: "
        + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none recorded")
    )
    lines.append(
        f"- Call-slot coverage: {_fmt_pct(report.get('call_slot_coverage'))} of "
        f"{report.get('call_slots_selected', 0)} selected slot(s) recorded; missing/rejected "
        "slots are logged coverage misses and never backfilled."
    )
    if calls:
        lines.append("")
        lines.append("| Ticker | Status | Direction | Confidence | Deadband | Prediction ID | Error |")
        lines.append("|---|---|---|---:|---:|---|---|")
        for row in calls:
            lines.append(
                f"| {row['ticker']} | {row['attempt_status']} | "
                f"{row['direction'] or 'n/a'} | "
                f"{_fmt_num(row['confidence'], 3)} | "
                f"{_fmt_pct(row['deadband'])} | {row['prediction_id'] or 'n/a'} | "
                f"{row.get('error') or ''} |"
            )
    lines.append("")
    lines.append("## 3. Virtual orders, fills, exits & portfolio")
    session_activity = (report.get("paper") or {}).get("session_activity") or {}
    lines.append(
        f"- Orders created: {len(session_activity.get('orders_created') or [])}; "
        f"fills: {len(session_activity.get('fills') or [])}; "
        f"closes: {len(session_activity.get('closes') or [])}; "
        f"skips: {len(session_activity.get('skips') or [])}."
    )
    for cohort, info in ((report.get("paper") or {}).get("summary", {}).get("cohorts") or {}).items():
        lines.append(
            f"- Cohort **{cohort}**: NAV {_fmt_money(info['nav'])} "
            f"(return {_fmt_pct(info['total_return'], signed=True)}, "
            f"net P&L {_fmt_money(info['net_pnl'])}); SPY {_fmt_pct(info['benchmark_return'], signed=True)}; "
            f"open positions {info['open_positions']}; pending orders {info['pending_orders']}; "
            f"costs {_fmt_money(info['costs_cum'])}; turnover {_fmt_money(info['turnover_cum'])}; "
            f"drawdown {_fmt_pct(info['drawdown'], signed=True)}."
        )
    for skip in session_activity.get("skips") or []:
        lines.append(f"- Skipped virtual order `{skip['order_id']}`: {skip['reason']}")
    worked = session_activity.get("what_worked") or []
    didnt = session_activity.get("what_didnt") or []
    lines.append("")
    lines.append("### What worked / what didn't (closed virtual trades today)")
    if worked:
        lines.append(
            "- Worked: "
            + "; ".join(
                f"{r['ticker']} {r['side']} {_fmt_pct(r['return_pct'], signed=True)} "
                f"({_fmt_money(r['net_pnl'])})"
                for r in worked
            )
        )
    else:
        lines.append("- Worked: no winning closed virtual trade today.")
    if didnt:
        lines.append(
            "- Didn't: "
            + "; ".join(
                f"{r['ticker']} {r['side']} {_fmt_pct(r['return_pct'], signed=True)} "
                f"({_fmt_money(r['net_pnl'])})"
                for r in didnt
            )
        )
    else:
        lines.append("- Didn't: no losing closed virtual trade today.")
    lines.append("")
    lines.append("## 4. Resolved research outcomes (exit session = report session)")
    resolved = report.get("resolved") or []
    if resolved:
        lines.append("| Ticker | Series | Call | Conf | Realized | Return | Hit | Failure mode |")
        lines.append("|---|---|---|---:|---|---:|---:|---|")
        for row in resolved:
            lines.append(
                f"| {row['ticker']} | {row['series']} | {row['direction']} | "
                f"{_fmt_num(row['confidence'], 3)} | {row['label']} | "
                f"{_fmt_pct(row['return_frac'], signed=True)} | "
                f"{'yes' if row['hit'] else 'no'} | {row.get('failure_mode') or 'n/a'} |"
            )
    else:
        lines.append("- No prediction outcomes exited on this session.")
    lines.append("")
    lines.append("## 5. Calibration gates & sample progress")
    gates = report.get("gates") or {}
    lines.append(
        f"- Total resolved calls: {gates.get('total_resolved_calls', 0)}; "
        f"overall status: **{gates.get('overall_status', 'insufficient')}**; "
        f"next threshold: {gates.get('overall_next_threshold')}."
    )
    for sl in gates.get("slices") or []:
        lines.append(
            f"- `{sl['series']}` {sl['horizon_days']}d: n={sl['n_resolved']}/{sl['n_predictions']} "
            f"(coverage {_fmt_pct(sl['coverage'])}), accuracy {_fmt_pct(sl['accuracy'])}, "
            f"Brier {_fmt_num(sl['brier'])}, log loss {_fmt_num(sl['log_loss'])}, "
            f"ECE {_fmt_num(sl['ece'])}, status **{sl['status']}**."
        )
    lines.append("")
    lines.append("## 6. Honest claims & limitations")
    for claim in report.get("honest_claims") or []:
        lines.append(f"- {claim}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Weekly report builder
# --------------------------------------------------------------------------- #
def latest_completed_week_end(as_of: date | None = None) -> date:
    """Last NYSE session of the most recent completed (or current Friday) week."""
    anchor = latest_expected_session(as_of or datetime.now(UTC).date())
    if is_last_session_of_week(anchor):
        return anchor
    # Walk back to the previous week's final session.
    prior = anchor - timedelta(days=anchor.weekday() + 3)
    return latest_expected_session(prior)


def _weekly_incidents(
    store: CopilotStore,
    *,
    week_start: date,
    week_end: date,
    predictions: Sequence[Prediction],
) -> list[dict[str, Any]]:
    incidents: list[dict[str, Any]] = []
    pred_map = {p.prediction_id: p for p in predictions}
    for attempt in store.list_call_attempts(series=DAILY_SERIES):
        if week_start <= attempt.as_of_session <= week_end and attempt.status not in {
            "recorded",
            "duplicate",
        }:
            incidents.append(
                {
                    "kind": "call_coverage_miss",
                    "session": attempt.as_of_session.isoformat(),
                    "ticker": attempt.ticker,
                    "status": attempt.status,
                    "detail": attempt.error or "",
                }
            )
    order_map = {o.order_id: o for o in store.list_paper_orders()}
    for skip in store.list_paper_order_skips():
        order = order_map.get(skip.order_id)
        if order is not None and week_start <= order.signal_session <= week_end:
            incidents.append(
                {
                    "kind": "paper_order_skip",
                    "session": order.signal_session.isoformat(),
                    "ticker": order.ticker,
                    "order_id": skip.order_id,
                    "detail": skip.reason,
                }
            )
    for scan in store.list_pool_scans(limit=100):
        if week_start <= scan.as_of_session <= week_end:
            for warning in scan.warnings:
                incidents.append(
                    {
                        "kind": "pool_scan_warning",
                        "session": scan.as_of_session.isoformat(),
                        "detail": warning,
                    }
                )
    runs = [
        r
        for r in store.list_research_runs(limit=5000)
        if week_start <= r.as_of_session <= week_end
    ]
    failed_runs = [r for r in runs if not r.audit_passed]
    for run in failed_runs[:25]:
        incidents.append(
            {
                "kind": "audit_rejected_memo",
                "session": run.as_of_session.isoformat(),
                "ticker": run.ticker,
                "series": run.series,
                "detail": "; ".join(run.audit.warnings[:3]) or "failed deterministic audit",
            }
        )
    if len(failed_runs) > 25:
        incidents.append(
            {
                "kind": "audit_rejected_memo_overflow",
                "detail": f"{len(failed_runs) - 25} additional rejected run(s) in week",
            }
        )
    # Include failure-mode context from any prediction series active in the week.
    _ = pred_map
    return incidents


def _lessons(
    *,
    cards: Sequence[Scorecard],
    failure_modes: Mapping[str, int],
    paper: Mapping[str, Any],
    call_attempts: Mapping[str, int],
) -> dict[str, Any]:
    daily_card = next((c for c in cards if c.series == DAILY_SERIES), None)
    total_attempts = sum(call_attempts.values())
    recorded = call_attempts.get("recorded", 0) + call_attempts.get("duplicate", 0)
    audit_pass = (recorded / total_attempts) if total_attempts else None
    top_failure = max(failure_modes.items(), key=lambda kv: kv[1]) if failure_modes else None
    items = [
        {
            "id": "coverage-v1",
            "lesson": (
                f"Daily call attempts completed at {audit_pass:.1%} of recorded attempts; "
                "missing/rejected calls are logged as coverage misses and never backfilled."
                if audit_pass is not None
                else "No daily call attempts recorded yet; coverage will be reported once the loop runs."
            ),
        },
        {
            "id": "failure-mode-v1",
            "lesson": (
                f"Most common deterministic failure mode: {top_failure[0]} ({top_failure[1]})."
                if top_failure
                else "No resolved outcome reviews yet; failure modes unavailable."
            ),
        },
        {
            "id": "costs-v1",
            "lesson": (
                "Virtual fills include 5 bps slippage and per-share commissions; net P&L is after "
                "explicit costs, but borrow/financing and market impact are not modeled."
            ),
        },
        {
            "id": "calibration-v1",
            "lesson": (
                f"Daily slice status: {daily_card.calibration_status} "
                f"(N={daily_card.n_resolved}); confidence calibration requires "
                f"{N_CALIBRATION_MIN} resolved calls and skill claims require {N_SKILL_CLAIM}."
                if daily_card
                else "Daily calibration slice unavailable."
            ),
        },
    ]
    return {"version": LESSONS_VERSION, "items": items}


def build_weekly_report(
    store: CopilotStore,
    *,
    week_end: date | None = None,
    as_of: date | None = None,
    market_provider: Any | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build the deterministic weekly report (calibration, paper P&L, audit, lessons)."""
    now = now_utc or datetime.now(UTC)
    end = week_end or latest_completed_week_end(as_of or now.date())
    start = end - timedelta(days=end.weekday())
    # Include all NYSE sessions in the week up to ``end`` (handles holidays).
    sessions = trading_sessions(start, end)
    week_start = sessions[0] if sessions else start
    all_predictions = [p for p in store.list_predictions() if p.as_of_session <= end]
    all_outcomes = [o for o in store.list_outcomes() if o.exit_session <= end]
    reviews = store.list_outcome_reviews()
    cards = _scorecards_for(
        all_predictions, all_outcomes, market_provider=market_provider, cutoff=end
    )
    paper = _filtered_paper_summary(store, end)
    gates = _gate_summary(cards, all_predictions, all_outcomes)

    # Daily model audit statistics by research run and call attempts for the week.
    runs = [
        r
        for r in store.list_research_runs(limit=5000)
        if week_start <= r.as_of_session <= end
    ]
    daily_runs = [r for r in runs if r.series == DAILY_SERIES]
    runs_passed = sum(1 for r in runs if r.audit_passed)
    daily_runs_passed = sum(1 for r in daily_runs if r.audit_passed)
    attempts = [
        a
        for a in store.list_call_attempts(series=DAILY_SERIES)
        if week_start <= a.as_of_session <= end
    ]
    all_attempts = store.list_call_attempts(series=DAILY_SERIES)
    attempt_counts = Counter(a.status for a in attempts)
    all_attempt_counts = Counter(a.status for a in all_attempts)
    scans_week = [
        scan for scan in store.list_pool_scans(limit=200) if week_start <= scan.as_of_session <= end
    ]
    scheduled_slots_week = sum(len(scan.selected) for scan in scans_week)
    recorded_slots_week = attempt_counts.get("recorded", 0) + attempt_counts.get("duplicate", 0)

    weekly_reviews = [
        r
        for r in reviews
        if week_start <= r.exit_session <= end
        and r.prediction_id in {p.prediction_id for p in all_predictions}
    ]
    failure_modes = dict(Counter(r.failure_mode for r in weekly_reviews))
    all_failure_modes = dict(Counter(r.failure_mode for r in reviews))

    resolved_week = _outcome_rows(
        all_outcomes, all_predictions, reviews, cutoff=end
    )
    resolved_week = [
        r for r in resolved_week if week_start <= date.fromisoformat(r["exit_session"]) <= end
    ]
    weekly_signals = [
        p
        for p in all_predictions
        if p.series == PRIMARY_SERIES and week_start <= p.as_of_session <= end
    ]
    weekly_orders = [
        o.model_dump(mode="json")
        for o in store.list_paper_orders(cohort="weekly")
        if week_start <= o.signal_session <= end
    ]
    weekly_fills = [
        f.model_dump(mode="json")
        for f in store.list_paper_fills(cohort="weekly")
        if week_start <= f.session <= end
    ]
    weekly_closes = [
        c.model_dump(mode="json")
        for c in store.list_paper_closes(cohort="weekly")
        if week_start <= c.exit_session <= end
    ]

    performance: dict[str, Any] = {}
    for cohort, info in paper["cohorts"].items():
        performance[cohort] = {
            "nav": info["nav"],
            "net_pnl": info["net_pnl"],
            "total_return": info["total_return"],
            "benchmark_ticker": BENCHMARK_TICKER,
            "benchmark_return": info["benchmark_return"],
            "excess_return": info["excess_return"],
            "realized_pnl": info["realized_pnl"],
            "unrealized_pnl": info["unrealized_pnl"],
            "drawdown": info["drawdown"],
            "turnover_cum": info["turnover_cum"],
            "costs_cum": info["costs_cum"],
            "cost_drag": info["cost_drag"],
            "open_positions": info["open_positions"],
            "pending_orders": info["pending_orders"],
            "closed_trades": info["closes"],
        }

    incidents = _weekly_incidents(
        store, week_start=week_start, week_end=end, predictions=all_predictions
    )
    lessons = _lessons(
        cards=cards,
        failure_modes=all_failure_modes,
        paper=paper,
        call_attempts={str(k): int(v) for k, v in all_attempt_counts.items()},
    )
    daily_card = next((c for c in cards if c.series == DAILY_SERIES), None)
    honest_claims = [
        PAPER_DISCLAIMER,
        WEEKLY_CADENCE_TARGETS,
        HONEST_CLAIM_BASE,
        (
            f"Weekly sample: {gates['total_resolved_calls']} resolved call(s) overall; "
            f"daily slice N={daily_card.n_resolved if daily_card else 0} "
            f"(status {daily_card.calibration_status if daily_card else 'insufficient'}). "
            "Calibration is provisional until the sample gate is reached and never proves future returns."
        ),
        (
            "Virtual P&L is a simulation with explicit modeled slippage/commissions; it omits "
            "borrow fees, financing, taxes, liquidity constraints and live execution risk."
        ),
    ]

    return {
        "report_type": "weekly",
        "week_start": week_start.isoformat(),
        "week_end": end.isoformat(),
        "generated_at": now.isoformat(),
        "paper_only": True,
        "disclaimer": PAPER_DISCLAIMER,
        "scorecards": [_scorecard_dict(c) for c in cards],
        "calibration": {
            (c.series + "_" + str(c.horizon_days) + "d"): {
                "n_predictions": c.n_predictions,
                "n_resolved": c.n_resolved,
                "coverage": c.coverage,
                "accuracy": c.accuracy,
                "ci_low": c.ci_low,
                "ci_high": c.ci_high,
                "n_dates": c.n_dates,
                "brier": c.brier,
                "brier_skill": c.brier_skill,
                "log_loss": c.log_loss,
                "ece": c.ece,
                "mean_confidence": c.mean_confidence,
                "baselines": c.baselines,
                "bins": [b.model_dump(mode="json") for b in c.calibration],
                "status": c.calibration_status,
                "status_note": c.calibration_status_note,
            }
            for c in cards
        },
        "paper": paper,
        "performance": performance,
        "weekly_cohort": {
            "signals": [p.model_dump(mode="json") for p in weekly_signals],
            "orders": weekly_orders,
            "fills": weekly_fills,
            "closes": weekly_closes,
        },
        "audit": {
            "research_runs_this_week": len(runs),
            "research_runs_passed": runs_passed,
            "audit_pass_rate_week": (runs_passed / len(runs)) if runs else None,
            "daily_runs_this_week": len(daily_runs),
            "daily_runs_passed": daily_runs_passed,
            "daily_audit_pass_rate_week": (
                (daily_runs_passed / len(daily_runs)) if daily_runs else None
            ),
            "daily_call_attempt_counts_week": dict(attempt_counts),
            "daily_call_attempt_counts_all_time": dict(all_attempt_counts),
            "daily_calls_recorded_week": attempt_counts.get("recorded", 0),
            "daily_call_slots_scheduled_week": scheduled_slots_week,
            "daily_call_slot_coverage_week": (
                recorded_slots_week / scheduled_slots_week if scheduled_slots_week else None
            ),
            "daily_call_coverage_week": (
                recorded_slots_week / sum(attempt_counts.values())
                if sum(attempt_counts.values())
                else None
            ),
        },
        "resolved_this_week": resolved_week,
        "failure_modes": {
            "this_week": failure_modes,
            "all_time": all_failure_modes,
        },
        "incidents": incidents,
        "lessons": lessons,
        "gates": gates,
        "honest_claims": honest_claims,
    }


def _weekly_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"# Weekly Paper-Trading Research Report — week ending {report['week_end']}"
    )
    lines.append("")
    lines.append(f"> {report['disclaimer']}")
    lines.append("")
    lines.append("## 1. Calibration & scorecards")
    for sl in (report.get("gates") or {}).get("slices") or []:
        lines.append(
            f"- `{sl['series']}` {sl['horizon_days']}d: N={sl['n_resolved']}/"
            f"{sl['n_predictions']} (coverage {_fmt_pct(sl['coverage'])}), "
            f"accuracy {_fmt_pct(sl['accuracy'])} "
            f"(CI {_fmt_pct(sl['ci_low'])}..{_fmt_pct(sl['ci_high'])}), "
            f"Brier {_fmt_num(sl['brier'])}, log loss {_fmt_num(sl['log_loss'])}, "
            f"ECE {_fmt_num(sl['ece'])}, status **{sl['status']}**."
        )
    for key, cal in (report.get("calibration") or {}).items():
        if key not in {f"{DAILY_SERIES}_1d", f"{PRIMARY_SERIES}_5d"}:
            continue
        lines.append("")
        lines.append(f"### {key} reliability curve")
        if not cal.get("bins"):
            lines.append("- No resolved calls / calibration bins yet.")
            continue
        lines.append("| Bin | N | Mean confidence | Accuracy |")
        lines.append("|---|---:|---:|---:|")
        for b in cal["bins"]:
            lines.append(
                f"| {b['bin_low']:.1f}-{b['bin_high']:.1f} | {b['n']} | "
                f"{_fmt_pct(b['mean_confidence'])} | {_fmt_pct(b['accuracy'])} |"
            )
        baselines = cal.get("baselines") or {}
        lines.append(
            "- Baselines: "
            + ", ".join(f"{k}={_fmt_pct(v)}" for k, v in baselines.items())
            + f"; CI date clusters={cal.get('n_dates', 0)}."
        )
        lines.append(f"- {cal.get('status_note', '')}")
    lines.append("")
    lines.append("## 2. Virtual paper-trading performance vs SPY")
    for cohort, perf in (report.get("performance") or {}).items():
        lines.append(
            f"- Cohort **{cohort}**: NAV {_fmt_money(perf['nav'])}; net P&L "
            f"{_fmt_money(perf['net_pnl'])}; return {_fmt_pct(perf['total_return'], signed=True)}; "
            f"SPY {_fmt_pct(perf['benchmark_return'], signed=True)}; excess "
            f"{_fmt_pct(perf['excess_return'], signed=True)}; drawdown "
            f"{_fmt_pct(perf['drawdown'], signed=True)}; realized "
            f"{_fmt_money(perf['realized_pnl'])}; unrealized "
            f"{_fmt_money(perf['unrealized_pnl'])}; turnover "
            f"{_fmt_money(perf['turnover_cum'])}; costs {_fmt_money(perf['costs_cum'])} "
            f"(cost drag {_fmt_pct(perf['cost_drag'])}); open positions "
            f"{perf['open_positions']}; pending orders {perf['pending_orders']}; closed trades "
            f"{perf['closed_trades']}."
        )
    lines.append("")
    lines.append("## 3. Weekly cohort (Friday-close signal -> Monday-open -> Friday-close)")
    wc = report.get("weekly_cohort") or {}
    lines.append(
        f"- Signals: {len(wc.get('signals') or [])}; orders: {len(wc.get('orders') or [])}; "
        f"fills: {len(wc.get('fills') or [])}; closes: {len(wc.get('closes') or [])}."
    )
    for o in (wc.get("orders") or [])[:20]:
        lines.append(
            f"- Order `{o['order_id']}` {o['ticker']} {o['side']} qty={o['quantity']} "
            f"signal={o['signal_session']} entry={o['planned_entry_session']} "
            f"exit={o['planned_exit_session']}"
        )
    lines.append("")
    lines.append("## 4. Audit statistics")
    audit = report.get("audit") or {}
    lines.append(
        f"- Research runs this week: {audit.get('research_runs_this_week', 0)} "
        f"(passed {audit.get('research_runs_passed', 0)}; pass rate "
        f"{_fmt_pct(audit.get('audit_pass_rate_week'))})."
    )
    lines.append(
        f"- Daily-lane runs this week: {audit.get('daily_runs_this_week', 0)} "
        f"(passed {audit.get('daily_runs_passed', 0)}; pass rate "
        f"{_fmt_pct(audit.get('daily_audit_pass_rate_week'))})."
    )
    lines.append(
        f"- Daily call attempts this week: {audit.get('daily_call_attempt_counts_week')}; "
        f"all-time: {audit.get('daily_call_attempt_counts_all_time')}; scheduled slots this week "
        f"{audit.get('daily_call_slots_scheduled_week', 0)}; slot coverage "
        f"{_fmt_pct(audit.get('daily_call_slot_coverage_week'))}; attempt coverage "
        f"{_fmt_pct(audit.get('daily_call_coverage_week'))}."
    )
    lines.append("")
    lines.append("## 5. Failure modes")
    fm = report.get("failure_modes") or {}
    lines.append(
        "- This week: "
        + (", ".join(f"{k}={v}" for k, v in sorted((fm.get("this_week") or {}).items())) or "none")
    )
    lines.append(
        "- All time: "
        + (", ".join(f"{k}={v}" for k, v in sorted((fm.get("all_time") or {}).items())) or "none")
    )
    lines.append("")
    lines.append("## 6. Incidents")
    incidents = report.get("incidents") or []
    if not incidents:
        lines.append("- No incidents recorded this week.")
    for item in incidents[:50]:
        bits = [item.get("kind", "incident")]
        if item.get("session"):
            bits.append(str(item["session"]))
        if item.get("ticker"):
            bits.append(str(item["ticker"]))
        if item.get("detail"):
            bits.append(str(item["detail"]))
        lines.append("- " + " | ".join(bits))
    if len(incidents) > 50:
        lines.append(f"- ... {len(incidents) - 50} more incident rows in JSON.")
    lines.append("")
    lines.append("## 7. Versioned lessons")
    lessons = report.get("lessons") or {}
    lines.append(f"- Version: `{lessons.get('version', '')}`")
    for item in lessons.get("items") or []:
        lines.append(f"- [{item.get('id', '')}] {item.get('lesson', '')}")
    lines.append("")
    lines.append("## 8. Honest claims & limitations")
    for claim in report.get("honest_claims") or []:
        lines.append(f"- {claim}")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Minimal pure-Python PDF writer (Helvetica, plain text, multi-page)
# --------------------------------------------------------------------------- #
def _pdf_escape(text: str) -> str:
    safe = text.encode("latin-1", "replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_text_lines(text: str, *, width: int = 98) -> list[str]:
    out: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            out.append("")
            continue
        wrapped = textwrap.wrap(line, width=width, replace_whitespace=False, drop_whitespace=True)
        out.extend(wrapped or [""])
    return out


def render_pdf_bytes(text: str) -> bytes:
    """Render plain text/markdown into a valid, dependency-free PDF 1.4 document."""
    lines = _pdf_text_lines(text)
    lines_per_page = 62
    pages = [lines[i : i + lines_per_page] for i in range(0, len(lines), lines_per_page)]
    if not pages:
        pages = [[""]]

    objects: list[bytes] = []

    def add_object(payload: bytes) -> int:
        objects.append(payload)
        return len(objects)

    # Placeholder object ids: 1 catalog, 2 pages, 3 font.
    objects.extend([b"", b"", b""])
    font_id = 3
    page_ids: list[int] = []
    for page_lines in pages:
        page_id = len(objects) + 1
        page_ids.append(page_id)
        stream_parts = ["BT", "/F1 9 Tf", "40 780 Td", "12 TL"]
        for line in page_lines:
            stream_parts.append(f"({_pdf_escape(line)}) Tj")
            stream_parts.append("T*")
        stream_parts.append("ET")
        stream = "\n".join(stream_parts).encode("latin-1", "replace")
        content_id = page_id + 1
        add_object(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        add_object(
            b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream"
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[2] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


# --------------------------------------------------------------------------- #
# File output
# --------------------------------------------------------------------------- #
def write_daily_report(
    store: CopilotStore,
    *,
    session: date | None = None,
    as_of: date | None = None,
    market_provider: Any | None = None,
    output_dir: Path | str | None = None,
    settings: Settings | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Path]:
    settings = settings or get_settings()
    report = build_daily_report(
        store,
        session=session,
        as_of=as_of,
        market_provider=market_provider,
        now_utc=now_utc,
    )
    out_dir = Path(output_dir) if output_dir is not None else settings.data_dir / "reports"
    markdown = _daily_markdown(report)
    paths = _paths_for(report, out_dir)
    _write_bundle(report, markdown, paths)
    return paths


def write_weekly_report(
    store: CopilotStore,
    *,
    week_end: date | None = None,
    as_of: date | None = None,
    market_provider: Any | None = None,
    output_dir: Path | str | None = None,
    settings: Settings | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Path]:
    settings = settings or get_settings()
    report = build_weekly_report(
        store,
        week_end=week_end,
        as_of=as_of,
        market_provider=market_provider,
        now_utc=now_utc,
    )
    out_dir = Path(output_dir) if output_dir is not None else settings.data_dir / "reports"
    markdown = _weekly_markdown(report)
    paths = _paths_for(report, out_dir)
    _write_bundle(report, markdown, paths)
    return paths


def _paths_for(report: Mapping[str, Any], output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"daily_{report['session']}"
        if report["report_type"] == "daily"
        else f"weekly_{report['week_end']}"
    )
    return {
        "json": output_dir / f"{stem}.json",
        "markdown": output_dir / f"{stem}.md",
        "pdf": output_dir / f"{stem}.pdf",
    }


def _write_bundle(report: Mapping[str, Any], markdown: str, paths: Mapping[str, Path]) -> None:
    payload = dict(report)
    payload["files"] = {k: str(v) for k, v in paths.items()}
    paths["json"].write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["markdown"].write_text(markdown, encoding="utf-8")
    paths["pdf"].write_bytes(render_pdf_bytes(markdown))


__all__ = [
    "HONEST_CLAIM_BASE",
    "LESSONS_VERSION",
    "PAPER_DISCLAIMER",
    "WEEKLY_CADENCE_TARGETS",
    "build_daily_report",
    "build_weekly_report",
    "latest_completed_week_end",
    "render_pdf_bytes",
    "write_daily_report",
    "write_weekly_report",
]
