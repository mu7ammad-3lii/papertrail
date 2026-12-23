"""Streamlit demo dashboard: research memo, audit flags, risk panel, prediction scorecard.

Run from the repository root (WSL)::

    streamlit run src/copilot/ui/app.py

The dashboard reads the SQLite store (``data/copilot.sqlite`` by default). With no data yet,
click **Run offline demo (stub LLM)** in the sidebar to record weekly + event-triggered calls
from the bundled fixtures, resolve their outcomes, and populate the scorecard — no network or
API key required. A live run can be produced separately with
``python -m copilot.predict.runner --mode weekly``; the UI will display it the same way.

The UI is a rendering layer only: every displayed number comes from the deterministic engines
or the audited memo stored in SQLite. Nothing here is investment advice, and there is no order
execution or execution guidance.
"""

from __future__ import annotations

import html
import json
import math
from datetime import date
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
import streamlit as st

from copilot.agents.explorer import run_discovery
from copilot.agents.llm import LLMClient, llm_budget_status
from copilot.config import Settings, get_settings
from copilot.engines.screener import FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE, UNTRACKED_DISCOVERY_UNIVERSE
from copilot.engines.valuation import capital_metrics, discounted_cash_flow
from copilot.ingest.market_data import CSVProvider, YFinanceProvider
from copilot.ingest.peer_comps import PEER_TICKERS, load_operating_peer_rows
from copilot.predict.contract import DISCOVERY_SERIES
from copilot.predict.discovery import discovery_excluded_tickers, persist_discovery_scan, tracked_tickers
from copilot.predict.memory import build_memory_digest
from copilot.predict.runner import default_providers, run_weekly
from copilot.predict.scoring import format_scorecard
from copilot.schemas.predictions import Scorecard
from copilot.storage import (
    CopilotStore,
    ResearchReviewRecord,
    ResearchRunRecord,
    ValuationScenarioRecord,
)
from copilot.ui import data as ui_data

DISCLAIMER = (
    "US-only POC · deterministic Python engines own every number · LLM agents interpret structured "
    "evidence only · research and risk diagnostics, not investment advice · no order execution"
)


# --------------------------------------------------------------------------- #
# Small rendering helpers
# --------------------------------------------------------------------------- #
def _bullets(items: list[str], empty: str = "_Nothing reported._") -> None:
    if not items:
        st.caption(empty)
        return
    for item in items:
        st.markdown(f"- {item}")


def _claims_frame(run: ResearchRunRecord) -> pd.DataFrame:
    rows = [
        {
            "Metric ID": claim.metric_id or "",
            "Claimed value": claim.claimed_value,
            "Unit": claim.unit or "",
            "Supported": "yes" if claim.supported else "NO",
            "Matched evidence ID": claim.matched_metric_id or "",
            "Note": claim.note or "",
        }
        for claim in run.memo.claims
    ]
    return pd.DataFrame(rows)


def _runs_frame(runs: list[ResearchRunRecord]) -> pd.DataFrame:
    rows = [
        {
            "Created (UTC)": run.created_at.isoformat(timespec="seconds"),
            "Ticker": run.ticker,
            "As of session": run.as_of_session.isoformat(),
            "Series": run.series or "",
            "Status": run.status,
            "Audit": "PASS" if run.audit_passed else "FAIL",
            "Pass rate": f"{run.audit.pass_rate:.1%}" if run.audit_pass_rate is not None else "",
            "Drafts": run.audit_attempts if run.audit_attempts is not None else "",
            "Model": run.model_slug or "",
            "Prediction ID": run.prediction_id or "",
            "Run ID": run.run_id,
        }
        for run in runs
    ]
    return pd.DataFrame(rows)


@st.cache_data(ttl=86400, show_spinner=False)
def _cached_peer_rows(ticker: str, as_of: str) -> list[dict]:
    return load_operating_peer_rows(ticker, date.fromisoformat(as_of))


# --------------------------------------------------------------------------- #
# Tab 1: memo & audit
# --------------------------------------------------------------------------- #
def render_memo_tab(run: ResearchRunRecord, store: CopilotStore) -> None:
    meta = run.memo.model_meta or {}
    st.subheader(f"{run.ticker} · audited research memo as of {run.as_of_session.isoformat()}")

    conf = run.memo.view_confidence
    view = run.memo.directional_view.value if run.memo.directional_view is not None else "n/a"
    row1 = st.columns(3)
    row1[0].metric("Deterministic audit", "PASS" if run.audit.passed else "FAIL")
    row1[1].metric("Numeric pass rate", f"{run.audit.pass_rate:.1%}")
    row1[2].metric("Drafts audited", str(run.audit_attempts if run.audit_attempts is not None else "n/a"))
    row2 = st.columns(2)
    row2[0].metric("Directional view (5d)", view.upper() if view != "n/a" else "n/a")
    row2[1].metric("View confidence", f"{conf:.0%}" if conf is not None else "n/a")
    st.caption(
        f"status={run.status or 'n/a'} · series={run.series or 'n/a'} · "
        f"model={run.model_slug or meta.get('model') or 'n/a'} · "
        f"generation={run.generation_id or 'n/a'} · run_id={run.run_id}"
    )

    flags = ui_data.audit_flags(run)
    if flags:
        st.error(f"Auditor flags ({len(flags)}) — review before relying on this memo.")
        st.dataframe(pd.DataFrame(flags), hide_index=True)
    else:
        st.success(
            "Deterministic auditor passed: every numeric claim is grounded in the EvidencePacket "
            "(within rounding tolerance), citations are valid, and ticker/as_of metadata matches."
        )

    if run.memo.directional_view is not None:
        st.info(
            "The directional view is a research-evaluation expectation for the prediction log — "
            "not investment advice, not a recommendation, and not evidence of alpha. "
            + ("Generated by the deterministic stub LLM in offline mode." if meta.get("stub") else "")
        )

    st.markdown("#### Thesis summary")
    st.write(run.memo.thesis_summary or "_No thesis summary produced._")

    def _case_card(title: str, items: list[str], variant: str) -> str:
        body = (
            "".join(f"<li>{html.escape(item)}</li>" for item in items)
            if items
            else '<li class="muted-empty">Nothing reported.</li>'
        )
        return (
            f'<div class="case-card case-card--{variant}">'
            f'<div class="case-card__title">{html.escape(title)}</div>'
            f'<ul class="case-card__list">{body}</ul>'
            "</div>"
        )

    col_bull, col_bear = st.columns(2)
    with col_bull:
        st.markdown(_case_card("Bull case", run.memo.bull_case, "bull"), unsafe_allow_html=True)
    with col_bear:
        st.markdown(_case_card("Bear case", run.memo.bear_case, "bear"), unsafe_allow_html=True)

    col_conf, col_limits = st.columns(2)
    with col_conf:
        st.markdown("**Conflicts / open questions**")
        _bullets(run.memo.conflicts)
    with col_limits:
        st.markdown("**Risk limits (deterministic engine output)**")
        _bullets(run.memo.risk_limits)

    st.markdown("#### Numeric claims checked by the auditor")
    if run.memo.claims:
        st.dataframe(_claims_frame(run), hide_index=True)
    else:
        st.caption("The memo listed no structured numeric claims (prose numbers are still audited).")

    st.markdown("#### Citations")
    if run.memo.citations:
        st.write(" · ".join(f"`{citation}`" for citation in run.memo.citations))
    else:
        st.write("none")

    st.markdown("#### Human report-quality review")
    st.caption(
        "Score the report itself, separately from forecast accuracy: factual accuracy, logical coherence, "
        "and clarity/storytelling. 0 = unusable; 10 = excellent. Reviews are saved against this immutable run."
    )
    reviews = store.list_research_reviews(run.run_id)
    if reviews:
        average = sum((r.accuracy + r.logic + r.clarity) / 3 for r in reviews) / len(reviews)
        st.metric("Reviewer score (mean of dimensions)", f"{average:.1f}/10", help=f"{len(reviews)} review(s); this is a report-quality rating, not forecast performance.")
        st.dataframe(
            pd.DataFrame([
                {
                    "Reviewed": r.created_at.isoformat(timespec="seconds"),
                    "Reviewer": r.reviewer or "Anonymous",
                    "Accuracy": r.accuracy,
                    "Logic": r.logic,
                    "Clarity": r.clarity,
                    "Notes": r.notes,
                }
                for r in reviews
            ]),
            hide_index=True,
        )
    with st.form(f"review-{run.run_id}"):
        reviewer = st.text_input("Reviewer name (optional)")
        score_cols = st.columns(3)
        accuracy = score_cols[0].slider("Factual accuracy", 0, 10, 7, help="Are important claims supported by the cited evidence?")
        logic = score_cols[1].slider("Logical coherence", 0, 10, 7, help="Do the reasons support the stated thesis, with conflicts acknowledged?")
        clarity = score_cols[2].slider("Clarity and storytelling", 0, 10, 7, help="Can a reader understand the thesis, risks, and uncertainty?")
        notes = st.text_area("Review notes", placeholder="What is strong, missing, or misleading?")
        if st.form_submit_button("Save report review"):
            store.save_research_review(
                ResearchReviewRecord(
                    review_id=str(uuid4()), run_id=run.run_id, reviewer=reviewer.strip(),
                    accuracy=accuracy, logic=logic, clarity=clarity, notes=notes.strip(),
                )
            )
            st.success("Review saved for this research run.")
            st.rerun()

    with st.expander(f"Evidence coverage and provenance ({len(run.packet.metric_sources)} metrics)"):
        st.markdown("**Coverage in this run**")
        metrics = run.packet.metrics
        coverage_cols = st.columns(4)
        coverage_cols[0].metric("Filed fundamentals", "available" if run.packet.statement else "missing")
        coverage_cols[1].metric("Technical metrics", sum(k.startswith("tech.") for k in metrics))
        coverage_cols[2].metric("Risk metrics", sum(k.startswith("risk.") for k in metrics))
        coverage_cols[3].metric("Point-in-time news", len(run.packet.news))
        if run.packet.statement:
            filing_age = max(0, (run.packet.as_of_date - run.packet.statement.filed_date).days)
            st.caption(
                f"Latest statement: {run.packet.statement.form_type or 'filing'} for period ending "
                f"{run.packet.statement.period_end.isoformat()}, filed {run.packet.statement.filed_date.isoformat()} "
                f"({filing_age} calendar days before this run)."
            )
        st.caption(f"Evidence packet assembled at {run.packet.generated_at.isoformat(timespec='seconds')} UTC.")
        latest_news_age = metrics.get("news.latest_age_days")
        if latest_news_age is not None:
            st.caption(f"Newest included news was {int(latest_news_age)} calendar day(s) old at the run date.")
        st.caption("Metric counts indicate what was available, not whether a source is complete or reliable.")
        provenance = pd.DataFrame(
            [{"Metric ID": k, "Source": v} for k, v in sorted(run.packet.metric_sources.items())]
        )
        st.dataframe(provenance, hide_index=True)
    with st.expander(f"Point-in-time news considered ({len(run.packet.news)} items)"):
        if run.packet.news:
            news_rows = [
                {
                    "Published (UTC)": item.published_at.isoformat(timespec="minutes"),
                    "Source": item.source,
                    "Source URL": item.url or "",
                    "Form": item.form_type or "",
                    "Materiality": item.materiality or "",
                    "Title": item.title,
                    "ID": item.id,
                }
                for item in run.packet.news
            ]
            st.dataframe(
                pd.DataFrame(news_rows),
                hide_index=True,
                column_config={"Source URL": st.column_config.LinkColumn("Source URL", display_text="Open source")},
            )
        else:
            st.caption("No point-in-time news items in the packet.")
    if run.packet.warnings:
        with st.expander(f"Engine and ingest warnings ({len(run.packet.warnings)})"):
            _bullets(run.packet.warnings)


# --------------------------------------------------------------------------- #
# Tab 2: risk panel
# --------------------------------------------------------------------------- #
def render_risk_tab(run: ResearchRunRecord) -> None:
    packet = run.packet
    st.subheader(f"{run.ticker} · risk, technicals & fundamentals as of {packet.as_of_date.isoformat()}")
    st.caption(
        "All figures are deterministic engine outputs for research diagnostics. Position sizing is "
        "illustrative arithmetic from the configured account equity / risk budget — it is not a "
        "recommendation and no orders are placed."
    )

    st.markdown("#### Risk & illustrative position sizing")
    rows = ui_data.risk_rows(packet)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Risk metrics are unavailable for this run (no price history at as_of).")

    st.markdown("#### Technicals (daily + weekly context)")
    rows = ui_data.technical_rows(packet)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Technical metrics are unavailable for this run.")

    st.markdown("#### Fundamentals & ratios (latest annual filing known at as_of)")
    rows = ui_data.fundamental_rows(packet)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Fundamental metrics are unavailable for this run.")
    if packet.statement is not None:
        st.caption(
            f"Statement provenance: {packet.statement.form_type} period ended "
            f"{packet.statement.period_end.isoformat()}, filed {packet.statement.filed_date.isoformat()}, "
            f"accession {packet.statement.accession_no or 'n/a'}."
        )
    if packet.statement is not None and packet.prior_statement is not None:
        trend_specs = (
            ("Revenue growth", "trend.revenue_growth_yoy", "percent"),
            ("Operating income growth", "trend.operating_income_growth_yoy", "percent"),
            ("Free cash flow growth", "trend.free_cash_flow_growth_yoy", "percent"),
            ("Gross margin change", "trend.gross_margin_change", "points"),
            ("Operating margin change", "trend.operating_margin_change", "points"),
        )
        trend_rows = []
        for label, metric_id, kind in trend_specs:
            value = packet.metrics.get(metric_id)
            if value is not None:
                change = f"{float(value):+.1%}" if kind == "percent" else f"{float(value) * 100:+.2f} pp"
                trend_rows.append({"Operating measure": label, "Change": change, "Evidence metric": metric_id})
        st.markdown("#### Year-over-year operating changes")
        if trend_rows:
            st.dataframe(pd.DataFrame(trend_rows), hide_index=True)
        else:
            st.info("Comparable annual inputs are incomplete for these trend calculations.")
        st.caption(
            f"Current period ended {packet.statement.period_end.isoformat()} (filed {packet.statement.filed_date.isoformat()}); "
            f"prior period ended {packet.prior_statement.period_end.isoformat()} "
            f"(filed {packet.prior_statement.filed_date.isoformat()})."
        )
    peers = PEER_TICKERS.get(run.ticker, ())
    if peers:
        with st.expander("SEC operating peer comparison"):
            st.caption(
                "Curated peer examples, not an automatically inferred industry set. SEC annual statements are "
                "selected as of this run date; unavailable or incomplete filings are shown as such."
            )
            peer_key = f"peer-loaded-{run.run_id}"
            if st.button("Load peer operating metrics", key=f"peer-load-{run.run_id}"):
                st.session_state[peer_key] = True
            if st.session_state.get(peer_key):
                with st.spinner("Loading point-in-time SEC peer filings…"):
                    peer_rows = _cached_peer_rows(run.ticker, run.packet.as_of_date.isoformat())
                peer_frame = pd.DataFrame(peer_rows)
                for column in ("Revenue growth", "Gross margin", "Operating margin", "FCF margin"):
                    if column in peer_frame:
                        peer_frame[column] = peer_frame[column].map(
                            lambda value: f"{float(value):.1%}" if pd.notna(value) and isinstance(value, (int, float)) else "n/a"
                        )
                st.dataframe(peer_frame, hide_index=True, width="stretch")
    if packet.audit is not None:
        identities = "PASS" if packet.audit.identities_passed else "FAIL"
        st.caption(
            f"Accounting identity checks: {identities} · balance-sheet residual "
            f"{packet.audit.balance_sheet_diff!r} · cash-flow residual {packet.audit.cash_flow_diff!r}"
        )
    if run.bull_argument or run.bear_argument:
        with st.expander("Bull / bear debate arguments"):
            for side, arg in (("Bull", run.bull_argument), ("Bear", run.bear_argument)):
                if not arg:
                    continue
                st.markdown(f"**{side}**")
                _bullets(list(arg.get("points") or []))
                if arg.get("rebuttals"):
                    st.caption("Rebuttals")
                    _bullets(list(arg.get("rebuttals") or []))
    if packet.warnings:
        with st.expander(f"Engine warnings ({len(packet.warnings)})"):
            _bullets(packet.warnings)


def render_valuation_tab(run: ResearchRunRecord, store: CopilotStore) -> None:
    """Show a deterministic enterprise DCF with visible assumptions and sensitivity."""
    statement = run.packet.statement
    st.subheader("Deterministic DCF scenario")
    st.caption(
        "This is a sensitivity model, not a target price. The starting cash flow is the latest filed "
        "annual free cash flow; growth and discount rates are editable assumptions. No share count is "
        "available here, so the app does not calculate per-share value."
    )
    if statement is None:
        st.info("Valuation metrics are unavailable because this run has no filed statement.")
        return
    with st.expander("Advanced: ROIC and illustrative WACC assumptions"):
        assumption_cols = st.columns(4)
        tax = assumption_cols[0].slider("Tax rate", 0, 35, 21, format="%d%%", key=f"tax-{run.run_id}") / 100
        risk_free = assumption_cols[1].slider("Risk-free rate", 0, 8, 4, format="%d%%", key=f"rf-{run.run_id}") / 100
        equity_premium = assumption_cols[2].slider("Equity risk premium", 2, 10, 5, format="%d%%", key=f"erp-{run.run_id}") / 100
        debt_cost = assumption_cols[3].slider("Pre-tax debt cost", 1, 12, 5, format="%d%%", key=f"debt-cost-{run.run_id}") / 100
        raw_beta = run.packet.metrics.get("risk.beta")
        beta = float(raw_beta) if isinstance(raw_beta, (int, float)) and not isinstance(raw_beta, bool) else None
        capital = capital_metrics(
            statement,
            run.packet.prior_statement,
            tax_rate=tax,
            risk_free_rate=risk_free,
            equity_risk_premium=equity_premium,
            pre_tax_cost_of_debt=debt_cost,
            beta=beta,
        )
        capital_cols = st.columns(3)
        capital_cols[0].metric("ROIC (NOPAT / invested capital)", f"{capital.roic:.1%}" if capital.roic is not None else "n/a")
        capital_cols[1].metric("CAPM cost of equity", f"{capital.cost_of_equity:.1%}" if capital.cost_of_equity is not None else "n/a")
        capital_cols[2].metric("Illustrative WACC", f"{capital.illustrative_wacc:.1%}" if capital.illustrative_wacc is not None else "n/a")
        capital_inputs = [
            {"Input": "Operating income", "Value": ui_data.format_money_compact(statement.operating_income)},
            {"Input": "Invested capital", "Value": ui_data.format_money_compact(capital.invested_capital)},
            {"Input": "Historical beta vs SPY", "Value": f"{run.packet.metrics['risk.beta']:.2f}" if run.packet.metrics.get("risk.beta") is not None else "n/a"},
            {"Input": "Book debt / book equity weights", "Value": f"{capital.debt_weight:.1%} / {capital.equity_weight:.1%}" if capital.debt_weight is not None and capital.equity_weight is not None else "n/a"},
        ]
        st.dataframe(pd.DataFrame(capital_inputs), hide_index=True)
        st.caption(
            "ROIC = operating income × (1 − assumed tax rate) ÷ invested capital; invested capital is debt + "
            "consolidated book equity − cash, averaged across available annual filings. WACC uses CAPM and book-value "
            "debt/equity weights because point-in-time market-value capital weights are not in this packet. It is an "
            "illustrative assumption, not a sourced company estimate."
        )
    fcf = statement.free_cash_flow if statement is not None else None
    if fcf is None or fcf <= 0:
        st.info("DCF is unavailable: this run has no positive, filed free-cash-flow starting value.")
        return

    st.caption(
        f"Starting FCF: {ui_data.format_money_compact(fcf)} · filing period ended "
        f"{statement.period_end.isoformat()} · filed {statement.filed_date.isoformat()} · "
        f"source {statement.accession_no or 'not recorded'}"
    )
    default_discount = int(round((capital.illustrative_wacc if capital.illustrative_wacc is not None else 0.10) * 100))
    default_discount = min(20, max(5, default_discount))
    with st.expander("Edit DCF assumptions"):
        assumptions = st.columns(3)
        growth = assumptions[0].slider("Annual FCF growth", -10, 25, 8, format="%d%%", key=f"dcf-growth-{run.run_id}") / 100
        discount = assumptions[1].slider("Discount rate", 5, 20, default_discount, format="%d%%", key=f"dcf-discount-{run.run_id}") / 100
        terminal = assumptions[2].slider("Terminal growth", 0, 5, 2, format="%d%%", key=f"dcf-terminal-{run.run_id}") / 100
    if discount <= terminal:
        st.error("Discount rate must be above terminal growth for this DCF formula.")
        return

    central = discounted_cash_flow(
        fcf, growth_rate=growth, discount_rate=discount, terminal_growth_rate=terminal
    )
    st.caption(
        "DCF formula: EV = Σ[FCFₜ ÷ (1 + discount rate)ᵗ] + "
        "[FCFₙ × (1 + terminal growth) ÷ (discount rate − terminal growth)] ÷ (1 + discount rate)ⁿ. "
        "The model holds the selected annual FCF growth constant for five years."
    )
    cols = st.columns(3)
    cols[0].metric("Scenario enterprise value", ui_data.format_money_compact(central.enterprise_value))
    cols[1].metric("PV of 5-year cash flows", ui_data.format_money_compact(central.present_value_explicit))
    cols[2].metric("PV of terminal value", ui_data.format_money_compact(central.present_value_terminal))

    growth_values = sorted({max(-0.10, growth - 0.05), growth, min(0.25, growth + 0.05)})
    discount_values = sorted({max(0.05, terminal + 0.01, discount - 0.02), discount, min(0.20, discount + 0.02)})
    matrix = []
    for g in growth_values:
        row: dict[str, str] = {"FCF growth ↓ / discount →": f"{g:.0%}"}
        for w in discount_values:
            result = discounted_cash_flow(
                fcf, growth_rate=g, discount_rate=w, terminal_growth_rate=terminal
            )
            row[f"{w:.0%}"] = ui_data.format_money_compact(result.enterprise_value)
        matrix.append(row)
    st.markdown("**Sensitivity · enterprise value**")
    st.dataframe(pd.DataFrame(matrix), hide_index=True, width="stretch")
    st.caption("Sensitivity varies FCF growth and discount rate around your selected assumptions; terminal growth stays fixed.")
    st.info("Not collected in this POC: earnings-call transcript text, structured management guidance, and segment-level financial history. Peer comparisons cover a curated set of consolidated operating metrics.")
    if st.button("Save these valuation assumptions", key=f"save-dcf-{run.run_id}"):
        store.save_valuation_scenario(
            ValuationScenarioRecord(
                scenario_id=str(uuid4()), run_id=run.run_id,
                starting_free_cash_flow=central.starting_free_cash_flow,
                growth_rate=central.growth_rate, discount_rate=central.discount_rate,
                terminal_growth_rate=central.terminal_growth_rate, years=central.years,
                enterprise_value=central.enterprise_value,
                present_value_explicit=central.present_value_explicit,
                present_value_terminal=central.present_value_terminal,
                tax_rate=tax, risk_free_rate=risk_free, equity_risk_premium=equity_premium,
                pre_tax_cost_of_debt=debt_cost, beta=beta,
                roic=capital.roic, cost_of_equity=capital.cost_of_equity,
                illustrative_wacc=capital.illustrative_wacc,
            )
        )
        st.success("Valuation scenario saved with this run's filing and market evidence snapshot.")
        st.rerun()

    scenarios = store.list_valuation_scenarios(run.run_id)
    if scenarios:
        st.markdown("**Saved valuation scenarios for this run**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Saved (UTC)": scenario.created_at.isoformat(timespec="seconds"),
                    "FCF growth": f"{scenario.growth_rate:.0%}",
                    "Discount rate": f"{scenario.discount_rate:.0%}",
                    "Terminal growth": f"{scenario.terminal_growth_rate:.0%}",
                    "Tax / risk-free / ERP / debt cost": (
                        f"{scenario.tax_rate:.0%} / {scenario.risk_free_rate:.0%} / "
                        f"{scenario.equity_risk_premium:.0%} / {scenario.pre_tax_cost_of_debt:.0%}"
                    ) if scenario.tax_rate is not None else "n/a",
                    "ROIC": f"{scenario.roic:.1%}" if scenario.roic is not None else "n/a",
                    "Illustrative WACC": f"{scenario.illustrative_wacc:.1%}" if scenario.illustrative_wacc is not None else "n/a",
                    "Years": scenario.years,
                    "Enterprise value": ui_data.format_money_compact(scenario.enterprise_value),
                }
                for scenario in scenarios
            ]),
            hide_index=True,
        )


# --------------------------------------------------------------------------- #
# Tab 3: prediction scorecard
# --------------------------------------------------------------------------- #
def _render_scorecard(card: Scorecard) -> None:
    ci = (
        f"{card.ci_low:.1%} – {card.ci_high:.1%}"
        if card.ci_low is not None and card.ci_high is not None
        else "n/a (<2 dates)"
    )
    row1 = st.columns(3)
    row1[0].metric("Recorded calls", card.n_predictions)
    row1[1].metric("Resolved (coverage)", f"{card.n_resolved} ({card.coverage:.0%})")
    row1[2].metric("Accuracy", f"{card.accuracy:.1%}" if card.accuracy is not None else "n/a")
    row2 = st.columns(3)
    row2[0].metric("95% CI (date-clustered)", ci)
    row2[1].metric("Brier (3-class)", f"{card.brier:.3f}" if card.brier is not None else "n/a")
    row2[2].metric("Log loss", f"{card.log_loss:.3f}" if card.log_loss is not None else "n/a")
    row3 = st.columns(3)
    row3[0].metric("Calibration gate", (card.calibration_status or "insufficient").upper())
    row3[1].metric(
        "Brier skill vs uniform",
        f"{card.brier_skill:+.3f}" if card.brier_skill is not None else "n/a",
    )
    row3[2].metric("ECE (lower is better)", f"{card.ece:.3f}" if card.ece is not None else "n/a")
    if card.calibration_status_note:
        st.caption(card.calibration_status_note)

    if card.n_resolved > 0:
        st.markdown("#### Baselines on the identical resolved sample")
        baseline_rows = [{"Strategy": "Recorded calls (this series)", "Accuracy": card.accuracy}]
        baseline_rows.extend({"Strategy": key, "Accuracy": value} for key, value in card.baselines.items())
        st.dataframe(pd.DataFrame(baseline_rows), hide_index=True)

        col_cal, col_tkr = st.columns(2)
        with col_cal:
            st.markdown("**Calibration (reliability bins)**")
            if card.calibration:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Confidence bin": f"{b.bin_low:.1f}–{b.bin_high:.1f}",
                                "N": b.n,
                                "Mean confidence": round(b.mean_confidence or 0.0, 3),
                                "Accuracy": round(b.accuracy or 0.0, 3),
                            }
                            for b in card.calibration
                        ]
                    ),
                    hide_index=True,
                )
        with col_tkr:
            st.markdown("**Accuracy by ticker**")
            if card.by_ticker:
                st.dataframe(
                    pd.DataFrame([{"Ticker": t, "Accuracy": round(a, 3)} for t, a in card.by_ticker.items()]),
                    hide_index=True,
                )

    st.markdown("#### Scorecard detail")
    st.code(format_scorecard(card), language="text")
    st.info(card.note)


def render_scorecard_tab(data: ui_data.DashboardData) -> None:
    st.subheader("Prediction scorecard — harness validation, not alpha")
    st.caption(
        "Primary series: weekly fixed-cadence calls after the Friday close, scored at 5 trading days "
        "(primary horizon) and 1 day (diagnostic). Event-triggered calls (material 8-K items) and "
        "discovery calls (exploratory setups, 5 days only) are scored separately; discovery is compared "
        "with the momentum_20d baseline. Flat thresholds are volatility-scaled and frozen at prediction "
        "time. Directional expectations for research evaluation only — not investment advice."
    )
    if not data.predictions:
        st.info(
            "No predictions recorded yet. Use the offline demo button in the sidebar, or run "
            "`python -m copilot.predict.runner --mode weekly` (add `--offline` for fixtures + stub LLM)."
        )
        return

    cards = data.scorecards
    labels = [
        f"{card.series} · {card.horizon_days}-day horizon · resolved {card.n_resolved}/{card.n_predictions}"
        for card in cards
    ]
    idx = st.selectbox("Scorecard slice", options=list(range(len(cards))), format_func=lambda i: labels[i])
    card = cards[idx]
    _render_scorecard(card)

    st.markdown("#### Why each call worked or failed (deterministic post-mortem)")
    st.caption(
        "Every resolved call gets exactly one failure mode derived from frozen fields — direction, "
        "deadband, event trigger, and the benchmark move over the same window. No LLM is involved, "
        "so the same records always produce the same post-mortem."
    )
    reviews = [
        r
        for r in data.outcome_reviews
        if r.series == card.series and r.horizon_days == card.horizon_days
    ]
    if reviews:
        review_rows = [
            {
                "Entry": r.as_of_session.isoformat(),
                "Exit": r.exit_session.isoformat(),
                "Ticker": r.ticker,
                "Call": r.direction,
                "Conf": round(r.confidence, 2),
                "Realised": r.realized_label,
                "Return %": round(r.return_frac * 100, 2),
                "Deadband %": round(r.deadband * 100, 2),
                "Result": "hit" if r.hit else "miss",
                "Failure mode": r.failure_mode,
                "Benchmark %": None if r.benchmark_return is None else round(r.benchmark_return * 100, 2),
                "Blamed claims": ", ".join(r.blamed_claims) or "—",
                "Note": r.note,
            }
            for r in reversed(reviews)
        ]
        st.dataframe(pd.DataFrame(review_rows), hide_index=True)
    else:
        st.info("No post-mortems recorded for this slice yet; they are created when outcomes resolve.")

    st.markdown("#### Recorded predictions & resolved outcomes")
    st.dataframe(pd.DataFrame(ui_data.prediction_table(data.predictions, data.outcomes)), hide_index=True)


def render_research_quality(data: ui_data.DashboardData, db_path: str) -> None:
    """Aggregate human memo reviews independently from prediction outcomes."""
    st.subheader("Research report quality · human review")
    store = CopilotStore(Path(db_path))
    reviewed: list[tuple[ResearchRunRecord, ResearchReviewRecord]] = []
    for run in data.runs:
        reviewed.extend((run, review) for review in store.list_research_reviews(run.run_id))
    if not reviewed:
        st.info("No saved report reviews yet. Open Decision details for a saved run and rate accuracy, logic, and clarity.")
        return
    review_rows = [
        {"Ticker": run.ticker, "Accuracy": review.accuracy, "Logic": review.logic,
         "Clarity": review.clarity, "Mean": (review.accuracy + review.logic + review.clarity) / 3}
        for run, review in reviewed
    ]
    frame = pd.DataFrame(review_rows)
    reviewed_runs = {run.run_id: run for run, _ in reviewed}
    row1 = st.columns(3)
    row1[0].metric("Reviews", len(reviewed))
    row1[1].metric("Accuracy mean", f"{frame['Accuracy'].mean():.1f}/10")
    row1[2].metric("Logic mean", f"{frame['Logic'].mean():.1f}/10")
    audit_rate = sum(run.audit.pass_rate for run in reviewed_runs.values()) / len(reviewed_runs)
    citation_rate = sum(
        not run.audit.missing_citations and not run.audit.invalid_citations
        for run in reviewed_runs.values()
    ) / len(reviewed_runs)
    row2 = st.columns(3)
    row2[0].metric("Clarity mean", f"{frame['Clarity'].mean():.1f}/10")
    row2[1].metric("Numeric grounding", f"{audit_rate:.1%}", help="Mean deterministic numeric audit pass rate across reviewed runs.")
    row2[2].metric("Citation checks", f"{citation_rate:.1%}", help="Reviewed runs with no missing or invalid citations.")
    st.dataframe(
        frame.groupby("Ticker", as_index=False).agg(
            Reviews=("Mean", "count"), Accuracy=("Accuracy", "mean"),
            Logic=("Logic", "mean"), Clarity=("Clarity", "mean"),
        ).round(2),
        hide_index=True,
    )
    st.caption("Human report ratings describe memo quality; forecast accuracy, calibration, and baselines are scored separately above.")


# --------------------------------------------------------------------------- #
# Tab 4: run history
# --------------------------------------------------------------------------- #
def render_history_tab(data: ui_data.DashboardData, ticker: str | None) -> None:
    st.subheader("Research-run history")
    st.caption(
        "Every graph run is snapshotted in SQLite, including drafts rejected by the deterministic "
        "auditor (status=rejected_audit). Rejected drafts never become predictions."
    )
    runs = [r for r in data.runs if ticker is None or r.ticker == ticker]
    if not runs:
        st.info("No research runs stored yet.")
        return
    st.dataframe(_runs_frame(runs), hide_index=True)


def render_paper_tab(db_path: str, settings: Settings) -> None:
    """Read-only view of the virtual daily/weekly paper-trading loop and reports."""
    st.subheader("Virtual paper-trading research loop")
    st.caption(
        "Paper simulation only — no broker, no real orders, not investment advice. The fixed "
        "pre-registered pool is screened deterministically, the top 25 names get audited 1-day "
        "`daily_primary` calls, and up to 10 passing non-flat calls become virtual trades at the "
        "next open. The weekly cohort is separate (Friday close signal, Monday open, Friday close)."
    )
    paper = ui_data.load_paper_data(db_path, settings=settings)
    if not paper["exists"]:
        st.info("No database exists yet. Run the post-close loop (`scripts/daily_loop.sh`) to populate it.")
        return
    summary = paper.get("summary") or {}
    for key, label in (("daily", "Daily cohort"), ("weekly", "Weekly cohort")):
        cohort = (summary.get("cohorts") or {}).get(key) or {}
        st.markdown(f"### {label}")
        cols = st.columns(4)
        cols[0].metric("NAV", f"${cohort.get('nav', 0):,.2f}")
        cols[1].metric("Total return", f"{cohort.get('total_return', 0.0):+.2%}")
        bmk = cohort.get("benchmark_return")
        cols[2].metric("SPY benchmark", "n/a" if bmk is None else f"{bmk:+.2%}")
        cols[3].metric("Max drawdown", f"{cohort.get('drawdown', 0.0):.2%}")
        cols2 = st.columns(4)
        cols2[0].metric("Realized P&L", f"${cohort.get('realized_pnl', 0.0):,.2f}")
        cols2[1].metric("Costs", f"${cohort.get('costs_cum', 0.0):,.2f}")
        cols2[2].metric("Open / pending", f"{cohort.get('open_positions', 0)} / {cohort.get('pending_orders', 0)}")
        cols2[3].metric("Orders / closes", f"{cohort.get('orders', 0)} / {cohort.get('closes', 0)}")
        snapshots = cohort.get("snapshots") or []
        if snapshots:
            st.dataframe(pd.DataFrame(snapshots), hide_index=True)
        else:
            st.caption("No session snapshots yet.")
    scans = paper.get("scans") or []
    if scans:
        st.markdown("### Recent pool scans")
        st.dataframe(pd.DataFrame([
            {
                "session": s["as_of_session"],
                "pool": s["pool_name"],
                "pool_size": s["pool_size"],
                "screened": s["screened"],
                "selected": len(s["selected"]),
                "call_slots": s["call_slots"],
                "warnings": "; ".join(s["warnings"]),
            }
            for s in scans
        ]), hide_index=True)
    attempts = paper.get("call_attempts") or []
    if attempts:
        st.markdown("### Recent audited call attempts")
        st.dataframe(pd.DataFrame(attempts[::-1][:60]), hide_index=True)
    closes = paper.get("closes") or []
    if closes:
        st.markdown("### Recent virtual closes")
        st.dataframe(pd.DataFrame(closes[::-1][:60]), hide_index=True)
    reports = paper.get("reports") or []
    st.markdown("### Deterministic reports")
    if not reports:
        st.caption("No reports have been written yet.")
    for report in reports:
        links = ", ".join(f"{ext.upper()}: `{name}`" for ext, name in sorted((report.get("files") or {}).items()))
        st.markdown(f"- **{report['name']}** — {links}")


@st.cache_data(ttl=300, show_spinner=False)
def _current_prices(ticker: str, cache_dir: str, refresh_generation: int) -> dict:
    """Fetch current daily bars from Yahoo Finance, retaining cache errors for honest labelling."""
    del refresh_generation  # cache key lets the user force a fresh request
    provider = YFinanceProvider(
        cache_dir=Path(cache_dir),
        fallback_dir=Path(cache_dir) / "no_fixture_fallback",
        cache_ttl_hours=0,
    )
    prices = provider.get_prices(ticker, refresh=True)
    return {
        "sessions": [stamp.date().isoformat() for stamp in prices.index],
        "closes": [float(value) for value in prices["close"].tolist()],
        "refresh_error": provider.last_error,
    }


def render_current_alignment(data: ui_data.DashboardData, ticker: str, settings) -> None:
    """Explain the latest registered call beside its observed market move."""
    st.markdown(f"## {ticker}: prediction and market check")
    st.write("This is the latest accepted forecast we have for this company. The comparison below shows what the share price has done since the call.")
    latest_run = ui_data.latest_run(data, ticker)
    if latest_run and latest_run.status in {"rejected_audit", "rejected_contract"}:
        detail = "The latest AI research attempt was rejected by the deterministic auditor; it did not become a prediction."
        if latest_run.status == "rejected_contract":
            detail = "The latest research attempt did not meet the frozen prediction contract; it did not become a prediction."
        st.error(f"Latest attempt · {latest_run.as_of_session}: {detail}")
        flags = ui_data.audit_flags(latest_run)
        if flags:
            st.dataframe(pd.DataFrame(flags), hide_index=True)
        st.caption("The accepted forecast below is older. It is not the rejected attempt above.")
    preds = [p for p in data.predictions if p.ticker == ticker and p.series == "weekly_primary"]
    if not preds:
        st.info("No accepted prediction is stored for this company yet. Use **Analyze now** above to create one.")
        return

    pred = max(preds, key=lambda p: (p.as_of_session, p.created_at))
    direction = pred.direction.value.upper()
    dir_variant = {"UP": "up", "DOWN": "down", "FLAT": "flat"}.get(direction, "flat")
    model_label = "deterministic stub" if pred.model_slug == "stub" else (pred.model_slug or "model not recorded")
    conf_pct = max(0, min(100, round(pred.confidence * 100)))
    ring_color = {"up": "#34D399", "down": "#FB7185", "flat": "#FBBF24"}[dir_variant]
    radius = 44
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1 - conf_pct / 100)
    arc_svg = (
        '<svg class="arc-gauge" viewBox="0 0 120 120" width="112" height="112" role="img" '
        f'aria-label="Confidence {conf_pct}%">'
        '<defs>'
        f'<filter id="arcGlow-{dir_variant}" x="-30%" y="-30%" width="160%" height="160%">'
        '<feGaussianBlur stdDeviation="2.6" result="blur" />'
        '<feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>'
        '</filter>'
        '</defs>'
        '<g class="arc-spin">'
        '<circle cx="60" cy="60" r="54" fill="none" stroke="rgba(34,211,238,0.22)" stroke-width="1.2" stroke-dasharray="3 7" />'
        '</g>'
        '<circle cx="60" cy="60" r="44" fill="none" stroke="rgba(148,163,184,0.16)" stroke-width="7" />'
        f'<circle cx="60" cy="60" r="44" fill="none" stroke="{ring_color}" stroke-width="7" '
        f'stroke-linecap="round" stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" '
        f'transform="rotate(-90 60 60)" filter="url(#arcGlow-{dir_variant})" />'
        '<circle cx="60" cy="60" r="34" fill="none" stroke="rgba(34,211,238,0.14)" stroke-width="1" />'
        f'<text x="60" y="58" text-anchor="middle" fill="#F0F9FF" font-size="22" font-weight="700" '
        f'font-family="JetBrains Mono, SF Mono, Menlo, monospace">{conf_pct}%</text>'
        '<text x="60" y="74" text-anchor="middle" fill="#7DD3FC" font-size="8.5" font-weight="700" '
        'letter-spacing="1.4" font-family="JetBrains Mono, SF Mono, Menlo, monospace">CONF</text>'
        '</svg>'
    )
    audit_note = (
        f"Audit gate cleared ({latest_run.audit.pass_rate:.0%} grounded)."
        if latest_run and latest_run.audit.passed
        else "Audit status: review Decision details."
    )
    briefing = (
        f"{ticker} holds a {direction} bias over the next {pred.horizon_primary_days} trading days "
        f"at {conf_pct}% confidence, with a frozen ±{pred.deadband:.2%} deadband. {audit_note}"
    )
    st.markdown(
        f'<div class="signal-hero signal-hero--{dir_variant} hud-frame">'
        '<div class="hud-hero-grid">'
        f'<div class="hud-hero-gauge">{arc_svg}</div>'
        '<div class="hud-hero-body">'
        '<div class="signal-hero__top">'
        f'<div><div class="signal-hero__eyebrow">{html.escape(ticker)} · {pred.horizon_primary_days}-TRADING-DAY FORECAST</div>'
        f'<div class="signal-hero__headline">Expected <span class="dir-pill dir-pill--{dir_variant}">{direction}</span></div></div>'
        '<div class="signal-hero__meta">'
        f'<span class="meta-chip">As of {html.escape(pred.as_of_session.strftime("%b %d, %Y"))}</span>'
        f'<span class="meta-chip">Flat ±{pred.deadband:.2%}</span>'
        f'<span class="meta-chip">{html.escape(model_label)}</span>'
        '</div></div>'
        f'<div class="jarvis-briefing"><span class="briefing-tag">BRIEFING</span> {html.escape(briefing)}</div>'
        '</div></div></div>',
        unsafe_allow_html=True,
    )
    if pred.model_slug == "stub":
        st.warning(f"This is demo data from {pred.as_of_session}. It came from a deterministic stub, not the AI model. Use Analyze {ticker} now for a current model forecast.")
    if pred.as_of_session < date.today():
        st.caption(f"Last accepted stored call. It is dated {pred.as_of_session}; it is not a new prediction for today.")

    refresh_col, _ = st.columns([1, 3])
    with refresh_col:
        if st.button("Refresh market comparison", key="refresh_market_comparison"):
            st.session_state["market_refresh_generation"] = st.session_state.get("market_refresh_generation", 0) + 1
    generation = st.session_state.get("market_refresh_generation", 0)
    try:
        with st.spinner("Checking the latest available daily close…"):
            snapshot = _current_prices(ticker, str(settings.cache_dir), generation)
    except Exception as exc:  # noqa: BLE001 — make market-data availability visible
        st.error(f"Could not fetch a current market comparison: {type(exc).__name__}: {exc}")
        return

    sessions = snapshot["sessions"]
    closes = snapshot["closes"]
    base_session = pred.as_of_session.isoformat()
    if base_session not in sessions or not sessions:
        st.warning(f"Price history does not contain the prediction's entry close ({base_session}); no alignment is calculated.")
        return

    entry_pos = sessions.index(base_session)
    latest_pos = len(sessions) - 1
    entry_close = closes[entry_pos]
    latest_close = closes[latest_pos]
    move = latest_close / entry_close - 1.0
    if move >= pred.deadband:
        observed_label = "up"
    elif move <= -pred.deadband:
        observed_label = "down"
    else:
        observed_label = "flat"
    aligned = observed_label == pred.direction.value
    sessions_elapsed = latest_pos - entry_pos
    horizon_open = sessions_elapsed < pred.horizon_primary_days

    st.markdown("### What the market did")
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Entry close", f"${entry_close:,.2f}")
    kpi_cols[1].metric("Latest close", f"${latest_close:,.2f}", delta=f"{move:+.2%}")
    kpi_cols[2].metric("Observed label", observed_label.upper())
    kpi_cols[3].metric("Sessions elapsed", f"{sessions_elapsed} / {pred.horizon_primary_days}")
    st.write(
        f"At the prediction close ({base_session}), {ticker} was **${entry_close:,.2f}**. "
        f"The latest available close ({sessions[-1]}) is **${latest_close:,.2f}**, "
        f"a move of **{move:+.2%}**. That is classified as **{observed_label.upper()}** "
        f"using the prediction's frozen ±{pred.deadband:.2%} flat range."
    )
    chart_start_pos = max(0, entry_pos - 20)
    chart_sessions = sessions[chart_start_pos:]
    chart_closes = closes[chart_start_pos:]
    band_low = entry_close * (1 - pred.deadband)
    band_high = entry_close * (1 + pred.deadband)
    is_light = st.session_state.get("ui_theme") == "Light"
    chart_bg, chart_border, chart_text, chart_grid = (
        ("#FFFFFF", "#E2E8F0", "#475569", "#E2E8F0")
        if is_light
        else ("#0F172A", "#1E293B", "#94A3B8", "#1E293B")
    )
    line_color = "#0284C7" if is_light else "#38BDF8"
    corridor_fill = "rgba(245, 158, 11, 0.10)" if is_light else "rgba(245, 158, 11, 0.08)"
    latest_dot_color = "#10B981" if aligned else ("#F59E0B" if horizon_open else "#F43F5E")
    width, height = 960, 340
    left, right, top, bottom = 68, 22, 22, 54
    plot_width, plot_height = width - left - right, height - top - bottom
    chart_values = [*chart_closes, band_low, band_high]
    low_value, high_value = min(chart_values), max(chart_values)
    spread = high_value - low_value
    padding = spread * 0.14 if spread > 0 else max(abs(high_value) * 0.05, 1)
    low_value -= padding
    high_value += padding
    def x_at(i: int) -> float:
        return left + (plot_width * i / max(len(chart_sessions) - 1, 1))
    def y_at(value: float) -> float:
        return top + (high_value - value) * plot_height / (high_value - low_value)
    price_points = " ".join(
        f"{x_at(i):.1f},{y_at(value):.1f}" for i, value in enumerate(chart_closes)
    )
    area_points = (
        f"{x_at(0):.1f},{top + plot_height:.1f} "
        + price_points
        + f" {x_at(len(chart_closes) - 1):.1f},{top + plot_height:.1f}"
    )
    grid_lines = []
    for i in range(5):
        value = high_value - (high_value - low_value) * i / 4
        y = y_at(value)
        grid_lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="{chart_grid}" stroke-dasharray="2 4" />'
            f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" fill="{chart_text}" font-size="11" font-family="JetBrains Mono, SF Mono, Menlo, monospace">${value:,.0f}</text>'
        )
    date_labels = []
    for i in sorted(set(round(j * (len(chart_sessions) - 1) / 4) for j in range(5))):
        date_labels.append(
            f'<text x="{x_at(i):.1f}" y="{height-24}" text-anchor="middle" fill="{chart_text}" font-size="11" font-family="JetBrains Mono, SF Mono, Menlo, monospace">{chart_sessions[i][5:]}</text>'
        )
    entry_chart_pos = entry_pos - chart_start_pos
    entry_x = x_at(entry_chart_pos)
    entry_y = y_at(entry_close)
    latest_x = x_at(len(chart_closes) - 1)
    latest_y = y_at(latest_close)
    band_y_top = y_at(band_high)
    band_y_bot = y_at(band_low)
    chart_svg = (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Observed adjusted closes and prediction range" '
        f'style="display:block;width:100%;height:auto;border-radius:12px;border:1px solid {chart_border}">'
        '<defs>'
        '<linearGradient id="priceArea" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{line_color}" stop-opacity="0.28" />'
        f'<stop offset="100%" stop-color="{line_color}" stop-opacity="0.0" />'
        '</linearGradient>'
        '<filter id="lineGlow" x="-5%" y="-15%" width="110%" height="130%">'
        '<feGaussianBlur stdDeviation="2.2" result="blur" />'
        '<feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>'
        '</filter>'
        '</defs>'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="{chart_bg}" />'
        f'<rect x="{left}" y="{band_y_top:.1f}" width="{plot_width}" height="{max(band_y_bot - band_y_top, 1):.1f}" fill="{corridor_fill}" />'
        f'{"".join(grid_lines)}'
        f'<polygon points="{area_points}" fill="url(#priceArea)" />'
        f'<line x1="{left}" y1="{band_y_bot:.1f}" x2="{width-right}" y2="{band_y_bot:.1f}" stroke="#94A3B8" stroke-dasharray="6 5" stroke-width="1.2" />'
        f'<line x1="{left}" y1="{band_y_top:.1f}" x2="{width-right}" y2="{band_y_top:.1f}" stroke="#F59E0B" stroke-dasharray="6 5" stroke-width="1.2" />'
        f'<line x1="{entry_x:.1f}" y1="{top}" x2="{entry_x:.1f}" y2="{top+plot_height}" stroke="#22D3EE" stroke-dasharray="4 4" stroke-width="1.4" />'
        f'<polyline points="{price_points}" fill="none" stroke="{line_color}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" filter="url(#lineGlow)" />'
        f'<circle cx="{entry_x:.1f}" cy="{entry_y:.1f}" r="5.5" fill="{chart_bg}" stroke="#22D3EE" stroke-width="2.4" />'
        f'<circle cx="{latest_x:.1f}" cy="{latest_y:.1f}" r="5.5" fill="{latest_dot_color}" stroke="{chart_bg}" stroke-width="2" />'
        f'{"".join(date_labels)}'
        f'<line x1="{left+10}" y1="{height-8}" x2="{left+30}" y2="{height-8}" stroke="{line_color}" stroke-width="2.6" />'
        f'<text x="{left+36}" y="{height-4}" fill="{chart_text}" font-size="11">Observed close</text>'
        f'<rect x="{left+142}" y="{height-13}" width="16" height="10" rx="2" fill="{corridor_fill}" stroke="#F59E0B" stroke-width="1" />'
        f'<text x="{left+164}" y="{height-4}" fill="{chart_text}" font-size="11">Flat range (±{pred.deadband:.2%})</text>'
        f'<circle cx="{left+320}" cy="{height-8}" r="4" fill="{chart_bg}" stroke="#22D3EE" stroke-width="2" />'
        f'<text x="{left+330}" y="{height-4}" fill="{chart_text}" font-size="11">Entry close</text>'
        f'<circle cx="{left+424}" cy="{height-8}" r="4" fill="{latest_dot_color}" />'
        f'<text x="{left+434}" y="{height-4}" fill="{chart_text}" font-size="11">Latest close</text>'
        '</svg>'
    )
    st.markdown("#### Recent market trajectory · prediction range")
    st.markdown(chart_svg, unsafe_allow_html=True)
    st.caption(
        f"The prediction's flat range is shown by its two boundary lines: ${band_low:,.2f}–${band_high:,.2f}. "
        "The chart includes recent history before the call and observed closes after it; it does not draw a model-generated price path."
    )
    remaining = max(0, pred.horizon_primary_days - sessions_elapsed)
    if horizon_open:
        match_text = "matches" if aligned else "does not match"
        st.info(f"So far, the market move **{match_text}** the {pred.direction.value.upper()} prediction. {sessions_elapsed} of {pred.horizon_primary_days} trading sessions have elapsed; {remaining} remain. This is provisional.")
    else:
        message = f"The {pred.horizon_primary_days}-day window is complete. The market result was {observed_label.upper()}; the prediction was {pred.direction.value.upper()}."
        if aligned:
            st.success(message)
        else:
            st.error(message)
    if snapshot["refresh_error"]:
        st.warning(f"Yahoo refresh failed; showing the most recent cached daily bar. {snapshot['refresh_error']}")
    else:
        st.caption(f"Yahoo Finance adjusted daily data · latest bar {sessions[-1]} · refreshed for this page check.")
    with st.expander("Why the model made this call"):
        if pred.rationale:
            st.write(pred.rationale)
        else:
            st.caption("No rationale was saved with this prediction.")
    st.caption("Market feed: Yahoo Finance adjusted daily closes. This feed can be delayed; latest bar date is shown above. This is a research comparison, not an order instruction.")


def render_predictions_and_quality_tab(data: ui_data.DashboardData, settings) -> None:
    """Dedicated window holding all recorded predictions and deterministic engine quality metrics."""
    st.subheader("All predictions & engine quality")
    st.caption(
        "Cross-watchlist command view of every recorded prediction, its resolved outcome, "
        "and deterministic engine/auditor quality across all research runs."
    )

    runs = data.all_runs or data.runs
    eq = ui_data.engine_quality_summary(runs, data.predictions, data.outcomes)

    st.markdown("#### Deterministic engine & auditor quality")
    q_row1 = st.columns(3)
    q_row1[0].metric(
        "Audit gate pass rate",
        f"{eq['audit_pass_rate']:.1%}" if eq["audit_pass_rate"] is not None else "n/a",
    )
    q_row1[1].metric(
        "Numeric grounding (mean)",
        f"{eq['mean_numeric_pass_rate']:.1%}" if eq["mean_numeric_pass_rate"] is not None else "n/a",
    )
    q_row1[2].metric(
        "Accounting identities pass",
        f"{eq['identity_pass_rate']:.1%}" if eq["identity_pass_rate"] is not None else "n/a",
    )

    q_row2 = st.columns(4)
    q_row2[0].metric(
        "Citation completeness",
        f"{eq['citation_complete_rate']:.1%}" if eq["citation_complete_rate"] is not None else "n/a",
    )
    q_row2[1].metric(
        "First-draft pass rate",
        f"{eq['first_pass_rate']:.1%}" if eq["first_pass_rate"] is not None else "n/a",
    )
    q_row2[2].metric(
        "Predictions (live / stub)",
        f"{eq['n_predictions']} ({eq['live_predictions']} / {eq['stub_predictions']})",
    )
    q_row2[3].metric("Research runs saved", eq["n_runs"])
    cost_label = f" · Total logged LLM cost: ${eq['total_cost_usd']:.4f}" if eq["total_cost_usd"] is not None else ""
    st.caption(
        f"Snapshot across {eq['n_runs']} research run(s): {eq['n_resolved_primary']} resolved 5d call(s), "
        f"{eq['n_pending_primary']} pending{cost_label}."
    )

    st.markdown("#### All recorded predictions")
    pred_by_id = {p.prediction_id: p for p in data.predictions}
    all_rows = []
    for row in ui_data.prediction_table(data.predictions, data.outcomes):
        pred_obj = pred_by_id.get(row["Prediction ID"])
        outcome_5d = row.get("5d outcome", "pending")
        hit_5d = "pending" if outcome_5d == "pending" else ("hit" if outcome_5d == row["Call"] else "miss")
        enriched = {
            **row,
            "5d hit": hit_5d,
            "Model": (pred_obj.model_slug or "unknown") if pred_obj else "unknown",
        }
        all_rows.append(enriched)
    if not all_rows:
        st.info("No predictions recorded yet. Load offline demo data or run a live analysis from the sidebar.")
    else:
        tickers = ["All", *sorted({r["Ticker"] for r in all_rows})]
        series_opts = ["All", *sorted({r["Series"] for r in all_rows})]
        call_opts = ["All", "up", "flat", "down"]
        status_opts = ["All", "Resolved", "Pending"]
        model_opts = ["All", *sorted({str(r["Model"]) for r in all_rows})]

        f_cols = st.columns(5)
        sel_ticker = f_cols[0].selectbox("Ticker", options=tickers, key="pq_filter_ticker")
        sel_series = f_cols[1].selectbox("Series", options=series_opts, key="pq_filter_series")
        sel_call = f_cols[2].selectbox("Call", options=call_opts, key="pq_filter_call")
        sel_status = f_cols[3].selectbox("5d status", options=status_opts, key="pq_filter_status")
        sel_model = f_cols[4].selectbox("Model", options=model_opts, key="pq_filter_model")

        filtered = [
            r for r in all_rows
            if (sel_ticker == "All" or r["Ticker"] == sel_ticker)
            and (sel_series == "All" or r["Series"] == sel_series)
            and (sel_call == "All" or r["Call"] == sel_call)
            and (sel_model == "All" or r["Model"] == sel_model)
            and (
                sel_status == "All"
                or (sel_status == "Resolved" and r.get("5d outcome") != "pending")
                or (sel_status == "Pending" and r.get("5d outcome") == "pending")
            )
        ]

        resolved_rows = [r for r in filtered if r.get("5d hit") in {"hit", "miss"}]
        hits = sum(1 for r in resolved_rows if r.get("5d hit") == "hit")
        mean_conf = sum(float(r["Confidence"]) for r in filtered) / len(filtered) if filtered else None

        s_cols = st.columns(4)
        s_cols[0].metric("Matching calls", len(filtered))
        s_cols[1].metric("Resolved (5d)", len(resolved_rows))
        s_cols[2].metric(
            "Hit rate (5d)",
            f"{hits / len(resolved_rows):.1%}" if resolved_rows else "n/a",
        )
        s_cols[3].metric(
            "Mean confidence",
            f"{mean_conf:.0%}" if mean_conf is not None else "n/a",
        )
        st.caption(
            "Matching calls counts accepted predictions matching the filters. Every analysis attempt is "
            "persisted in SQLite; rejected drafts remain listed under Run History."
        )

        st.dataframe(pd.DataFrame(filtered), hide_index=True, width="stretch")

    if eq["by_ticker"]:
        st.markdown("#### Engine & prediction breakdown by ticker")
        st.dataframe(pd.DataFrame(eq["by_ticker"]), hide_index=True, width="stretch")

    render_golden_report(data, settings)


def render_discovery_tab(db_path: str, settings) -> None:
    """Exploratory universe scanner and grounded trade-setup discovery."""
    st.subheader("Exploratory stock & trade discovery")
    st.caption(
        "Stage 1 screens a universe deterministically (EMA trend, RSI, MACD, ATR stops, 8-K catalysts). "
        "Stage 2 asks the cheap-tier LLM to propose grounded trade setups verified against the shortlist. "
        "Watchlist names (and any ticker with a weekly call) are excluded so Discovery surfaces only new ideas. "
        "Clicking Deep Analyze on a Discovery idea records its weekly call, adds that ticker to tracked stocks, "
        "and excludes it from future scans. "
        f"Live scans use {len(UNTRACKED_DISCOVERY_UNIVERSE)} pre-registered US large caps; "
        f"offline scans use the {len(FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE)} fixture-backed names."
    )

    has_key = settings.has_llm_key
    live_available = has_key and not settings.llm_stub_mode

    ctrl_cols = st.columns([2, 2, 1])
    universe_choice = ctrl_cols[0].selectbox(
        "Universe",
        options=[
            "Untracked US leaders (pre-registered)",
            "Custom tickers",
        ],
        key="disc_universe",
    )
    offline_scan = ctrl_cols[1].checkbox(
        "Offline fixtures + stub LLM",
        value=not live_available,
        key="disc_offline",
        help="Use bundled fixture prices and deterministic stub LLM (no network or API spend).",
    )
    top_n = int(ctrl_cols[2].number_input("Shortlist", min_value=3, max_value=20, value=8, key="disc_top_n"))

    custom_raw = ""
    if universe_choice == "Custom tickers":
        custom_raw = st.text_input(
            "Tickers (comma-separated)",
            value="AMD, AVGO, META, TSLA",
            key="disc_custom_tickers",
        )

    if universe_choice.startswith("Untracked"):
        tickers: list[str] = list(
            FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE if offline_scan else UNTRACKED_DISCOVERY_UNIVERSE
        )
    else:
        tickers = [t.strip().upper() for t in custom_raw.split(",") if t.strip()]

    if st.button("Scan universe & generate setups", type="primary", key="disc_run_btn"):
        if not tickers:
            st.warning("Enter at least one ticker to scan.")
        else:
            with st.spinner(f"Scanning {len(tickers)} ticker(s)…"):
                try:
                    if offline_scan:
                        mkt: CSVProvider | YFinanceProvider = CSVProvider(settings.fixtures_dir / "prices")
                        llm = LLMClient(settings=settings, stub=True)
                        scan_as_of = date(2026, 12, 18)
                    else:
                        mkt = YFinanceProvider(settings=settings, offline=False)
                        llm = LLMClient(settings=settings, stub=False)
                        scan_as_of = date.today()
                    tracked = discovery_excluded_tickers(CopilotStore(Path(db_path)))
                    memory = build_memory_digest(
                        CopilotStore(Path(db_path)),
                        ticker=None,
                        series=DISCOVERY_SERIES,
                        as_of_session=scan_as_of,
                    )
                    report, audit, candidates, warnings = run_discovery(
                        tickers,
                        market_provider=mkt,
                        as_of=scan_as_of,
                        llm=llm,
                        top_n=top_n,
                        exclude_tickers=tracked,
                        memory=memory,
                    )
                    scan_id = f"scan-{scan_as_of.isoformat()}-{uuid4().hex[:8]}"
                    persisted = persist_discovery_scan(
                        CopilotStore(Path(db_path)),
                        report,
                        audit,
                        candidates,
                        market_provider=mkt,
                        scan_id=scan_id,
                        memory=memory,
                    )
                except Exception as exc:  # noqa: BLE001 — surface scan errors cleanly
                    st.error(f"Discovery scan failed: {type(exc).__name__}: {exc}")
                else:
                    st.session_state["discovery_result"] = {
                        "report": report,
                        "audit": audit,
                        "candidates": candidates,
                        "warnings": warnings,
                        "persisted": persisted,
                    }

    saved = st.session_state.get("discovery_result")
    if not saved:
        st.info("Click **Scan universe & generate setups** above to screen candidates and propose grounded trade ideas.")
        return

    report = saved["report"]
    audit = saved["audit"]
    candidates = saved["candidates"]
    warnings = saved["warnings"]
    persisted = saved.get("persisted") or {}

    if persisted:
        note = (
            f"Logged {persisted.get('ideas_saved', 0)} discovery idea(s) to SQLite; "
            f"{persisted.get('predictions_recorded', 0)} queued under series='discovery' for "
            "automatic 5-trading-day scoring against the momentum_20d baseline."
        )
        duplicates = int(persisted.get("predictions_duplicate", 0))
        rejected = int(persisted.get("predictions_rejected", 0))
        if duplicates:
            note += f" {duplicates} prediction(s) already recorded for this session."
        if rejected:
            note += f" {rejected} idea(s) not queued (audit/contract gate)."
        st.info(note)

    k_cols = st.columns(4)
    k_cols[0].metric("Universe scanned", report.universe_size)
    k_cols[1].metric("Shortlisted", report.shortlist_count)
    k_cols[2].metric("Trade setups", len(report.ideas))
    audit_label = (
        "PASS" if audit.passed and report.ideas else ("N/A" if audit.passed else "FLAGGED")
    )
    k_cols[3].metric("Grounding audit", audit_label)

    if report.market_regime_summary:
        st.markdown(
            f'<div class="jarvis-briefing"><span class="briefing-tag">SCANNER</span> {html.escape(report.market_regime_summary)}</div>',
            unsafe_allow_html=True,
        )
    if not audit.passed:
        st.warning(
            f"Discovery grounding check flagged issues — unknown_tickers={audit.unknown_tickers}, "
            f"invalid_citations={audit.invalid_citations}"
        )
    if warnings:
        with st.expander(f"Scan notes / skipped tickers ({len(warnings)})"):
            _bullets(warnings)

    if report.ideas:
        st.markdown("#### Proposed trade setups (research only)")
        for idx in range(0, len(report.ideas), 2):
            pair = st.columns(2)
            for col_idx, idea in enumerate(report.ideas[idx : idx + 2]):
                bias = idea.bias.value.upper()
                variant = {"UP": "up", "DOWN": "down", "FLAT": "flat"}.get(bias, "flat")
                card_html = (
                    f'<div class="case-card case-card--{"bull" if bias == "UP" else ("bear" if bias == "DOWN" else "flat")}">'
                    '<div class="signal-hero__top">'
                    f'<div class="signal-hero__headline">{html.escape(idea.ticker)} '
                    f'<span class="dir-pill dir-pill--{variant}">{bias}</span></div>'
                    f'<span class="meta-chip">{html.escape(idea.setup_type)} · {idea.conviction:.0%}</span>'
                    "</div>"
                    f'<p style="margin:.6rem 0 .45rem;font-size:.9rem;">{html.escape(idea.thesis)}</p>'
                    f'<div class="mono" style="font-size:.76rem;color:#7DD3FC;">'
                    f'Entry: {html.escape(idea.entry_reference)} · Stop: {html.escape(idea.invalidation_level)}'
                    "</div>"
                    f'<div style="font-size:.78rem;color:#94A3B8;margin-top:.3rem;">{html.escape(idea.risk_note)}</div>'
                    "</div>"
                )
                pair[col_idx].markdown(card_html, unsafe_allow_html=True)

    if candidates:
        st.markdown("#### Deterministic screener shortlist")
        shortlist_rows = [
            {
                "Ticker": c.ticker,
                "Close": f"${c.close:,.2f}",
                "Setup": c.setup_tag,
                "Score": c.score,
                "Daily": c.trend_daily or "—",
                "Weekly": c.trend_weekly or "—",
                "RSI 14": round(c.rsi_14, 1) if c.rsi_14 is not None else None,
                "ATR %": f"{c.atr_pct:.2%}" if c.atr_pct is not None else "—",
                "Stop 1.5x": f"${c.stop_1_5x:,.2f}" if c.stop_1_5x is not None else "—",
                "Rec. shares": c.recommended_shares,
            }
            for c in candidates
        ]
        st.dataframe(pd.DataFrame(shortlist_rows), hide_index=True, width="stretch")

        st.markdown("#### Send candidate to full AI research")
        deep_cols = st.columns([2, 2])
        target_ticker = deep_cols[0].selectbox(
            "Select candidate",
            options=[c.ticker for c in candidates],
            key="disc_deep_ticker",
        )
        if deep_cols[1].button(
            f"Run full AI analysis · {target_ticker}",
            disabled=not live_available,
            key="disc_deep_run",
        ):
            with st.status(f"Running full 4-worker + CIO + Auditor pipeline for {target_ticker}…", expanded=True) as progress:
                try:
                    providers = default_providers(offline=False, tickers=[target_ticker], settings=settings)
                    res_rows = run_weekly(
                        CopilotStore(Path(db_path)),
                        tickers=[target_ticker],
                        providers=providers,
                        offline=False,
                        settings=settings,
                        progress_callback=lambda msg: progress.update(label=msg),
                    )
                except Exception as exc:  # noqa: BLE001 — report provider errors
                    st.error(f"Deep analysis failed: {type(exc).__name__}: {exc}")
                else:
                    row = res_rows[0] if res_rows else {}
                    if row.get("direction"):
                        st.success(f"Recorded {row['direction'].upper()} call for {target_ticker} ({row.get('session')}).")
                        st.rerun()
                    else:
                        st.warning(f"No forecast saved: {row.get('error') or row.get('status', 'no result')}")


def render_golden_report(data: ui_data.DashboardData, settings) -> None:
    """Show the deterministic fixture replay acceptance results."""
    st.markdown("## Fixture replay checks")
    if data.scorecards:
        rows = []
        for card in data.scorecards:
            rows.append({
                "Series": card.series,
                "Horizon": f"{card.horizon_days} trading day(s)",
                "Resolved / recorded": f"{card.n_resolved} / {card.n_predictions}",
                "Coverage": f"{card.coverage:.0%}",
                "Accuracy": f"{card.accuracy:.1%}" if card.accuracy is not None else "—",
                "95% CI": (f"{card.ci_low:.1%}–{card.ci_high:.1%}" if card.ci_low is not None and card.ci_high is not None else "—"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption("The live prediction track record is empty until calls reach their evaluation horizon.")

    report_path = settings.data_dir / "reports" / "golden_eval.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            st.warning("The saved golden evaluation report could not be read.")
        else:
            passed = bool(report.get("targets_met"))
            st.markdown("### Golden replay · " + ("all targets met" if passed else "targets need review"))
            st.caption(f"{report.get('n_cases', 0)} fixture cases · generated {report.get('generated_at', 'unknown')}")
            targets = report.get("targets", {})
            measures = [
                ("Statement checks", "statement_pass_rate", "n_statement_passed", "n_cases"),
                ("Numeric grounding", "numeric_grounding_pass_rate", "n_checks_supported", "n_checks_total"),
                ("Memo audit", "memo_audit_pass_rate", "n_memos_passed", "n_cases"),
                ("Citation completeness", "citation_completeness", "n_memos_complete_citations", "n_cases"),
                ("Point-in-time replay", "pit_pass_rate", "n_pit_passed", "n_cases"),
                ("Planted flaw detection", "planted_flaw_detection_rate", None, None),
            ]
            target_rows = []
            for label, key, count_key, total_key in measures:
                value = report.get(key)
                target = targets.get(key)
                count = (f"{report.get(count_key, 0)} / {report.get(total_key, 0)}" if count_key else "—")
                target_rows.append({"Acceptance check": label, "Result": f"{value:.1%}" if value is not None else "not run", "Target": f"≥ {target:.0%}" if target is not None else "—", "Cases / checks": count, "Status": "PASS" if value is not None and target is not None and value >= target else "REVIEW"})
            st.dataframe(pd.DataFrame(target_rows), hide_index=True, width="stretch")
    else:
        st.caption("No saved golden replay report yet. Run `python -m copilot.eval.golden_runner --cases data/golden_cases.json --out data/reports/golden_eval.json` to include it here.")


def _fmt_budget_int(value: Any) -> str:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{int(value):,}"


def _fmt_budget_tokens(value: Any) -> str:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    amount = float(value)
    if amount >= 1_000_000:
        return f"{amount / 1_000_000:.2f}M"
    if amount >= 1_000:
        return f"{amount / 1_000:.1f}K"
    return f"{int(amount)}"


def _budget_strip_html(budget: dict[str, Any]) -> str:
    """Compact Streamlit strip: active key, pool meters and per-key budgets."""

    def _as_dict(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    raw_keys = budget.get("keys")
    keys: list[dict[str, Any]] = (
        [item for item in raw_keys if isinstance(item, dict)] if isinstance(raw_keys, list) else []
    )
    if not budget.get("live_ready") or not keys:
        title = "OFFLINE STUB" if budget.get("stub_mode") else "NO API KEY"
        message = html.escape(str(budget.get("message") or "UNAVAILABLE"))
        return (
            '<div class="llm-budget-strip"><div class="lb-identity">'
            '<span class="lb-label">LLM Key</span>'
            f'<span class="lb-key">{title}</span>'
            f'<span class="lb-state exhausted">{message}</span>'
            '<span class="lb-label">AUTO-ROTATE OFF</span></div></div>'
        )

    active = _as_dict(budget.get("active_key"))
    next_key = _as_dict(budget.get("next_key"))
    active_row = next((k for k in keys if k.get("index") == active.get("index")), None)
    active_info: dict[str, Any] = active_row if active_row is not None else active
    status = str(active_info.get("status") or "ready")
    if status == "cooling":
        seconds = math.ceil(float(active_info.get("cooldown_remaining") or 0.0))
        status_text = f"COOLING {seconds}s"
    else:
        status_text = status.upper()

    def meter(title: str, total: dict[str, Any], formatter: Any) -> str:
        used = total.get("used") or 0
        limit = total.get("limit")
        if limit is None:
            text = f"{formatter(used)} used · cap off"
        else:
            remaining = total.get("remaining")
            if remaining is None:
                remaining = max(0, limit - used)
            text = f"{formatter(remaining)} left · {formatter(used)} / {formatter(limit)}"
        pct = 0.0 if not limit else max(0.0, min(100.0, float(used) / float(limit) * 100.0))
        fill_cls = "lb-fill crit" if pct >= 90 else ("lb-fill warn" if pct >= 70 else "lb-fill")
        return (
            f'<div class="lb-meter"><div class="lb-meter-head"><span>{title}</span>'
            f'<strong>{text}</strong></div><div class="lb-track">'
            f'<div class="{fill_cls}" style="width:{pct:.1f}%"></div></div></div>'
        )

    def remaining_text(value: Any, formatter: Any) -> str:
        return "off" if value is None else f"{formatter(value)} left"

    def used_of(used: Any, limit: Any, formatter: Any) -> str:
        return f"{formatter(used)}/{'off' if limit is None else formatter(limit)}"

    totals = _as_dict(budget.get("totals"))
    chips: list[str] = []
    for key in keys:
        key_status = str(key.get("status") or "ready")
        if key_status == "cooling":
            key_state = f"COOLING {math.ceil(float(key.get('cooldown_remaining') or 0.0))}s"
        else:
            key_state = key_status.upper()
        dot_cls = "" if key_status == "ready" else f" {html.escape(key_status)}"
        title_text = (
            f"Key #{key.get('number')} {key.get('mask')} · "
            f"{'active' if key.get('active') else 'standby'} · "
            f"RPD {used_of(key.get('rpd_used'), key.get('rpd_limit'), _fmt_budget_int)} used · "
            f"RPM {used_of(key.get('rpm_used'), key.get('rpm_limit'), _fmt_budget_int)} used · "
            f"TPM {used_of(key.get('tpm_used'), key.get('tpm_limit'), _fmt_budget_tokens)} used · "
            "resets 00:00 PT"
        )
        chip_text = (
            f"#{key.get('number')} {key.get('mask')} · "
            f"RPD {remaining_text(key.get('rpd_remaining'), _fmt_budget_int)} · "
            f"RPM {remaining_text(key.get('rpm_remaining'), _fmt_budget_int)} · "
            f"TPM {remaining_text(key.get('tpm_remaining'), _fmt_budget_tokens)} · {key_state}"
        )
        chips.append(
            f'<span class="lb-chip{" active" if key.get("active") else ""}" '
            f'title="{html.escape(title_text)}"><span class="dot{dot_cls}"></span>'
            f"{html.escape(chip_text)}</span>"
        )
    meters = (
        meter("RPM · pool", _as_dict(totals.get("rpm")), _fmt_budget_int)
        + meter("TPM · pool", _as_dict(totals.get("tpm")), _fmt_budget_tokens)
        + meter("RPD · pool", _as_dict(totals.get("rpd")), _fmt_budget_int)
    )
    next_label = next_key.get("label") or "—"
    return (
        '<div class="llm-budget-strip"><div class="lb-identity">'
        '<span class="lb-label">LLM Key</span>'
        f'<span class="lb-key">{html.escape(str(active.get("label") or "—"))}</span>'
        f'<span class="lb-state {html.escape(status)}">{html.escape(status_text)}</span>'
        f'<span class="lb-label">AUTO-ROTATE · {len(keys)} KEYS · '
        f'NEXT {html.escape(str(next_label))}</span></div>'
        f'<div class="lb-meters">{meters}</div>'
        f'<div class="lb-keys">{"".join(chips)}</div></div>'
    )


@st.fragment(run_every=10)
def _llm_budget_fragment(settings: Settings) -> None:
    st.markdown(_budget_strip_html(llm_budget_status(settings)), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title="Research & Risk Copilot (POC)",
        page_icon=":bar_chart:",
        layout="wide",
    )
    settings = get_settings()
    theme_mode = st.sidebar.radio("Appearance", ["Dark", "Light"], horizontal=True, key="ui_theme")
    light_theme_css = """
      :root {color-scheme: light;}
      .stApp {background: #F8FAFC; color: #0F172A;}
      [data-testid="stHeader"] {background: rgba(248,250,252,.92); border-bottom-color: #E2E8F0;}
      [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {background: #F1F5F9; border-right-color: #E2E8F0;}
      .app-masthead {background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%); border-color: #E2E8F0;}
      h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {color: #0F172A;}
      .masthead-subtitle, [data-testid="stCaptionContainer"] p {color: #64748B;}
      [data-testid="stMetric"] {background: #FFFFFF; border-color: #E2E8F0; box-shadow: 0 1px 2px rgba(15,23,42,.04);}
      [data-testid="stMetricLabel"] {color: #64748B;}
      [data-testid="stMetricValue"] {color: #0F172A;}
      [data-testid="stTabs"] [data-baseweb="tab-list"] {background: #F1F5F9; border-color: #E2E8F0;}
      [data-testid="stTabs"] button[role="tab"] {color: #64748B;}
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {background: #FFFFFF; color: #0F172A; box-shadow: 0 1px 3px rgba(15,23,42,.08);}
      [data-testid="stExpander"] {background: #FFFFFF; border-color: #E2E8F0; color: #0F172A;}
      [data-testid="stAlert"], [data-testid="stAlert"] > div {background: #F0F9FF !important; border-color: #BAE6FD !important; color: #0F172A !important;}
      [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p, [data-testid="stAlert"] svg {color: #0F172A !important; fill: #0284C7 !important;}
      [data-testid="stBaseButton-secondary"] {background: #FFFFFF; color: #0F172A; border-color: #CBD5E1;}
      [data-testid="stBaseButton-secondary"]:hover {background: #F1F5F9; color: #0F172A; border-color: #0EA5E9;}
      [data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="combobox"] {background: #FFFFFF !important; border-color: #CBD5E1 !important; color: #0F172A !important;}
      [data-testid="stSelectbox"] [data-baseweb="select"] *, [data-testid="stSelectbox"] [role="combobox"] * {color: #0F172A !important;}
      [data-baseweb="input"] > div, [data-baseweb="textarea"] > div {background: #FFFFFF; border-color: #CBD5E1;}
      .model-badge {background: #FFFFFF; border-color: #CBD5E1; color: #475569;}
      .model-badge code {color: #0284C7;}
      .llm-budget-strip {background: #FFFFFF; border-color: #E2E8F0;}
      .llm-budget-strip .lb-label {color: #64748B;}
      .llm-budget-strip .lb-key {color: #0284C7; background: #E0F2FE; border-color: #7DD3FC;}
      .llm-budget-strip .lb-state {color: #64748B; border-color: #CBD5E1;}
      .llm-budget-strip .lb-state.ready {color: #047857; border-color: #6EE7B7; background: #ECFDF5;}
      .llm-budget-strip .lb-state.cooling {color: #B45309; border-color: #FCD34D; background: #FFFBEB;}
      .llm-budget-strip .lb-state.capped, .llm-budget-strip .lb-state.exhausted {color: #BE123C; border-color: #FDA4AF; background: #FFF1F2;}
      .llm-budget-strip .lb-meter-head {color: #64748B;}
      .llm-budget-strip .lb-meter-head strong {color: #0F172A;}
      .llm-budget-strip .lb-track {background: #E2E8F0; border-color: #CBD5E1;}
      .llm-budget-strip .lb-fill {background: #0284C7;}
      .llm-budget-strip .lb-chip {color: #475569; background: #F8FAFC; border-color: #CBD5E1;}
      .llm-budget-strip .lb-chip.active {color: #0F172A; background: #E0F2FE; border-color: #38BDF8;}
      .signal-hero {background: #FFFFFF; border-color: #E2E8F0; box-shadow: 0 4px 16px rgba(15,23,42,.05);}
      .signal-hero__eyebrow, .meter-label {color: #64748B;}
      .signal-hero__headline {color: #0F172A;}
      .meta-chip {background: #F1F5F9; border-color: #E2E8F0; color: #334155;}
      .meter-track {background: #E2E8F0;}
      .case-card {background: #FFFFFF; border-color: #E2E8F0;}
      .case-card__list li {color: #334155;}
      .hud-status {color: #0284C7;}
      .telemetry-strip {background: #FFFFFF; border-color: #E2E8F0;}
      .t-node {background: #F8FAFC; border-color: #CBD5E1; color: #334155;}
      .t-node--ok {border-color: rgba(16,185,129,.4); color: #047857;}
      .t-node--fail {border-color: rgba(244,63,94,.4); color: #BE123C;}
      .jarvis-briefing {background: #F0F9FF; border-color: #BAE6FD; color: #0F172A;}
      .briefing-tag {background: #0284C7; color: #FFFFFF;}
      .arc-gauge text:first-of-type {fill: #0F172A;}
      .arc-gauge text:last-of-type {fill: #0284C7;}
      [data-testid="stMarkdownContainer"] code {color: #0284C7; background: #E0F2FE;}
      hr {border-color: #E2E8F0;}
    """ if theme_mode == "Light" else ""
    st.markdown("""
    <style>
      :root {color-scheme: dark;}
      @keyframes hudPulse {
        0%, 100% {opacity: 1; box-shadow: 0 0 8px #22D3EE;}
        50% {opacity: .45; box-shadow: 0 0 2px #22D3EE;}
      }
      @keyframes arcSpin {
        from {transform: rotate(0deg);}
        to {transform: rotate(360deg);}
      }
      html, body, .stApp {font-family: Inter, -apple-system, system-ui, BlinkMacSystemFont, sans-serif;}
      .stApp {
        background-color: #030712;
        background-image:
          radial-gradient(circle at 50% 0%, rgba(34,211,238,.09) 0%, transparent 55%),
          linear-gradient(rgba(34,211,238,.03) 1px, transparent 1px),
          linear-gradient(90deg, rgba(34,211,238,.03) 1px, transparent 1px);
        background-size: 100% 100%, 40px 40px, 40px 40px;
        color: #E0F2FE;
        min-height: 100vh;
      }
      [data-testid="stHeader"] {height: 3.1rem; background: rgba(3,7,18,.88); backdrop-filter: blur(10px); border-bottom: 1px solid rgba(34,211,238,.18);}
      [data-testid="stSidebar"] {width: clamp(256px, 20vw, 340px) !important; min-width: clamp(256px, 20vw, 340px) !important; background: #060D1A; border-right: 1px solid rgba(34,211,238,.18);}
      [data-testid="stSidebar"] > div:first-child {background: #060D1A;}
      .block-container {max-width: 1340px; padding: 3.9rem 2rem 2.5rem;}
      .hud-frame {
        position: relative;
        box-shadow: 0 0 24px rgba(34,211,238,.06), inset 0 0 20px rgba(34,211,238,.03);
      }
      .hud-frame::before, .hud-frame::after {
        content: "";
        position: absolute;
        width: 14px;
        height: 14px;
        pointer-events: none;
      }
      .hud-frame::before {top: -1px; left: -1px; border-top: 2px solid #22D3EE; border-left: 2px solid #22D3EE; border-top-left-radius: 6px;}
      .hud-frame::after {bottom: -1px; right: -1px; border-bottom: 2px solid #22D3EE; border-right: 2px solid #22D3EE; border-bottom-right-radius: 6px;}
      .app-masthead {display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin: 0 0 .9rem; padding: 1.05rem 1.35rem; border-radius: 12px; background: linear-gradient(135deg, rgba(8,18,36,.95) 0%, rgba(12,26,52,.92) 100%); border: 1px solid rgba(34,211,238,.25);}
      .hud-status {display: inline-flex; align-items: center; gap: .45rem; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: .65rem; font-weight: 700; letter-spacing: .12em; color: #22D3EE; margin-bottom: .3rem;}
      .pulse-dot {width: 7px; height: 7px; border-radius: 50%; background: #22D3EE; display: inline-block; animation: hudPulse 2.2s ease-in-out infinite;}
      .app-masthead h1 {line-height: 1.15; letter-spacing: -.03em; font-size: 1.45rem; font-weight: 700; margin: 0;}
      .masthead-subtitle {margin-top: .25rem; color: #7DD3FC; font-size: .68rem; font-weight: 600; letter-spacing: .12em;}
      .telemetry-strip {display: flex; align-items: center; flex-wrap: wrap; gap: .45rem; padding: .55rem .85rem; margin-bottom: .95rem; border-radius: 10px; background: rgba(8,18,36,.85); border: 1px solid rgba(34,211,238,.2); font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: .68rem; letter-spacing: .05em;}
      .t-node {display: inline-flex; align-items: center; gap: .38rem; padding: .24rem .55rem; border-radius: 6px; background: rgba(15,23,42,.9); border: 1px solid rgba(148,163,184,.2); color: #94A3B8;}
      .t-node strong {font-weight: 700;}
      .t-node--ok {border-color: rgba(34,211,238,.38); color: #E0F2FE; background: rgba(34,211,238,.08);}
      .t-node--ok .t-dot {background: #22D3EE; box-shadow: 0 0 6px #22D3EE;}
      .t-node--fail {border-color: rgba(251,113,133,.45); color: #FFE4E6; background: rgba(244,63,94,.12);}
      .t-node--fail .t-dot {background: #FB7185; box-shadow: 0 0 6px #FB7185;}
      .t-node--idle .t-dot {background: #64748B;}
      .t-dot {width: 6px; height: 6px; border-radius: 50%; display: inline-block;}
      .t-arrow {color: #38BDF8; font-weight: 700; padding: 0 .1rem;}
      h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {color: #E0F2FE;}
      h2 {font-size: 1.18rem; font-weight: 650; letter-spacing: -.02em; margin-top: .8rem;}
      h3 {font-size: 1.02rem; font-weight: 600; margin-top: .9rem;}
      [data-testid="stCaptionContainer"] p {color: #94A3B8;}
      [data-testid="stMetric"] {background: rgba(8,18,36,.92); border: 1px solid rgba(34,211,238,.22); padding: .95rem 1.1rem; border-radius: 10px; box-shadow: inset 0 1px 0 rgba(34,211,238,.08);}
      [data-testid="stMetricLabel"] {color: #7DD3FC; font-size: .7rem; font-weight: 600; text-transform: uppercase; letter-spacing: .07em;}
      [data-testid="stMetricValue"] {color: #F0F9FF; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 1.48rem; font-weight: 700; font-variant-numeric: tabular-nums;}
      [data-testid="stTabs"] [data-baseweb="tab-list"] {gap: .3rem; padding: .3rem; background: rgba(8,18,36,.9); border: 1px solid rgba(34,211,238,.2); border-radius: 10px; margin-bottom: 1.1rem;}
      [data-testid="stTabs"] button[role="tab"] {color: #94A3B8; padding: .5rem .95rem; border-radius: 7px; border: none !important; font-weight: 500; font-size: .86rem;}
      [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {background: rgba(34,211,238,.14); color: #F0F9FF; font-weight: 600; box-shadow: inset 0 -2px 0 #22D3EE;}
      [data-testid="stTabs"] [data-baseweb="tab-highlight"] {display: none;}
      [data-testid="stExpander"] {background: rgba(8,18,36,.9); border: 1px solid rgba(34,211,238,.2); border-radius: 10px;}
      [data-testid="stAlert"] {background: rgba(8,18,36,.92); border: 1px solid rgba(34,211,238,.3); color: #E0F2FE; border-radius: 10px;}
      [data-testid="stDataFrame"] {border: 1px solid rgba(34,211,238,.22); border-radius: 10px; overflow: hidden;}
      [data-testid="stBaseButton-primary"] {background: linear-gradient(135deg, #0891B2 0%, #22D3EE 100%); border: none; border-radius: 8px; font-weight: 700; color: #030712; letter-spacing: .02em;}
      [data-testid="stBaseButton-primary"]:hover {background: linear-gradient(135deg, #06B6D4 0%, #67E8F9 100%); box-shadow: 0 0 16px rgba(34,211,238,.35);}
      [data-testid="stBaseButton-secondary"] {background: rgba(8,18,36,.9); color: #E0F2FE; border: 1px solid rgba(34,211,238,.28); border-radius: 8px;}
      [data-testid="stBaseButton-secondary"]:hover {background: rgba(34,211,238,.12); color: #FFFFFF; border-color: #22D3EE;}
      [data-testid="stWidgetLabel"] p {color: #BAE6FD;}
      [data-testid="stSelectbox"] [data-baseweb="select"] > div, [data-testid="stSelectbox"] [role="combobox"] {background: rgba(8,18,36,.95) !important; border-color: rgba(34,211,238,.28) !important; color: #E0F2FE !important; border-radius: 8px;}
      [data-testid="stSelectbox"] [data-baseweb="select"] *, [data-testid="stSelectbox"] [role="combobox"] * {color: #E0F2FE !important;}
      [data-baseweb="input"] > div, [data-baseweb="textarea"] > div {background: rgba(8,18,36,.95); border-color: rgba(34,211,238,.28); border-radius: 8px;}
      [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {color: #E0F2FE;}
      .model-badge {padding: 8px 13px; border: 1px solid rgba(34,211,238,.34); border-radius: 9px; background: rgba(34,211,238,.08); color: #7DD3FC; font-size: .68rem; font-weight: 600; line-height: 1.45; text-transform: uppercase; letter-spacing: .06em;}
      .model-badge code {color: #F0F9FF; background: transparent; padding: 0; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; text-transform: none; letter-spacing: 0;}
      .llm-budget-strip {display: flex; align-items: center; gap: .45rem .95rem; flex-wrap: wrap; padding: .55rem .85rem; margin: 0 0 .9rem; border-radius: 10px; background: rgba(8,18,36,.85); border: 1px solid rgba(34,211,238,.2); font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: .68rem; color: #94A3B8;}
      .llm-budget-strip .lb-identity {display: flex; align-items: center; gap: .4rem; flex-wrap: wrap;}
      .llm-budget-strip .lb-label {font-size: .6rem; letter-spacing: .09em; text-transform: uppercase; color: #7DD3FC;}
      .llm-budget-strip .lb-key {font-size: .72rem; font-weight: 700; color: #22D3EE; background: rgba(34,211,238,.1); border: 1px solid rgba(34,211,238,.34); border-radius: 5px; padding: .16rem .42rem; white-space: nowrap;}
      .llm-budget-strip .lb-state {font-size: .6rem; font-weight: 700; letter-spacing: .05em; text-transform: uppercase; padding: .12rem .38rem; border-radius: 4px; border: 1px solid rgba(148,163,184,.3); color: #94A3B8; white-space: nowrap;}
      .llm-budget-strip .lb-state.ready {color: #34D399; border-color: rgba(52,211,153,.5); background: rgba(52,211,153,.1);}
      .llm-budget-strip .lb-state.cooling {color: #FBBF24; border-color: rgba(251,191,36,.5); background: rgba(251,191,36,.1);}
      .llm-budget-strip .lb-state.capped, .llm-budget-strip .lb-state.exhausted {color: #FB7185; border-color: rgba(251,113,133,.5); background: rgba(251,113,133,.1);}
      .llm-budget-strip .lb-meters {display: flex; gap: .45rem .95rem; flex: 1 1 320px; flex-wrap: wrap;}
      .llm-budget-strip .lb-meter {flex: 1 1 120px; min-width: 110px;}
      .llm-budget-strip .lb-meter-head {display: flex; justify-content: space-between; gap: .4rem; font-size: .6rem; color: #7DD3FC; margin-bottom: .2rem;}
      .llm-budget-strip .lb-meter-head strong {color: #F0F9FF; font-size: .66rem;}
      .llm-budget-strip .lb-track {height: 4px; border-radius: 3px; background: rgba(15,23,42,.9); border: 1px solid rgba(148,163,184,.2); overflow: hidden;}
      .llm-budget-strip .lb-fill {height: 100%; background: #22D3EE;}
      .llm-budget-strip .lb-fill.warn {background: #FBBF24;}
      .llm-budget-strip .lb-fill.crit {background: #FB7185;}
      .llm-budget-strip .lb-keys {display: flex; gap: .35rem; flex-wrap: wrap; flex-basis: 100%;}
      .llm-budget-strip .lb-chip {display: inline-flex; align-items: center; gap: .3rem; font-size: .6rem; padding: .1rem .4rem; border: 1px solid rgba(148,163,184,.22); border-radius: 4px; color: #94A3B8; background: rgba(15,23,42,.9); white-space: nowrap;}
      .llm-budget-strip .lb-chip.active {color: #E0F2FE; border-color: rgba(34,211,238,.5); background: rgba(34,211,238,.1);}
      .llm-budget-strip .lb-chip .dot {width: 5px; height: 5px; border-radius: 50%; background: #34D399; display: inline-block;}
      .llm-budget-strip .lb-chip .dot.cooling {background: #FBBF24;}
      .llm-budget-strip .lb-chip .dot.capped, .llm-budget-strip .lb-chip .dot.exhausted {background: #FB7185;}
      .signal-hero {margin: .4rem 0 1rem; padding: 1.2rem 1.35rem; border-radius: 12px; background: linear-gradient(135deg, rgba(8,18,36,.96) 0%, rgba(12,26,52,.94) 100%); border: 1px solid rgba(34,211,238,.25); border-left: 4px solid #F59E0B;}
      .signal-hero--up {border-left-color: #10B981;}
      .signal-hero--down {border-left-color: #F43F5E;}
      .signal-hero--flat {border-left-color: #F59E0B;}
      .hud-hero-grid {display: flex; align-items: center; gap: 1.25rem; flex-wrap: wrap;}
      .hud-hero-gauge {flex: 0 0 auto; display: flex; align-items: center; justify-content: center;}
      .hud-hero-body {flex: 1 1 320px; min-width: 0;}
      .arc-spin {transform-origin: 60px 60px; animation: arcSpin 28s linear infinite;}
      .signal-hero__top {display: flex; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; gap: .85rem;}
      .signal-hero__eyebrow {font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: .7rem; font-weight: 700; letter-spacing: .1em; color: #7DD3FC; text-transform: uppercase; margin-bottom: .3rem;}
      .signal-hero__headline {font-size: 1.5rem; font-weight: 700; color: #F0F9FF; display: flex; align-items: center; gap: .6rem; flex-wrap: wrap;}
      .dir-pill {display: inline-block; padding: .16rem .68rem; border-radius: 999px; font-size: .95rem; font-weight: 700; letter-spacing: .06em; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace;}
      .dir-pill--up {background: rgba(16,185,129,.16); color: #34D399; border: 1px solid rgba(16,185,129,.45);}
      .dir-pill--down {background: rgba(244,63,94,.16); color: #FB7185; border: 1px solid rgba(244,63,94,.45);}
      .dir-pill--flat {background: rgba(245,158,11,.16); color: #FBBF24; border: 1px solid rgba(245,158,11,.45);}
      .signal-hero__meta {display: flex; flex-wrap: wrap; gap: .4rem; align-items: center;}
      .meta-chip {padding: .25rem .6rem; border-radius: 999px; background: rgba(34,211,238,.08); border: 1px solid rgba(34,211,238,.22); color: #BAE6FD; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: .72rem; font-weight: 500;}
      .jarvis-briefing {margin-top: .85rem; padding: .65rem .85rem; border-radius: 8px; background: rgba(34,211,238,.06); border: 1px solid rgba(34,211,238,.2); color: #E0F2FE; font-size: .88rem; line-height: 1.45;}
      .briefing-tag {display: inline-block; margin-right: .45rem; padding: .1rem .4rem; border-radius: 4px; background: rgba(34,211,238,.2); color: #22D3EE; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: .66rem; font-weight: 700; letter-spacing: .08em; vertical-align: middle;}
      .mono {font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-variant-numeric: tabular-nums;}
      .case-card {height: 100%; padding: 1rem 1.15rem; border-radius: 10px; background: rgba(8,18,36,.9); border: 1px solid rgba(34,211,238,.2); border-top: 3px solid #64748B; margin-bottom: .75rem;}
      .case-card--bull {border-top-color: #10B981;}
      .case-card--bear {border-top-color: #F43F5E;}
      .case-card__title {font-size: .78rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; margin-bottom: .6rem;}
      .case-card--bull .case-card__title {color: #34D399;}
      .case-card--bear .case-card__title {color: #FB7185;}
      .case-card__list {margin: 0; padding-left: 1.1rem;}
      .case-card__list li {margin-bottom: .45rem; line-height: 1.48; color: #CBD5E1; font-size: .9rem;}
      .muted-empty {color: #64748B; font-style: italic; list-style: none; margin-left: -1.1rem;}
      [data-testid="stMarkdownContainer"] code {color: #22D3EE; background: #081224; border: 1px solid rgba(34,211,238,.22); border-radius: 5px; padding: .1rem .35rem;}
      hr {border-color: rgba(34,211,238,.16);}
    </style>
    """, unsafe_allow_html=True)
    if light_theme_css:
        st.markdown(f"<style>{light_theme_css}</style>", unsafe_allow_html=True)
    provider = settings.active_llm_provider
    has_key = settings.has_llm_key
    provider_model = settings.gemini_model_cheap if provider == "google" else settings.openrouter_model_cheap
    provider_name = "Google AI Studio" if provider == "google" else "OpenRouter"
    model_badge = (
        f'<div class="model-badge">LLM · {provider_name}<br><code>{provider_model}</code></div>'
        if has_key and not settings.llm_stub_mode
        else '<div class="model-badge">LLM · offline demo stub</div>'
    )
    st.markdown(
        f'<div class="app-masthead hud-frame"><div>'
        '<div class="hud-status"><span class="pulse-dot"></span>SYSTEM ONLINE · AUDIT GATE ARMED</div>'
        '<h1>Investment research copilot</h1>'
        '<div class="masthead-subtitle">US EQUITIES · TACTICAL RESEARCH &amp; RISK HUD</div></div>'
        f'{model_badge}</div>',
        unsafe_allow_html=True,
    )
    _llm_budget_fragment(settings)

    with st.sidebar:
        st.header("Tracked stocks")
        tracked_options = list(tracked_tickers(CopilotStore(Path(settings.db_path))))
        ticker = st.selectbox("Choose a company", options=tracked_options, key="active_ticker", label_visibility="collapsed")
        st.caption(
            "Watchlist names plus tickers added to tracking when a Discovery idea is deep-analyzed. "
            "Select a ticker to open its latest saved forecast and market comparison."
        )
        with st.expander("Demo data and advanced settings"):
            db_path = st.text_input("Database file", value=str(settings.db_path))
            fixtures_ready = (settings.fixtures_dir / "edgar").is_dir() and (
                settings.fixtures_dir / "prices"
            ).is_dir()
            if st.button("Load offline demo data", disabled=not fixtures_ready):
                with st.spinner("Loading sample predictions from bundled fixtures…"):
                    try:
                        result = ui_data.run_offline_demo(CopilotStore(Path(db_path)), settings=settings)
                    except Exception as exc:  # noqa: BLE001 — report demo failure in the UI
                        st.error(f"Offline demo failed: {type(exc).__name__}: {exc}")
                    else:
                        st.success(f"Sample data loaded: {result['n_predictions']} predictions, {result['n_resolved']} new outcomes.")
                        st.rerun()
            st.caption("Offline demo data is generated by a deterministic stub. Use it to explore the screens, not as an AI forecast.")

        st.markdown("### Get a current forecast")
        if has_key and not settings.llm_stub_mode:
            if st.button(f"Run AI analysis · {ticker}", type="primary", use_container_width=True):
                with st.status(f"Starting {provider.title()} analysis for {ticker}…", expanded=True) as progress:
                    try:
                        providers = default_providers(offline=False, tickers=[ticker], settings=settings)
                        progress.update(label="Connecting to market, SEC, and news sources…")
                        result_rows = run_weekly(
                            CopilotStore(Path(db_path)), tickers=[ticker],
                            providers=providers, offline=False, settings=settings,
                            progress_callback=lambda message: progress.update(label=message),
                        )
                    except Exception as exc:  # noqa: BLE001 — report provider errors
                        st.error(f"Analysis could not finish: {type(exc).__name__}: {exc}")
                    else:
                        row = result_rows[0] if result_rows else {}
                        if row.get("direction"):
                            st.success(
                                f"Accepted {row['direction'].upper()} forecast for the {row.get('session')} close. "
                                f"{ticker} is in your tracked stocks."
                            )
                            st.rerun()
                        elif row.get("status") == "rejected_audit":
                            st.error("The draft failed evidence checks and was not saved. See Run history.")
                        else:
                            st.warning(f"No forecast saved: {row.get('error') or row.get('status', 'no result')}")
        else:
            st.caption("Add the configured API key in .env to run a live analysis.")
        st.caption("SEC filing facts · yfinance prices · point-in-time news · deterministic audit")

    data = ui_data.load_dashboard(db_path, ticker=ticker, settings=settings)
    has_ai_data = any(p.model_slug and p.model_slug != "stub" for p in data.predictions) or any(
        r.model_slug != "stub" and not (r.memo.model_meta or {}).get("stub")
        for r in (data.all_runs or data.runs)
    )
    with st.sidebar:
        ai_only = st.checkbox(
            "AI data only (hide demo stub)",
            value=has_ai_data,
            key="ui_ai_only",
            help="Show only live AI model predictions and research runs; uncheck to include deterministic stub demo data.",
        )
    if ai_only:
        data = ui_data.filter_ai_only(data, settings=settings)
    with st.sidebar:
        st.caption(f"For {ticker}: {len(data.predictions)} saved prediction(s) · {len(data.outcomes)} scored outcome(s)")

    active_run = ui_data.latest_run(data, ticker)
    analyses = active_run.worker_analyses if active_run else {}
    telemetry_nodes = []
    for key, label in (
        ("fundamental", "FUNDAMENTAL"),
        ("technical", "TECHNICAL"),
        ("news", "NEWS"),
        ("risk", "RISK"),
    ):
        node_on = bool(analyses.get(key))
        node_cls = "ok" if node_on else "idle"
        node_state = "LOCKED" if node_on else "STANDBY"
        telemetry_nodes.append(
            f'<div class="t-node t-node--{node_cls}"><span class="t-dot"></span>{label}: <strong>{node_state}</strong></div>'
        )
    if active_run and active_run.audit.passed:
        auditor_chip = f'<div class="t-node t-node--ok"><span class="t-dot"></span>AUDITOR: <strong>{active_run.audit.pass_rate:.0%} PASS</strong></div>'
    elif active_run:
        auditor_chip = '<div class="t-node t-node--fail"><span class="t-dot"></span>AUDITOR: <strong>FLAGGED</strong></div>'
    else:
        auditor_chip = '<div class="t-node t-node--idle"><span class="t-dot"></span>AUDITOR: <strong>ARMED</strong></div>'
    st.markdown(
        f'<div class="telemetry-strip">{"".join(telemetry_nodes)}<span class="t-arrow">→</span>{auditor_chip}</div>',
        unsafe_allow_html=True,
    )

    tab_today, tab_all, tab_discovery, tab_track, tab_paper, tab_evidence, tab_valuation, tab_history = st.tabs(
        ["Today", "Predictions & quality", "Discovery", "Track record", "Paper loop", "Decision details", "DCF & scenarios", "Run history"]
    )
    with tab_today:
        render_current_alignment(data, ticker, settings)

    with tab_all:
        render_predictions_and_quality_tab(data, settings)

    with tab_discovery:
        render_discovery_tab(db_path, settings)

    with tab_track:
        st.markdown("## Past forecast results")
        st.write("Accuracy compares each saved direction with the outcome at its stated horizon. Small samples can swing widely.")
        render_scorecard_tab(data)
        render_research_quality(data, db_path)
        render_golden_report(data, settings)

    with tab_paper:
        render_paper_tab(db_path, settings)

    with tab_evidence:
        run = ui_data.latest_run(data, ticker)
        if run is None:
            st.info("No research memo is stored for this stock yet.")
        else:
            with st.expander("Research memo, reasons, and evidence", expanded=True):
                render_memo_tab(run, CopilotStore(Path(db_path)))
            with st.expander("Risk figures and source data"):
                render_risk_tab(run)

    with tab_valuation:
        run = ui_data.latest_run(data, ticker)
        if run is None:
            st.info("No saved research run is available for this stock yet.")
        else:
            render_valuation_tab(run, CopilotStore(Path(db_path)))

    with tab_history:
        render_history_tab(data, ticker)

    st.divider()
    st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
