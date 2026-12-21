"""Deterministic evidence assembly + specialist worker nodes.

The engines own every number. :func:`build_evidence_packet` gathers fundamentals,
ratios, technicals, risk metrics and news into a single :class:`EvidencePacket`
with stable metric IDs. Each specialist worker then sends *only its slice* of
the packet to the cheap LLM, which must return a schema-valid JSON
:class:`WorkerAnalysis` (no free-form math).
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import pandas as pd

from copilot.config import BENCHMARK_TICKER
from copilot.engines.ratios_and_checks import audit_statement, compute_ratios
from copilot.engines.risk import compute_risk
from copilot.engines.technicals import compute_technicals
from copilot.ingest.edgar import EdgarProvider, StatementBundle
from copilot.ingest.market_data import YFinanceProvider
from copilot.schemas.agents import EvidencePacket, NewsItem, WorkerAnalysis, WorkerName
from copilot.schemas.financials import MONETARY_FIELDS, AuditReport, CanonicalStatement, RatioSet
from copilot.schemas.market import RiskReport, TechnicalReport

#: Numeric fields of RatioSet exported as ``ratio.<field>`` metric IDs.
RATIO_METRICS: tuple[str, ...] = (
    "current_ratio",
    "quick_ratio",
    "total_debt",
    "net_debt",
    "debt_to_equity",
    "net_debt_to_ebitda",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "roe",
    "cash_conversion",
)

#: Numeric fields of TechnicalSummary exported as ``tech.<timeframe>.<field>``.
TECHNICAL_METRICS: tuple[str, ...] = (
    "close",
    "ema_9",
    "ema_20",
    "ema_50",
    "ema_200",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_upper",
    "bb_mid",
    "bb_lower",
    "atr_14",
    "atr_pct",
    "swing_high",
    "swing_low",
)

#: Numeric fields of RiskReport exported as ``risk.<field>``.
RISK_METRICS: tuple[str, ...] = (
    "price",
    "annualized_vol",
    "max_drawdown",
    "beta",
    "var_95_hist",
    "var_99_hist",
    "var_95_param",
    "var_99_param",
    "atr_14",
    "stop_1_5x",
    "stop_2x",
    "account_equity",
    "risk_budget",
    "risk_per_trade",
    "max_position_pct",
    "selected_stop",
    "stop_distance",
    "shares_by_risk",
    "shares_by_cap",
    "recommended_shares",
    "position_value",
    "position_pct",
    "risk_at_stop",
)

WORKERS: tuple[WorkerName, ...] = ("fundamental", "technical", "news", "risk")

WORKER_PROMPTS: dict[WorkerName, str] = {
    "fundamental": (
        "You are the fundamental-analysis worker of a research copilot. Interpret ONLY the supplied "
        "structured metric JSON (fund.* and ratio.* plus warnings). Do not compute or invent new numbers. "
        "Summarize the earnings quality, balance-sheet strength and cash conversion in 1-2 sentences, "
        "list the most decision-relevant observations (cite metric IDs in parentheses), and carry forward "
        "any data warnings as flags. Output JSON only. This is research evaluation, not investment advice."
    ),
    "technical": (
        "You are the technical-analysis worker. Interpret ONLY the supplied tech.* metrics from the daily "
        "and weekly timeframes. Do not compute or invent new numbers. Describe trend, momentum, volatility "
        "and support/resistance context in 1-2 sentences, with concise numbered observations citing metric "
        "IDs in parentheses, and surface data warnings as flags. Output JSON only. No trading advice."
    ),
    "news": (
        "You are the news/disclosure triage worker. Interpret ONLY the supplied timestamped disclosures "
        "(EDGAR 8-K items and RSS items) and news.* counts. Do not invent facts. Separate material company "
        "events from routine/noise items, cite each used item by its news id, and note data gaps as flags. "
        "Output JSON only. Every item is already filtered to published_at <= as_of."
    ),
    "risk": (
        "You are the risk worker. Interpret ONLY the supplied risk.* metrics (volatility, drawdown, beta, "
        "VaR, ATR stops, illustrative position sizing). Do not compute or invent numbers. Summarize the "
        "risk budget and constraints in 1-2 sentences, list observations citing metric IDs, and surface "
        "warnings (caps, elevated vol, missing beta) as flags. Output JSON only. Never give execution advice."
    ),
}

_SOURCE_BY_PREFIX = {
    "fund.": "fundamentals",
    "ratio.": "ratio",
    "tech.": "technical",
    "risk.": "risk",
    "news.": "news",
}


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _put(
    metrics: dict[str, float | int | str], sources: dict[str, str], key: str, value: Any, source: str
) -> None:
    """Add a metric if it is a finite number or a non-empty string (None/NaN skipped)."""
    if value is None:
        return
    if _is_finite_number(value):
        metrics[key] = value
        sources[key] = source
    elif isinstance(value, str) and value:
        metrics[key] = value
        sources[key] = source


def _statement_source(statement: CanonicalStatement) -> str:
    form = statement.form_type or "filing"
    accn = statement.accession_no or "n/a"
    return f"SEC EDGAR {form} {accn} (filed {statement.filed_date.isoformat()}, period_end {statement.period_end.isoformat()})"


def _price_source(prices: pd.DataFrame, label: str, as_of: date) -> str:
    if prices is None or len(prices) == 0:
        return f"{label}: no bars on or before {as_of.isoformat()}"
    last = pd.Timestamp(prices.index[-1]).date().isoformat()
    return f"{label}: {len(prices)} daily bars, last session {last} (truncated at as_of)"


def build_evidence_packet(
    *,
    ticker: str,
    as_of: date,
    bundle: StatementBundle | None = None,
    statement: CanonicalStatement | None = None,
    prior_statement: CanonicalStatement | None = None,
    ratios: RatioSet | None = None,
    audit: AuditReport | None = None,
    prices: pd.DataFrame | None = None,
    benchmark_prices: pd.DataFrame | None = None,
    news: list[NewsItem] | None = None,
    benchmark_ticker: str = BENCHMARK_TICKER,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
    market_label: str = "market data",
) -> EvidencePacket:
    """Build the deterministic :class:`EvidencePacket` for ``ticker`` at ``as_of`` (no LLM)."""
    ticker = ticker.upper()
    as_of = as_of
    warnings: list[str] = []
    news = list(news or [])

    if bundle is not None:
        statement = bundle.statement
        prior_statement = bundle.prior
        ratios = bundle.ratios if ratios is None else ratios
        audit = bundle.audit if audit is None else audit
    elif statement is not None:
        ratios = ratios if ratios is not None else compute_ratios(statement)
        audit = audit if audit is not None else audit_statement(statement)
    if statement is None or ratios is None or audit is None:
        raise ValueError("build_evidence_packet requires a bundle or a statement")

    # Point-in-time guard: never use data that post-dates as_of.
    if statement.as_of_date != as_of:
        raise ValueError(f"statement as_of_date {statement.as_of_date} != requested as_of {as_of}")
    if statement.filed_date > as_of:
        raise ValueError(f"look-ahead: statement filed {statement.filed_date} after as_of {as_of}")

    metrics: dict[str, float | int | str] = {}
    sources: dict[str, str] = {}
    stmt_src = _statement_source(statement)

    for field in MONETARY_FIELDS:
        _put(metrics, sources, f"fund.{field}", getattr(statement, field), stmt_src)
    _put(metrics, sources, "fund.period_end", statement.period_end.isoformat(), stmt_src)

    for field in RATIO_METRICS:
        _put(metrics, sources, f"ratio.{field}", getattr(ratios, field), stmt_src)

    if prior_statement is not None and prior_statement.filed_date <= as_of:
        prior_src = _statement_source(prior_statement)
        trend_src = f"current [{statement.accession_no or statement.form_type}] vs prior [{prior_statement.accession_no or prior_statement.form_type}]"
        for name, current_value, prior_value in (
            ("revenue_growth_yoy", statement.revenue, prior_statement.revenue),
            ("operating_income_growth_yoy", statement.operating_income, prior_statement.operating_income),
            ("free_cash_flow_growth_yoy", statement.free_cash_flow, prior_statement.free_cash_flow),
        ):
            if current_value is not None and prior_value is not None and prior_value > 0:
                _put(metrics, sources, f"trend.{name}", current_value / prior_value - 1.0, trend_src)
        for name, current_value, prior_value in (
            ("gross_margin_change", statement.gross_profit, prior_statement.gross_profit),
            ("operating_margin_change", statement.operating_income, prior_statement.operating_income),
        ):
            if (
                current_value is not None and prior_value is not None
                and statement.revenue and statement.revenue > 0
                and prior_statement.revenue and prior_statement.revenue > 0
            ):
                current_margin = current_value / statement.revenue
                prior_margin = prior_value / prior_statement.revenue
                _put(metrics, sources, f"trend.{name}", current_margin - prior_margin, trend_src)
        _put(metrics, sources, "trend.prior_period_end", prior_statement.period_end.isoformat(), prior_src)

    warnings.extend(audit.warnings)

    tech: TechnicalReport | None = None
    risk: RiskReport | None = None
    if prices is not None:
        price_src = _price_source(prices, market_label, as_of)
        tech = compute_technicals(prices, ticker=ticker, as_of=as_of)
        warnings.extend(f"technical: {w}" for w in tech.warnings)
        if tech.daily is not None:
            for field in TECHNICAL_METRICS:
                _put(metrics, sources, f"tech.daily.{field}", getattr(tech.daily, field), price_src)
            _put(metrics, sources, "tech.daily.trend", tech.daily.trend, price_src)
        if tech.weekly is not None:
            for field in TECHNICAL_METRICS:
                _put(metrics, sources, f"tech.weekly.{field}", getattr(tech.weekly, field), price_src)
            _put(metrics, sources, "tech.weekly.trend", tech.weekly.trend, price_src)
        _put(metrics, sources, "tech.support", tech.support, price_src)
        _put(metrics, sources, "tech.resistance", tech.resistance, price_src)

        risk = compute_risk(
            prices,
            ticker=ticker,
            as_of=as_of,
            benchmark=benchmark_prices,
            benchmark_ticker=benchmark_ticker,
            account_equity=account_equity,
            risk_per_trade=risk_per_trade,
            max_position_pct=max_position_pct,
        )
        warnings.extend(f"risk: {w}" for w in risk.warnings)
        for field in RISK_METRICS:
            _put(metrics, sources, f"risk.{field}", getattr(risk, field), price_src)
        if risk.benchmark:
            _put(metrics, sources, "risk.benchmark", risk.benchmark, price_src)
    else:
        warnings.append("prices unavailable: technical and risk metrics were not computed")

    # News summary metrics (strictly from the already point-in-time filtered items).
    if news:
        cutoff = pd.Timestamp(as_of)
        ages = [(cutoff - pd.Timestamp(item.published_at.date())).days for item in news]
        latest_age = max(0, min(ages))
        _put(
            metrics,
            sources,
            "news.count_90d",
            len(news),
            "NewsAggregator (EDGAR 8-K + RSS, published_at <= as_of)",
        )
        _put(
            metrics,
            sources,
            "news.high_materiality_count_90d",
            sum(1 for n in news if n.materiality == "high"),
            "NewsAggregator (EDGAR 8-K + RSS, published_at <= as_of)",
        )
        _put(
            metrics,
            sources,
            "news.latest_age_days",
            int(latest_age),
            "NewsAggregator (EDGAR 8-K + RSS, published_at <= as_of)",
        )

    return EvidencePacket(
        ticker=ticker,
        as_of_date=as_of,
        metrics=metrics,
        metric_sources=sources,
        news=news,
        statement=statement,
        prior_statement=prior_statement,
        ratios=ratios,
        audit=audit,
        warnings=list(dict.fromkeys(warnings)),
    )


def ingest_and_build_packet(
    ticker: str,
    as_of: date | None = None,
    *,
    statement_provider: Any | None = None,
    market_provider: Any | None = None,
    news_provider: Any | None = None,
    benchmark_prices: pd.DataFrame | None = None,
    benchmark_ticker: str = BENCHMARK_TICKER,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
    news_days: int = 90,
    news_limit: int = 25,
    market_label: str = "yfinance",
) -> EvidencePacket:
    """Fetch point-in-time data via providers and build the EvidencePacket."""
    ticker = ticker.upper()
    as_of = as_of or date.today()
    statement_provider = statement_provider or EdgarProvider()
    market_provider = market_provider or YFinanceProvider()

    if hasattr(statement_provider, "get_bundle"):
        bundle: StatementBundle | None = statement_provider.get_bundle(ticker, as_of=as_of)
        packet_statement = None
    else:
        bundle = None
        packet_statement = statement_provider.get_statement(ticker, as_of=as_of)

    prices = market_provider.get_prices(ticker, as_of=as_of)
    extra_warnings: list[str] = []
    if benchmark_prices is None:
        try:
            benchmark_prices = market_provider.get_prices(benchmark_ticker, as_of=as_of)
        except Exception as exc:  # noqa: BLE001 — beta is optional
            benchmark_prices = None
            extra_warnings.append(f"benchmark {benchmark_ticker} unavailable: {exc}")

    news: list[NewsItem] = []
    if news_provider is not None:
        since = as_of - timedelta(days=news_days)
        try:
            news = news_provider.get_news([ticker], as_of=as_of, since=since, limit=news_limit)
        except Exception as exc:  # noqa: BLE001 — news is optional
            extra_warnings.append(f"news unavailable: {exc}")

    if bundle is not None:
        # StatementBundle has no slot for extra warnings; they carry into the packet below.
        packet = build_evidence_packet(
            ticker=ticker,
            as_of=as_of,
            bundle=bundle,
            prices=prices,
            benchmark_prices=benchmark_prices,
            news=news,
            benchmark_ticker=benchmark_ticker,
            account_equity=account_equity,
            risk_per_trade=risk_per_trade,
            max_position_pct=max_position_pct,
            market_label=market_label,
        )
    else:
        packet = build_evidence_packet(
            ticker=ticker,
            as_of=as_of,
            statement=packet_statement,
            prices=prices,
            benchmark_prices=benchmark_prices,
            news=news,
            benchmark_ticker=benchmark_ticker,
            account_equity=account_equity,
            risk_per_trade=risk_per_trade,
            max_position_pct=max_position_pct,
            market_label=market_label,
        )
    if extra_warnings:
        packet = packet.model_copy(update={"warnings": [*extra_warnings, *packet.warnings]})
    return packet


# --------------------------------------------------------------------------- #
# Worker nodes (LLM interpretation of a packet slice)
# --------------------------------------------------------------------------- #
def worker_payload(worker: WorkerName, packet: EvidencePacket) -> dict[str, Any]:
    """The slice of the EvidencePacket visible to one worker."""
    payload: dict[str, Any] = {
        "ticker": packet.ticker,
        "as_of": packet.as_of_date.isoformat(),
        "worker": worker,
        "warnings": packet.warnings,
    }
    if worker == "fundamental":
        payload["metrics"] = {k: v for k, v in packet.metrics.items() if k.startswith(("fund.", "ratio.", "trend."))}
        if packet.statement is not None:
            st = packet.statement
            payload["statement_meta"] = {
                "form_type": st.form_type,
                "accession_no": st.accession_no,
                "period_end": st.period_end.isoformat(),
                "filed_date": st.filed_date.isoformat(),
                "raw_tags": st.raw_tags,
            }
    elif worker == "technical":
        payload["metrics"] = {k: v for k, v in packet.metrics.items() if k.startswith("tech.")}
    elif worker == "risk":
        payload["metrics"] = {k: v for k, v in packet.metrics.items() if k.startswith("risk.")}
    elif worker == "news":
        payload["metrics"] = {k: v for k, v in packet.metrics.items() if k.startswith("news.")}
        payload["news"] = [n.model_dump(mode="json") for n in packet.news]
    return payload


def run_worker(worker: WorkerName, state: dict[str, Any], llm: Any) -> dict[str, Any]:
    """Execute one specialist worker node against the packet in ``state``."""
    packet = EvidencePacket.model_validate(state["packet"])
    payload = worker_payload(worker, packet)
    result = llm.complete_json(
        system_prompt=WORKER_PROMPTS[worker],
        payload=payload,
        schema=WorkerAnalysis,
        role="cheap",
        temperature=0.0,
    )
    analysis: WorkerAnalysis = result.parsed
    if analysis.worker != worker:
        analysis = analysis.model_copy(update={"worker": worker})
    return {f"{worker}_analysis": analysis.model_dump(mode="json")}


__all__ = [
    "RATIO_METRICS",
    "RISK_METRICS",
    "TECHNICAL_METRICS",
    "WORKERS",
    "WORKER_PROMPTS",
    "build_evidence_packet",
    "ingest_and_build_packet",
    "run_worker",
    "worker_payload",
]
