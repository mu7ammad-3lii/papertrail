"""Deterministic universe screener for exploratory stock and trade discovery.

No LLM is involved here. Every candidate score, setup tag, stop level, and
sizing figure is computed deterministically from point-in-time price bars and
news disclosures using :mod:`copilot.engines.technicals` and
:mod:`copilot.engines.risk`.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from copilot.config import BENCHMARK_TICKER, DEFAULT_WATCHLIST
from copilot.engines.risk import compute_risk
from copilot.engines.technicals import compute_technicals
from copilot.schemas.agents import NewsItem

#: Fixture-backed untracked leaders: the original 12-name Discovery universe.
#: Their price fixtures ship in ``data/fixtures/prices`` so offline replay works
#: without network access. All 12 are also part of the broad universe below.
FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE: tuple[str, ...] = (
    "AMD",
    "AVGO",
    "META",
    "TSLA",
    "NFLX",
    "CRM",
    "ORCL",
    "COST",
    "LLY",
    "UNH",
    "GS",
    "V",
)

#: Pre-registered default Discovery universe for live scans: liquid US large caps
#: outside the tracked watchlist. Discovery is for new ideas only: tracked names
#: (and any ticker that already has a weekly call) are excluded automatically, so
#: the universe must be broad enough to keep surfacing fresh names after earlier
#: discoveries are sent to full weekly analysis. Offline scans use the fixture
#: subset (12 names) instead of fetching all of these tickers.
UNTRACKED_DISCOVERY_UNIVERSE: tuple[str, ...] = (
    # Technology & communication
    "AMD", "AVGO", "META", "TSLA", "NFLX", "CRM", "ORCL", "ADBE", "CSCO", "IBM", "INTC",
    "QCOM", "TXN", "AMAT", "MU", "NOW", "INTU", "LRCX", "KLAC", "ADI", "ANET", "PANW",
    "UBER", "DIS", "CMCSA", "T", "VZ", "TMUS", "ABNB",
    # Consumer
    "COST", "HD", "LOW", "MCD", "SBUX", "NKE", "TGT", "BKNG", "TJX", "PEP", "KO", "PG",
    "PM", "MO", "MDLZ", "CL", "KMB", "KR", "SYY", "ORLY", "MAR", "LULU",
    # Financials
    "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW", "AXP", "V", "MA", "PYPL", "SPGI", "CB",
    "PGR", "MET", "PRU", "USB", "PNC", "COF", "ICE", "CME", "AIG", "AON", "TRV", "BRK-B",
    "FISV",
    # Health care
    "UNH", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "AMGN", "GILD", "CVS", "MDT",
    "BMY", "VRTX", "REGN", "ZTS", "SYK", "BSX", "ISRG", "ELV", "HCA", "MCK",
    # Energy
    "CVX", "COP", "SLB", "EOG", "OXY", "PSX", "MPC", "VLO", "KMI", "WMB",
    # Industrials
    "UNP", "UPS", "HON", "GE", "RTX", "LMT", "BA", "DE", "MMM", "ADP", "ETN", "FDX", "NOC",
    "GD", "WM", "EMR", "ITW", "CARR", "URI", "GEV",
    # Utilities
    "NEE", "DUK", "SO", "AEP", "SRE", "EXC",
    # Materials
    "LIN", "SHW", "APD", "FCX", "NEM", "NUE", "ECL",
    # Real estate
    "PLD", "AMT", "CCI", "EQIX", "SPG", "O", "PSA", "DLR", "WELL",
)

#: Full extended US large-cap universe (watchlist + untracked leaders). Kept for
#: callers that want the superset; Discovery UIs should use UNTRACKED_DISCOVERY_UNIVERSE.
EXTENDED_DISCOVERY_UNIVERSE: tuple[str, ...] = (
    *DEFAULT_WATCHLIST,
    *UNTRACKED_DISCOVERY_UNIVERSE,
)

#: Fixed, pre-registered pool for the autonomous daily paper-trading research loop:
#: the 10 watchlist names plus the 151 liquid US large caps outside the watchlist
#: (161 unique tickers). Frozen before any live loop calls: do not edit mid-sample.
DAILY_TRADING_POOL: tuple[str, ...] = EXTENDED_DISCOVERY_UNIVERSE
DAILY_TRADING_POOL_VERSION = "us-large-cap-161-v1"


class ScreenerCandidate(BaseModel):
    """Deterministic technical, risk, and catalyst snapshot for one screened ticker."""

    ticker: str
    as_of_date: date
    close: float
    trend_daily: str | None = None
    trend_weekly: str | None = None
    rsi_14: float | None = None
    macd_hist: float | None = None
    atr_pct: float | None = None
    annualized_vol: float | None = None
    beta: float | None = None
    stop_1_5x: float | None = None
    support: float | None = None
    resistance: float | None = None
    recommended_shares: int | None = None
    news_count: int = 0
    high_materiality_news: int = 0
    setup_tag: str
    score: float
    reasons: list[str] = Field(default_factory=list)
    metrics: dict[str, float | int | str] = Field(default_factory=dict)


def _classify_setup(
    *,
    trend_daily: str | None,
    trend_weekly: str | None,
    rsi_14: float | None,
    macd_hist: float | None,
    high_materiality_news: int,
) -> tuple[str, float, list[str]]:
    """Compute a transparent, deterministic setup tag, score, and human-readable reasons."""
    score = 0.0
    reasons: list[str] = []

    if trend_daily == "up":
        score += 2.0
        reasons.append("daily EMA structure bullish (tech.daily.trend=up)")
    elif trend_daily == "down":
        score -= 1.5
        reasons.append("daily EMA structure bearish (tech.daily.trend=down)")

    if trend_weekly == "up":
        score += 1.5
        reasons.append("weekly EMA structure bullish (tech.weekly.trend=up)")
    elif trend_weekly == "down":
        score -= 1.0
        reasons.append("weekly EMA structure bearish (tech.weekly.trend=down)")

    if rsi_14 is not None:
        if 55.0 <= rsi_14 <= 70.0:
            score += 1.0
            reasons.append(f"constructive momentum RSI {rsi_14:.1f} (tech.daily.rsi_14)")
        elif rsi_14 < 35.0:
            score += 1.25
            reasons.append(f"oversold RSI {rsi_14:.1f} (tech.daily.rsi_14)")
        elif rsi_14 > 75.0:
            score -= 0.5
            reasons.append(f"stretched RSI {rsi_14:.1f} (tech.daily.rsi_14)")

    if macd_hist is not None:
        if macd_hist > 0:
            score += 0.75
            reasons.append(f"positive MACD histogram {macd_hist:.2f} (tech.daily.macd_hist)")
        elif macd_hist < 0:
            score -= 0.5

    if high_materiality_news > 0:
        score += 1.0
        reasons.append(f"{high_materiality_news} high-materiality disclosure(s) (news.high_materiality_count)")

    if high_materiality_news > 0 and trend_daily == "up":
        setup_tag = "catalyst_momentum"
    elif rsi_14 is not None and rsi_14 < 35.0:
        setup_tag = "oversold_pullback"
    elif trend_daily == "up" and trend_weekly == "up":
        setup_tag = "trend_continuation"
    elif trend_daily == "down" and trend_weekly == "down":
        setup_tag = "bearish_trend"
    else:
        setup_tag = "range_bound"

    return setup_tag, round(score, 2), reasons


def screen_ticker(
    ticker: str,
    prices: pd.DataFrame,
    *,
    as_of: date,
    benchmark_prices: pd.DataFrame | None = None,
    news: list[NewsItem] | None = None,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
) -> ScreenerCandidate | None:
    """Compute a deterministic screener snapshot for one ticker on or before ``as_of``."""
    ticker = ticker.upper()
    tech = compute_technicals(prices, ticker=ticker, as_of=as_of)
    if tech.daily is None or tech.daily.close is None:
        return None
    risk = compute_risk(
        prices,
        ticker=ticker,
        as_of=as_of,
        benchmark=benchmark_prices,
        benchmark_ticker=BENCHMARK_TICKER,
        account_equity=account_equity,
        risk_per_trade=risk_per_trade,
        max_position_pct=max_position_pct,
    )
    items = [n for n in (news or []) if n.published_at.date() <= as_of]
    high_news = sum(1 for n in items if n.materiality == "high")

    setup_tag, score, reasons = _classify_setup(
        trend_daily=tech.daily.trend,
        trend_weekly=tech.weekly.trend if tech.weekly else None,
        rsi_14=tech.daily.rsi_14,
        macd_hist=tech.daily.macd_hist,
        high_materiality_news=high_news,
    )

    metrics: dict[str, float | int | str] = {}
    for k, v in (
        ("tech.daily.close", tech.daily.close),
        ("tech.daily.rsi_14", tech.daily.rsi_14),
        ("tech.daily.macd_hist", tech.daily.macd_hist),
        ("tech.daily.atr_pct", tech.daily.atr_pct),
        ("tech.daily.trend", tech.daily.trend),
        ("tech.weekly.trend", tech.weekly.trend if tech.weekly else None),
        ("tech.support", tech.support),
        ("tech.resistance", tech.resistance),
        ("risk.annualized_vol", risk.annualized_vol),
        ("risk.beta", risk.beta),
        ("risk.stop_1_5x", risk.stop_1_5x),
        ("risk.recommended_shares", risk.recommended_shares),
        ("news.count", len(items)),
        ("news.high_materiality_count", high_news),
    ):
        if v is not None:
            metrics[k] = v

    return ScreenerCandidate(
        ticker=ticker,
        as_of_date=tech.as_of_date,
        close=tech.daily.close,
        trend_daily=tech.daily.trend,
        trend_weekly=tech.weekly.trend if tech.weekly else None,
        rsi_14=tech.daily.rsi_14,
        macd_hist=tech.daily.macd_hist,
        atr_pct=tech.daily.atr_pct,
        annualized_vol=risk.annualized_vol,
        beta=risk.beta,
        stop_1_5x=risk.stop_1_5x,
        support=tech.support,
        resistance=tech.resistance,
        recommended_shares=risk.recommended_shares,
        news_count=len(items),
        high_materiality_news=high_news,
        setup_tag=setup_tag,
        score=score,
        reasons=reasons,
        metrics=metrics,
    )


def screen_universe(
    tickers: list[str] | tuple[str, ...],
    *,
    market_provider: Any,
    as_of: date,
    news_provider: Any | None = None,
    benchmark_ticker: str = BENCHMARK_TICKER,
    top_n: int = 10,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
) -> tuple[list[ScreenerCandidate], list[str]]:
    """Screen a universe of tickers deterministically and return ``(top_candidates, warnings)``."""
    warnings: list[str] = []
    prefetch = getattr(market_provider, "prefetch", None)
    if callable(prefetch):
        try:
            prefetch([*tickers, benchmark_ticker])
        except Exception:  # noqa: BLE001 — warm-up only; per-ticker fetch still runs below
            pass
    benchmark_prices: pd.DataFrame | None = None
    try:
        benchmark_prices = market_provider.get_prices(benchmark_ticker, as_of=as_of)
    except Exception as exc:  # noqa: BLE001 — benchmark is optional
        warnings.append(f"benchmark {benchmark_ticker} unavailable: {exc}")

    candidates: list[ScreenerCandidate] = []
    seen: set[str] = set()
    for raw in tickers:
        symbol = raw.strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        try:
            prices = market_provider.get_prices(symbol, as_of=as_of)
        except Exception as exc:  # noqa: BLE001 — skip unavailable tickers cleanly
            warnings.append(f"{symbol}: prices unavailable ({type(exc).__name__})")
            continue
        news: list[NewsItem] = []
        if news_provider is not None:
            try:
                news = news_provider.get_news([symbol], as_of=as_of, limit=10)
            except Exception:  # noqa: BLE001 — news is optional during screening
                news = []
        cand = screen_ticker(
            symbol,
            prices,
            as_of=as_of,
            benchmark_prices=benchmark_prices,
            news=news,
            account_equity=account_equity,
            risk_per_trade=risk_per_trade,
            max_position_pct=max_position_pct,
        )
        if cand is not None:
            candidates.append(cand)

    # Sort by absolute conviction / setup score descending, then ticker for determinism.
    candidates.sort(key=lambda c: (-abs(c.score), -c.score, c.ticker))
    return candidates[: max(1, top_n)], warnings


__all__ = [
    "DAILY_TRADING_POOL",
    "DAILY_TRADING_POOL_VERSION",
    "EXTENDED_DISCOVERY_UNIVERSE",
    "FIXTURE_UNTRACKED_DISCOVERY_UNIVERSE",
    "UNTRACKED_DISCOVERY_UNIVERSE",
    "ScreenerCandidate",
    "screen_ticker",
    "screen_universe",
]
