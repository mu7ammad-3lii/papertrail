"""Provider protocols — the plug-in seams between markets/data sources and the engines.

The deterministic engines and the agent graph only ever see these protocols, so a
new market (e.g. Tadawul PDF statements, licensed market data, regional news) can
be added by implementing them without touching any math or prompt code.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from copilot.schemas.agents import NewsItem
from copilot.schemas.financials import CanonicalStatement


@runtime_checkable
class StatementProvider(Protocol):
    """Point-in-time annual/quarterly statements for a ticker in one market."""

    def get_statement(
        self,
        ticker: str,
        as_of: date | None = None,
        period_end: date | None = None,
    ) -> CanonicalStatement: ...


@runtime_checkable
class MarketDataProvider(Protocol):
    """Daily OHLCV price history (split/dividend adjusted) truncated at ``as_of``.

    Returned frames are indexed by tz-naive session date with lowercase columns
    ``open, high, low, close`` (and ``volume`` when available).
    """

    def get_prices(self, ticker: str, as_of: date | None = None) -> pd.DataFrame: ...


@runtime_checkable
class NewsProvider(Protocol):
    """Timestamped disclosure/news items, strictly filtered to ``published_at <= as_of``."""

    def get_news(
        self,
        tickers: list[str],
        as_of: datetime | date | None = None,
        since: date | None = None,
        limit: int | None = None,
    ) -> list[NewsItem]: ...


@runtime_checkable
class BundleProvider(StatementProvider, Protocol):
    """Optional richer provider that also returns prior year, ratios and the audit report.

    The concrete return type is ``copilot.ingest.edgar.StatementBundle``; it is typed
    loosely here to avoid a protocol ↔ concrete-module import cycle.
    """

    def get_bundle(
        self,
        ticker: str,
        as_of: date | None = None,
        period_end: date | None = None,
    ) -> Any: ...


__all__ = [
    "BundleProvider",
    "MarketDataProvider",
    "NewsProvider",
    "StatementProvider",
]
