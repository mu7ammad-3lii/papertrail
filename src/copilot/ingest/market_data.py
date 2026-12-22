"""Market-data providers: yfinance (default, POC) and CSV fallback, with a local cache.

``yfinance`` is an unofficial, delayed source and is treated as a POC
placeholder: everything goes through the :class:`MarketDataProvider` protocol
so a licensed feed can be dropped in later without touching the engines.

Price frames are indexed by tz-naive session date (midnight) with lowercase
columns ``open, high, low, close`` plus ``volume`` when available. yfinance is
queried with ``auto_adjust=True`` so OHLC are split/dividend adjusted.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Protocol, runtime_checkable

import pandas as pd

from copilot.config import Settings, get_settings

REQUIRED_COLUMNS = ("open", "high", "low", "close")


class MarketDataError(RuntimeError):
    """Raised when price data cannot be loaded."""


@runtime_checkable
class MarketDataProvider(Protocol):
    def get_prices(self, ticker: str, as_of: date | None = None) -> pd.DataFrame: ...


def normalize_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw price frame to tz-naive session dates and lowercase OHLC columns."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    out = out.rename(columns={"adj close": "adj_close", "adjclose": "adj_close"})
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        raise MarketDataError(f"price frame missing required columns: {missing}")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    cols = [c for c in (*REQUIRED_COLUMNS, "volume", "adj_close") if c in out.columns]
    return out[cols].astype(float).dropna(subset=["close"])


def _truncate(df: pd.DataFrame, as_of: date | None) -> pd.DataFrame:
    if as_of is None:
        return df
    return df.loc[df.index <= pd.Timestamp(as_of)]


class CSVProvider:
    """Reads ``<directory>/<TICKER>.csv`` with a ``date`` column (or date index)."""

    def __init__(self, directory: Path | str) -> None:
        self.directory = Path(directory)

    def get_prices(self, ticker: str, as_of: date | None = None) -> pd.DataFrame:
        path = self.directory / f"{ticker.upper()}.csv"
        if not path.exists():
            raise MarketDataError(f"no CSV price file for {ticker} at {path}")
        raw = pd.read_csv(path)
        date_col = next((c for c in raw.columns if str(c).lower() in {"date", "datetime", "timestamp"}), None)
        if date_col is not None:
            raw[date_col] = pd.to_datetime(raw[date_col])
            raw = raw.set_index(date_col)
        else:
            raise MarketDataError(f"CSV price file {path} has no date column")
        df = normalize_prices(raw)
        return _truncate(df, as_of)


class YFinanceProvider:
    """yfinance-backed provider with on-disk CSV cache and optional offline mode.

    * Fresh cache (< ``cache_ttl_hours``) is used without hitting the network.
    * If a download fails, a stale cache is served when present.
    * ``offline=True`` never touches the network (cache or fallback CSV only).
    * ``fallback_dir`` (a directory of CSV files) is consulted when no cache exists.
    """

    def __init__(
        self,
        cache_dir: Path | str | None = None,
        settings: Settings | None = None,
        period: str = "3y",
        offline: bool = False,
        cache_ttl_hours: float = 6.0,
        fallback_dir: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.settings.cache_dir / "prices"
        self.period = period
        self.offline = offline
        self.cache_ttl_hours = cache_ttl_hours
        self.fallback_dir = (
            Path(fallback_dir) if fallback_dir is not None else self.settings.fixtures_dir / "prices"
        )
        self.last_error: str | None = None

    def cache_path(self, ticker: str) -> Path:
        return self.cache_dir / f"{ticker.upper()}.csv"

    def _fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        age_hours = (time.time() - path.stat().st_mtime) / 3600.0
        return age_hours < self.cache_ttl_hours

    def _read_cache(self, ticker: str) -> pd.DataFrame | None:
        path = self.cache_path(ticker)
        if not path.exists():
            return None
        try:
            return normalize_prices(pd.read_csv(path, parse_dates=["date"], index_col="date"))
        except (OSError, ValueError, KeyError, MarketDataError):
            return None

    def _write_cache(self, ticker: str, df: pd.DataFrame) -> None:
        path = self.cache_path(ticker)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        out.index = out.index.strftime("%Y-%m-%d")
        out.index.name = "date"
        out.reset_index().to_csv(path, index=False)

    def _download(self, ticker: str) -> pd.DataFrame:
        import yfinance as yf  # lazy: heavy import, not needed for cached/offline runs

        raw = yf.Ticker(ticker).history(period=self.period, interval="1d", auto_adjust=True, actions=False)
        if raw is None or raw.empty:
            raise MarketDataError(f"yfinance returned no data for {ticker}")
        return normalize_prices(raw)

    def prefetch(self, tickers: Iterable[str], *, refresh: bool = False) -> None:
        """Warm the on-disk cache for many tickers with one batched download.

        Only missing/stale cache entries are requested (unless ``refresh=True``, which
        re-downloads every requested ticker: the post-close loop uses this so a cache
        written earlier the same day cannot hide today's close bar). Any failure is
        swallowed: :meth:`get_prices` still resolves each ticker individually (cache,
        stale cache, or fixtures), so prefetching is purely a latency optimisation.
        """
        if self.offline:
            return
        symbols = sorted({str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()})
        needed = symbols if refresh else [sym for sym in symbols if not self._fresh(self.cache_path(sym))]
        if not needed:
            return
        try:
            import yfinance as yf

            raw = yf.download(
                needed,
                period=self.period,
                interval="1d",
                auto_adjust=True,
                actions=False,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        except Exception:  # noqa: BLE001 — per-ticker fallback handles failures
            return
        if raw is None or raw.empty:
            return
        multi = isinstance(raw.columns, pd.MultiIndex)
        for sym in needed:
            try:
                frame = raw[sym] if multi else raw
                normalized = normalize_prices(frame.dropna(how="all"))
            except (KeyError, MarketDataError, ValueError):
                continue
            if normalized.empty:
                continue
            try:
                self._write_cache(sym, normalized)
            except OSError:
                continue

    def get_prices(self, ticker: str, as_of: date | None = None, refresh: bool = False) -> pd.DataFrame:
        ticker = ticker.upper()
        path = self.cache_path(ticker)
        df: pd.DataFrame | None = None
        if not self.offline and (refresh or not self._fresh(path)):
            try:
                df = self._download(ticker)
                self._write_cache(ticker, df)
            except Exception as exc:  # network / parsing failures → fall back to cache
                self.last_error = f"{ticker}: {exc}"
                df = None
        if df is None:
            df = self._read_cache(ticker)
        if df is None and self.fallback_dir.exists():
            try:
                df = CSVProvider(self.fallback_dir).get_prices(ticker)
            except MarketDataError:
                df = None
        if df is None:
            detail = f" ({self.last_error})" if self.last_error else ""
            raise MarketDataError(f"no price data available for {ticker}{detail}")
        return _truncate(df, as_of)
