"""Technical indicators implemented in-house with pandas/numpy (no pandas-ta dependency).

Indicators: EMA(9/20/50/200), RSI(14, Wilder), MACD(12,26,9), Bollinger(20, 2σ),
ATR(14, Wilder), and recent swing highs/lows (rolling window).

Conventions
-----------
* Input frames are indexed by trading date with lowercase columns
  ``open, high, low, close`` (``volume`` optional). Callers should pass
  split/dividend-adjusted OHLC so indicators are not distorted by corporate actions.
* RSI/ATR use Wilder's smoothing seeded with a simple average of the first
  ``period`` observations.
* MACD uses EMA with ``adjust=False`` and ``min_periods=period``; the signal line
  is a 9-period EMA of the MACD line.
* Bollinger Bands use the population standard deviation (ddof=0).
* Swing high/low are the rolling max of highs / min of lows over ``swing_window``
  sessions ending at the as-of date (i.e. recent 20-session high/low).
* Multi-timeframe: daily plus weekly bars resampled on Friday (W-FRI).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from copilot.schemas.market import TechnicalReport, TechnicalSummary

EMA_PERIODS: tuple[int, ...] = (9, 20, 50, 200)
RSI_PERIOD = 14
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
BB_PERIOD, BB_STD = 20, 2.0
ATR_PERIOD = 14
SWING_WINDOW_DAILY = 20
SWING_WINDOW_WEEKLY = 10

REQUIRED_COLUMNS = ("open", "high", "low", "close")


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def _clean_frame(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    df.columns = [str(c).lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"price frame missing required columns: {missing}")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    keep = [c for c in (*REQUIRED_COLUMNS, "volume", "adj_close") if c in df.columns]
    return df[keep].astype(float)


def wilder_smooth(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder smoothing: seed = SMA of first ``period`` values, then recursive average.

    Returns an array of the same length with NaN for the first ``period - 1`` positions.
    """
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan, dtype=float)
    if len(values) < period:
        return out
    out[period - 1] = np.mean(values[:period])
    for i in range(period, len(values)):
        out[i] = (out[i - 1] * (period - 1) + values[i]) / period
    return out


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's Relative Strength Index. Flat series → 50, only gains → 100."""
    delta = close.diff().to_numpy(dtype=float)[1:]
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = wilder_smooth(gain, period)
    avg_loss = wilder_smooth(loss, period)

    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    out = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, out)
    out = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, out)
    out = np.where(np.isnan(avg_gain) | np.isnan(avg_loss), np.nan, out)
    return pd.Series(out, index=close.index[1:], name=f"rsi_{period}").reindex(close.index)


def macd(
    close: pd.Series,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger(
    close: pd.Series, period: int = BB_PERIOD, num_std: float = BB_STD
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def true_range(df: pd.DataFrame) -> pd.Series:
    high, low, prev_close = df["high"], df["low"], df["close"].shift(1)
    return pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(
        axis=1, skipna=True
    )


def atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    tr = true_range(df)
    out = wilder_smooth(tr.to_numpy(dtype=float), period)
    return pd.Series(out, index=df.index, name=f"atr_{period}")


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def _last_float(series: pd.Series | None) -> float | None:
    if series is None or len(series) == 0:
        return None
    value = series.iloc[-1]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def _trend_label(close: float | None, ema20: float | None, ema50: float | None) -> str | None:
    if close is None or ema20 is None or ema50 is None:
        return None
    if close > ema20 > ema50:
        return "up"
    if close < ema20 < ema50:
        return "down"
    return "mixed"


def summarize(
    df: pd.DataFrame,
    timeframe: str,
    as_of_date: date,
    swing_window: int = SWING_WINDOW_DAILY,
) -> TechnicalSummary:
    """Compute an indicator snapshot from a (cleaned, lower-case) OHLC frame."""
    close = df["close"]
    notes: list[str] = []
    if len(df) < 2:
        notes.append(f"insufficient data for {timeframe} indicators ({len(df)} bars)")

    emas = {p: _last_float(ema(close, p)) for p in EMA_PERIODS}
    rsi_series = rsi(close, RSI_PERIOD)
    macd_line, signal_line, hist = macd(close)
    bb_upper, bb_mid, bb_lower = bollinger(close)
    atr_series = atr(df, ATR_PERIOD)

    close_last = _last_float(close)
    atr_last = _last_float(atr_series)
    swing_high = _last_float(df["high"].rolling(swing_window, min_periods=swing_window).max())
    swing_low = _last_float(df["low"].rolling(swing_window, min_periods=swing_window).min())

    ema20 = emas[20]
    ema50 = emas[50]
    trend = _trend_label(close_last, ema20, ema50)
    if trend is not None and ema20 is not None and ema50 is not None:
        notes.append(f"close {close_last:,.2f}; EMA20 {ema20:,.2f}; EMA50 {ema50:,.2f} → {trend}")

    return TechnicalSummary(
        timeframe=timeframe,  # type: ignore[arg-type]
        as_of_date=as_of_date,
        close=close_last,
        ema_9=emas[9],
        ema_20=emas[20],
        ema_50=emas[50],
        ema_200=emas[200],
        rsi_14=_last_float(rsi_series),
        macd=_last_float(macd_line),
        macd_signal=_last_float(signal_line),
        macd_hist=_last_float(hist),
        bb_upper=_last_float(bb_upper),
        bb_mid=_last_float(bb_mid),
        bb_lower=_last_float(bb_lower),
        atr_14=atr_last,
        atr_pct=(atr_last / close_last) if (atr_last is not None and close_last) else None,
        swing_high=swing_high,
        swing_low=swing_low,
        trend=trend,
        notes=notes,
    )


def weekly_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily bars to weekly bars labelled by Friday (W-FRI)."""
    agg: dict[str, str] = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    out = df.resample("W-FRI").agg(agg).dropna(subset=["close"])
    return out


def compute_technicals(
    prices: pd.DataFrame,
    ticker: str,
    as_of: date | None = None,
    swing_window: int = SWING_WINDOW_DAILY,
) -> TechnicalReport:
    """Build a daily + weekly technical report using only bars dated <= ``as_of``."""
    warnings: list[str] = []
    df = _clean_frame(prices)
    if as_of is not None:
        df = df.loc[df.index <= pd.Timestamp(as_of)]
    if df.empty:
        return TechnicalReport(
            ticker=ticker,
            as_of_date=as_of or date.today(),
            warnings=["no price data on or before as_of date"],
        )

    effective_as_of = as_of or df.index[-1].date()
    daily = summarize(df, "daily", effective_as_of, swing_window=swing_window)
    if len(df) < 200:
        warnings.append(f"only {len(df)} daily bars; EMA200 may be unavailable")

    weekly_df = weekly_bars(df)
    weekly: TechnicalSummary | None = None
    if len(weekly_df) >= 2:
        weekly = summarize(weekly_df, "weekly", effective_as_of, swing_window=SWING_WINDOW_WEEKLY)
    else:
        warnings.append("insufficient data for weekly timeframe")

    support = daily.swing_low if daily.swing_low is not None else (weekly.swing_low if weekly else None)
    resistance = daily.swing_high if daily.swing_high is not None else (weekly.swing_high if weekly else None)

    return TechnicalReport(
        ticker=ticker,
        as_of_date=effective_as_of,
        daily=daily,
        weekly=weekly,
        support=support,
        resistance=resistance,
        warnings=warnings,
    )
