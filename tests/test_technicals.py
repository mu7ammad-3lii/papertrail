"""Unit tests for in-house technical indicators and summaries."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from copilot.engines.technicals import (
    atr,
    bollinger,
    compute_technicals,
    ema,
    macd,
    rsi,
    summarize,
    true_range,
    weekly_bars,
    wilder_smooth,
)


def make_ohlc(closes: list[float] | np.ndarray, spread: float = 1.0) -> pd.DataFrame:
    """Simple OHLC frame around a close path (high = close + spread, low = close - spread)."""
    idx = pd.bdate_range("2023-01-02", periods=len(closes))
    close = pd.Series(np.asarray(closes, dtype=float), index=idx)
    return pd.DataFrame(
        {
            "open": close,
            "high": close + spread,
            "low": close - spread,
            "close": close,
            "volume": 1_000_000.0,
        }
    )


def _ewm_reference(values: list[float], period: int) -> list[float]:
    """Explicit EMA recurrence (alpha = 2/(n+1), adjust=False) for cross-checking."""
    alpha = 2.0 / (period + 1.0)
    out: list[float] = []
    prev: float | None = None
    for v in values:
        if len(out) < period - 1:
            out.append(float("nan"))
            prev = v if prev is None else prev + alpha * (v - prev)
            continue
        if len(out) == period - 1:
            # first emitted value is the recursive value reached from the first observation
            out.append(prev + alpha * (v - prev))
            prev = out[-1]
        else:
            out.append(prev + alpha * (v - prev))
            prev = out[-1]
    return out


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def test_ema_matches_explicit_recurrence_and_min_periods():
    values = [10.0, 11.0, 12.0, 11.5, 13.0, 14.0, 13.5, 15.0, 16.0, 15.5]
    s = pd.Series(values)
    got = ema(s, 4)
    expected = _ewm_reference(values, 4)
    assert got.iloc[:3].isna().all()
    for i in range(3, len(values)):
        assert got.iloc[i] == pytest.approx(expected[i], rel=1e-12)


def test_wilder_smooth_hand_computed():
    # period 3 over [1, 2, 3, 4, 5]: seed=(1+2+3)/3=2; then (2*2+4)/3=8/3; then (2*8/3+5)/3=31/9
    out = wilder_smooth(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2] == pytest.approx(2.0)
    assert out[3] == pytest.approx(8.0 / 3.0)
    assert out[4] == pytest.approx(31.0 / 9.0)
    # Too short → all NaN
    assert np.isnan(wilder_smooth(np.array([1.0, 2.0]), 3)).all()


def test_rsi_wilder_stockcharts_reference():
    # Classic 22-close Wilder example (StockCharts RSI tutorial).
    closes = [
        44.34,
        44.09,
        44.15,
        43.61,
        44.33,
        44.83,
        45.10,
        45.42,
        45.84,
        46.08,
        45.89,
        46.03,
        45.61,
        46.28,
        46.28,
        46.00,
        46.03,
        46.41,
        46.22,
        45.64,
        46.21,
    ]
    r = rsi(pd.Series(closes), 14)
    assert r.iloc[:14].isna().all()

    # Independent Wilder loop (exact arithmetic, no smoothing library).
    deltas = np.diff(closes)
    gains = [d if d > 0 else 0.0 for d in deltas]
    losses = [-d if d < 0 else 0.0 for d in deltas]
    avg_gain = sum(gains[:14]) / 14.0
    avg_loss = sum(losses[:14]) / 14.0
    reference = [100.0 - 100.0 / (1.0 + avg_gain / avg_loss)]
    for i in range(14, len(deltas)):
        avg_gain = (avg_gain * 13 + gains[i]) / 14.0
        avg_loss = (avg_loss * 13 + losses[i]) / 14.0
        reference.append(100.0 - 100.0 / (1.0 + avg_gain / avg_loss))

    for offset, exp in enumerate(reference):
        assert r.iloc[14 + offset] == pytest.approx(exp, abs=1e-9), f"index {14 + offset}"

    # Sanity vs the commonly cited StockCharts values (which use rounded averages):
    # 70.53, 66.32, 66.55, 69.41, 66.36, 57.97
    published = [70.53, 66.32, 66.55, 69.41, 66.36, 57.97]
    assert r.iloc[14] == pytest.approx(70.46, abs=0.01)
    for offset, exp in enumerate(published):
        assert r.iloc[14 + offset] == pytest.approx(exp, abs=0.15), f"index {14 + offset}"


def test_rsi_extremes_and_bounds():
    up = pd.Series(np.arange(1.0, 30.0))
    down = pd.Series(np.arange(30.0, 1.0, -1.0))
    flat = pd.Series([5.0] * 30)
    assert rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    assert rsi(down, 14).iloc[-1] == pytest.approx(0.0)
    assert rsi(flat, 14).iloc[-1] == pytest.approx(50.0)

    rng = np.random.default_rng(7)
    noisy = pd.Series(100 + np.cumsum(rng.normal(0, 1, 200)))
    r = rsi(noisy, 14).dropna()
    assert len(r) > 100
    assert ((r >= 0) & (r <= 100)).all()


def test_macd_matches_reference_definition():
    rng = np.random.default_rng(11)
    closes = 100 + np.cumsum(rng.normal(0.1, 1.0, 80))
    s = pd.Series(closes)
    macd_line, signal_line, hist = macd(s)
    ref_fast = s.ewm(span=12, adjust=False, min_periods=12).mean()
    ref_slow = s.ewm(span=26, adjust=False, min_periods=26).mean()
    ref_macd = ref_fast - ref_slow
    ref_signal = ref_macd.ewm(span=9, adjust=False, min_periods=9).mean()
    assert macd_line.iloc[:25].isna().all()
    assert macd_line.iloc[30] == pytest.approx(ref_macd.iloc[30], rel=1e-12)
    # Signal first available 9 bars after MACD starts: index 25 + 8 = 33
    assert signal_line.iloc[:33].isna().all()
    assert signal_line.iloc[40] == pytest.approx(ref_signal.iloc[40], rel=1e-12)
    assert hist.iloc[40] == pytest.approx(ref_macd.iloc[40] - ref_signal.iloc[40], rel=1e-10)


def test_bollinger_bands_hand_computed():
    s = pd.Series(np.arange(1.0, 21.0))
    upper, mid, lower = bollinger(s, 20, 2.0)
    assert s.iloc[:19].pipe(lambda _: upper.iloc[:19].isna().all())
    assert mid.iloc[-1] == pytest.approx(10.5)
    # Population variance of 1..20 = (n^2 - 1)/12 = 33.25
    std = np.sqrt(33.25)
    assert upper.iloc[-1] == pytest.approx(10.5 + 2 * std)
    assert lower.iloc[-1] == pytest.approx(10.5 - 2 * std)

    flat = pd.Series([10.0] * 25)
    u, m, lo = bollinger(flat)
    assert u.iloc[-1] == pytest.approx(10.0) and lo.iloc[-1] == pytest.approx(10.0)


def test_true_range_and_atr_constant_range():
    df = make_ohlc([100.0] * 20, spread=1.0)
    # high - low = 2 always; gaps are zero → TR == 2 for every bar
    assert (true_range(df).round(10) == 2.0).all()
    a = atr(df, 14)
    assert a.iloc[:13].isna().all()
    assert a.iloc[13:].round(10).eq(2.0).all()


def test_atr_wilder_recursion_with_gap():
    # Construct TR values: bar0 high-low=1; then a gap up: prev_close=100, high=105, low=104 → TR=5
    idx = pd.bdate_range("2024-01-01", periods=16)
    close = [100.0] * 16
    high = [100.5] + [105.0] + [100.5] * 14
    low = [99.5] + [104.0] + [99.5] * 14
    close[1] = 104.5
    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close}, index=idx)
    tr = true_range(df).to_numpy()
    assert tr[0] == pytest.approx(1.0)
    assert tr[1] == pytest.approx(5.0)  # |105 - 100|
    assert tr[2] == pytest.approx(5.0)  # |100.5 - 104.5|
    expected = wilder_smooth(tr, 14)
    got = atr(df, 14).to_numpy()
    np.testing.assert_allclose(got[13:], expected[13:], rtol=1e-12)


# ---------------------------------------------------------------------------
# Summaries, multi-timeframe, point-in-time
# ---------------------------------------------------------------------------
def _synthetic_prices(n: int = 300, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0005, 0.015, n)
    close = 100 * np.cumprod(1 + returns)
    spread = close * 0.01
    idx = pd.bdate_range("2023-01-03", periods=n)
    return pd.DataFrame(
        {
            "open": close - spread * 0.3,
            "high": close + spread,
            "low": close - spread,
            "close": close,
            "volume": rng.integers(500_000, 2_000_000, n).astype(float),
        },
        index=idx,
    )


def test_technical_report_daily_and_weekly():
    prices = _synthetic_prices()
    report = compute_technicals(prices, "TEST")
    assert report.daily is not None and report.weekly is not None
    d = report.daily
    assert d.timeframe == "daily"
    assert d.close == pytest.approx(prices["close"].iloc[-1])
    for name in (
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
    ):
        value = getattr(d, name)
        assert value is not None and np.isfinite(value), name
    assert 0 <= d.rsi_14 <= 100
    assert d.bb_lower < d.bb_mid < d.bb_upper
    assert d.swing_low <= d.close <= d.swing_high or d.swing_high >= d.swing_low
    assert d.trend in {"up", "down", "mixed"}
    assert report.support == pytest.approx(d.swing_low)
    assert report.resistance == pytest.approx(d.swing_high)

    w = report.weekly
    assert w is not None and w.timeframe == "weekly"
    assert w.rsi_14 is not None and 0 <= w.rsi_14 <= 100
    # Weekly bars: ~300 business days → ~60 weeks
    weekly = weekly_bars(prices)
    assert 55 <= len(weekly) <= 65
    # Each W-FRI bar covers the sessions in (previous Friday, this Friday].
    label5 = weekly.index[5]
    mask = (prices.index > weekly.index[4]) & (prices.index <= label5)
    assert weekly["high"].iloc[5] == pytest.approx(prices.loc[mask, "high"].max())
    assert weekly["low"].iloc[5] == pytest.approx(prices.loc[mask, "low"].min())
    assert weekly["close"].iloc[5] == pytest.approx(prices.loc[mask, "close"].iloc[-1])
    assert weekly["open"].iloc[5] == pytest.approx(prices.loc[mask, "open"].iloc[0])


def test_insufficient_history_yields_partial_summary_with_warnings():
    prices = _synthetic_prices(n=30)
    report = compute_technicals(prices, "TEST")
    assert report.daily is not None
    assert report.daily.ema_200 is None
    assert report.daily.ema_50 is None
    assert report.daily.ema_20 is not None
    assert any("EMA200 may be unavailable" in w for w in report.warnings)
    # 30 business days → ~6 weekly bars → weekly summary exists but lacks EMA20/50
    assert report.weekly is not None
    assert report.weekly.ema_200 is None


def test_compute_technicals_no_lookahead():
    prices = _synthetic_prices(n=260)
    as_of = prices.index[199].date()
    base = compute_technicals(prices, "TEST", as_of=as_of)

    tampered = prices.copy()
    tampered.iloc[200:, tampered.columns.get_loc("close")] *= 5.0
    tampered.iloc[200:, tampered.columns.get_loc("high")] *= 5.0
    tampered.iloc[200:, tampered.columns.get_loc("low")] *= 5.0
    after = compute_technicals(tampered, "TEST", as_of=as_of)

    assert base.daily is not None and after.daily is not None
    assert base.daily.close == pytest.approx(after.daily.close)
    assert base.daily.rsi_14 == pytest.approx(after.daily.rsi_14)
    assert base.daily.atr_14 == pytest.approx(after.daily.atr_14)
    assert base.daily.swing_high == pytest.approx(after.daily.swing_high)
    assert base.as_of_date == as_of
    # Bars after as_of must be ignored.
    assert base.daily.close == pytest.approx(prices["close"].iloc[199])


def test_missing_columns_raises():
    with pytest.raises(ValueError, match="missing required columns"):
        compute_technicals(pd.DataFrame({"close": [1.0, 2.0]}), "TEST")


def test_empty_or_no_data_before_as_of():
    prices = _synthetic_prices(n=20)
    report = compute_technicals(prices, "TEST", as_of=date(2000, 1, 1))
    assert report.daily is None
    assert any("no price data" in w for w in report.warnings)


def test_summarize_accepts_direct_frame():
    df = make_ohlc(np.linspace(100, 130, 40))
    summary = summarize(df, "daily", df.index[-1].date(), swing_window=10)
    assert summary.close == pytest.approx(130.0)
    assert summary.swing_high == pytest.approx(130.0 + 1.0)
    assert summary.swing_low == pytest.approx(min(np.linspace(100, 130, 40)[-10:] - 1.0))
