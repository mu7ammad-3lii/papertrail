"""Unit tests for deterministic risk metrics, ATR stops, and position sizing."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from copilot.engines.risk import (
    Z_95,
    Z_99,
    compute_beta,
    compute_risk,
    historical_var,
    max_drawdown,
    parametric_var,
    size_position,
)


def frame_from_closes(closes, spread_pct: float = 0.01, start: str = "2023-01-03") -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(start, periods=len(closes))
    spread = closes * spread_pct
    return pd.DataFrame(
        {"open": closes, "high": closes + spread, "low": closes - spread, "close": closes, "volume": 1e6},
        index=idx,
    )


def prices_from_returns(returns: np.ndarray, start_price: float = 100.0) -> pd.DataFrame:
    """Build a price frame whose close-to-close returns are exactly ``returns``."""
    closes = np.concatenate([[start_price], start_price * np.cumprod(1 + returns)])
    return frame_from_closes(closes)


def flat_frame(price: float = 100.0, spread: float = 1.0, n: int = 30) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-02", periods=n)
    close = pd.Series([price] * n, index=idx, dtype=float)
    return pd.DataFrame(
        {"open": close, "high": close + spread, "low": close - spread, "close": close, "volume": 1e6}
    )


# ---------------------------------------------------------------------------
# Volatility, drawdown, beta
# ---------------------------------------------------------------------------
def test_annualized_vol_matches_independent_calculation():
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0004, 0.015, 260)
    prices = prices_from_returns(rets)
    report = compute_risk(prices, "TEST")

    # Engine uses the trailing 252 sessions (252 returns out of 260 generated).
    clean = pd.Series(rets[-252:])
    expected_vol = clean.std(ddof=1) * math.sqrt(252)
    assert report.annualized_vol == pytest.approx(expected_vol, rel=1e-9)
    assert report.price == pytest.approx(float(prices["close"].iloc[-1]))


def test_max_drawdown_hand_computed():
    closes = pd.Series([100.0, 120.0, 90.0, 110.0])
    assert max_drawdown(closes) == pytest.approx(-0.25)

    # Rising series → zero drawdown
    assert max_drawdown(pd.Series([1.0, 2.0, 3.0])) == pytest.approx(0.0)

    report = compute_risk(frame_from_closes([100.0, 120.0, 90.0, 110.0]), "TEST")
    assert report.max_drawdown == pytest.approx(-0.25)


def test_beta_two_for_doubled_returns_and_one_for_identical():
    rng = np.random.default_rng(7)
    bench_rets = rng.normal(0.0005, 0.01, 200)
    bench = prices_from_returns(bench_rets, 400.0)
    doubled = prices_from_returns(2 * bench_rets, 100.0)
    identical = prices_from_returns(bench_rets, 50.0)

    report_2x = compute_risk(doubled, "TEST", benchmark=bench, benchmark_ticker="IDX")
    assert report_2x.beta == pytest.approx(2.0, rel=1e-9)
    assert report_2x.benchmark == "IDX"

    report_1x = compute_risk(identical, "TEST", benchmark=bench)
    assert report_1x.beta == pytest.approx(1.0, rel=1e-9)

    # Benchmark accepted as a plain Series too.
    report_series = compute_risk(identical, "TEST", benchmark=bench["close"])
    assert report_series.beta == pytest.approx(1.0, rel=1e-9)


def test_beta_unavailable_without_benchmark_or_short_overlap():
    prices = prices_from_returns(np.full(100, 0.001))
    report = compute_risk(prices, "TEST")
    assert report.beta is None
    assert any("beta unavailable: no benchmark data" in w for w in report.warnings)

    short_stock = prices_from_returns(np.full(20, 0.001))
    short_bench = prices_from_returns(np.full(20, 0.001))
    report_short = compute_risk(short_stock, "TEST", benchmark=short_bench)
    assert report_short.beta is None
    assert any("overlapping return observations" in w for w in report_short.warnings)

    beta, n = compute_beta(pd.Series([0.01, -0.01] * 5), pd.Series([0.01, -0.01] * 5))
    assert beta is None and n == 10


# ---------------------------------------------------------------------------
# VaR
# ---------------------------------------------------------------------------
def test_historical_var_matches_empirical_quantile():
    rng = np.random.default_rng(3)
    rets = rng.normal(0.0005, 0.02, 500)
    prices = prices_from_returns(rets)
    report = compute_risk(prices, "TEST")
    sample = pd.Series(rets[-252:])  # trailing 252-session window
    assert report.var_95_hist == pytest.approx(max(0.0, -np.quantile(sample, 0.05)), rel=1e-9)
    assert report.var_99_hist == pytest.approx(max(0.0, -np.quantile(sample, 0.01)), rel=1e-9)
    assert report.var_95_hist is not None and report.var_95_hist > 0
    assert report.var_99_hist > report.var_95_hist  # deeper tail


def test_parametric_var_formula():
    rets = pd.Series([0.01, -0.01] * 50)  # mean 0, sample std ~ 0.01005
    mean = rets.mean()
    sigma = rets.std(ddof=1)
    assert parametric_var(rets, 0.95) == pytest.approx(Z_95 * sigma - mean)
    assert parametric_var(rets, 0.99) == pytest.approx(Z_99 * sigma - mean)
    # Loss fractions are positive for this sample.
    assert parametric_var(rets, 0.99) > parametric_var(rets, 0.95) > 0

    # Zero-variance positive drift → no loss at either confidence.
    assert parametric_var(pd.Series([0.02] * 30), 0.95) == 0.0
    assert parametric_var(pd.Series([0.02] * 30), 0.99) == 0.0
    # Hand-computed: constant 0.01/-0.01 alternation → sigma = sqrt(1/99 * 0.02^2 * 100/?) check via formula
    assert Z_95 == pytest.approx(1.6448536269514722)
    assert Z_99 == pytest.approx(2.3263478740408408)


def test_historical_var_clamps_negative_loss_to_zero():
    # Monotonic rise: the 5% quantile of returns is positive → VaR is 0, not negative.
    rising = pd.Series([0.01, 0.02, 0.015, 0.03, 0.005] * 4)
    assert historical_var(rising, 0.95) == 0.0


# ---------------------------------------------------------------------------
# ATR stops and position sizing
# ---------------------------------------------------------------------------
def test_atr_stops_and_sizing_with_cap_binding():
    # Closes constant at 100, high/low = +/- 1 → TR = 2 every bar → ATR(14) = 2.
    df = flat_frame(price=100.0, spread=1.0, n=30)
    report = compute_risk(df, "TEST", account_equity=100_000.0, risk_per_trade=0.01, max_position_pct=0.10)

    assert report.atr_14 == pytest.approx(2.0)
    assert report.stop_1_5x == pytest.approx(97.0)
    assert report.stop_2x == pytest.approx(96.0)
    assert report.selected_stop == pytest.approx(97.0)

    # risk budget = 1,000; stop distance = 3 → 333 shares by risk
    # position cap = 10,000 / 100 → 100 shares by cap
    assert report.risk_budget == pytest.approx(1_000.0)
    assert report.stop_distance == pytest.approx(3.0)
    assert report.shares_by_risk == 333
    assert report.shares_by_cap == 100
    assert report.recommended_shares == 100
    assert report.position_value == pytest.approx(10_000.0)
    assert report.position_pct == pytest.approx(0.10)
    assert report.risk_at_stop == pytest.approx(300.0)
    assert any("capped by max_position_pct" in w for w in report.warnings)


def test_sizing_risk_budget_binding_when_cap_is_wide():
    df = flat_frame(price=100.0, spread=1.0, n=30)
    report = compute_risk(df, "TEST", account_equity=100_000.0, risk_per_trade=0.01, max_position_pct=0.50)
    assert report.shares_by_risk == 333
    assert report.shares_by_cap == 500
    assert report.recommended_shares == 333
    assert report.position_value == pytest.approx(33_300.0)
    assert report.risk_at_stop == pytest.approx(999.0)
    assert report.position_pct == pytest.approx(0.333)
    assert not any("capped" in w for w in report.warnings)


def test_two_atr_multiple_stop():
    df = flat_frame(price=100.0, spread=1.0, n=30)
    report = compute_risk(
        df, "TEST", atr_multiple=2.0, account_equity=100_000.0, risk_per_trade=0.01, max_position_pct=0.50
    )
    assert report.selected_stop == pytest.approx(96.0)
    assert report.stop_distance == pytest.approx(4.0)
    assert report.shares_by_risk == 250
    assert report.recommended_shares == 250
    assert report.risk_at_stop == pytest.approx(1_000.0)


def test_size_position_direct():
    out = size_position(
        price=50.0, stop=48.0, account_equity=10_000.0, risk_per_trade=0.02, max_position_pct=0.25
    )
    # budget 200 / 2 = 100 shares by risk; cap 2500/50 = 50 shares → 50
    assert out["shares_by_risk"] == 100
    assert out["shares_by_cap"] == 50
    assert out["recommended_shares"] == 50
    assert out["position_value"] == pytest.approx(2_500.0)
    assert out["position_pct"] == pytest.approx(0.25)
    assert out["risk_at_stop"] == pytest.approx(100.0)

    # Stop at/above price → risk size undefined, never negative
    bad = size_position(
        price=50.0, stop=55.0, account_equity=10_000.0, risk_per_trade=0.02, max_position_pct=0.25
    )
    assert bad["shares_by_risk"] is None
    assert bad["recommended_shares"] == 0


def test_flat_series_has_zero_var_and_does_not_crash():
    df = flat_frame(price=100.0, spread=1.0, n=30)
    report = compute_risk(df, "TEST")
    assert report.annualized_vol == 0.0
    assert report.var_95_hist == 0.0
    assert report.var_99_hist == 0.0
    assert report.var_95_param == 0.0
    assert report.var_99_param == 0.0
    assert any("short return history" in w for w in report.warnings)


# ---------------------------------------------------------------------------
# Point-in-time behavior
# ---------------------------------------------------------------------------
def test_risk_respects_as_of_and_ignores_future_data():
    rng = np.random.default_rng(5)
    rets = rng.normal(0.0002, 0.012, 300)
    prices = prices_from_returns(rets)
    as_of = prices.index[249].date()

    base = compute_risk(prices, "TEST", as_of=as_of)
    tampered = prices.copy()
    tampered.iloc[250:, tampered.columns.get_loc("close")] *= 0.2
    tampered.iloc[250:, tampered.columns.get_loc("high")] *= 0.2
    tampered.iloc[250:, tampered.columns.get_loc("low")] *= 0.2
    after = compute_risk(tampered, "TEST", as_of=as_of)

    assert base.as_of_date == as_of
    assert base.price == pytest.approx(prices["close"].iloc[249])
    assert base.price == pytest.approx(after.price)
    assert base.annualized_vol == pytest.approx(after.annualized_vol)
    assert base.var_95_hist == pytest.approx(after.var_95_hist)
    assert base.recommended_shares == after.recommended_shares


def test_no_data_returns_warning_report():
    prices = prices_from_returns(np.full(10, 0.001))
    report = compute_risk(prices, "TEST", as_of=date(2000, 1, 1))
    assert report.price is None
    assert report.warnings == ["no price data"]
