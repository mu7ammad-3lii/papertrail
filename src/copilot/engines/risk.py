"""Risk metrics and position sizing (deterministic).

Conventions
-----------
* Returns are simple close-to-close returns ``close_t / close_{t-1} - 1`` computed
  on adjusted closes, using the trailing ``lookback`` (default 252) sessions up
  to and including ``as_of``.
* Annualized volatility = stdev(daily returns, ddof=1) * sqrt(252).
* Max drawdown = minimum of ``close / running_max - 1`` over the trailing window
  (non-positive fraction; -0.25 == a 25% drawdown).
* Beta vs benchmark = sample cov(stock, benchmark) / sample var(benchmark) on
  date-aligned daily returns over the trailing window (requires >= 30 overlapping
  returns and a non-zero benchmark variance).
* Historical VaR (1-day) = max(0, -empirical quantile(returns, 1 - confidence)).
* Parametric VaR (1-day) = max(0, z_c * sigma - mean), with z_95 = 1.6449 and
  z_99 = 2.3263; reported as a positive loss fraction of position value.
* ATR stops for longs: stop = price - k * ATR(14), k in {1.5, 2.0} by default;
  the tighter 1.5x stop is selected unless ``atr_multiple`` says otherwise.
* Position sizing:
      risk_budget      = account_equity * risk_per_trade
      shares_by_risk   = floor(risk_budget / (price - stop))
      shares_by_cap    = floor(account_equity * max_position_pct / price)
      recommended      = min(shares_by_risk, shares_by_cap)
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from copilot.config import BENCHMARK_TICKER, TRADING_DAYS_PER_YEAR
from copilot.engines.technicals import _clean_frame, atr
from copilot.schemas.market import RiskReport

Z_95 = 1.6448536269514722
Z_99 = 2.3263478740408408
LOOKBACK_SESSIONS = 252
MIN_BETA_OBSERVATIONS = 30
DEFAULT_ATR_MULTIPLE = 1.5


def _close_series(data: pd.DataFrame | pd.Series, as_of: date | None = None) -> pd.Series:
    if isinstance(data, pd.Series):
        s = data.astype(float).copy()
    else:
        df = data.copy()
        df.columns = [str(c).lower() for c in df.columns]
        s = df["close"].astype(float)
    s.index = pd.to_datetime(s.index)
    if s.index.tz is not None:
        s.index = s.index.tz_localize(None)
    s = s.sort_index()
    if as_of is not None:
        s = s.loc[s.index <= pd.Timestamp(as_of)]
    return s.dropna()


def annualized_volatility(returns: pd.Series) -> float | None:
    if len(returns) < 2:
        return None
    return float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(close: pd.Series) -> float | None:
    if len(close) < 2:
        return None
    running_max = close.cummax()
    drawdown = close / running_max - 1.0
    return float(drawdown.min())


def compute_beta(stock_returns: pd.Series, benchmark_returns: pd.Series) -> tuple[float | None, int]:
    """Return (beta, n_overlapping_observations)."""
    joined = pd.concat(
        [stock_returns.rename("s"), benchmark_returns.rename("b")], axis=1, join="inner"
    ).dropna()
    n = len(joined)
    if n < MIN_BETA_OBSERVATIONS:
        return None, n
    var_b = joined["b"].var(ddof=1)
    if not var_b or var_b <= 0 or math.isnan(var_b):
        return None, n
    cov = joined["s"].cov(joined["b"])
    return float(cov / var_b), n


def historical_var(returns: pd.Series, confidence: float) -> float | None:
    if len(returns) < 2:
        return None
    q = float(np.quantile(returns.to_numpy(dtype=float), 1.0 - confidence))
    return max(0.0, -q)


def parametric_var(returns: pd.Series, confidence: float) -> float | None:
    if len(returns) < 2:
        return None
    mean = float(returns.mean())
    sigma = float(returns.std(ddof=1))
    if confidence == 0.95:
        z = Z_95
    elif confidence == 0.99:
        z = Z_99
    else:
        from statistics import NormalDist

        z = NormalDist().inv_cdf(confidence)
    return max(0.0, z * sigma - mean)


def size_position(
    price: float,
    stop: float,
    account_equity: float,
    risk_per_trade: float,
    max_position_pct: float,
) -> dict[str, float | int | None]:
    """Risk-budget and position-cap sizing for a long trade with a stop at ``stop``."""
    stop_distance = price - stop
    risk_budget = account_equity * risk_per_trade
    max_position_value = account_equity * max_position_pct

    shares_by_risk = int(math.floor(risk_budget / stop_distance)) if stop_distance > 0 else None
    shares_by_cap = int(math.floor(max_position_value / price)) if price > 0 else None

    if shares_by_risk is None or shares_by_cap is None:
        recommended = 0
    else:
        recommended = max(0, min(shares_by_risk, shares_by_cap))

    position_value = recommended * price
    return {
        "risk_budget": risk_budget,
        "stop_distance": stop_distance,
        "shares_by_risk": shares_by_risk,
        "shares_by_cap": shares_by_cap,
        "recommended_shares": recommended,
        "position_value": position_value,
        "position_pct": (position_value / account_equity) if account_equity > 0 else None,
        "risk_at_stop": recommended * stop_distance,
    }


def compute_risk(
    prices: pd.DataFrame,
    ticker: str,
    as_of: date | None = None,
    benchmark: pd.DataFrame | pd.Series | None = None,
    benchmark_ticker: str = BENCHMARK_TICKER,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
    atr_multiple: float = DEFAULT_ATR_MULTIPLE,
    lookback: int = LOOKBACK_SESSIONS,
) -> RiskReport:
    """Compute volatility, drawdown, beta, VaR, ATR stops, and position sizing."""
    warnings: list[str] = []
    df = _clean_frame(prices)
    if as_of is not None:
        df = df.loc[df.index <= pd.Timestamp(as_of)]
    if df.empty:
        return RiskReport(ticker=ticker, as_of_date=as_of or date.today(), warnings=["no price data"])

    effective_as_of = as_of or df.index[-1].date()
    close = df["close"].dropna()
    price = float(close.iloc[-1])

    window_close = close.tail(lookback + 1)
    all_returns = window_close.pct_change().dropna()
    if len(all_returns) < 60:
        warnings.append(f"short return history: risk metrics use {len(all_returns)} observations")

    vol = annualized_volatility(all_returns)
    mdd = max_drawdown(window_close)

    beta: float | None = None
    if benchmark is None:
        warnings.append("beta unavailable: no benchmark data provided")
    else:
        bench_close = _close_series(benchmark, as_of).tail(lookback + 1)
        bench_returns = bench_close.pct_change().dropna()
        beta, n_obs = compute_beta(all_returns, bench_returns)
        if beta is None:
            warnings.append(
                f"beta unavailable: only {n_obs} overlapping return observations "
                f"(need >= {MIN_BETA_OBSERVATIONS})"
            )

    var_95_hist = historical_var(all_returns, 0.95)
    var_99_hist = historical_var(all_returns, 0.99)
    var_95_param = parametric_var(all_returns, 0.95)
    var_99_param = parametric_var(all_returns, 0.99)

    atr_series = atr(df, 14)
    atr_last = atr_series.iloc[-1] if len(atr_series) else np.nan
    atr_value = None if pd.isna(atr_last) else float(atr_last)

    stop_1_5x: float | None = None
    stop_2x: float | None = None
    selected_stop: float | None = None
    sizing: dict[str, float | int | None] = {}
    if atr_value is not None and atr_value > 0:
        stop_1_5x = max(0.0, price - 1.5 * atr_value)
        stop_2x = max(0.0, price - 2.0 * atr_value)
        selected_stop = max(0.0, price - atr_multiple * atr_value)
        sizing = size_position(price, selected_stop, account_equity, risk_per_trade, max_position_pct)
        if (
            sizing.get("shares_by_risk") is not None
            and sizing.get("shares_by_cap") is not None
            and sizing["shares_by_cap"] < sizing["shares_by_risk"]  # type: ignore[operator]
        ):
            warnings.append("position size capped by max_position_pct (cap < risk-budget size)")
        if sizing.get("recommended_shares") == 0:
            warnings.append("recommended position rounds to zero shares")
    else:
        warnings.append("ATR unavailable: cannot compute stops or position size")

    if vol is not None and vol > 0.80:
        warnings.append(f"elevated volatility: annualized {vol:.1%}")

    return RiskReport(
        ticker=ticker,
        as_of_date=effective_as_of,
        price=price,
        annualized_vol=vol,
        max_drawdown=mdd,
        beta=beta,
        benchmark=benchmark_ticker if beta is not None else None,
        var_95_hist=var_95_hist,
        var_99_hist=var_99_hist,
        var_95_param=var_95_param,
        var_99_param=var_99_param,
        atr_14=atr_value,
        stop_1_5x=stop_1_5x,
        stop_2x=stop_2x,
        account_equity=account_equity,
        risk_per_trade=risk_per_trade,
        max_position_pct=max_position_pct,
        selected_stop=selected_stop,
        stop_distance=sizing.get("stop_distance"),  # type: ignore[arg-type]
        shares_by_risk=sizing.get("shares_by_risk"),  # type: ignore[arg-type]
        shares_by_cap=sizing.get("shares_by_cap"),  # type: ignore[arg-type]
        recommended_shares=sizing.get("recommended_shares"),  # type: ignore[arg-type]
        position_value=sizing.get("position_value"),  # type: ignore[arg-type]
        position_pct=sizing.get("position_pct"),  # type: ignore[arg-type]
        risk_at_stop=sizing.get("risk_at_stop"),  # type: ignore[arg-type]
        risk_budget=sizing.get("risk_budget"),  # type: ignore[arg-type]
        warnings=warnings,
    )
