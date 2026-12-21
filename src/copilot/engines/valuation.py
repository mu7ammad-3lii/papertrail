"""Deterministic, assumption-explicit discounted cash-flow scenarios.

This engine produces an enterprise-value sensitivity only. It does not infer a
share count or publish a per-share target price.
"""

from __future__ import annotations

from dataclasses import dataclass

from copilot.engines.ratios_and_checks import consolidated_equity
from copilot.schemas.financials import CanonicalStatement


@dataclass(frozen=True)
class DCFResult:
    enterprise_value: float
    present_value_explicit: float
    present_value_terminal: float
    starting_free_cash_flow: float
    growth_rate: float
    discount_rate: float
    terminal_growth_rate: float
    years: int


@dataclass(frozen=True)
class CapitalMetrics:
    roic: float | None
    invested_capital: float | None
    cost_of_equity: float | None
    illustrative_wacc: float | None
    debt_weight: float | None
    equity_weight: float | None


def _invested_capital(statement: CanonicalStatement) -> float | None:
    equity = consolidated_equity(statement)
    if statement.total_debt is None or equity is None:
        return None
    cash = statement.cash_and_equivalents or 0.0
    return statement.total_debt + equity - cash


def capital_metrics(
    statement: CanonicalStatement,
    prior_statement: CanonicalStatement | None,
    *,
    tax_rate: float,
    risk_free_rate: float,
    equity_risk_premium: float,
    pre_tax_cost_of_debt: float,
    beta: float | None,
) -> CapitalMetrics:
    """Compute ROIC and a book-capital-weighted illustrative CAPM WACC.

    Book equity weights are a POC proxy because point-in-time market capitalization
    and debt market values are not included in the evidence packet.
    """
    if not 0 <= tax_rate < 1:
        raise ValueError("tax rate must be in [0, 1)")
    if not 0 <= risk_free_rate < 1 or not 0 <= equity_risk_premium < 1:
        raise ValueError("rates must be in [0, 1)")
    if not 0 <= pre_tax_cost_of_debt < 1:
        raise ValueError("pre-tax cost of debt must be in [0, 1)")

    capital_now = _invested_capital(statement)
    capital_prior = _invested_capital(prior_statement) if prior_statement is not None else None
    average_capital = (
        (capital_now + capital_prior) / 2
        if capital_now is not None and capital_prior is not None
        else capital_now
    )
    roic = None
    if statement.operating_income is not None and average_capital and average_capital > 0:
        roic = statement.operating_income * (1 - tax_rate) / average_capital

    cost_equity = risk_free_rate + beta * equity_risk_premium if beta is not None else None
    debt = statement.total_debt
    equity = consolidated_equity(statement)
    total_capital = (debt or 0.0) + (equity or 0.0)
    if (
        cost_equity is None
        or debt is None
        or equity is None
        or debt < 0
        or equity <= 0
        or total_capital <= 0
    ):
        return CapitalMetrics(roic, average_capital, cost_equity, None, None, None)
    debt_weight = debt / total_capital
    equity_weight = equity / total_capital
    wacc = equity_weight * cost_equity + debt_weight * pre_tax_cost_of_debt * (1 - tax_rate)
    return CapitalMetrics(roic, average_capital, cost_equity, wacc, debt_weight, equity_weight)


def discounted_cash_flow(
    starting_free_cash_flow: float,
    *,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    years: int = 5,
) -> DCFResult:
    """Calculate an enterprise DCF sensitivity from explicit user-selected assumptions.

    Note: ``CanonicalStatement.free_cash_flow`` is ``OCF - capex`` (which may reflect
    after-interest cash flows rather than strict unlevered FCFF). Treat results as
    illustrative assumption sensitivities rather than exact intrinsic valuations.
    """
    if starting_free_cash_flow <= 0:
        raise ValueError("starting free cash flow must be positive for this DCF model")
    if years < 1:
        raise ValueError("years must be at least 1")
    if discount_rate <= terminal_growth_rate:
        raise ValueError("discount rate must be greater than terminal growth")
    if growth_rate <= -1 or terminal_growth_rate <= -1:
        raise ValueError("growth assumptions must be greater than -100%")

    projected = [starting_free_cash_flow * (1 + growth_rate) ** year for year in range(1, years + 1)]
    pv_explicit = sum(cash_flow / (1 + discount_rate) ** year for year, cash_flow in enumerate(projected, 1))
    terminal_value = projected[-1] * (1 + terminal_growth_rate) / (discount_rate - terminal_growth_rate)
    pv_terminal = terminal_value / (1 + discount_rate) ** years
    return DCFResult(
        enterprise_value=pv_explicit + pv_terminal,
        present_value_explicit=pv_explicit,
        present_value_terminal=pv_terminal,
        starting_free_cash_flow=starting_free_cash_flow,
        growth_rate=growth_rate,
        discount_rate=discount_rate,
        terminal_growth_rate=terminal_growth_rate,
        years=years,
    )


__all__ = ["CapitalMetrics", "DCFResult", "capital_metrics", "discounted_cash_flow"]
