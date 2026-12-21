"""Ratios and accounting identity / sanity checks (pure, deterministic, no LLM).

Conventions
-----------
* Monetary values on :class:`CanonicalStatement` are in base currency units.
* All ratios are returned as fractions (0.15 == 15%) unless the name ends in
  ``_ratio`` / ``_to_equity`` / ``_ebitda`` (multiples).
* ``total_equity`` is equity attributable to the parent. Total equity of the
  consolidated entity is ``total_equity + noncontrolling_interest +
  temporary_equity`` (temporary/mezzanine redeemable equity sits between
  liabilities and permanent equity on many balance sheets).
* ``capex`` is a positive number representing a cash outflow.

Identity tolerances
-------------------
* Balance sheet: ``|assets - (liabilities + equity + NCI + temporary equity)|``
  must be <= max(1% of total assets, 1 base unit).
* Cash flow: ``|(CFO + CFI + CFF + FX) - (ending cash - beginning cash)|`` must
  be <= max(1% of max(|beginning cash|, |ending cash|), 1 base unit).
  Note ``OCF - capex = FCF`` is a *definition*, not an independent identity;
  it is checked separately only for internal consistency.
"""

from __future__ import annotations

from copilot.schemas.financials import (
    MONETARY_FIELDS,
    AuditReport,
    CanonicalStatement,
    RatioSet,
    UnitScale,
)

BALANCE_SHEET_TOLERANCE_FRAC = 0.01
CASH_FLOW_TOLERANCE_FRAC = 0.01
ABS_TOLERANCE_BASE_UNITS = 1.0


# ---------------------------------------------------------------------------
# Unit normalization
# ---------------------------------------------------------------------------
def normalize_values(values: dict[str, float | None], scale: UnitScale) -> dict[str, float | None]:
    """Multiply raw monetary values by the unit-scale multiplier (idempotent for UNITS)."""
    m = scale.multiplier
    return {k: (v * m if v is not None else None) for k, v in values.items()}


def normalize_statement(statement: CanonicalStatement) -> CanonicalStatement:
    """Return a copy with monetary fields converted to base units and ``unit_scale=UNITS``."""
    data = statement.model_dump()
    scaled = normalize_values(
        {f: data.get(f) for f in MONETARY_FIELDS},
        statement.unit_scale,
    )
    data.update(scaled)
    data["unit_scale"] = UnitScale.UNITS
    return CanonicalStatement.model_validate(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def consolidated_equity(statement: CanonicalStatement) -> float | None:
    """Equity attributable to parent + NCI + temporary equity (None if parent equity unknown)."""
    if statement.total_equity is None:
        return None
    return (
        statement.total_equity
        + (statement.noncontrolling_interest or 0.0)
        + (statement.temporary_equity or 0.0)
    )


def _safe_div(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def derive_free_cash_flow(statement: CanonicalStatement) -> float | None:
    """FCF = operating cash flow - capex (capex positive outflow)."""
    if statement.free_cash_flow is not None:
        return statement.free_cash_flow
    if statement.operating_cash_flow is None or statement.capex is None:
        return None
    return statement.operating_cash_flow - statement.capex


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------
def compute_ratios(
    statement: CanonicalStatement,
    prior: CanonicalStatement | None = None,
) -> RatioSet:
    """Compute liquidity, leverage, profitability, and cash-conversion ratios.

    ``prior`` is the preceding comparable period (e.g. prior fiscal year). When
    provided, ROE uses average total equity (incl. NCI) across the two periods;
    otherwise period-end total equity is used.
    """
    s = statement
    equity_now = consolidated_equity(s)

    quick_assets = None
    if s.current_assets is not None:
        quick_assets = s.current_assets - (s.inventory or 0.0)

    net_debt: float | None = None
    if s.total_debt is not None:
        net_debt = s.total_debt - (s.cash_and_equivalents or 0.0)

    roe: float | None = None
    if s.net_income is not None and equity_now is not None:
        if prior is not None and prior.period_end < s.period_end:
            equity_prior = consolidated_equity(prior)
            if equity_prior is not None:
                avg_equity = (equity_prior + equity_now) / 2.0
                if avg_equity != 0:
                    roe = s.net_income / avg_equity
        if roe is None and equity_now != 0:
            roe = s.net_income / equity_now

    cash_conversion = None
    if s.operating_cash_flow is not None and s.net_income is not None and s.net_income > 0:
        cash_conversion = s.operating_cash_flow / s.net_income

    nii = s.net_income

    return RatioSet(
        ticker=s.ticker,
        period_end=s.period_end,
        current_ratio=_safe_div(s.current_assets, s.current_liabilities),
        quick_ratio=_safe_div(quick_assets, s.current_liabilities),
        total_debt=s.total_debt,
        net_debt=net_debt,
        debt_to_equity=_safe_div(s.total_debt, equity_now),
        net_debt_to_ebitda=(
            net_debt / s.ebitda if net_debt is not None and s.ebitda is not None and s.ebitda > 0 else None
        ),
        gross_margin=_safe_div(s.gross_profit, s.revenue),
        operating_margin=_safe_div(s.operating_income, s.revenue),
        net_margin=_safe_div(nii, s.revenue),
        roe=roe,
        cash_conversion=cash_conversion,
    )


# ---------------------------------------------------------------------------
# Audit checks
# ---------------------------------------------------------------------------
def check_balance_sheet_identity(statement: CanonicalStatement) -> tuple[float | None, bool, list[str]]:
    """Assets ?= Liabilities + Equity (parent) + NCI + temporary equity."""
    s = statement
    warnings: list[str] = []
    required = ("total_assets", "total_liabilities", "total_equity")
    missing = [name for name in required if getattr(s, name) is None]
    if missing:
        warnings.append(f"balance_sheet_identity skipped: missing {', '.join(missing)}")
        return None, False, warnings

    assets = float(s.total_assets)  # type: ignore[arg-type]
    rhs = float(s.total_liabilities) + float(s.total_equity)  # type: ignore[arg-type]
    rhs += s.noncontrolling_interest or 0.0
    rhs += s.temporary_equity or 0.0
    diff = assets - rhs
    tolerance = max(BALANCE_SHEET_TOLERANCE_FRAC * abs(assets), ABS_TOLERANCE_BASE_UNITS)
    if abs(diff) > tolerance:
        warnings.append(
            f"balance_sheet_identity failed: assets - (liabilities + equity + NCI + temporary) = "
            f"{diff:,.0f} exceeds tolerance {tolerance:,.0f}"
        )
        return diff, False, warnings
    return diff, True, warnings


def check_cash_flow_identity(statement: CanonicalStatement) -> tuple[float | None, bool, list[str]]:
    """CFO + CFI + CFF + FX effect ?= ending cash - beginning cash."""
    s = statement
    warnings: list[str] = []
    required = (
        "operating_cash_flow",
        "investing_cash_flow",
        "financing_cash_flow",
        "cash_begin_of_period",
        "cash_end_of_period",
    )
    missing = [name for name in required if getattr(s, name) is None]
    if missing:
        warnings.append(f"cash_flow_identity skipped: missing {', '.join(missing)}")
        return None, False, warnings

    fx = s.fx_effect_on_cash or 0.0
    net_flows = (
        float(s.operating_cash_flow)  # type: ignore[arg-type]
        + float(s.investing_cash_flow)  # type: ignore[arg-type]
        + float(s.financing_cash_flow)  # type: ignore[arg-type]
        + fx
    )
    delta_cash = float(s.cash_end_of_period) - float(s.cash_begin_of_period)  # type: ignore[arg-type]
    diff = net_flows - delta_cash
    scale = max(abs(float(s.cash_begin_of_period)), abs(float(s.cash_end_of_period)))  # type: ignore[arg-type]
    tolerance = max(CASH_FLOW_TOLERANCE_FRAC * scale, ABS_TOLERANCE_BASE_UNITS)
    if abs(diff) > tolerance:
        warnings.append(
            f"cash_flow_identity failed: (CFO+CFI+CFF+FX) - (ending - beginning cash) = "
            f"{diff:,.0f} exceeds tolerance {tolerance:,.0f}"
        )
        return diff, False, warnings
    return diff, True, warnings


def _unit_scale_warnings(statement: CanonicalStatement) -> list[str]:
    """Flag statements whose magnitudes look inconsistent with their declared unit_scale."""
    warnings: list[str] = []
    magnitudes = [
        abs(getattr(statement, f))
        for f in ("revenue", "total_assets", "operating_cash_flow")
        if getattr(statement, f) is not None
    ]
    if not magnitudes:
        return warnings
    largest = max(magnitudes)

    # Values are supposed to be normalized to base units. A company with total
    # assets below $1M or above $10T is almost certainly mis-scaled.
    if statement.unit_scale == UnitScale.UNITS:
        if largest < 1_000_000:
            warnings.append(
                f"unit_scale anomaly: unit_scale=units but largest monetary value is {largest:,.0f}; "
                "values may still be in thousands"
            )
        elif largest > 1e13:
            warnings.append(
                f"unit_scale anomaly: unit_scale=units but largest monetary value is {largest:,.0f}; "
                "values may not have been normalized"
            )
    elif statement.unit_scale != UnitScale.UNITS and largest < 1_000:
        warnings.append(
            f"unit_scale anomaly: unit_scale={statement.unit_scale.value} but values look un-scaled/normalized"
        )
    return warnings


def _sign_warnings(statement: CanonicalStatement) -> list[str]:
    warnings: list[str] = []
    s = statement
    if s.revenue is not None and s.revenue <= 0:
        warnings.append(f"revenue is non-positive ({s.revenue:,.0f})")
    if s.total_assets is not None and s.total_assets <= 0:
        warnings.append(f"total_assets is non-positive ({s.total_assets:,.0f})")
    if s.capex is not None and s.capex < 0:
        warnings.append("capex is negative; expected positive-outflow convention")
    for nonneg in ("inventory", "receivables", "cash_and_equivalents", "current_assets", "total_debt"):
        val = getattr(s, nonneg)
        if val is not None and val < 0:
            warnings.append(f"{nonneg} is negative ({val:,.0f})")
    if s.current_liabilities is not None and s.current_liabilities <= 0:
        warnings.append("current_liabilities is non-positive; liquidity ratios not meaningful")
    if s.ebitda is not None and s.ebitda <= 0:
        warnings.append("EBITDA is non-positive; net debt/EBITDA not meaningful")
    if s.net_income is not None and s.net_income <= 0:
        warnings.append("net income is non-positive; cash conversion and ROE may not be meaningful")
    if s.gross_profit is not None and s.revenue is not None and s.revenue > 0:
        gm = s.gross_profit / s.revenue
        if gm < -0.5 or gm > 1.0:
            warnings.append(f"gross margin out of plausible bounds ({gm:.1%}); possible tag mismatch")
    return warnings


def _temporal_warnings(statement: CanonicalStatement) -> list[str]:
    warnings: list[str] = []
    if statement.filed_date < statement.period_end:
        warnings.append(f"filed_date {statement.filed_date} precedes period_end {statement.period_end}")
    if statement.as_of_date < statement.filed_date:
        warnings.append(
            f"look-ahead warning: as_of_date {statement.as_of_date} precedes filed_date "
            f"{statement.filed_date}"
        )
    return warnings


def _fcf_consistency_warning(statement: CanonicalStatement) -> tuple[bool | None, list[str]]:
    """If FCF is supplied alongside OCF and capex, verify FCF == OCF - capex."""
    s = statement
    if s.free_cash_flow is None or s.operating_cash_flow is None or s.capex is None:
        return None, []
    expected = s.operating_cash_flow - s.capex
    tolerance = max(0.005 * max(abs(s.operating_cash_flow), 1.0), ABS_TOLERANCE_BASE_UNITS)
    if abs(s.free_cash_flow - expected) > tolerance:
        return False, [
            f"free_cash_flow inconsistent with OCF - capex: reported {s.free_cash_flow:,.0f}, "
            f"expected {expected:,.0f}"
        ]
    return True, []


def detect_restatement(current: CanonicalStatement, prior: CanonicalStatement) -> list[str]:
    """Warn when two statements describe the same period with materially different values."""
    if current.period_end != prior.period_end:
        return []
    changed: list[str] = []
    for field in MONETARY_FIELDS:
        a = getattr(current, field)
        b = getattr(prior, field)
        if a is None or b is None:
            continue
        scale = max(abs(a), abs(b), 1.0)
        if abs(a - b) > 0.001 * scale:
            changed.append(field)
    if not changed:
        return []
    return [f"restated period {current.period_end}: values differ between filings for {', '.join(changed)}"]


def audit_statement(
    statement: CanonicalStatement,
    prior: CanonicalStatement | None = None,
) -> AuditReport:
    """Run identity checks, FCF consistency, sign, unit-scale, and temporal checks."""
    passed: list[str] = []
    warnings: list[str] = []

    bs_diff, bs_ok, bs_warn = check_balance_sheet_identity(statement)
    warnings.extend(bs_warn)
    if bs_ok:
        passed.append("balance_sheet_identity")

    cf_diff, cf_ok, cf_warn = check_cash_flow_identity(statement)
    warnings.extend(cf_warn)
    if cf_ok:
        passed.append("cash_flow_identity")

    fcf_ok, fcf_warn = _fcf_consistency_warning(statement)
    warnings.extend(fcf_warn)
    if fcf_ok is True:
        passed.append("free_cash_flow_consistency")

    unit_warn = _unit_scale_warnings(statement)
    if not unit_warn:
        passed.append("unit_scale_plausible")
    warnings.extend(unit_warn)

    sign_warn = _sign_warnings(statement)
    if not sign_warn:
        passed.append("sign_sanity")
    warnings.extend(sign_warn)

    time_warn = _temporal_warnings(statement)
    if not time_warn:
        passed.append("temporal_sanity")
    warnings.extend(time_warn)

    if prior is not None:
        restated = detect_restatement(statement, prior)
        if restated:
            warnings.extend(restated)
        else:
            passed.append("no_restatement_conflict")

    return AuditReport(
        balance_sheet_diff=bs_diff,
        cash_flow_diff=cf_diff,
        passed_checks=passed,
        warnings=warnings,
    )
