"""Unit tests for deterministic ratios and accounting identity checks."""

from __future__ import annotations

from datetime import date

import pytest

from copilot.engines.ratios_and_checks import (
    audit_statement,
    check_balance_sheet_identity,
    check_cash_flow_identity,
    compute_ratios,
    consolidated_equity,
    detect_restatement,
    normalize_statement,
    normalize_values,
)
from copilot.schemas.financials import (
    AuditReport,
    CanonicalStatement,
    FiscalPeriod,
    MarketCode,
    UnitScale,
)


def make_statement(**overrides) -> CanonicalStatement:
    """A clean, internally consistent FY2024 statement (all values in USD units)."""
    base: dict = dict(
        ticker="TEST",
        cik="0000000001",
        market=MarketCode.US,
        unit_scale=UnitScale.UNITS,
        period_end=date(2024, 12, 31),
        period_start=date(2024, 1, 1),
        fiscal_period=FiscalPeriod.FY,
        as_of_date=date(2025, 2, 15),
        filed_date=date(2025, 2, 10),
        accession_no="0000000001-25-000001",
        form_type="10-K",
        revenue=100_000_000.0,
        gross_profit=45_000_000.0,
        operating_income=20_000_000.0,
        ebitda=25_000_000.0,
        net_income=15_000_000.0,
        operating_cash_flow=22_000_000.0,
        capex=5_000_000.0,
        free_cash_flow=17_000_000.0,
        investing_cash_flow=-6_000_000.0,
        financing_cash_flow=-10_000_000.0,
        fx_effect_on_cash=-100_000.0,
        cash_begin_of_period=30_000_000.0,
        cash_end_of_period=35_900_000.0,
        total_assets=200_000_000.0,
        current_assets=80_000_000.0,
        cash_and_equivalents=35_900_000.0,
        inventory=10_000_000.0,
        receivables=12_000_000.0,
        total_liabilities=120_000_000.0,
        current_liabilities=40_000_000.0,
        total_debt=50_000_000.0,
        total_equity=75_000_000.0,
        noncontrolling_interest=3_000_000.0,
        temporary_equity=2_000_000.0,
    )
    base.update(overrides)
    return CanonicalStatement(**base)


def make_prior(**overrides) -> CanonicalStatement:
    """Prior-year comparative used for average-equity ROE and restatement checks."""
    base: dict = dict(
        period_end=date(2023, 12, 31),
        period_start=date(2023, 1, 1),
        filed_date=date(2024, 2, 12),
        as_of_date=date(2024, 2, 20),
        revenue=90_000_000.0,
        net_income=12_000_000.0,
        total_assets=185_000_000.0,
        total_liabilities=115_000_000.0,
        total_equity=66_000_000.0,
        noncontrolling_interest=2_000_000.0,
        temporary_equity=2_000_000.0,
    )
    base.update(overrides)
    return make_statement(**base)


# ---------------------------------------------------------------------------
# Balance sheet identity
# ---------------------------------------------------------------------------
def test_clean_statement_passes_all_identities():
    report = audit_statement(make_statement())
    assert isinstance(report, AuditReport)
    assert report.balance_sheet_diff == pytest.approx(0.0)
    assert report.cash_flow_diff == pytest.approx(0.0)
    assert "balance_sheet_identity" in report.passed_checks
    assert "cash_flow_identity" in report.passed_checks
    assert "free_cash_flow_consistency" in report.passed_checks
    assert report.identities_passed
    assert report.warnings == []


def test_balance_sheet_mismatch_is_flagged():
    s = make_statement(total_assets=215_000_000.0)
    diff, ok, warnings = check_balance_sheet_identity(s)
    assert diff == pytest.approx(15_000_000.0)
    assert ok is False
    assert any("balance_sheet_identity failed" in w for w in warnings)
    report = audit_statement(s)
    assert "balance_sheet_identity" not in report.passed_checks


def test_balance_sheet_tolerance_allows_small_rounding():
    # 0.5% of assets is inside the 1% tolerance.
    s = make_statement(total_assets=201_000_000.0)
    diff, ok, warnings = check_balance_sheet_identity(s)
    assert diff == pytest.approx(1_000_000.0)
    assert ok is True
    assert warnings == []


def test_nci_and_temporary_equity_are_required_for_identity():
    # Dropping NCI and temporary equity must break A = L + E.
    s = make_statement(noncontrolling_interest=0.0, temporary_equity=0.0)
    diff, ok, _ = check_balance_sheet_identity(s)
    assert diff == pytest.approx(5_000_000.0)
    assert ok is False

    # Omitting them (None) is treated as zero, same failure.
    s_none = make_statement(noncontrolling_interest=None, temporary_equity=None)
    diff_none, ok_none, _ = check_balance_sheet_identity(s_none)
    assert diff_none == pytest.approx(5_000_000.0)
    assert ok_none is False


def test_missing_fields_skip_identity_with_warning():
    s = make_statement(total_liabilities=None)
    report = audit_statement(s)
    assert report.balance_sheet_diff is None
    assert "balance_sheet_identity" not in report.passed_checks
    assert any("balance_sheet_identity skipped: missing total_liabilities" in w for w in report.warnings)
    # The other identity is unaffected.
    assert "cash_flow_identity" in report.passed_checks


# ---------------------------------------------------------------------------
# Cash flow identity (CFO + CFI + CFF + FX == change in cash)
# ---------------------------------------------------------------------------
def test_cash_flow_identity_failure_is_flagged():
    s = make_statement(cash_end_of_period=40_900_000.0)
    diff, ok, warnings = check_cash_flow_identity(s)
    assert diff == pytest.approx(-5_000_000.0)
    assert ok is False
    assert any("cash_flow_identity failed" in w for w in warnings)
    report = audit_statement(s)
    assert "cash_flow_identity" not in report.passed_checks
    assert report.cash_flow_diff == pytest.approx(-5_000_000.0)


def test_cash_flow_identity_missing_fx_defaults_to_zero():
    # Without the FX effect, net flows are 6.0M vs delta cash 5.9M: 0.1M diff is
    # within 1% of ending cash, so the identity still passes.
    s = make_statement(fx_effect_on_cash=None)
    diff, ok, warnings = check_cash_flow_identity(s)
    assert diff == pytest.approx(100_000.0)
    assert ok is True
    assert warnings == []


def test_cash_flow_identity_skipped_when_fields_missing():
    s = make_statement(investing_cash_flow=None)
    diff, ok, warnings = check_cash_flow_identity(s)
    assert diff is None and ok is False
    assert any("cash_flow_identity skipped" in w for w in warnings)


def test_free_cash_flow_must_equal_ocf_minus_capex():
    s = make_statement(free_cash_flow=12_000_000.0)
    report = audit_statement(s)
    assert "free_cash_flow_consistency" not in report.passed_checks
    assert any("free_cash_flow inconsistent" in w for w in report.warnings)
    assert "balance_sheet_identity" in report.passed_checks


# ---------------------------------------------------------------------------
# Unit normalization & anomalies
# ---------------------------------------------------------------------------
def test_normalize_values_and_statement_scale_to_base_units():
    assert normalize_values({"revenue": 1.5, "inventory": None}, UnitScale.BILLIONS) == {
        "revenue": 1_500_000_000.0,
        "inventory": None,
    }
    assert normalize_values({"revenue": 2.0}, UnitScale.UNITS)["revenue"] == 2.0

    # Same economic statement expressed in millions, then normalized.
    millions = make_statement(
        unit_scale=UnitScale.MILLIONS,
        revenue=100.0,
        gross_profit=45.0,
        operating_income=20.0,
        ebitda=25.0,
        net_income=15.0,
        operating_cash_flow=22.0,
        capex=5.0,
        free_cash_flow=17.0,
        investing_cash_flow=-6.0,
        financing_cash_flow=-10.0,
        fx_effect_on_cash=-0.1,
        cash_begin_of_period=30.0,
        cash_end_of_period=35.9,
        total_assets=200.0,
        current_assets=80.0,
        cash_and_equivalents=35.9,
        inventory=10.0,
        receivables=12.0,
        total_liabilities=120.0,
        current_liabilities=40.0,
        total_debt=50.0,
        total_equity=75.0,
        noncontrolling_interest=3.0,
        temporary_equity=2.0,
    )
    normalized = normalize_statement(millions)
    assert normalized.unit_scale == UnitScale.UNITS
    assert normalized.revenue == pytest.approx(100_000_000.0)
    assert normalized.total_assets == pytest.approx(200_000_000.0)
    assert normalized.fx_effect_on_cash == pytest.approx(-100_000.0)
    report = audit_statement(normalized)
    assert report.identities_passed
    assert report.warnings == []

    # Normalizing again is a no-op (idempotent for UNITS).
    assert normalize_statement(normalized).revenue == pytest.approx(100_000_000.0)


def test_unit_scale_anomaly_small_magnitudes_in_units():
    # Every monetary value is in thousands (largest = 200,000) but declared as base units.
    from copilot.schemas.financials import MONETARY_FIELDS

    raw = make_statement().model_dump()
    for field in MONETARY_FIELDS:
        if raw[field] is not None:
            raw[field] = raw[field] / 1_000.0
    raw["unit_scale"] = UnitScale.UNITS
    s = CanonicalStatement.model_validate(raw)
    report = audit_statement(s)
    assert "unit_scale_plausible" not in report.passed_checks
    assert any("unit_scale anomaly" in w and "may still be in thousands" in w for w in report.warnings)
    # The identities themselves still hold after the uniform mis-scaling.
    assert report.balance_sheet_diff == pytest.approx(0.0)
    assert "balance_sheet_identity" in report.passed_checks


def test_unit_scale_anomaly_and_clean_scaled_statement():
    # Raw values declared in thousands are fine before normalization.
    s = make_statement(unit_scale=UnitScale.THOUSANDS, revenue=100_000.0)
    report = audit_statement(s)
    assert "unit_scale_plausible" in report.passed_checks


# ---------------------------------------------------------------------------
# Sign sanity, temporal sanity, restatements
# ---------------------------------------------------------------------------
def test_sign_and_margin_warnings():
    s = make_statement(revenue=-100.0, capex=-5_000_000.0)
    report = audit_statement(s)
    assert "sign_sanity" not in report.passed_checks
    assert any("revenue is non-positive" in w for w in report.warnings)
    assert any("capex is negative" in w for w in report.warnings)


def test_implausible_gross_margin_warns():
    s = make_statement(gross_profit=130_000_000.0)
    report = audit_statement(s)
    assert any("gross margin out of plausible bounds" in w for w in report.warnings)


def test_lookahead_warning_when_as_of_precedes_filing():
    s = make_statement(as_of_date=date(2025, 2, 1), filed_date=date(2025, 2, 10))
    report = audit_statement(s)
    assert "temporal_sanity" not in report.passed_checks
    assert any("look-ahead warning" in w for w in report.warnings)


def test_filed_date_before_period_end_warns():
    s = make_statement(filed_date=date(2024, 12, 1))
    report = audit_statement(s)
    assert any("precedes period_end" in w for w in report.warnings)


def test_restatement_detection_same_period_only():
    current = make_statement()
    restated = make_prior(revenue=88_000_000.0, period_end=date(2024, 12, 31))  # same period as current
    warnings = detect_restatement(current, restated)
    assert len(warnings) == 1
    assert "restated period 2024-12-31" in warnings[0]
    assert "revenue" in warnings[0]

    report = audit_statement(current, prior=restated)
    assert "no_restatement_conflict" not in report.passed_checks
    assert any("restated period" in w for w in report.warnings)

    # Identical values for the same period → no restatement warning.
    same = make_statement()
    assert detect_restatement(current, same) == []

    # Different period (normal prior-year comparative) → never a restatement.
    assert detect_restatement(current, make_prior()) == []


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------
def test_ratios_clean_statement():
    ratios = compute_ratios(make_statement())
    assert ratios.current_ratio == pytest.approx(80 / 40)
    assert ratios.quick_ratio == pytest.approx((80 - 10) / 40)
    assert ratios.net_debt == pytest.approx(50_000_000.0 - 35_900_000.0)
    assert ratios.debt_to_equity == pytest.approx(50_000_000.0 / 80_000_000.0)
    assert ratios.net_debt_to_ebitda == pytest.approx(14_100_000.0 / 25_000_000.0)
    assert ratios.gross_margin == pytest.approx(0.45)
    assert ratios.operating_margin == pytest.approx(0.20)
    assert ratios.net_margin == pytest.approx(0.15)
    # No prior → period-end consolidated equity (75 + 3 + 2 = 80).
    assert ratios.roe == pytest.approx(15_000_000.0 / 80_000_000.0)
    assert ratios.cash_conversion == pytest.approx(22_000_000.0 / 15_000_000.0)


def test_roe_uses_average_equity_when_prior_provided():
    prior = make_prior()  # consolidated equity 66 + 2 + 2 = 70
    ratios = compute_ratios(make_statement(), prior=prior)
    avg_equity = (70_000_000.0 + 80_000_000.0) / 2.0
    assert ratios.roe == pytest.approx(15_000_000.0 / avg_equity)
    assert consolidated_equity(prior) == pytest.approx(70_000_000.0)


def test_ratio_edge_cases_return_none_not_errors():
    s = make_statement(
        current_liabilities=0.0,
        net_income=-5_000_000.0,
        ebitda=-1_000_000.0,
        inventory=None,
        cash_and_equivalents=None,
    )
    ratios = compute_ratios(s)
    assert ratios.current_ratio is None
    assert ratios.quick_ratio is None  # current liabilities is 0
    assert ratios.cash_conversion is None  # negative net income
    assert ratios.net_debt_to_ebitda is None  # non-positive EBITDA
    assert ratios.net_debt == pytest.approx(50_000_000.0)  # cash treated as 0

    # Inventory missing → quick ratio approximated as current ratio (inventory=0).
    s2 = make_statement(inventory=None)
    r2 = compute_ratios(s2)
    assert r2.quick_ratio == pytest.approx(80 / 40)
