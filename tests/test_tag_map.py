"""Unit tests for XBRL tag mapping, point-in-time selection, restatements and composites."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from copilot.engines.ratios_and_checks import audit_statement, detect_restatement
from copilot.ingest import tag_map as tm

AS_OF = date(2025, 7, 1)
FY_END = date(2024, 12, 31)
FY_START = date(2024, 1, 1)
FY_PRIOR_END = date(2023, 12, 31)
FY_PRIOR_START = date(2023, 1, 1)


# ---------------------------------------------------------------------------
# Synthetic companyfacts helpers
# ---------------------------------------------------------------------------
def instant(val: float, end: date, filed: date, form: str = "10-K", accn: str = "acc-1") -> dict[str, Any]:
    return {"val": val, "end": end.isoformat(), "filed": filed.isoformat(), "form": form, "accn": accn}


def duration(
    val: float,
    start: date,
    end: date,
    filed: date,
    form: str = "10-K",
    accn: str = "acc-1",
) -> dict[str, Any]:
    return {
        "val": val,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "filed": filed.isoformat(),
        "form": form,
        "accn": accn,
    }


def make_facts(tag_entries: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        "cik": 1,
        "entityName": "TEST CORP",
        "facts": {"us-gaap": {t: {"units": {"USD": e}} for t, e in tag_entries.items()}},
    }


def full_fy_facts(
    filed: date = date(2025, 2, 15), *, revenue: float = 100.0, accn: str = "0000000001-25-000001"
) -> dict[str, Any]:
    """A minimal internally consistent FY2024 annual fact set (all USD, consistent values)."""
    return make_facts(
        {
            # income statement
            "Revenues": [duration(revenue, FY_START, FY_END, filed, accn=accn)],
            "GrossProfit": [duration(45.0, FY_START, FY_END, filed, accn=accn)],
            "OperatingIncomeLoss": [duration(20.0, FY_START, FY_END, filed, accn=accn)],
            "NetIncomeLoss": [duration(15.0, FY_START, FY_END, filed, accn=accn)],
            "DepreciationDepletionAndAmortization": [duration(5.0, FY_START, FY_END, filed, accn=accn)],
            # cash flow
            "NetCashProvidedByUsedInOperatingActivities": [
                duration(22.0, FY_START, FY_END, filed, accn=accn)
            ],
            "NetCashProvidedByUsedInInvestingActivities": [
                duration(-6.0, FY_START, FY_END, filed, accn=accn)
            ],
            "NetCashProvidedByUsedInFinancingActivities": [
                duration(-10.0, FY_START, FY_END, filed, accn=accn)
            ],
            "EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents": [
                duration(-0.1, FY_START, FY_END, filed, accn=accn)
            ],
            "PaymentsToAcquirePropertyPlantAndEquipment": [duration(5.0, FY_START, FY_END, filed, accn=accn)],
            # balance sheet
            "Assets": [instant(200.0, FY_END, filed, accn=accn)],
            "AssetsCurrent": [instant(80.0, FY_END, filed, accn=accn)],
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents": [
                instant(35.9, FY_END, filed, accn=accn),
                instant(30.0, FY_PRIOR_END, filed, accn=accn),
            ],
            "InventoryNet": [instant(10.0, FY_END, filed, accn=accn)],
            "AccountsReceivableNetCurrent": [instant(12.0, FY_END, filed, accn=accn)],
            "Liabilities": [instant(120.0, FY_END, filed, accn=accn)],
            "LiabilitiesCurrent": [instant(40.0, FY_END, filed, accn=accn)],
            "StockholdersEquity": [instant(75.0, FY_END, filed, accn=accn)],
            "MinorityInterest": [instant(3.0, FY_END, filed, accn=accn)],
            "TemporaryEquityCarryingAmountAttributableToParent": [instant(2.0, FY_END, filed, accn=accn)],
            "LongTermDebt": [instant(50.0, FY_END, filed, accn=accn)],
        }
    )


# ---------------------------------------------------------------------------
# Tag preference & filtering
# ---------------------------------------------------------------------------
def test_prefers_first_available_tag_in_preference_order() -> None:
    facts = make_facts(
        {
            "Revenues": [duration(100.0, FY_START, FY_END, date(2025, 2, 15))],
            "RevenueFromContractWithCustomerExcludingAssessedTax": [
                duration(90.0, FY_START, FY_END, date(2025, 2, 15))
            ],
            "SalesRevenueNet": [duration(80.0, FY_START, FY_END, date(2025, 2, 15))],
        }
    )
    val, tag, _ = tm.select_value(facts, "revenue", FY_END, AS_OF)
    assert val == 90.0 and tag == "RevenueFromContractWithCustomerExcludingAssessedTax"

    # Remove the preferred tag -> falls back to Revenues, not SalesRevenueNet.
    del facts["facts"]["us-gaap"]["RevenueFromContractWithCustomerExcludingAssessedTax"]
    val, tag, _ = tm.select_value(facts, "revenue", FY_END, AS_OF)
    assert val == 100.0 and tag == "Revenues"


def test_unmatched_fields_stay_none() -> None:
    facts = make_facts({"Revenues": [duration(100.0, FY_START, FY_END, date(2025, 2, 15))]})
    val, tag, entry = tm.select_value(facts, "gross_profit", FY_END, AS_OF)
    assert val is None and tag is None and entry is None


def test_duration_facts_must_be_annual() -> None:
    facts = make_facts(
        {
            # quarterly duration (90 days) must be ignored
            "Revenues": [
                duration(25.0, date(2024, 10, 1), FY_END, date(2025, 2, 15)),
                duration(100.0, FY_START, FY_END, date(2025, 2, 15)),
            ]
        }
    )
    val, _, entry = tm.select_value(facts, "revenue", FY_END, AS_OF)
    assert val == 100.0
    assert entry is not None and entry["start"] == FY_START.isoformat()

    # Only a quarterly duration exists -> treated as missing, never guessed.
    facts_q = make_facts({"Revenues": [duration(25.0, date(2024, 10, 1), FY_END, date(2025, 2, 15))]})
    val, tag, _ = tm.select_value(facts_q, "revenue", FY_END, AS_OF)
    assert val is None and tag is None


def test_fiscal_year_52_53_week_durations_are_accepted() -> None:
    end = date(2024, 2, 3)
    start_52 = date(2023, 2, 5)  # 363 days
    start_53 = date(2023, 1, 29)  # 370 days
    facts = make_facts(
        {
            "Revenues": [
                duration(11.0, start_53, end, date(2024, 3, 1)),
                duration(10.0, start_52, end, date(2024, 3, 1)),
            ]
        }
    )
    assert tm.is_annual(facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"][0])
    assert tm.is_annual(facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"][1])
    assert tm.is_annual({"start": "2023-01-01", "end": "2024-12-31"}) is False


def test_instant_facts_ignore_duration_entries_and_only_use_10k() -> None:
    facts = make_facts(
        {
            "Assets": [
                # anomalous entry with a start date -> not an instant fact
                duration(999.0, FY_START, FY_END, date(2025, 2, 15)),
                instant(200.0, FY_END, date(2025, 2, 15), form="10-K", accn="k"),
                instant(210.0, FY_END, date(2025, 5, 1), form="10-Q", accn="q"),
            ]
        }
    )
    val, tag, entry = tm.select_value(facts, "total_assets", FY_END, AS_OF)
    assert val == 200.0 and tag == "Assets"
    assert entry is not None and entry["form"] == "10-K"


# ---------------------------------------------------------------------------
# Point-in-time & restatements
# ---------------------------------------------------------------------------
def test_point_in_time_excludes_facts_filed_after_as_of() -> None:
    facts = full_fy_facts(filed=date(2025, 2, 15))
    # Before the 10-K was filed: no annual facts at all -> explicit error, no look-ahead.
    with pytest.raises(tm.DataUnavailableError):
        tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 2, 1))

    # On the filing date the facts are available.
    st = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 2, 15))
    assert st.period_end == FY_END
    assert st.filed_date == date(2025, 2, 15)
    assert st.accession_no == "0000000001-25-000001"
    assert st.form_type == "10-K"


def test_as_of_before_new_filing_falls_back_to_prior_year() -> None:
    facts = full_fy_facts(filed=date(2025, 2, 15))
    prior_filed = date(2024, 2, 14)
    facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        duration(90.0, FY_PRIOR_START, FY_PRIOR_END, prior_filed, accn="0000000001-24-000001")
    )
    facts["facts"]["us-gaap"]["Assets"]["units"]["USD"].append(
        instant(180.0, FY_PRIOR_END, prior_filed, accn="0000000001-24-000001")
    )
    facts["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        duration(12.0, FY_PRIOR_START, FY_PRIOR_END, prior_filed, accn="0000000001-24-000001")
    )
    facts["facts"]["us-gaap"]["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"].append(
        duration(18.0, FY_PRIOR_START, FY_PRIOR_END, prior_filed, accn="0000000001-24-000001")
    )

    st = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 2, 1))
    assert st.period_end == FY_PRIOR_END
    assert st.revenue == 90.0
    assert st.filed_date == prior_filed
    assert st.as_of_date == date(2025, 2, 1)
    assert tm.annual_period_ends(facts, date(2025, 2, 1)) == [FY_PRIOR_END]
    assert tm.annual_period_ends(facts, date(2025, 3, 1)) == [FY_END, FY_PRIOR_END]


def test_latest_filed_restatement_wins_only_after_its_filing_date() -> None:
    original_filed = date(2025, 2, 15)
    amended_filed = date(2025, 6, 1)
    facts = full_fy_facts(filed=original_filed, revenue=100.0, accn="0000000001-25-000001")
    # 10-K/A restates revenue of the same period (90 instead of 100).
    facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        duration(90.0, FY_START, FY_END, amended_filed, form="10-K/A", accn="0000000001-25-000099")
    )

    before = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 3, 1))
    after = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 7, 1))
    assert before.revenue == 100.0 and before.accession_no == "0000000001-25-000001"
    assert after.revenue == 90.0 and after.accession_no == "0000000001-25-000099"
    assert after.form_type == "10-K/A"

    # A later filing that changes the same period is flagged as a restatement.
    warnings = detect_restatement(after, before)
    assert any("restated period" in w and "revenue" in w for w in warnings)


def test_restatement_conflict_warning_via_audit_deterministic() -> None:
    facts = full_fy_facts(filed=date(2025, 2, 15), revenue=100.0)
    facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        duration(100.0, FY_START, FY_END, date(2025, 6, 1), form="10-K/A", accn="amended")
    )
    # Same period, different values (amended gross profit) -> detect_restatement warns.
    facts["facts"]["us-gaap"]["GrossProfit"]["units"]["USD"].append(
        duration(40.0, FY_START, FY_END, date(2025, 6, 1), form="10-K/A", accn="amended")
    )
    before = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 3, 1))
    after = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 7, 1))
    assert detect_restatement(after, after) == []
    audit = audit_statement(after, prior=before)
    assert "no_restatement_conflict" not in audit.passed_checks
    assert any("restated" in w for w in audit.warnings)


# ---------------------------------------------------------------------------
# Composite fields
# ---------------------------------------------------------------------------
def test_debt_composition_uses_total_tag_first_and_sums_short_term() -> None:
    facts = make_facts(
        {
            "LongTermDebt": [instant(50.0, FY_END, date(2025, 2, 15))],
            "ShortTermBorrowings": [instant(5.0, FY_END, date(2025, 2, 15))],
            "LongTermDebtNoncurrent": [instant(45.0, FY_END, date(2025, 2, 15))],
        }
    )
    val, _, _ = tm._select_debt(facts, FY_END, AS_OF)
    assert val == 55.0


def test_debt_composition_sums_noncurrent_current_and_short_term() -> None:
    facts = make_facts(
        {
            "LongTermDebtNoncurrent": [instant(40.0, FY_END, date(2025, 2, 15))],
            "LongTermDebtCurrent": [instant(8.0, FY_END, date(2025, 2, 15))],
            "ShortTermBorrowings": [instant(2.0, FY_END, date(2025, 2, 15))],
        }
    )
    val, tags, _ = tm._select_debt(facts, FY_END, AS_OF)
    assert val == 50.0
    assert (
        "LongTermDebtNoncurrent" in tags and "LongTermDebtCurrent" in tags and "ShortTermBorrowings" in tags
    )


def test_debt_composition_falls_back_to_debt_current() -> None:
    facts = make_facts(
        {
            "LongTermDebtNoncurrent": [instant(40.0, FY_END, date(2025, 2, 15))],
            "LongTermDebtCurrent": [instant(999.0, FY_END, date(2025, 2, 15), form="10-Q")],  # ignored (10-Q)
            "DebtCurrent": [instant(6.0, FY_END, date(2025, 2, 15))],
        }
    )
    val, tags, _ = tm._select_debt(facts, FY_END, AS_OF)
    assert val == 46.0
    assert "DebtCurrent" in tags and "LongTermDebtCurrent" not in tags


def test_debt_missing_when_no_debt_tags() -> None:
    facts = make_facts({"Assets": [instant(100.0, FY_END, date(2025, 2, 15))]})
    val, tags, _ = tm._select_debt(facts, FY_END, AS_OF)
    assert val is None and tags == []


def test_da_components_summed_when_no_combined_tag() -> None:
    facts = make_facts(
        {
            "Depreciation": [duration(5.0, FY_START, FY_END, date(2025, 2, 15))],
            "AmortizationOfIntangibleAssets": [duration(2.0, FY_START, FY_END, date(2025, 2, 15))],
        }
    )
    val, tag, entries = tm._select_depreciation_amortization(facts, FY_END, AS_OF)
    assert val == 7.0
    assert tag == "Depreciation+AmortizationOfIntangibleAssets"
    assert len(entries) == 2


def test_da_combined_tag_preferred_over_components() -> None:
    facts = make_facts(
        {
            "DepreciationDepletionAndAmortization": [duration(9.0, FY_START, FY_END, date(2025, 2, 15))],
            "Depreciation": [duration(5.0, FY_START, FY_END, date(2025, 2, 15))],
        }
    )
    val, tag, _ = tm._select_depreciation_amortization(facts, FY_END, AS_OF)
    assert val == 9.0 and tag == "DepreciationDepletionAndAmortization"


def test_equity_including_nci_minus_noncontrolling_interest() -> None:
    facts = make_facts(
        {
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": [
                instant(100.0, FY_END, date(2025, 2, 15))
            ],
            "MinorityInterest": [instant(4.0, FY_END, date(2025, 2, 15))],
        }
    )
    val, tag, _ = tm._select_equity_including_nci(facts, FY_END, AS_OF)
    assert val == 96.0
    assert tag == "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest-MinorityInterest"


def test_10q_comparative_fallback_is_point_in_time_and_labelled() -> None:
    filed_10k = date(2025, 2, 15)
    filed_10q = date(2025, 5, 5)
    facts = full_fy_facts(filed=filed_10k)
    # The 10-K did not tag StockholdersEquity; a later 10-Q carries the same FY-end balance.
    del facts["facts"]["us-gaap"]["StockholdersEquity"]
    facts["facts"]["us-gaap"]["StockholdersEquity"] = {
        "units": {"USD": [instant(75.0, FY_END, filed_10q, form="10-Q", accn="0000000001-25-000002")]}
    }

    # Before the 10-Q was filed the field is unavailable; liabilities identity warning follows.
    early = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 3, 1))
    assert early.total_equity is None
    assert "total_equity" not in early.raw_tags
    assert early.form_type == "10-K"

    # After the 10-Q filing the comparative value is used, labelled @10-Q, provenance stays 10-K.
    late = tm.build_statement(facts, ticker="TEST", cik="1", as_of=date(2025, 6, 1))
    assert late.total_equity == 75.0
    assert late.raw_tags["total_equity"] == "StockholdersEquity@10-Q"
    assert late.form_type == "10-K"
    assert late.accession_no == "0000000001-25-000001"
    assert late.filed_date == filed_10k


def test_total_liabilities_derived_only_when_liabilities_tag_missing() -> None:
    facts = full_fy_facts(filed=date(2025, 2, 15))
    del facts["facts"]["us-gaap"]["Liabilities"]
    st = tm.build_statement(facts, ticker="TEST", cik="1", as_of=AS_OF)
    assert st.total_liabilities == pytest.approx(200.0 - 75.0 - 3.0 - 2.0)
    assert st.raw_tags["total_liabilities"].startswith("derived:")
    # Identity still holds because the derivation is definitional.
    audit = audit_statement(st)
    assert audit.identities_passed

    # When the reported tag exists it is used verbatim (even if it differs from the derivation).
    facts2 = full_fy_facts(filed=date(2025, 2, 15))
    facts2["facts"]["us-gaap"]["Liabilities"]["units"]["USD"][0]["val"] = 121.0
    st2 = tm.build_statement(facts2, ticker="TEST", cik="1", as_of=AS_OF)
    assert st2.total_liabilities == 121.0
    assert st2.raw_tags["total_liabilities"] == "Liabilities"


def test_derived_ebitda_and_free_cash_flow() -> None:
    facts = full_fy_facts(filed=date(2025, 2, 15))
    st = tm.build_statement(facts, ticker="TEST", cik="1", as_of=AS_OF)
    assert st.ebitda == 25.0  # operating income 20 + D&A 5
    assert st.free_cash_flow == 17.0  # OCF 22 - capex 5
    assert st.raw_tags["ebitda"] == "derived:operating_income+depreciation_and_amortization"
    assert st.raw_tags["free_cash_flow"] == "derived:operating_cash_flow-capex"

    # Without D&A, EBITDA is not guessed.
    del facts["facts"]["us-gaap"]["DepreciationDepletionAndAmortization"]
    st2 = tm.build_statement(facts, ticker="TEST", cik="1", as_of=AS_OF)
    assert st2.ebitda is None


def test_build_statement_full_fixture_passes_identities_and_prior() -> None:
    facts = full_fy_facts(filed=date(2025, 2, 15))
    st = tm.build_statement(facts, ticker="test", cik="1", as_of=AS_OF)
    assert st.ticker == "TEST"
    assert st.cik == "0000000001"
    assert st.cash_begin_of_period == 30.0 and st.cash_end_of_period == 35.9
    assert st.cash_begin_of_period is not None
    assert st.filed_date == date(2025, 2, 15)
    audit = audit_statement(st)
    assert audit.identities_passed
    assert audit.balance_sheet_diff == 0.0
    assert audit.cash_flow_diff == pytest.approx(0.0)

    # Prior statement builder returns None when no earlier annual period exists.
    assert tm.build_prior_statement(facts, st, AS_OF) is None


def test_cash_begin_searches_prior_year_end_within_lookback() -> None:
    filed = date(2025, 2, 15)
    facts = full_fy_facts(filed=filed)
    # Add an old prior value outside the 450-day lookback and a nearer one inside it.
    entries = facts["facts"]["us-gaap"]["CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"][
        "units"
    ]["USD"]
    entries.append(instant(11.0, date(2022, 12, 31), filed))  # > 450 days before FY_END -> ignored
    val, entry = tm._select_prior_cash(
        facts, "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", FY_END, AS_OF
    )
    assert val == 30.0 and entry is not None and entry["end"] == FY_PRIOR_END.isoformat()
    _ = timedelta  # keep import used for readers extending the window tests
