"""Map SEC XBRL us-gaap tags to canonical statement fields, point-in-time.

All facts come from the EDGAR ``companyfacts`` payload. The rules are:

* Only facts reported in annual filings (``form`` starts with ``10-K``) are used.
* Duration facts (income statement, cash flow) must cover a ~1-year window
  (340–400 days, covering 52/53-week fiscal years) ending on ``period_end``.
* Instant facts (balance sheet) must have ``end == period_end``.
* Point-in-time: facts with ``filed > as_of`` are ignored. When the same field
  and period appear in several filings (e.g. a 10-K/A restatement), the latest
  ``filed`` date on or before ``as_of`` wins.
* Each canonical field maps to an ordered list of preferred tags; the first tag
  that has a value for the period is used and recorded in
  ``CanonicalStatement.raw_tags``. Missing fields stay ``None`` (never guessed).
* Values in companyfacts are already in USD base units, so the canonical
  statement is produced with ``unit_scale=UNITS``.

Derived fields
--------------
* ``depreciation_and_amortization``: preferred D&A tags from the cash flow statement.
* ``ebitda`` = ``operating_income + depreciation_and_amortization``.
* ``free_cash_flow`` = ``operating_cash_flow - capex`` (capex positive outflow).
* ``cash_begin_of_period`` = the same cash tag's latest instant value at a prior
  fiscal year end within 450 days before ``period_end``.
* ``total_debt`` = long-term debt total + short-term borrowings, composed from
  ``LongTermDebt`` (or ``LongTermDebtNoncurrent + LongTermDebtCurrent`` or
  ``LongTermDebtNoncurrent + DebtCurrent``) + ``ShortTermBorrowings``.
"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from typing import Any

from copilot.schemas.financials import (
    CanonicalStatement,
    CurrencyCode,
    FiscalPeriod,
    MarketCode,
    UnitScale,
)

ANNUAL_MIN_DAYS = 340
ANNUAL_MAX_DAYS = 400
PRIOR_CASH_MAX_GAP_DAYS = 450

# ---------------------------------------------------------------------------
# Tag preference tables
# ---------------------------------------------------------------------------
TAG_PREFERENCES: dict[str, tuple[str, ...]] = {
    # Income statement (duration facts)
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "RevenuesNetOfInterestExpense",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ),
    "gross_profit": ("GrossProfit",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    # Cash flow statement (duration facts)
    "operating_cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "investing_cash_flow": (
        "NetCashProvidedByUsedInInvestingActivities",
        "NetCashProvidedByUsedInInvestingActivitiesContinuingOperations",
    ),
    "financing_cash_flow": (
        "NetCashProvidedByUsedInFinancingActivities",
        "NetCashProvidedByUsedInFinancingActivitiesContinuingOperations",
    ),
    "fx_effect_on_cash": (
        "EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsIncludingDisposalGroupAndDiscontinuedOperations",
        "EffectOfExchangeRateOnCashAndCashEquivalents",
        "EffectOfExchangeRateOnCashAndCashEquivalentsContinuingOperations",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireOtherPropertyPlantAndEquipment",
        "PaymentsToAcquirePropertyPlantAndEquipmentAndIntangibleAssets",
    ),
    "depreciation_and_amortization": (
        "DepreciationDepletionAndAmortization",
        "DepreciationAmortizationAndAccretionNet",
        "DepreciationAndAmortization",
    ),
    # Balance sheet (instant facts)
    "total_assets": ("Assets",),
    "current_assets": ("AssetsCurrent",),
    "cash_and_equivalents": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "Cash",
    ),
    "inventory": ("InventoryNet", "InventoryFinishedGoodsNetOfReserves"),
    "receivables": (
        "AccountsReceivableNetCurrent",
        "ReceivablesNetCurrent",
        "AccountsAndOtherReceivablesNetCurrent",
    ),
    "total_liabilities": ("Liabilities",),
    "liabilities_and_equity": ("LiabilitiesAndStockholdersEquity",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "total_equity": ("StockholdersEquity",),
    "noncontrolling_interest": ("MinorityInterest",),
    "temporary_equity": (
        "TemporaryEquityCarryingAmountAttributableToParent",
        "RedeemableNoncontrollingInterestEquityCarryingAmount",
        "TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests",
        "TemporaryEquityCarryingAmount",
    ),
}

#: Cash tags used for the cash-flow identity, in preference order (ASU 2016-18
#: total cash including restricted cash first).
CASH_FLOW_CASH_TAGS: tuple[str, ...] = (
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "CashAndCashEquivalentsAtCarryingValue",
    "Cash",
)

DEBT_LONG_TERM_TOTAL_TAGS: tuple[str, ...] = (
    "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
    "LongTermDebtAndCapitalLeaseObligations",
)
DEBT_LONG_TERM_NONCURRENT_TAGS: tuple[str, ...] = ("LongTermDebtNoncurrent",)
DEBT_LONG_TERM_CURRENT_TAGS: tuple[str, ...] = ("LongTermDebtCurrent", "DebtCurrent")
DEBT_SHORT_TERM_TAGS: tuple[str, ...] = ("ShortTermBorrowings",)

#: Tags for parent equity when the parent-only ``StockholdersEquity`` tag is absent:
#: total equity attributable to parent + NCI (NCI is subtracted afterwards).
EQUITY_INCLUDING_NCI_TAGS: tuple[str, ...] = (
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
#: Separate D&A components summed when no combined D&A tag exists (e.g. MSFT/GOOGL).
DA_COMPONENT_TAGS: tuple[str, ...] = ("Depreciation", "AmortizationOfIntangibleAssets")

INSTANT_FIELDS: frozenset[str] = frozenset(
    {
        "total_assets",
        "current_assets",
        "cash_and_equivalents",
        "inventory",
        "receivables",
        "total_liabilities",
        "liabilities_and_equity",
        "current_liabilities",
        "total_equity",
        "noncontrolling_interest",
        "temporary_equity",
    }
)
DURATION_FIELDS: frozenset[str] = frozenset(TAG_PREFERENCES) - INSTANT_FIELDS

#: Fields that are derived (never looked up directly through TAG_PREFERENCES).
DERIVED_FIELDS: frozenset[str] = frozenset({"ebitda", "free_cash_flow"})


class DataUnavailableError(RuntimeError):
    """Raised when the requested data cannot be computed from available sources."""


# ---------------------------------------------------------------------------
# Low-level fact access
# ---------------------------------------------------------------------------
def get_entries(facts: dict[str, Any], tag: str, unit: str = "USD", taxonomy: str = "us-gaap") -> list[dict]:
    """Return raw fact entries for ``tag`` (empty list if absent)."""
    node = facts.get("facts", {}).get(taxonomy, {}).get(tag)
    if not node:
        return []
    return list(node.get("units", {}).get(unit, []))


def _parse_date(value: str) -> date:
    return date.fromisoformat(value[:10])


def is_annual(entry: dict, min_days: int = ANNUAL_MIN_DAYS, max_days: int = ANNUAL_MAX_DAYS) -> bool:
    if "start" not in entry or "end" not in entry:
        return False
    days = (_parse_date(entry["end"]) - _parse_date(entry["start"])).days
    return min_days <= days <= max_days


def is_10k(entry: dict) -> bool:
    return str(entry.get("form", "")).startswith("10-K")


def tag_label(tag: str, entry: dict) -> str:
    """Raw-tag label recorded for provenance; 10-Q-sourced fallbacks get an ``@10-Q`` suffix."""
    form = str(entry.get("form", ""))
    return f"{tag}@10-Q" if form.startswith("10-Q") else tag


def _select_entry(
    entries: list[dict],
    *,
    as_of: date,
    period_end: date,
    duration: bool,
    allow_10q: bool = False,
) -> dict | None:
    """Pick the latest-filed 10-K fact for ``period_end`` with ``filed <= as_of``.

    With ``allow_10q=True`` (comparative instant facts only), 10-Q facts are
    accepted as well; they are used as a fallback when the 10-K filing itself
    did not tag an instant balance-sheet line.
    """
    best: dict | None = None
    best_key: tuple | None = None
    for e in entries:
        if "val" not in e or "end" not in e or "filed" not in e:
            continue
        if not (is_10k(e) or (allow_10q and str(e.get("form", "")).startswith("10-Q"))):
            continue
        if _parse_date(e["end"]) != period_end:
            continue
        if duration:
            if not is_annual(e):
                continue
        elif "start" in e:
            # Instant facts never have a duration; ignore anomalous entries.
            continue
        filed = _parse_date(e["filed"])
        if filed > as_of:
            continue
        key = (filed, str(e.get("accn", "")), str(e.get("val")))
        if best_key is None or key > best_key:
            best, best_key = e, key
    return best


def select_value(
    facts: dict[str, Any],
    field_name: str,
    period_end: date,
    as_of: date,
) -> tuple[float | None, str | None, dict | None]:
    """Look up one canonical field through its tag preference list.

    Pass 1: tags reported in a 10-K (or 10-K/A) at ``period_end``.
    Pass 2 (instant fields only): tags reported as comparative prior-year-end
    balances in a 10-Q filed on or before ``as_of`` (e.g. JNJ does not tag
    ``StockholdersEquity`` in its 10-K facts, but later 10-Qs carry the same
    fiscal-year-end balance).
    """
    duration = field_name in DURATION_FIELDS
    tags = TAG_PREFERENCES[field_name]
    for tag in tags:
        entry = _select_entry(get_entries(facts, tag), as_of=as_of, period_end=period_end, duration=duration)
        if entry is not None:
            return float(entry["val"]), tag, entry
    if not duration:
        for tag in tags:
            entry = _select_entry(
                get_entries(facts, tag),
                as_of=as_of,
                period_end=period_end,
                duration=False,
                allow_10q=True,
            )
            if entry is not None:
                return float(entry["val"]), tag, entry
    return None, None, None


# ---------------------------------------------------------------------------
# Composite fields
# ---------------------------------------------------------------------------
def _select_prior_cash(
    facts: dict[str, Any], tag: str, period_end: date, as_of: date
) -> tuple[float | None, dict | None]:
    """Latest instant value of ``tag`` at a fiscal year end before ``period_end``."""
    candidates: list[dict] = []
    for e in get_entries(facts, tag):
        if "val" not in e or "end" not in e or "filed" not in e or "start" in e:
            continue
        if not is_10k(e):
            continue
        if _parse_date(e["filed"]) > as_of:
            continue
        end = _parse_date(e["end"])
        if end >= period_end:
            continue
        if (period_end - end).days > PRIOR_CASH_MAX_GAP_DAYS:
            continue
        candidates.append(e)
    if not candidates:
        return None, None
    latest_end = max(_parse_date(e["end"]) for e in candidates)
    at_end = [e for e in candidates if _parse_date(e["end"]) == latest_end]
    best = max(at_end, key=lambda e: (_parse_date(e["filed"]), str(e.get("accn", ""))))
    return float(best["val"]), best


def _select_debt(
    facts: dict[str, Any], period_end: date, as_of: date
) -> tuple[float | None, list[str], list[dict]]:
    """Compose total debt = long-term debt (incl. current portion) + short-term borrowings."""

    def inst(tag: str) -> dict | None:
        return _select_entry(get_entries(facts, tag), as_of=as_of, period_end=period_end, duration=False)

    used_tags: list[str] = []
    used_entries: list[dict] = []

    def take(tag: str) -> float | None:
        e = inst(tag)
        if e is None:
            return None
        used_tags.append(tag)
        used_entries.append(e)
        return float(e["val"])

    def first(candidates: tuple[str, ...]) -> float | None:
        for tag in candidates:
            val = take(tag)
            if val is not None:
                return val
        return None

    total: float | None = None
    ltd_total = first(DEBT_LONG_TERM_TOTAL_TAGS)
    if ltd_total is not None:
        total = ltd_total
    else:
        noncurrent = first(DEBT_LONG_TERM_NONCURRENT_TAGS)
        current = first(DEBT_LONG_TERM_CURRENT_TAGS)
        if noncurrent is not None or current is not None:
            total = (noncurrent or 0.0) + (current or 0.0)

    short_term = first(DEBT_SHORT_TERM_TAGS)
    if short_term is not None:
        total = (total or 0.0) + short_term

    if total is None:
        return None, [], []
    return total, used_tags, used_entries


def _select_depreciation_amortization(
    facts: dict[str, Any], period_end: date, as_of: date
) -> tuple[float | None, str | None, list[dict]]:
    """D&A: combined tag first, else sum of available components (Depreciation + intangible amortization)."""
    for tag in TAG_PREFERENCES["depreciation_and_amortization"]:
        entry = _select_entry(get_entries(facts, tag), as_of=as_of, period_end=period_end, duration=True)
        if entry is not None:
            return float(entry["val"]), tag, [entry]

    total = 0.0
    used_tags: list[str] = []
    used_entries: list[dict] = []
    for tag in DA_COMPONENT_TAGS:
        entry = _select_entry(get_entries(facts, tag), as_of=as_of, period_end=period_end, duration=True)
        if entry is not None:
            total += float(entry["val"])
            used_tags.append(tag)
            used_entries.append(entry)
    if not used_tags:
        return None, None, []
    return total, "+".join(used_tags), used_entries


def _select_equity_including_nci(
    facts: dict[str, Any], period_end: date, as_of: date
) -> tuple[float | None, str | None, list[dict]]:
    """Parent equity from ``...IncludingPortionAttributableToNoncontrollingInterest`` minus NCI."""
    for tag in EQUITY_INCLUDING_NCI_TAGS:
        entries = get_entries(facts, tag)
        entry = _select_entry(entries, as_of=as_of, period_end=period_end, duration=False)
        if entry is None:
            entry = _select_entry(entries, as_of=as_of, period_end=period_end, duration=False, allow_10q=True)
        if entry is None:
            continue
        nci_entry = _select_entry(
            get_entries(facts, "MinorityInterest"), as_of=as_of, period_end=period_end, duration=False
        )
        nci = float(nci_entry["val"]) if nci_entry is not None else 0.0
        label = f"{tag}-MinorityInterest" if nci_entry is not None else tag
        return float(entry["val"]) - nci, label, [entry]
    return None, None, []


def annual_period_ends(facts: dict[str, Any], as_of: date) -> list[date]:
    """Fiscal year ends observable from annual 10-K facts filed on or before ``as_of``."""
    ends: set[date] = set()
    probe_tags = (
        "Assets",
        "NetCashProvidedByUsedInOperatingActivities",
        "NetIncomeLoss",
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
    )
    for tag in probe_tags:
        for e in get_entries(facts, tag):
            if "val" not in e or "end" not in e or "filed" not in e:
                continue
            if not is_10k(e) or _parse_date(e["filed"]) > as_of:
                continue
            end = _parse_date(e["end"])
            if end > as_of:
                continue
            if "start" in e and not is_annual(e):
                continue
            ends.add(end)
    return sorted(ends, reverse=True)


# ---------------------------------------------------------------------------
# Statement builder
# ---------------------------------------------------------------------------
def build_statement(
    facts: dict[str, Any],
    *,
    ticker: str,
    cik: str,
    as_of: date,
    period_end: date | None = None,
    currency: CurrencyCode = CurrencyCode.USD,
    market: MarketCode = MarketCode.US,
) -> CanonicalStatement:
    """Build a point-in-time annual :class:`CanonicalStatement` from companyfacts."""
    cik10 = cik.zfill(10)
    if period_end is None:
        ends = annual_period_ends(facts, as_of)
        if not ends:
            raise DataUnavailableError(
                f"no annual 10-K facts for {ticker} (CIK {cik10}) filed on or before {as_of}"
            )
        period_end = ends[0]

    values: dict[str, float | None] = {}
    raw_tags: dict[str, str] = {}
    entries: dict[str, dict] = {}
    extra_entries: list[dict] = []

    for field_name in TAG_PREFERENCES:
        if field_name == "depreciation_and_amortization":
            continue  # handled via _select_depreciation_amortization (combined tag or components)
        value, tag, entry = select_value(facts, field_name, period_end, as_of)
        values[field_name] = value
        if tag is not None and entry is not None:
            raw_tags[field_name] = tag_label(tag, entry)
            entries[field_name] = entry

    # Depreciation & amortization: combined tag first, else sum of components.
    da_value, da_tag, da_entries = _select_depreciation_amortization(facts, period_end, as_of)
    values["depreciation_and_amortization"] = da_value
    if da_value is not None and da_tag is not None and da_entries:
        raw_tags["depreciation_and_amortization"] = da_tag
        entries["depreciation_and_amortization"] = da_entries[0]
        extra_entries.extend(da_entries[1:])

    # Equity attributable to parent: StockholdersEquity, else incl-NCI tag minus NCI.
    if values.get("total_equity") is None:
        eq_value, eq_tag, eq_entries = _select_equity_including_nci(facts, period_end, as_of)
        if eq_value is not None and eq_tag is not None and eq_entries:
            values["total_equity"] = eq_value
            raw_tags["total_equity"] = tag_label(eq_tag, eq_entries[0])
            entries["total_equity"] = eq_entries[0]

    # Total liabilities: reported Liabilities tag, else derived from assets - equity.
    assets_v = values.get("total_assets")
    equity_v = values.get("total_equity")
    if values.get("total_liabilities") is None and assets_v is not None and equity_v is not None:
        values["total_liabilities"] = (
            assets_v
            - equity_v
            - (values.get("noncontrolling_interest") or 0.0)
            - (values.get("temporary_equity") or 0.0)
        )
        raw_tags["total_liabilities"] = "derived:total_assets-total_equity-nci-temporary_equity"

    # Cash at end / beginning of period for the cash-flow identity.
    for tag in CASH_FLOW_CASH_TAGS:
        end_entry = _select_entry(get_entries(facts, tag), as_of=as_of, period_end=period_end, duration=False)
        if end_entry is None:
            continue
        values["cash_end_of_period"] = float(end_entry["val"])
        raw_tags["cash_end_of_period"] = tag
        entries["cash_end_of_period"] = end_entry
        begin_val, begin_entry = _select_prior_cash(facts, tag, period_end, as_of)
        if begin_val is not None and begin_entry is not None:
            values["cash_begin_of_period"] = begin_val
            raw_tags["cash_begin_of_period"] = f"{tag}@prior_year_end"
            extra_entries.append(begin_entry)
        break

    # Total debt composition.
    debt_val, debt_tags, debt_entries = _select_debt(facts, period_end, as_of)
    values["total_debt"] = debt_val
    if debt_tags:
        raw_tags["total_debt"] = "+".join(debt_tags)
        extra_entries.extend(debt_entries)

    # Derived metrics.
    operating_income_v = values.get("operating_income")
    if operating_income_v is not None and da_value is not None:
        values["ebitda"] = operating_income_v + da_value
        raw_tags["ebitda"] = "derived:operating_income+depreciation_and_amortization"
    else:
        values["ebitda"] = None

    ocf_v = values.get("operating_cash_flow")
    capex_v = values.get("capex")
    if ocf_v is not None and capex_v is not None:
        values["free_cash_flow"] = ocf_v - capex_v
        raw_tags["free_cash_flow"] = "derived:operating_cash_flow-capex"
    else:
        values["free_cash_flow"] = None

    # Period start: most common start among the annual duration facts used.
    starts = Counter(e["start"] for f, e in entries.items() if f in DURATION_FIELDS and "start" in e)
    period_start = _parse_date(starts.most_common(1)[0][0]) if starts else period_end - timedelta(days=365)

    # Filing provenance: the latest-filed annual report among the entries actually
    # used. Supplementary instant facts taken from a later 10-Q comparative do not
    # change the statement's filing provenance (those are labelled ``@10-Q`` in
    # ``raw_tags`` and remain subject to the same filed <= as_of rule).
    all_used = list(entries.values()) + extra_entries
    annual_used = [e for e in all_used if is_10k(e)]
    provenance_entry: dict | None = None
    if annual_used:
        provenance_entry = max(annual_used, key=lambda e: (_parse_date(e["filed"]), str(e.get("accn", ""))))
    elif all_used:
        provenance_entry = max(all_used, key=lambda e: (_parse_date(e["filed"]), str(e.get("accn", ""))))
    filed_date = _parse_date(provenance_entry["filed"]) if provenance_entry else as_of
    accession_no = provenance_entry.get("accn") if provenance_entry else None
    form_type = provenance_entry.get("form") if provenance_entry else None

    return CanonicalStatement(
        ticker=ticker.upper(),
        cik=cik10,
        market=market,
        currency=currency,
        unit_scale=UnitScale.UNITS,
        period_end=period_end,
        period_start=period_start,
        fiscal_period=FiscalPeriod.FY,
        as_of_date=as_of,
        filed_date=filed_date,
        accession_no=accession_no,
        form_type=form_type,
        source_ref=f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json",
        raw_tags=raw_tags,
        **values,
    )


def build_prior_statement(
    facts: dict[str, Any],
    primary: CanonicalStatement,
    as_of: date,
) -> CanonicalStatement | None:
    """Build the preceding fiscal-year statement (for average-equity ROE and restatement checks)."""
    earlier = [e for e in annual_period_ends(facts, as_of) if e < primary.period_end]
    if not earlier:
        return None
    prior_end = earlier[0]
    try:
        return build_statement(
            facts,
            ticker=primary.ticker,
            cik=primary.cik or "",
            as_of=as_of,
            period_end=prior_end,
            currency=primary.currency,
            market=primary.market,
        )
    except DataUnavailableError:
        return None
