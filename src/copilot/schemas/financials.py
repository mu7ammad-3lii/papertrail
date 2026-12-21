"""Canonical financial statement, ratio, and audit schemas.

All monetary fields on :class:`CanonicalStatement` are stored in **base currency
units** (e.g. USD, not thousands/millions). ``unit_scale`` records the scale of
the source document they were normalized *from*, so the original magnitude can
be reconstructed and scaling anomalies flagged.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from copilot.config import DEFAULT_WATCHLIST


class MarketCode(StrEnum):
    US = "US"
    SA = "SA"


class CurrencyCode(StrEnum):
    USD = "USD"
    SAR = "SAR"


class UnitScale(StrEnum):
    UNITS = "units"
    THOUSANDS = "thousands"
    MILLIONS = "millions"
    BILLIONS = "billions"

    @property
    def multiplier(self) -> float:
        return {
            UnitScale.UNITS: 1.0,
            UnitScale.THOUSANDS: 1_000.0,
            UnitScale.MILLIONS: 1_000_000.0,
            UnitScale.BILLIONS: 1_000_000_000.0,
        }[self]


class FiscalPeriod(StrEnum):
    FY = "FY"
    Q1 = "Q1"
    Q2 = "Q2"
    Q3 = "Q3"
    Q4 = "Q4"


#: Canonical monetary fields (in addition to the identity-only fields below).
MONETARY_FIELDS: tuple[str, ...] = (
    "revenue",
    "gross_profit",
    "operating_income",
    "ebitda",
    "net_income",
    "operating_cash_flow",
    "capex",
    "free_cash_flow",
    "total_assets",
    "current_assets",
    "cash_and_equivalents",
    "inventory",
    "receivables",
    "total_liabilities",
    "liabilities_and_equity",
    "current_liabilities",
    "total_debt",
    "total_equity",
    "noncontrolling_interest",
    "temporary_equity",
    "depreciation_and_amortization",
    "investing_cash_flow",
    "financing_cash_flow",
    "fx_effect_on_cash",
    "cash_end_of_period",
    "cash_begin_of_period",
)


class CanonicalStatement(BaseModel):
    """Normalized income statement / balance sheet / cash flow for one period."""

    model_config = ConfigDict(extra="ignore")

    ticker: str = Field(description="Ticker symbol, e.g. NVDA")
    cik: str | None = Field(default=None, description="Zero-padded SEC CIK, if known")
    market: MarketCode = MarketCode.US
    currency: CurrencyCode = CurrencyCode.USD
    unit_scale: UnitScale = Field(
        default=UnitScale.UNITS,
        description="Scale of the source document the values were normalized from",
    )

    period_end: date
    period_start: date | None = None
    fiscal_period: FiscalPeriod | None = None
    as_of_date: date = Field(description="Date the data was known / evaluated at (point-in-time)")
    filed_date: date = Field(description="Filing date of the source document")
    accession_no: str | None = None
    form_type: str | None = Field(default=None, description="e.g. 10-K, 10-Q")
    source_ref: str | None = Field(default=None, description="URL or fixture reference")

    # Income statement
    revenue: float | None = None
    gross_profit: float | None = None
    operating_income: float | None = None
    ebitda: float | None = None
    depreciation_and_amortization: float | None = None
    net_income: float | None = None
    # Cash flow
    operating_cash_flow: float | None = None
    capex: float | None = Field(default=None, description="Positive = cash outflow on capex")
    free_cash_flow: float | None = None
    investing_cash_flow: float | None = None
    financing_cash_flow: float | None = None
    fx_effect_on_cash: float | None = None
    cash_end_of_period: float | None = None
    cash_begin_of_period: float | None = None
    # Balance sheet
    total_assets: float | None = None
    current_assets: float | None = None
    cash_and_equivalents: float | None = None
    inventory: float | None = None
    receivables: float | None = None
    total_liabilities: float | None = None
    liabilities_and_equity: float | None = Field(
        default=None,
        description="Reported total of liabilities + equity (balance-sheet total line)",
    )
    current_liabilities: float | None = None
    total_debt: float | None = None
    total_equity: float | None = Field(
        default=None,
        description="Equity attributable to parent (excludes NCI and temporary equity)",
    )
    noncontrolling_interest: float | None = None
    temporary_equity: float | None = Field(
        default=None,
        description="Redeemable / mezzanine equity reported outside permanent equity",
    )

    #: canonical field -> XBRL tag (or other provenance) actually used
    raw_tags: dict[str, str] = Field(default_factory=dict)


class RatioSet(BaseModel):
    """Deterministically computed ratios. Fractions internally (0.15 == 15%)."""

    ticker: str | None = None
    period_end: date | None = None

    # Liquidity
    current_ratio: float | None = None
    quick_ratio: float | None = None
    # Leverage
    total_debt: float | None = None
    net_debt: float | None = None
    debt_to_equity: float | None = None
    net_debt_to_ebitda: float | None = None
    # Profitability
    gross_margin: float | None = None
    operating_margin: float | None = None
    net_margin: float | None = None
    roe: float | None = None
    # Cash conversion
    cash_conversion: float | None = Field(default=None, description="OCF / Net income")


class AuditReport(BaseModel):
    """Result of deterministic accounting identity / sanity checks."""

    balance_sheet_diff: float | None = Field(
        default=None,
        description="Assets - (Liabilities + Equity attributable to parent + NCI + temporary equity), base units",
    )
    cash_flow_diff: float | None = Field(
        default=None,
        description="(CFO + CFI + CFF + FX effect) - (ending cash - beginning cash), base units",
    )
    passed_checks: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def identities_passed(self) -> bool:
        return "balance_sheet_identity" in self.passed_checks and "cash_flow_identity" in self.passed_checks


class TickerNotFoundError(LookupError):
    """Raised when a ticker is not in the known universe."""


def default_watchlist() -> tuple[str, ...]:
    return DEFAULT_WATCHLIST
