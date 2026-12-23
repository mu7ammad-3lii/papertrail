"""Deterministic ``insider.*`` metrics from normalized Form 4 / 4/A filings.

All calculations are point-in-time: only filings accepted on or before the
``as_of`` date cutoff (UTC end-of-day) are eligible.  Windows are applied to the
economic ``transactionDate`` inside that already-public filing set; transaction
dates after ``as_of`` are never counted.  Values are ``shares × pricePerShare``
for non-derivative open-market ``P`` (buy) and ``S`` (sell) transactions only.

Windows
-------
* ``_90d``: ``as_of - 90 days < transactionDate <= as_of``
* ``_30d``: ``as_of - 30 days < transactionDate <= as_of``
* ``insider.latest_buy_age_days``: days from the most recent eligible open-market
  buy (any accepted history supplied) to ``as_of``.

A metric is omitted when it is undefined (for example the buy/sell value ratio
with no sell value, or latest-buy age with no buy), distinct from a genuine zero.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from copilot.ownership.form4 import (
    Form4Filing,
    Form4ReportingOwner,
    Form4Transaction,
    resolve_form4_filings,
)

INSIDER_METRIC_VERSION = "insider_v1"

INSIDER_METRIC_IDS: tuple[str, ...] = (
    "insider.open_market_buy_count_90d",
    "insider.open_market_sell_count_90d",
    "insider.buy_value_90d",
    "insider.sell_value_90d",
    "insider.net_open_market_buy_value_90d",
    "insider.cluster_buyer_count_30d",
    "insider.ceo_cfo_buy_value_90d",
    "insider.latest_buy_age_days",
    "insider.buy_sell_value_ratio_90d",
)

_CEO_RE = re.compile(r"\bceo\b|chief executive officer|chief executive", re.IGNORECASE)
_CFO_RE = re.compile(r"\bcfo\b|chief financial officer|chief financial", re.IGNORECASE)


class InsiderMetricsResult(BaseModel):
    """Versioned deterministic insider metrics plus provenance and data-quality warnings."""

    as_of: date
    metric_version: str = INSIDER_METRIC_VERSION
    metrics: dict[str, float | int] = Field(default_factory=dict)
    metric_sources: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    accepted_filing_count: int = 0
    effective_filing_count: int = 0
    effective_accessions: list[str] = Field(default_factory=list)
    superseded_accessions: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Signal:
    side: Literal["buy", "sell"]
    transaction_date: date
    value: float
    owner_keys: tuple[str, ...]
    ceo_cfo: bool


def _cutoff(as_of: date) -> datetime:
    return datetime.combine(as_of, time(23, 59, 59, 999999), tzinfo=UTC)


def _owner_keys(filing: Form4Filing) -> tuple[str, ...]:
    keys: list[str] = []
    for owner in filing.reporting_owners:
        key = owner.cik or ((owner.name or "").strip().upper())
        if key and key not in keys:
            keys.append(key)
    if not keys:
        keys.append(f"unknown-owner:{filing.accession_no or filing.filing_date or 'na'}")
    return tuple(keys)


def _is_ceo_or_cfo(owner: Form4ReportingOwner) -> bool:
    title = owner.officer_title or ""
    if not title:
        return False
    return bool(_CEO_RE.search(title) or _CFO_RE.search(title))


def _in_window(transaction_date: date, as_of: date, days: int) -> bool:
    return as_of - timedelta(days=days) < transaction_date <= as_of


def _valid_signal_value(
    filing: Form4Filing,
    txn: Form4Transaction,
    *,
    as_of: date,
    warnings: list[str],
) -> _Signal | None:
    """Validate one already-classified open-market transaction and compute its value."""
    context = f"{filing.accession_no or 'form4'}:{txn.table}[{txn.row_index}]"
    if txn.transaction_date is None:
        warnings.append(f"{context}: missing transactionDate; excluded from insider metrics")
        return None
    if txn.transaction_date > as_of:
        # Economic date after the point-in-time cutoff: never look ahead.
        return None
    if txn.shares is None or txn.shares <= 0:
        warnings.append(f"{context}: missing/non-positive shares; excluded from insider metrics")
        return None
    if txn.price_per_share is None or txn.price_per_share < 0:
        warnings.append(f"{context}: missing/invalid pricePerShare; excluded from insider metrics")
        return None
    if txn.signal_side not in {"buy", "sell"}:
        return None
    value = float(txn.shares) * float(txn.price_per_share)
    return _Signal(
        side=txn.signal_side,
        transaction_date=txn.transaction_date,
        value=value,
        owner_keys=_owner_keys(filing),
        ceo_cfo=any(_is_ceo_or_cfo(owner) for owner in filing.reporting_owners),
    )


def compute_insider_metrics(
    filings: Sequence[Form4Filing],
    *,
    as_of: date,
) -> InsiderMetricsResult:
    """Compute the pre-registered ``insider_v1`` metric set for one ticker at ``as_of``."""
    cutoff = _cutoff(as_of)
    warnings: list[str] = []

    eligible: list[Form4Filing] = []
    for filing in filings:
        accepted = filing.accepted_at()
        if accepted is None:
            warnings.append(f"{filing.accession_no or 'form4'}: missing acceptance/filing date; excluded")
            continue
        if accepted <= cutoff:
            eligible.append(filing)

    if not eligible:
        return InsiderMetricsResult(
            as_of=as_of,
            warnings=["no Form 4 filings accepted on or before the as_of cutoff"],
        )

    resolution = resolve_form4_filings(eligible)
    effective = resolution.effective
    effective_accessions = [f.accession_no for f in effective if f.accession_no]
    superseded_accessions = [f.accession_no for f in resolution.superseded if f.accession_no]

    for filing in effective:
        for warning in filing.warnings:
            prefix = filing.accession_no or "form4"
            text = warning if warning.startswith(prefix) else f"{prefix}: {warning}"
            if text not in warnings:
                warnings.append(text)

    signals: list[_Signal] = []
    for filing in effective:
        for txn in filing.transactions:
            if not txn.is_open_market:
                continue
            signal = _valid_signal_value(filing, txn, as_of=as_of, warnings=warnings)
            if signal is not None:
                signals.append(signal)

    buys_90d = [s for s in signals if s.side == "buy" and _in_window(s.transaction_date, as_of, 90)]
    sells_90d = [s for s in signals if s.side == "sell" and _in_window(s.transaction_date, as_of, 90)]
    buys_30d = [s for s in signals if s.side == "buy" and _in_window(s.transaction_date, as_of, 30)]

    buy_value = round(sum(s.value for s in buys_90d), 2)
    sell_value = round(sum(s.value for s in sells_90d), 2)
    net_value = round(buy_value - sell_value, 2)
    ceo_cfo_value = round(sum(s.value for s in buys_90d if s.ceo_cfo), 2)
    cluster_buyers = {key for s in buys_30d for key in s.owner_keys}

    buy_dates = [s.transaction_date for s in signals if s.side == "buy"]
    latest_buy_age = (as_of - max(buy_dates)).days if buy_dates else None
    ratio = round(buy_value / sell_value, 6) if sell_value > 0 else None
    if sell_value == 0 and buy_value > 0:
        warnings.append("ratio omitted: no open-market sell value in the 90-day window")

    metrics: dict[str, float | int] = {
        "insider.open_market_buy_count_90d": len(buys_90d),
        "insider.open_market_sell_count_90d": len(sells_90d),
        "insider.buy_value_90d": buy_value,
        "insider.sell_value_90d": sell_value,
        "insider.net_open_market_buy_value_90d": net_value,
        "insider.cluster_buyer_count_30d": len(cluster_buyers),
        "insider.ceo_cfo_buy_value_90d": ceo_cfo_value,
    }
    if latest_buy_age is not None:
        metrics["insider.latest_buy_age_days"] = int(latest_buy_age)
    if ratio is not None:
        metrics["insider.buy_sell_value_ratio_90d"] = ratio

    accession_note = ", ".join(effective_accessions) or "none"
    base_source = (
        f"{INSIDER_METRIC_VERSION}; SEC Form 4 non-derivative open-market P/S; "
        f"accepted <= {cutoff.isoformat()}; effective accessions [{accession_note}]"
    )
    window_90 = f"({as_of - timedelta(days=90)}, {as_of}]"
    window_30 = f"({as_of - timedelta(days=30)}, {as_of}]"
    metric_sources: dict[str, str] = {
        "insider.open_market_buy_count_90d": f"{base_source}; count P txns in {window_90}",
        "insider.open_market_sell_count_90d": f"{base_source}; count S txns in {window_90}",
        "insider.buy_value_90d": f"{base_source}; sum shares*price of P txns in {window_90}",
        "insider.sell_value_90d": f"{base_source}; sum shares*price of S txns in {window_90}",
        "insider.net_open_market_buy_value_90d": (
            f"{base_source}; buy_value_90d - sell_value_90d in {window_90}"
        ),
        "insider.cluster_buyer_count_30d": (
            f"{base_source}; distinct reporting owners with P txns in {window_30}"
        ),
        "insider.ceo_cfo_buy_value_90d": (
            f"{base_source}; P value in {window_90} where a CEO/CFO owner is reported"
        ),
    }
    if latest_buy_age is not None:
        metric_sources["insider.latest_buy_age_days"] = (
            f"{base_source}; as_of minus most recent eligible P transactionDate"
        )
    if ratio is not None:
        metric_sources["insider.buy_sell_value_ratio_90d"] = (
            f"{base_source}; buy_value_90d / sell_value_90d"
        )

    warnings = list(dict.fromkeys(warnings))
    return InsiderMetricsResult(
        as_of=as_of,
        metrics=metrics,
        metric_sources=metric_sources,
        warnings=warnings,
        accepted_filing_count=len(eligible),
        effective_filing_count=len(effective),
        effective_accessions=effective_accessions,
        superseded_accessions=superseded_accessions,
    )


__all__ = [
    "INSIDER_METRIC_IDS",
    "INSIDER_METRIC_VERSION",
    "InsiderMetricsResult",
    "compute_insider_metrics",
]
