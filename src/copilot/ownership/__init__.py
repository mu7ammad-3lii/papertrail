"""Narrow SEC ownership ingestion (Form 4 / 4/A) and deterministic insider metrics."""

from copilot.ownership.form4 import (
    Form4Filing,
    Form4Issuer,
    Form4ParseError,
    Form4RawFiling,
    Form4ReportingOwner,
    Form4Resolution,
    Form4Transaction,
    classify_transaction,
    effective_form4_filings,
    parse_form4_raw,
    parse_form4_xml,
    resolve_form4_filings,
)
from copilot.ownership.metrics import (
    INSIDER_METRIC_IDS,
    INSIDER_METRIC_VERSION,
    InsiderMetricsResult,
    compute_insider_metrics,
)
from copilot.ownership.provider import Form4Provider, resolve_form4_document_name

__all__ = [
    "Form4Filing",
    "Form4Issuer",
    "Form4ParseError",
    "Form4Provider",
    "Form4RawFiling",
    "Form4ReportingOwner",
    "Form4Resolution",
    "Form4Transaction",
    "INSIDER_METRIC_IDS",
    "INSIDER_METRIC_VERSION",
    "InsiderMetricsResult",
    "classify_transaction",
    "compute_insider_metrics",
    "effective_form4_filings",
    "parse_form4_raw",
    "parse_form4_xml",
    "resolve_form4_document_name",
    "resolve_form4_filings",
]
