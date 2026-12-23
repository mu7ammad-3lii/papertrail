"""Narrow, dependency-free SEC Form 4 + Form 4/A parser and normalizer.

Scope
-----
Only the structured ownership XML of Form 4 / Form 4/A (``ownershipDocument``)
is parsed.  The parser keeps raw field strings alongside normalized values, is
strict about required fields, and emits explicit warnings for malformed or
incomplete filings instead of silently dropping rows.  It uses the Python
standard library XML parser; no third-party SEC library is required at runtime.

Point-in-time rule
------------------
The SEC *acceptance datetime* is authoritative.  ``transactionDate`` is an
economic event date and is never used to decide whether a filing was public.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, time
from typing import Literal
from xml.etree import ElementTree as ET

from pydantic import BaseModel, Field

SIGNAL_CODES: dict[str, Literal["buy", "sell"]] = {"P": "buy", "S": "sell"}
NON_SIGNAL_CODES = frozenset({"A", "C", "D", "E", "F", "G", "I", "J", "L", "M", "V", "Z"})


class Form4ParseError(ValueError):
    """Raised when Form 4 XML cannot be parsed at all (e.g. malformed XML)."""


class Form4Issuer(BaseModel):
    cik: str | None = None
    name: str | None = None
    ticker: str | None = None


class Form4ReportingOwner(BaseModel):
    cik: str | None = None
    name: str | None = None
    is_director: bool = False
    is_officer: bool = False
    is_ten_percent_owner: bool = False
    is_other: bool = False
    officer_title: str | None = None
    other_text: str | None = None


class Form4Transaction(BaseModel):
    """One non-derivative or derivative transaction line from a Form 4 filing."""

    table: Literal["non_derivative", "derivative"]
    row_index: int
    security_title: str | None = None
    transaction_date: date | None = None
    transaction_code: str | None = None
    transaction_form_type: str | None = None
    equity_swap_involved: bool | None = None
    shares: float | None = None
    price_per_share: float | None = None
    acquired_disposed: Literal["A", "D"] | None = None
    shares_owned_following: float | None = None
    direct_or_indirect: Literal["D", "I"] | None = None
    nature_of_ownership: str | None = None
    footnote_ids: list[str] = Field(default_factory=list)

    # Derivative-table fields (also kept as raw strings in ``raw_values``).
    underlying_security_title: str | None = None
    underlying_shares: float | None = None
    conversion_or_exercise_price: float | None = None
    exercise_date: date | None = None
    expiration_date: date | None = None

    # Original XML text values so deterministic numbers can always be audited
    # back to the exact source representation.
    raw_values: dict[str, str] = Field(default_factory=dict)

    # Deterministic classification (Phase 3).
    is_open_market: bool = False
    signal_side: Literal["buy", "sell"] | None = None


class Form4Filing(BaseModel):
    """Normalized Form 4 / 4/A filing with provenance and parser warnings."""

    ticker: str | None = None
    accession_no: str | None = None
    form: str | None = None
    filing_date: date | None = None
    acceptance_datetime: datetime | None = None
    document_url: str | None = None
    raw_xml_sha256: str | None = None
    retrieved_at: datetime | None = None

    issuer: Form4Issuer = Field(default_factory=Form4Issuer)
    reporting_owners: list[Form4ReportingOwner] = Field(default_factory=list)
    period_of_report: date | None = None
    not_subject_to_section16: bool | None = None
    aff10b5_one: bool | None = None
    transactions: list[Form4Transaction] = Field(default_factory=list)
    footnotes: dict[str, str] = Field(default_factory=dict)
    remarks: str | None = None
    schema_version: str | None = None
    warnings: list[str] = Field(default_factory=list)

    @property
    def is_amendment(self) -> bool:
        return bool(self.form and self.form.upper().endswith("/A"))

    def accepted_at(self) -> datetime | None:
        """SEC acceptance timestamp in UTC, falling back to filing-date end-of-day."""
        if self.acceptance_datetime is not None:
            dt = self.acceptance_datetime
            return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)
        if self.filing_date is not None:
            return datetime.combine(self.filing_date, time(23, 59, 59, 999999), tzinfo=UTC)
        return None


class Form4RawFiling(BaseModel):
    """Raw XML + immutable fetch provenance cached by :class:`Form4Provider`."""

    ticker: str
    issuer_cik: str
    accession_no: str
    form: str
    filing_date: date
    acceptance_datetime: datetime | None = None
    report_date: date | None = None
    primary_document: str | None = None
    document_name: str
    document_url: str
    retrieved_at: datetime
    sha256: str
    raw_xml: str


class Form4Resolution(BaseModel):
    """Result of deterministic amendment resolution (original vs 4/A restatement)."""

    effective: list[Form4Filing] = Field(default_factory=list)
    superseded: list[Form4Filing] = Field(default_factory=list)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _find(element: ET.Element | None, *path: str) -> ET.Element | None:
    node = element
    for name in path:
        if node is None:
            return None
        node = next((child for child in node if _local(child.tag) == name), None)
    return node


def _findall(element: ET.Element | None, name: str) -> list[ET.Element]:
    if element is None:
        return []
    return [child for child in element if _local(child.tag) == name]


def _text(element: ET.Element | None, *path: str) -> str | None:
    node = _find(element, *path)
    if node is None:
        return None
    text = "".join(node.itertext()).strip()
    return text or None


def _all_text(element: ET.Element | None) -> str | None:
    if element is None:
        return None
    text = "".join(element.itertext()).strip()
    return text or None


def _parse_bool(raw: str | None) -> bool | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value in {"1", "true", "y", "yes"}:
        return True
    if value in {"0", "false", "n", "no"}:
        return False
    return None


def _parse_float(
    raw: str | None,
    *,
    field: str,
    context: str,
    warnings: list[str],
) -> float | None:
    if raw is None:
        return None
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        warnings.append(f"{context}: invalid {field} value {raw!r}")
        return None
    if not math.isfinite(value):
        warnings.append(f"{context}: non-finite {field} value {raw!r}")
        return None
    return value


def _parse_date(
    raw: str | None,
    *,
    field: str,
    context: str,
    warnings: list[str],
) -> date | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return date.fromisoformat(cleaned[:10])
    except ValueError:
        warnings.append(f"{context}: invalid {field} date {raw!r}")
        return None


def _cik(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return text.zfill(10) if text.isdigit() else text


def _collect_footnote_ids(element: ET.Element) -> list[str]:
    ids: list[str] = []
    for node in element.iter():
        if _local(node.tag) != "footnoteId":
            continue
        value = (node.attrib.get("id") or _all_text(node) or "").strip()
        if value and value not in ids:
            ids.append(value)
    return ids


def _raw_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = raw.strip()
    return text or None


def _parse_transaction(
    element: ET.Element,
    *,
    table: Literal["non_derivative", "derivative"],
    row_index: int,
    context: str,
    warnings: list[str],
) -> Form4Transaction:
    txn_context = f"{context}: {table}[{row_index}]"
    raw_date = _text(element, "transactionDate", "value")
    raw_code = _text(element, "transactionCoding", "transactionCode")
    raw_form_type = _text(element, "transactionCoding", "transactionFormType")
    raw_swap = _text(element, "transactionCoding", "equitySwapInvolved")
    raw_shares = _text(element, "transactionAmounts", "transactionShares", "value")
    raw_price = _text(element, "transactionAmounts", "transactionPricePerShare", "value")
    raw_acq = _text(element, "transactionAmounts", "transactionAcquiredDisposedCode", "value")
    raw_owned = _text(
        element, "postTransactionAmounts", "sharesOwnedFollowingTransaction", "value"
    )
    raw_direct = _text(element, "ownershipNature", "directOrIndirectOwnership", "value")
    raw_nature = _text(element, "ownershipNature", "natureOfOwnership", "value")

    raw_underlying_title = _text(
        element, "underlyingSecurity", "underlyingSecurityTitle", "value"
    )
    raw_underlying_shares = _text(
        element, "underlyingSecurity", "underlyingSecurityShares", "value"
    )
    raw_conversion = _text(element, "conversionOrExercisePrice", "value")
    raw_exercise = _text(element, "exerciseDate", "value")
    raw_expiration = _text(element, "expirationDate", "value")

    code = raw_code.upper() if raw_code else None
    acq_raw = raw_acq.upper() if raw_acq else None
    acq: Literal["A", "D"] | None
    if acq_raw in {"A", "D"}:
        acq = acq_raw  # type: ignore[assignment]
    else:
        acq = None
        if acq_raw:
            warnings.append(f"{txn_context}: invalid transactionAcquiredDisposedCode {raw_acq!r}")
        else:
            warnings.append(f"{txn_context}: missing transactionAcquiredDisposedCode")

    direct_raw = raw_direct.upper() if raw_direct else None
    direct: Literal["D", "I"] | None
    if direct_raw in {"D", "I"}:
        direct = direct_raw  # type: ignore[assignment]
    else:
        direct = None
        if direct_raw:
            warnings.append(f"{txn_context}: invalid directOrIndirectOwnership {raw_direct!r}")
        else:
            warnings.append(f"{txn_context}: missing directOrIndirectOwnership")

    if not raw_code:
        warnings.append(f"{txn_context}: missing transactionCode")
    if not raw_date:
        warnings.append(f"{txn_context}: missing transactionDate")
    if not raw_shares:
        warnings.append(f"{txn_context}: missing transactionShares")
    if not _text(element, "securityTitle", "value"):
        warnings.append(f"{txn_context}: missing securityTitle")

    tx_date = _parse_date(
        raw_date, field="transactionDate", context=txn_context, warnings=warnings
    )
    shares = _parse_float(
        raw_shares, field="transactionShares", context=txn_context, warnings=warnings
    )
    price = _parse_float(
        raw_price, field="transactionPricePerShare", context=txn_context, warnings=warnings
    )
    owned = _parse_float(
        raw_owned,
        field="sharesOwnedFollowingTransaction",
        context=txn_context,
        warnings=warnings,
    )
    underlying_shares = _parse_float(
        raw_underlying_shares,
        field="underlyingSecurityShares",
        context=txn_context,
        warnings=warnings,
    )
    conversion = _parse_float(
        raw_conversion,
        field="conversionOrExercisePrice",
        context=txn_context,
        warnings=warnings,
    )
    exercise_date = _parse_date(
        raw_exercise, field="exerciseDate", context=txn_context, warnings=warnings
    )
    expiration_date = _parse_date(
        raw_expiration, field="expirationDate", context=txn_context, warnings=warnings
    )

    if code in SIGNAL_CODES and price is None:
        warnings.append(f"{txn_context}: missing transactionPricePerShare for code {code}")

    raw_values: dict[str, str] = {}
    for key, value in (
        ("transaction_date", raw_date),
        ("transaction_code", raw_code),
        ("shares", raw_shares),
        ("price_per_share", raw_price),
        ("acquired_disposed", raw_acq),
        ("shares_owned_following", raw_owned),
        ("direct_or_indirect", raw_direct),
        ("nature_of_ownership", raw_nature),
        ("underlying_security_title", raw_underlying_title),
        ("underlying_shares", raw_underlying_shares),
        ("conversion_or_exercise_price", raw_conversion),
        ("exercise_date", raw_exercise),
        ("expiration_date", raw_expiration),
    ):
        cleaned_raw = _raw_value(value)
        if cleaned_raw is not None:
            raw_values[key] = cleaned_raw

    return Form4Transaction(
        table=table,
        row_index=row_index,
        security_title=_text(element, "securityTitle", "value"),
        transaction_date=tx_date,
        transaction_code=code,
        transaction_form_type=raw_form_type.upper() if raw_form_type else None,
        equity_swap_involved=_parse_bool(raw_swap),
        shares=shares,
        price_per_share=price,
        acquired_disposed=acq,
        shares_owned_following=owned,
        direct_or_indirect=direct,
        nature_of_ownership=_raw_value(raw_nature),
        footnote_ids=_collect_footnote_ids(element),
        underlying_security_title=_raw_value(raw_underlying_title),
        underlying_shares=underlying_shares,
        conversion_or_exercise_price=conversion,
        exercise_date=exercise_date,
        expiration_date=expiration_date,
        raw_values=raw_values,
    )


def classify_transaction(transaction: Form4Transaction) -> Form4Transaction:
    """Mark only non-derivative open-market purchases/sales as signal transactions.

    Form 4 codes ``P`` (open-market/private purchase) and ``S`` (open-market sale) are
    signal candidates only in the ``nonDerivativeTable`` with the direction matching the
    code (``P`` must be acquired ``A``; ``S`` must be disposed ``D``).  Grants, option
    exercises, tax withholding, gifts, conversions and derivative transactions remain
    visible as context but are never counted as open-market signal.
    """
    side: Literal["buy", "sell"] | None = None
    if transaction.table == "non_derivative":
        code = (transaction.transaction_code or "").upper()
        if code == "P" and transaction.acquired_disposed == "A":
            side = "buy"
        elif code == "S" and transaction.acquired_disposed == "D":
            side = "sell"
    return transaction.model_copy(update={"is_open_market": side is not None, "signal_side": side})


def parse_form4_xml(
    raw_xml: str,
    *,
    ticker: str | None = None,
    accession_no: str | None = None,
    form: str | None = None,
    filing_date: date | None = None,
    acceptance_datetime: datetime | None = None,
    document_url: str | None = None,
    raw_xml_sha256: str | None = None,
    retrieved_at: datetime | None = None,
) -> Form4Filing:
    """Parse a Form 4 / 4/A ``ownershipDocument`` XML into a normalized filing."""
    context = accession_no or "form4"
    warnings: list[str] = []
    try:
        root = ET.fromstring(raw_xml.encode("utf-8"))
    except ET.ParseError as exc:
        raise Form4ParseError(f"{context}: malformed Form 4 XML: {exc}") from exc

    if _local(root.tag) != "ownershipDocument":
        warnings.append(f"{context}: unexpected root element {_local(root.tag)!r}")

    xml_form = _text(root, "documentType")
    xml_form_norm = xml_form.upper() if xml_form else None
    form_norm = form.upper() if form else xml_form_norm
    if not xml_form_norm:
        warnings.append(f"{context}: missing documentType")
    if form_norm and xml_form_norm and form_norm != xml_form_norm:
        warnings.append(
            f"{context}: filing form {form_norm!r} differs from XML documentType {xml_form_norm!r}"
        )

    issuer_el = _find(root, "issuer")
    issuer = Form4Issuer(
        cik=_cik(_text(issuer_el, "issuerCik")),
        name=_text(issuer_el, "issuerName"),
        ticker=_text(issuer_el, "issuerTradingSymbol"),
    )
    if issuer_el is None:
        warnings.append(f"{context}: missing issuer block")

    owners: list[Form4ReportingOwner] = []
    for owner_el in _findall(root, "reportingOwner"):
        relationship = _find(owner_el, "reportingOwnerRelationship")
        owner_context = f"{context}: reportingOwner[{len(owners)}]"
        if relationship is None:
            warnings.append(f"{owner_context}: missing reportingOwnerRelationship")
        relation_values = {
            "isDirector": _parse_bool(_text(relationship, "isDirector")),
            "isOfficer": _parse_bool(_text(relationship, "isOfficer")),
            "isTenPercentOwner": _parse_bool(_text(relationship, "isTenPercentOwner")),
            "isOther": _parse_bool(_text(relationship, "isOther")),
        }
        for key, value in relation_values.items():
            if value is None and _text(relationship, key) is not None:
                warnings.append(f"{owner_context}: invalid {key} value")
        owners.append(
            Form4ReportingOwner(
                cik=_cik(_text(owner_el, "reportingOwnerId", "rptOwnerCik")),
                name=_text(owner_el, "reportingOwnerId", "rptOwnerName"),
                is_director=bool(relation_values["isDirector"]),
                is_officer=bool(relation_values["isOfficer"]),
                is_ten_percent_owner=bool(relation_values["isTenPercentOwner"]),
                is_other=bool(relation_values["isOther"]),
                officer_title=_text(relationship, "officerTitle"),
                other_text=_text(relationship, "otherText"),
            )
        )
    if not owners:
        warnings.append(f"{context}: missing reportingOwner block")

    footnotes: dict[str, str] = {}
    for note in _findall(_find(root, "footnotes"), "footnote"):
        note_id = (note.attrib.get("id") or "").strip()
        if note_id:
            footnotes[note_id] = _all_text(note) or ""

    transactions: list[Form4Transaction] = []
    any_table = False
    for table_name, tags in (
        ("non_derivative", ("nonDerivativeTransaction",)),
        ("derivative", ("derivativeTransaction",)),
    ):
        table_el = _find(
            root,
            "nonDerivativeTable" if table_name == "non_derivative" else "derivativeTable",
        )
        if table_el is not None:
            any_table = True
        row_index = 0
        for child in [] if table_el is None else list(table_el):
            if _local(child.tag) not in tags:
                continue
            txn = _parse_transaction(
                child,
                table=table_name,  # type: ignore[arg-type]
                row_index=row_index,
                context=context,
                warnings=warnings,
            )
            txn = classify_transaction(txn)
            if (
                txn.transaction_code in SIGNAL_CODES
                and not txn.is_open_market
                and txn.table == "non_derivative"
            ):
                warnings.append(
                    f"{context}: {table_name}[{row_index}] code {txn.transaction_code} "
                    f"with acquired/disposed {txn.acquired_disposed!r} is not a valid signal"
                )
            transactions.append(txn)
            row_index += 1
    if not any_table:
        warnings.append(f"{context}: missing nonDerivativeTable and derivativeTable")

    raw_period = _text(root, "periodOfReport")
    if not raw_period:
        warnings.append(f"{context}: missing periodOfReport")
    period_of_report = _parse_date(
        raw_period,
        field="periodOfReport",
        context=context,
        warnings=warnings,
    )

    return Form4Filing(
        ticker=ticker.upper() if ticker else (issuer.ticker.upper() if issuer.ticker else None),
        accession_no=accession_no,
        form=form_norm,
        filing_date=filing_date,
        acceptance_datetime=acceptance_datetime,
        document_url=document_url,
        raw_xml_sha256=raw_xml_sha256,
        retrieved_at=retrieved_at,
        issuer=issuer,
        reporting_owners=owners,
        period_of_report=period_of_report,
        not_subject_to_section16=_parse_bool(_text(root, "notSubjectToSection16")),
        aff10b5_one=_parse_bool(_text(root, "aff10b5One")),
        transactions=transactions,
        footnotes=footnotes,
        remarks=_all_text(_find(root, "remarks")),
        schema_version=_text(root, "schemaVersion"),
        warnings=warnings,
    )


def parse_form4_raw(raw: Form4RawFiling) -> Form4Filing:
    """Parse a cached/raw :class:`Form4RawFiling` produced by the EDGAR provider."""
    return parse_form4_xml(
        raw.raw_xml,
        ticker=raw.ticker,
        accession_no=raw.accession_no,
        form=raw.form,
        filing_date=raw.filing_date,
        acceptance_datetime=raw.acceptance_datetime,
        document_url=raw.document_url,
        raw_xml_sha256=raw.sha256,
        retrieved_at=raw.retrieved_at,
    )


def _owner_keys(filing: Form4Filing) -> tuple[str, ...]:
    keys: list[str] = []
    for owner in filing.reporting_owners:
        key = owner.cik or ((owner.name or "").strip().upper())
        if key:
            keys.append(key)
    return tuple(sorted(set(keys)))


def _issuer_key(filing: Form4Filing) -> str:
    return (
        filing.issuer.cik
        or (filing.issuer.name or "").strip().upper()
        or (filing.ticker or "").strip().upper()
    )


def _accepted_sort_key(filing: Form4Filing) -> tuple[datetime, str]:
    accepted = filing.accepted_at()
    return (
        accepted or datetime.min.replace(tzinfo=UTC),
        filing.accession_no or "",
    )


def resolve_form4_filings(filings: list[Form4Filing] | tuple[Form4Filing, ...]) -> Form4Resolution:
    """Resolve original Form 4s and restating Form 4/As without double counting.

    Deterministic rule: group by issuer + reporting owner(s) + period of report.  When a
    group contains one or more ``4/A`` amendments, only the latest accepted amendment is
    effective and every earlier original/amendment in that group is superseded.  Without
    an amendment all original Form 4s stay effective.  Duplicate accession numbers are
    collapsed first.  The rule is intentionally conservative: when the grouping key is
    incomplete the filing is kept (never merged across unknown owners/periods).
    """
    unique: list[Form4Filing] = []
    seen_accessions: set[str] = set()
    for filing in filings:
        accession = filing.accession_no
        if accession:
            if accession in seen_accessions:
                continue
            seen_accessions.add(accession)
        unique.append(filing)

    groups: dict[tuple[str, tuple[str, ...], date], list[int]] = {}
    for index, filing in enumerate(unique):
        owner_keys = _owner_keys(filing)
        issuer_key = _issuer_key(filing)
        period = filing.period_of_report or filing.filing_date
        if not owner_keys or not issuer_key or period is None:
            continue
        groups.setdefault((issuer_key, owner_keys, period), []).append(index)

    keep = [True] * len(unique)
    for indexes in groups.values():
        amendments = [i for i in indexes if unique[i].is_amendment]
        if not amendments:
            continue
        latest_index = max(amendments, key=lambda i: _accepted_sort_key(unique[i]))
        for index in indexes:
            if index != latest_index:
                keep[index] = False

    return Form4Resolution(
        effective=[filing for index, filing in enumerate(unique) if keep[index]],
        superseded=[filing for index, filing in enumerate(unique) if not keep[index]],
    )


def effective_form4_filings(
    filings: list[Form4Filing] | tuple[Form4Filing, ...],
) -> list[Form4Filing]:
    """Convenience wrapper returning only effective (non-superseded) filings."""
    return resolve_form4_filings(filings).effective


__all__ = [
    "Form4Filing",
    "Form4Issuer",
    "Form4ParseError",
    "Form4RawFiling",
    "Form4ReportingOwner",
    "Form4Resolution",
    "Form4Transaction",
    "NON_SIGNAL_CODES",
    "SIGNAL_CODES",
    "classify_transaction",
    "effective_form4_filings",
    "parse_form4_raw",
    "parse_form4_xml",
    "resolve_form4_filings",
]
