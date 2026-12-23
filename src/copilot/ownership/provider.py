"""Point-in-time Form 4 / 4/A fetching with cached raw filings and provenance.

The provider reuses the project's :class:`EdgarClient` and :class:`EdgarProvider`
for submissions/index data, rate limits and retries.  For each filing it locates
the structured ownership XML in the filing index, fetches the raw XML, and caches
one immutable envelope (``form4_<accession>.json``) containing provenance:

* ticker, issuer CIK, accession number, form, filing/report dates
* SEC acceptance datetime
* selected document name and source URL
* retrieval timestamp and SHA-256 of the raw XML text
* the raw XML itself

Offline replay reads only the cached submissions/index/XML envelopes and enforces
the same point-in-time acceptance cutoff as the live path.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import ValidationError

from copilot.ingest.edgar import SEC_DOCUMENT_URL, EdgarClient, EdgarProvider, Filing
from copilot.ingest.tag_map import DataUnavailableError
from copilot.ownership.form4 import (
    Form4Filing,
    Form4RawFiling,
    parse_form4_raw,
    resolve_form4_filings,
)

FORM4_FORMS: tuple[str, ...] = ("4", "4/A")


def _as_of_cutoff(as_of: datetime | date | None) -> datetime:
    if as_of is None:
        return datetime.now(UTC)
    if isinstance(as_of, datetime):
        return as_of.astimezone(UTC) if as_of.tzinfo else as_of.replace(tzinfo=UTC)
    return datetime.combine(as_of, time(23, 59, 59, 999999), tzinfo=UTC)


def _accepted_at(item: Filing | Form4RawFiling) -> datetime:
    accepted = item.acceptance_datetime
    if accepted is not None:
        return accepted.astimezone(UTC) if accepted.tzinfo else accepted.replace(tzinfo=UTC)
    return datetime.combine(item.filing_date, time(23, 59, 59, 999999), tzinfo=UTC)


def resolve_form4_document_name(
    primary_document: str | None,
    documents: list[dict[str, Any]],
    *,
    accession_no: str = "form4",
) -> str:
    """Pick the raw Form 4 XML from a filing index without relying on XSL paths.

    The submissions ``primaryDocument`` is often the rendered XSL path
    (``xslF345X06/wk-form4_*.xml``) while the filing index lists the raw XML
    (``wk-form4_*.xml``).  Prefer an exact/basename match, then the sole
    Form-4-looking or sole XML document; ambiguous indexes fail explicitly.
    """
    xml_names: list[str] = []
    for item in documents:
        name = str(item.get("name") or "").strip().replace("\\", "/")
        if name and name.startswith("/"):
            continue
        if name.lower().endswith(".xml") and name not in xml_names:
            xml_names.append(name)
    if not xml_names:
        raise DataUnavailableError(f"{accession_no}: filing index has no XML document")

    if primary_document:
        primary = primary_document.strip().replace("\\", "/")
        primary_base = primary.rsplit("/", 1)[-1].lower()
        for name in xml_names:
            if name.lower() == primary.lower():
                return name
        for name in xml_names:
            if name.rsplit("/", 1)[-1].lower() == primary_base:
                return name

    form4_names = [name for name in xml_names if "form4" in name.rsplit("/", 1)[-1].lower()]
    candidates = form4_names or xml_names
    if len(candidates) == 1:
        return candidates[0]
    raise DataUnavailableError(
        f"{accession_no}: ambiguous Form 4 XML documents in filing index: {sorted(candidates)}"
    )


class Form4Provider:
    """Fetch, cache and parse Form 4 / 4/A filings point-in-time."""

    def __init__(
        self,
        client: EdgarClient | None = None,
        *,
        edgar: EdgarProvider | None = None,
    ) -> None:
        self.edgar = edgar or EdgarProvider(client)
        self.client = self.edgar.client
        self.cache_dir = self.client.cache_dir / "form4"

    # -- raw cache -----------------------------------------------------
    def _cache_path(self, accession_no: str) -> Path:
        safe = accession_no.replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"form4_{safe}.json"

    def _load_cache(self, path: Path, expected_accession: str) -> Form4RawFiling | None:
        if not path.exists():
            return None
        try:
            raw = Form4RawFiling.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, ValidationError):
            return None
        if raw.accession_no != expected_accession:
            return None
        digest = hashlib.sha256(raw.raw_xml.encode("utf-8")).hexdigest()
        if digest != raw.sha256:
            return None
        return raw

    def _write_cache(self, path: Path, raw: Form4RawFiling) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(raw.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def _get_raw(self, filing: Filing, *, refresh: bool) -> Form4RawFiling:
        accession = filing.accession_no
        path = self._cache_path(accession)
        if not refresh:
            cached = self._load_cache(path, accession)
            if cached is not None:
                return cached
            if path.exists() and self.client.offline:
                raise DataUnavailableError(
                    f"offline mode: cached Form 4 envelope for {accession} is unreadable "
                    "or failed SHA-256 validation"
                )
        if self.client.offline:
            raise DataUnavailableError(
                f"offline mode: no cached Form 4 XML envelope for {accession}"
            )

        issuer_cik = filing.issuer_cik
        if not issuer_cik:
            issuer_cik = self.edgar.candidate_ciks(filing.ticker)[0]
        issuer_cik = issuer_cik.zfill(10)
        try:
            cik_int = int(issuer_cik)
        except ValueError as exc:
            raise DataUnavailableError(
                f"{accession}: invalid issuer CIK {issuer_cik!r} for Form 4"
            ) from exc
        documents = self.client.filing_documents(issuer_cik, accession, refresh=refresh)
        document_name = resolve_form4_document_name(
            filing.primary_document,
            documents,
            accession_no=accession,
        )
        try:
            url = SEC_DOCUMENT_URL.format(
                cik_int=cik_int,
                acc_nodash=accession.replace("-", ""),
                document=quote(document_name, safe="/"),
            )
        except (KeyError, ValueError) as exc:
            raise DataUnavailableError(f"{accession}: invalid Form 4 document URL") from exc
        payload = self.client.fetch_bytes(url)
        try:
            raw_xml = payload.decode("utf-8")
        except UnicodeDecodeError:
            raw_xml = payload.decode("latin-1")
        digest = hashlib.sha256(raw_xml.encode("utf-8")).hexdigest()
        raw = Form4RawFiling(
            ticker=filing.ticker.upper(),
            issuer_cik=issuer_cik,
            accession_no=accession,
            form=(filing.form or "").upper(),
            filing_date=filing.filing_date,
            acceptance_datetime=filing.acceptance_datetime,
            report_date=filing.report_date,
            primary_document=filing.primary_document,
            document_name=document_name,
            document_url=url,
            retrieved_at=datetime.now(UTC),
            sha256=digest,
            raw_xml=raw_xml,
        )
        self._write_cache(path, raw)
        return raw

    # -- public API ----------------------------------------------------
    def raw_filings(
        self,
        ticker: str,
        *,
        as_of: datetime | date | None = None,
        since: date | None = None,
        refresh: bool = False,
    ) -> list[Form4RawFiling]:
        """Raw Form 4/file envelopes accepted on or before ``as_of``.

        Filtering uses SEC acceptance datetime (end-of-day UTC fallback only when
        acceptance is absent), never the economic transaction date.
        """
        cutoff = _as_of_cutoff(as_of)
        filings = self.edgar.filings(
            ticker,
            forms=FORM4_FORMS,
            since=since,
            until=cutoff.date(),
            limit=None,
        )
        out: list[Form4RawFiling] = []
        for filing in filings:
            if _accepted_at(filing) > cutoff:
                continue
            raw = self._get_raw(filing, refresh=refresh)
            if _accepted_at(raw) > cutoff:
                continue
            out.append(raw)
        return out

    def filings(
        self,
        ticker: str,
        *,
        as_of: datetime | date | None = None,
        since: date | None = None,
        refresh: bool = False,
    ) -> list[Form4Filing]:
        """Parsed Form 4 / 4/A filings accepted on or before ``as_of``."""
        return [
            parse_form4_raw(raw)
            for raw in self.raw_filings(ticker, as_of=as_of, since=since, refresh=refresh)
        ]

    def effective_filings(
        self,
        ticker: str,
        *,
        as_of: datetime | date | None = None,
        since: date | None = None,
        refresh: bool = False,
    ) -> list[Form4Filing]:
        """Parsed filings after deterministic 4/A amendment supersession."""
        return resolve_form4_filings(
            self.filings(ticker, as_of=as_of, since=since, refresh=refresh)
        ).effective


__all__ = [
    "FORM4_FORMS",
    "Form4Provider",
    "resolve_form4_document_name",
]
