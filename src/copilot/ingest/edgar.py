"""SEC EDGAR client + StatementProvider implementation (US market).

Endpoints (all free, no API key; SEC requires a descriptive User-Agent):
* ``https://www.sec.gov/files/company_tickers.json`` — ticker → CIK
* ``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`` — all XBRL facts
* ``https://data.sec.gov/submissions/CIK##########.json`` — recent filings

Responses are cached as JSON under ``<data_dir>/cache/edgar/``. With
``offline=True`` only the cache is read (used by tests and deterministic replays).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from datetime import time as dt_time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from copilot.config import Settings, get_settings
from copilot.engines.ratios_and_checks import audit_statement, compute_ratios
from copilot.ingest.tag_map import (
    DataUnavailableError,
    annual_period_ends,
    build_prior_statement,
    build_statement,
)
from copilot.schemas.agents import NewsItem
from copilot.schemas.financials import AuditReport, CanonicalStatement, RatioSet

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{accession}-index.htm"
SEC_FTS_URL = "https://efts.sec.gov/LATEST/search-index"
SEC_DOCUMENT_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{document}"
SEC_FILING_INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/index.json"

#: Tickers whose SEC ticker→CIK map points at a newly formed holding company (or
#: another entity without the operating history) while the historical financials
#: live under a predecessor CIK. Fundamentals use the first candidate CIK that
#: yields annual 10-K facts at the as-of date; filings/news search all candidates.
#: XOM: ExxonMobil Holdings Corp (CIK 2115436) became the listed registrant in
#: July 2026; annual statements remain under Exxon Mobil Corp (CIK 34088) until
#: the holding company files its first 10-K.
CIK_ALIASES: dict[str, tuple[str, ...]] = {
    "XOM": ("0000034088",),
}

# ---------------------------------------------------------------------------
# 8-K item taxonomy (materiality heuristic for the news triage layer)
# ---------------------------------------------------------------------------
EIGHT_K_ITEMS: dict[str, tuple[str, str]] = {
    # item code: (title, materiality)
    "1.01": ("Entry into a Material Definitive Agreement", "medium"),
    "1.02": ("Termination of a Material Definitive Agreement", "medium"),
    "1.03": ("Bankruptcy or Receivership", "high"),
    "2.01": ("Completion of Acquisition or Disposition of Assets", "high"),
    "2.02": ("Results of Operations and Financial Condition (earnings)", "high"),
    "2.03": ("Creation of a Direct Financial Obligation", "medium"),
    "2.04": ("Triggering Events That Accelerate or Increase a Direct Financial Obligation", "high"),
    "2.05": ("Costs Associated with Exit or Disposal Activities", "medium"),
    "2.06": ("Material Impairments", "high"),
    "3.01": ("Notice of Delisting or Failure to Satisfy a Continued Listing Rule", "high"),
    "3.02": ("Unregistered Sales of Equity Securities", "low"),
    "3.03": ("Material Modification to Rights of Security Holders", "medium"),
    "4.01": ("Changes in Registrant's Certifying Accountant", "high"),
    "4.02": ("Non-Reliance on Previously Issued Financial Statements", "high"),
    "5.01": ("Changes in Control of Registrant", "high"),
    "5.02": ("Departure/Election of Directors or Principal Officers", "medium"),
    "5.03": ("Amendments to Articles of Incorporation or Bylaws", "low"),
    "7.01": ("Regulation FD Disclosure", "low"),
    "8.01": ("Other Events", "low"),
    "9.01": ("Financial Statements and Exhibits", "low"),
}
MATERIALITY_ORDER = {"low": 0, "medium": 1, "high": 2}
#: Items that make an 8-K a high-materiality event even when other items are attached.
EVENT_ITEM_CODES = frozenset({"1.03", "2.01", "2.02", "2.04", "2.06", "3.01", "4.01", "4.02", "5.01"})


@dataclass
class Filing:
    ticker: str
    accession_no: str
    form: str
    filing_date: date
    acceptance_datetime: datetime | None
    report_date: date | None
    items: list[str] = field(default_factory=list)
    primary_document: str | None = None
    primary_doc_description: str | None = None
    url: str | None = None
    issuer_cik: str | None = None


@dataclass
class StatementBundle:
    """Everything derived deterministically from a company's EDGAR facts at an as-of date."""

    ticker: str
    cik: str
    as_of: date
    statement: CanonicalStatement
    prior: CanonicalStatement | None
    ratios: RatioSet
    audit: AuditReport
    available_period_ends: list[date] = field(default_factory=list)


class EdgarClient:
    """Cached, rate-limited HTTP client for SEC EDGAR JSON endpoints."""

    def __init__(
        self,
        settings: Settings | None = None,
        cache_dir: Path | None = None,
        offline: bool = False,
        min_interval: float = 0.15,
        timeout: float = 60.0,
        retry_backoff: float = 2.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.settings.cache_dir / "edgar"
        self.offline = offline
        self.min_interval = min_interval
        self.timeout = timeout
        self.retry_backoff = retry_backoff
        self._last_request = 0.0
        self._http: httpx.Client | None = None

    # -- cache ---------------------------------------------------------
    def _cache_file(self, key: str) -> Path:
        return self.cache_dir / key

    def _read_cache(self, key: str) -> Any | None:
        path = self._cache_file(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _write_cache(self, key: str, payload: Any) -> None:
        path = self._cache_file(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)

    # -- HTTP ----------------------------------------------------------
    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(
                timeout=self.timeout,
                headers={
                    "User-Agent": self.settings.sec_user_agent,
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                },
                follow_redirects=True,
            )
        return self._http

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def _get_json(self, url: str, cache_key: str, refresh: bool = False, attempts: int = 3) -> Any:
        if not refresh:
            cached = self._read_cache(cache_key)
            if cached is not None:
                return cached
        if self.offline:
            raise DataUnavailableError(f"offline mode: no cached copy of {cache_key}")
        last_error: str = ""
        for attempt in range(attempts):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self._client().get(url)
            except httpx.HTTPError as exc:  # transient network failure → retry, then try stale cache
                last_error = str(exc)
                self._last_request = time.monotonic()
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff * (attempt + 1))
                continue
            finally:
                self._last_request = time.monotonic()
            if resp.status_code >= 400:
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < attempts:
                    time.sleep(self.retry_backoff * (attempt + 1))
                    continue
                break
            data = resp.json()
            self._write_cache(cache_key, data)
            return data
        stale = self._read_cache(cache_key)
        if stale is not None:
            return stale
        raise DataUnavailableError(f"EDGAR request failed for {url}: {last_error}")

    def fetch_bytes(
        self,
        url: str,
        *,
        attempts: int = 3,
        accept: str = "application/xml,text/xml,*/*",
    ) -> bytes:
        """Fetch a raw EDGAR document with the client's rate limit and retry policy.

        Unlike :meth:`_get_json` this does not write a cache entry; callers that
        need provenance (Form 4 raw XML + SHA-256) own that envelope.
        """
        if self.offline:
            raise DataUnavailableError(f"offline mode: no network fetch for {url}")
        last_error = ""
        for attempt in range(attempts):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self._client().get(url, headers={"Accept": accept})
            except httpx.HTTPError as exc:
                last_error = str(exc)
                self._last_request = time.monotonic()
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff * (attempt + 1))
                continue
            finally:
                self._last_request = time.monotonic()
            if resp.status_code >= 400:
                last_error = f"HTTP {resp.status_code}"
                if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < attempts:
                    time.sleep(self.retry_backoff * (attempt + 1))
                    continue
                break
            return resp.content
        raise DataUnavailableError(f"EDGAR request failed for {url}: {last_error}")

    # -- endpoints -----------------------------------------------------
    def company_tickers(self, refresh: bool = False) -> dict[str, str]:
        """Return ``{TICKER: cik10}`` from SEC's company_tickers.json."""
        raw = self._get_json(SEC_TICKERS_URL, "company_tickers.json", refresh=refresh)
        out: dict[str, str] = {}
        for item in raw.values():
            ticker = str(item.get("ticker", "")).upper()
            cik = str(item.get("cik_str", "")).zfill(10)
            if ticker and cik.strip("0"):
                out[ticker] = cik
        return out

    def cik_for_ticker(self, ticker: str) -> str:
        mapping = self.company_tickers()
        cik = mapping.get(ticker.upper())
        if cik is None:
            raise DataUnavailableError(f"ticker {ticker!r} not found in SEC company_tickers.json")
        return cik

    def company_facts(self, cik: str, refresh: bool = False) -> dict[str, Any]:
        cik10 = cik.zfill(10)
        data = self._get_json(SEC_FACTS_URL.format(cik=cik10), f"facts_CIK{cik10}.json", refresh=refresh)
        if not isinstance(data, dict) or "facts" not in data:
            raise DataUnavailableError(f"unexpected companyfacts payload for CIK {cik10}")
        return data

    def submissions(self, cik: str, refresh: bool = False) -> dict[str, Any]:
        cik10 = cik.zfill(10)
        data = self._get_json(
            SEC_SUBMISSIONS_URL.format(cik=cik10), f"submissions_CIK{cik10}.json", refresh=refresh
        )
        if not isinstance(data, dict):
            raise DataUnavailableError(f"unexpected submissions payload for CIK {cik10}")
        return data

    def full_text_search(
        self,
        query: str,
        *,
        forms: tuple[str, ...] = ("8-K",),
        start: date | None = None,
        end: date | None = None,
        limit: int = 20,
        refresh: bool = False,
    ) -> list[FullTextHit]:
        """EDGAR full-text search (efts.sec.gov) over filings, newest first.

        ``query`` is passed through as an EDGAR phrase search (quoted). Only
        documents filed on or before ``end`` are returned; when ``end`` is None
        today's date is used so callers never see the future.
        """
        end = end or date.today()
        params: dict[str, str] = {"q": f'"{query}"', "forms": ",".join(forms)}
        if start is not None:
            params.update({"dateRange": "custom", "startdt": start.isoformat(), "enddt": end.isoformat()})
        url = f"{SEC_FTS_URL}?{urlencode(params)}"
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:16]
        data = self._get_json(url, f"fts_{digest}.json", refresh=refresh)
        return parse_full_text_hits(data, limit=limit, until=end)

    def filing_documents(self, cik: str, accession_no: str, refresh: bool = False) -> list[dict[str, Any]]:
        """Files inside a filing directory (``index.json``), e.g. to locate EX-99.1 exhibits."""
        cik10 = cik.zfill(10)
        acc_nodash = accession_no.replace("-", "")
        url = SEC_FILING_INDEX_URL.format(cik_int=int(cik10), acc_nodash=acc_nodash)
        data = self._get_json(url, f"index_CIK{cik10}_{acc_nodash}.json", refresh=refresh)
        return list(data.get("directory", {}).get("item", []))


@dataclass
class FullTextHit:
    accession_no: str
    cik: str
    display_name: str
    form: str
    file_date: date
    document: str
    url: str
    description: str | None = None


def parse_full_text_hits(
    data: dict[str, Any], *, limit: int = 20, until: date | None = None
) -> list[FullTextHit]:
    """Normalize an EDGAR full-text search payload into :class:`FullTextHit` records."""
    out: list[FullTextHit] = []
    for hit in data.get("hits", {}).get("hits", []):
        src = hit.get("_source", {}) or {}
        uid = str(hit.get("_id", ""))
        accession = str(src.get("adsh") or uid.split(":")[0])
        document = uid.split(":", 1)[1] if ":" in uid else ""
        ciks = src.get("ciks") or []
        cik = str(ciks[0]).zfill(10) if ciks else ""
        file_raw = str(src.get("file_date") or "")
        try:
            file_date = date.fromisoformat(file_raw[:10])
        except ValueError:
            continue
        if until is not None and file_date > until:
            continue
        names = src.get("display_names") or []
        display = str(names[0]) if names else ""
        url = (
            SEC_DOCUMENT_URL.format(
                cik_int=int(cik), acc_nodash=accession.replace("-", ""), document=document
            )
            if cik and document
            else SEC_ARCHIVE_URL.format(
                cik_int=int(cik or 0), acc_nodash=accession.replace("-", ""), accession=accession
            )
        )
        desc = src.get("file_description")
        out.append(
            FullTextHit(
                accession_no=accession,
                cik=cik,
                display_name=display,
                form=str(src.get("form") or src.get("file_type") or ""),
                file_date=file_date,
                document=document,
                url=url,
                description=str(desc) if desc else None,
            )
        )
        if len(out) >= limit:
            break
    return out


def _filings_from_submissions(
    data: dict[str, Any],
    *,
    ticker: str,
    cik: str,
    forms: tuple[str, ...] | None = None,
    since: date | None = None,
    until: date | None = None,
) -> list[Filing]:
    """Parse the ``filings.recent`` columns of a submissions payload into Filings."""
    recent = data.get("filings", {}).get("recent", {})
    n = len(recent.get("accessionNumber", []))
    out: list[Filing] = []
    for i in range(n):
        form = str(recent["form"][i])
        if forms is not None and not any(form == f or form.startswith(f + "/") for f in forms):
            continue
        filing_date = date.fromisoformat(str(recent["filingDate"][i])[:10])
        if since is not None and filing_date < since:
            continue
        if until is not None and filing_date > until:
            continue
        acc = str(recent["accessionNumber"][i])
        acc_nodash = acc.replace("-", "")
        items_raw = str(recent.get("items", [""] * n)[i] or "")
        items = [s.strip() for s in items_raw.split(",") if s.strip()]
        report_raw = str(recent.get("reportDate", [""] * n)[i] or "")
        out.append(
            Filing(
                ticker=ticker,
                accession_no=acc,
                form=form,
                filing_date=filing_date,
                acceptance_datetime=_parse_acceptance(
                    str(recent.get("acceptanceDateTime", [""] * n)[i] or "")
                ),
                report_date=date.fromisoformat(report_raw[:10]) if report_raw else None,
                items=items,
                primary_document=str(recent.get("primaryDocument", [""] * n)[i] or "") or None,
                primary_doc_description=str(recent.get("primaryDocDescription", [""] * n)[i] or "") or None,
                url=SEC_ARCHIVE_URL.format(cik_int=int(cik), acc_nodash=acc_nodash, accession=acc),
                issuer_cik=cik.zfill(10),
            )
        )
    return out


class EdgarProvider:
    """StatementProvider for US equities backed by :class:`EdgarClient`."""

    def __init__(self, client: EdgarClient | None = None) -> None:
        self.client = client or EdgarClient()

    # -- CIK resolution ------------------------------------------------
    def candidate_ciks(self, ticker: str) -> list[str]:
        """Candidate CIKs for ``ticker``: alias/predecessor CIKs first, then the SEC map."""
        ticker = ticker.upper()
        candidates: list[str] = [c.zfill(10) for c in CIK_ALIASES.get(ticker, ())]
        try:
            mapped = self.client.cik_for_ticker(ticker)
        except DataUnavailableError:
            mapped = None
        if mapped is not None and mapped not in candidates:
            candidates.append(mapped)
        if not candidates:
            raise DataUnavailableError(f"no CIK found for ticker {ticker!r}")
        return candidates

    def _facts_for(self, ticker: str, as_of: date, period_end: date | None) -> tuple[str, dict[str, Any]]:
        """First candidate CIK whose companyfacts can produce a statement at ``as_of``."""
        errors: list[str] = []
        for cik in self.candidate_ciks(ticker):
            try:
                facts = self.client.company_facts(cik)
                if period_end is not None or annual_period_ends(facts, as_of):
                    return cik, facts
                errors.append(f"CIK {cik}: no annual 10-K facts filed on or before {as_of}")
            except DataUnavailableError as exc:
                errors.append(f"CIK {cik}: {exc}")
        raise DataUnavailableError(f"no usable EDGAR facts for {ticker}: {'; '.join(errors)}")

    # -- fundamentals --------------------------------------------------
    def get_statement(
        self,
        ticker: str,
        as_of: date | None = None,
        period_end: date | None = None,
    ) -> CanonicalStatement:
        as_of = as_of or date.today()
        cik, facts = self._facts_for(ticker, as_of, period_end)
        return build_statement(facts, ticker=ticker.upper(), cik=cik, as_of=as_of, period_end=period_end)

    def get_bundle(
        self, ticker: str, as_of: date | None = None, period_end: date | None = None
    ) -> StatementBundle:
        """Statement + prior year + ratios + audit report at ``as_of``."""
        as_of = as_of or date.today()
        cik, facts = self._facts_for(ticker, as_of, period_end)
        statement = build_statement(facts, ticker=ticker.upper(), cik=cik, as_of=as_of, period_end=period_end)
        prior = build_prior_statement(facts, statement, as_of)
        ratios = compute_ratios(statement, prior=prior)
        audit = audit_statement(statement, prior=prior)
        return StatementBundle(
            ticker=ticker.upper(),
            cik=cik,
            as_of=as_of,
            statement=statement,
            prior=prior,
            ratios=ratios,
            audit=audit,
            available_period_ends=annual_period_ends(facts, as_of),
        )

    def available_period_ends(self, ticker: str, as_of: date | None = None) -> list[date]:
        as_of = as_of or date.today()
        cik, facts = self._facts_for(ticker, as_of, None)
        return annual_period_ends(facts, as_of)

    # -- filings & news ------------------------------------------------
    def filings(
        self,
        ticker: str,
        forms: tuple[str, ...] | None = None,
        since: date | None = None,
        until: date | None = None,
        limit: int | None = None,
    ) -> list[Filing]:
        """Recent filings from the submissions payload(s), newest first.

        When a ticker has alias/predecessor CIKs (see :data:`CIK_ALIASES`), the
        filings of every candidate CIK are merged so that corporate events filed
        under either entity are visible.
        """
        merged: list[Filing] = []
        errors: list[str] = []
        for cik in self.candidate_ciks(ticker):
            try:
                data = self.client.submissions(cik)
            except DataUnavailableError as exc:
                errors.append(str(exc))
                continue
            merged.extend(
                _filings_from_submissions(
                    data, ticker=ticker.upper(), cik=cik, forms=forms, since=since, until=until
                )
            )
        if not merged and errors:
            raise DataUnavailableError("; ".join(errors))
        merged.sort(
            key=lambda f: (
                f.acceptance_datetime or datetime.combine(f.filing_date, dt_time(23, 59), tzinfo=UTC)
            ),
            reverse=True,
        )
        if limit is not None:
            merged = merged[:limit]
        return merged

    def eight_k_news(
        self,
        ticker: str,
        as_of: datetime | date | None = None,
        since: date | None = None,
        limit: int = 30,
    ) -> list[NewsItem]:
        """8-K filings converted into timestamped, materiality-tagged NewsItems.

        Strictly point-in-time: items whose publication timestamp is after
        ``as_of`` are excluded. The timestamp is the SEC acceptance datetime
        (UTC) when available, otherwise 23:59 UTC on the filing date.
        """
        if as_of is None:
            as_of_dt = datetime.now(UTC)
        elif isinstance(as_of, datetime):
            as_of_dt = as_of if as_of.tzinfo else as_of.replace(tzinfo=UTC)
        else:
            as_of_dt = datetime.combine(as_of, dt_time(23, 59, 59), tzinfo=UTC)

        filings = self.filings(ticker, forms=("8-K",), since=since, until=as_of_dt.date(), limit=None)
        items: list[NewsItem] = []
        for f in filings:
            published = f.acceptance_datetime or datetime.combine(f.filing_date, dt_time(23, 59), tzinfo=UTC)
            if published.astimezone(UTC) > as_of_dt:
                # Acceptance time can be later in the day than an intraday as_of; be strict.
                continue
            news = news_item_from_filing(f, published)
            items.append(news)
            if len(items) >= limit:
                break
        return items


def _parse_acceptance(value: str) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def classify_8k_items(items: list[str]) -> tuple[str, str, str]:
    """Return (materiality, title_suffix, reason) for a set of 8-K item codes."""
    known = [(code, *EIGHT_K_ITEMS[code]) for code in items if code in EIGHT_K_ITEMS]
    if not known:
        return "medium", "Other event", "no recognized 8-K item codes"
    materiality = max((m for _, _, m in known), key=lambda m: MATERIALITY_ORDER[m])
    titles = "; ".join(f"Item {code} {title}" for code, title, _ in known)
    reason = f"8-K items: {', '.join(code for code, _, _ in known)}"
    return materiality, titles, reason


def news_item_from_filing(filing: Filing, published_at: datetime) -> NewsItem:
    materiality, titles, reason = classify_8k_items(filing.items)
    return NewsItem(
        id=f"sec-8k-{filing.accession_no}",
        source="SEC EDGAR 8-K",
        url=filing.url,
        published_at=published_at.astimezone(UTC),
        tickers=[filing.ticker],
        title=f"8-K: {titles}",
        summary=filing.primary_doc_description,
        form_type=filing.form,
        accession_no=filing.accession_no,
        materiality=materiality,  # type: ignore[arg-type]
        materiality_reason=reason,
    )


def is_event_filing(filing: Filing) -> bool:
    """True when the 8-K carries at least one high-materiality event item."""
    return any(code in EVENT_ITEM_CODES for code in filing.items)


__all__ = [
    "CIK_ALIASES",
    "EIGHT_K_ITEMS",
    "EVENT_ITEM_CODES",
    "EdgarClient",
    "EdgarProvider",
    "Filing",
    "FullTextHit",
    "StatementBundle",
    "classify_8k_items",
    "is_event_filing",
    "news_item_from_filing",
    "parse_full_text_hits",
]
