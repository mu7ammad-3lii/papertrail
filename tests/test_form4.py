"""Form 4 narrow ingestion: parser, point-in-time provider, amendments and metrics."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import pytest

from copilot.ingest.edgar import EdgarClient
from copilot.ingest.tag_map import DataUnavailableError
from copilot.ownership import (
    INSIDER_METRIC_IDS,
    INSIDER_METRIC_VERSION,
    Form4Filing,
    Form4Issuer,
    Form4ParseError,
    Form4Provider,
    Form4RawFiling,
    Form4ReportingOwner,
    Form4Transaction,
    classify_transaction,
    compute_insider_metrics,
    effective_form4_filings,
    parse_form4_raw,
    parse_form4_xml,
    resolve_form4_document_name,
    resolve_form4_filings,
)

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "data" / "fixtures" / "form4"
FIX_EDGAR = FIX / "edgar"
EDGE = FIX / "edge_cases"


def _provider(cache_dir: Path = FIX_EDGAR) -> Form4Provider:
    return Form4Provider(EdgarClient(offline=True, cache_dir=cache_dir))


def _envelope(accession: str) -> Form4RawFiling:
    path = FIX_EDGAR / "form4" / f"form4_{accession}.json"
    return Form4RawFiling.model_validate_json(path.read_text(encoding="utf-8"))


def _txn(
    code: str,
    direction: Literal["A", "D"],
    transaction_date: date,
    shares: float | None,
    price: float | None,
    *,
    table: Literal["non_derivative", "derivative"] = "non_derivative",
    row: int = 0,
) -> Form4Transaction:
    return classify_transaction(
        Form4Transaction(
            table=table,
            row_index=row,
            security_title="Common Stock" if table == "non_derivative" else "Stock Option",
            transaction_date=transaction_date,
            transaction_code=code,
            shares=shares,
            price_per_share=price,
            acquired_disposed=direction,
            direct_or_indirect="D",
        )
    )


def _filing(
    accession: str,
    accepted: datetime,
    transactions: list[Form4Transaction],
    *,
    owner_cik: str = "0000000001",
    owner_name: str = "DOE JANE",
    officer_title: str | None = None,
    period: date = date(2026, 1, 1),
    form: str = "4",
    issuer_cik: str = "0000000001",
    ticker: str = "TEST",
) -> Form4Filing:
    return Form4Filing(
        ticker=ticker,
        accession_no=accession,
        form=form,
        filing_date=accepted.date(),
        acceptance_datetime=accepted,
        period_of_report=period,
        issuer=Form4Issuer(cik=issuer_cik, name="TEST CORP", ticker=ticker),
        reporting_owners=[
            Form4ReportingOwner(
                cik=owner_cik,
                name=owner_name,
                is_officer=bool(officer_title),
                officer_title=officer_title,
            )
        ],
        transactions=transactions,
    )


# ---------------------------------------------------------------------------
# Parser: real snapshots and synthetic edge cases
# ---------------------------------------------------------------------------
def test_parse_real_nvda_sale_snapshot() -> None:
    raw = _envelope("0001696841-26-000022")
    filing = parse_form4_raw(raw)

    assert filing.ticker == "NVDA"
    assert filing.accession_no == raw.accession_no
    assert filing.form == "4"
    assert filing.acceptance_datetime == datetime(2026, 12, 16, 22, 4, 49, tzinfo=UTC)
    assert filing.period_of_report == date(2026, 12, 14)
    assert filing.aff10b5_one is True
    assert filing.issuer.cik == "0001045810"
    assert filing.issuer.name == "NVIDIA CORP"
    assert filing.issuer.ticker == "NVDA"
    assert len(filing.reporting_owners) == 1
    owner = filing.reporting_owners[0]
    assert owner.cik == "0001696841"
    assert owner.name == "Teter Timothy S."
    assert owner.is_officer and not owner.is_director
    assert owner.officer_title == "EVP, General Counsel and Sec"

    assert len(filing.transactions) == 3
    assert [t.transaction_code for t in filing.transactions] == ["S", "S", "S"]
    assert all(t.is_open_market and t.signal_side == "sell" for t in filing.transactions)
    first = filing.transactions[0]
    assert first.transaction_date == date(2026, 12, 14)
    assert first.shares == 4629
    assert first.price_per_share == pytest.approx(127.2796)
    assert first.acquired_disposed == "D"
    assert first.direct_or_indirect == "I"
    assert first.nature_of_ownership == "By Trust"
    assert first.shares_owned_following == 2683494
    assert "F4" in first.footnote_ids
    assert "F1" in filing.footnotes
    assert "F4" in filing.footnotes
    assert filing.warnings == []


def test_parse_real_cat_open_market_purchase_snapshot() -> None:
    filing = parse_form4_raw(_envelope("0001104659-26-127088"))
    assert filing.ticker == "CAT"
    assert filing.acceptance_datetime == datetime(2026, 11, 13, 21, 21, 28, tzinfo=UTC)
    assert len(filing.transactions) == 1
    txn = filing.transactions[0]
    assert txn.table == "non_derivative"
    assert txn.transaction_code == "P"
    assert txn.acquired_disposed == "A"
    assert txn.shares == 350
    assert txn.price_per_share == pytest.approx(596.1)
    assert txn.is_open_market and txn.signal_side == "buy"
    assert txn.footnote_ids == ["F1"]
    assert filing.warnings == []


def test_parse_real_derivative_and_exempt_codes_snapshot() -> None:
    filing = parse_form4_raw(_envelope("0001140361-26-048649"))
    assert filing.ticker == "AAPL"
    assert len(filing.transactions) == 4
    assert [(t.table, t.transaction_code) for t in filing.transactions] == [
        ("non_derivative", "M"),
        ("non_derivative", "F"),
        ("non_derivative", "S"),
        ("derivative", "M"),
    ]
    assert [t.signal_side for t in filing.transactions] == [None, None, "sell", None]
    assert [t.is_open_market for t in filing.transactions] == [False, False, True, False]
    assert filing.warnings == []


def test_parse_real_gift_is_not_a_signal() -> None:
    filing = parse_form4_raw(_envelope("0001140361-26-044773"))
    assert filing.ticker == "AAPL"
    assert [t.transaction_code for t in filing.transactions] == ["S", "S", "G"]
    assert [t.signal_side for t in filing.transactions] == ["sell", "sell", None]
    assert filing.transactions[2].is_open_market is False


def test_parse_namespaced_buy_and_formatted_numbers() -> None:
    filing = parse_form4_xml(
        (EDGE / "namespaced_buy.xml").read_text(encoding="utf-8"),
        ticker="acme",
        accession_no="0000000001-26-000001",
    )
    assert filing.ticker == "ACME"
    assert filing.issuer.cik == "0000123456"
    assert filing.period_of_report == date(2026, 12, 20)
    assert filing.aff10b5_one is False
    owner = filing.reporting_owners[0]
    assert owner.cik == "0000000123"
    assert owner.is_officer and not owner.is_director
    assert owner.officer_title == "Chief Executive Officer"

    txn = filing.transactions[0]
    assert txn.is_open_market and txn.signal_side == "buy"
    assert txn.shares == 1000
    assert txn.price_per_share == 25.5
    assert txn.raw_values["shares"] == "1,000"
    assert txn.raw_values["price_per_share"] == "$25.50"
    assert txn.direct_or_indirect == "I"
    assert txn.nature_of_ownership == "By Family Trust"
    assert txn.footnote_ids == ["F1"]
    assert filing.footnotes == {"F1": "Shares held by revocable trust."}
    assert filing.warnings == []


def test_signal_direction_mismatch_and_derivative_p_are_not_signals() -> None:
    filing = parse_form4_xml((EDGE / "signal_direction_mismatch.xml").read_text(encoding="utf-8"))
    assert len(filing.transactions) == 3
    assert [t.is_open_market for t in filing.transactions] == [False, False, False]
    assert all(t.signal_side is None for t in filing.transactions)
    mismatch_warnings = [w for w in filing.warnings if "not a valid signal" in w]
    assert len(mismatch_warnings) == 2
    assert "code P" in mismatch_warnings[0]
    assert "code S" in mismatch_warnings[1]


def test_exempt_and_derivative_codes_only_count_non_derivative_sale() -> None:
    filing = parse_form4_xml((EDGE / "exempt_and_derivative.xml").read_text(encoding="utf-8"))
    assert len(filing.transactions) == 7
    signals = [(t.table, t.transaction_code, t.signal_side) for t in filing.transactions if t.is_open_market]
    assert signals == [("non_derivative", "S", "sell")]
    assert all(t.signal_side is None for t in filing.transactions if t.transaction_code != "S")
    assert filing.transactions[0].table == "non_derivative"
    assert [t.table for t in filing.transactions[-3:]] == ["derivative", "derivative", "derivative"]
    assert filing.warnings == []


def test_missing_and_invalid_fields_warn_without_crashing() -> None:
    filing = parse_form4_xml(
        (EDGE / "missing_and_invalid.xml").read_text(encoding="utf-8"),
        ticker="brkn",
        accession_no="0000000001-26-000002",
    )
    assert filing.issuer.cik == "not-a-cik"
    assert filing.period_of_report is None
    assert len(filing.transactions) == 2
    first, second = filing.transactions
    assert first.transaction_date is None
    assert first.shares is None
    assert first.price_per_share is None
    assert first.acquired_disposed is None
    assert first.direct_or_indirect is None
    assert first.security_title is None
    assert not first.is_open_market
    assert second.transaction_code == "P"
    assert second.price_per_share is None
    assert second.raw_values["shares"] == "10"
    assert second.is_open_market and second.signal_side == "buy"

    joined = "\n".join(filing.warnings)
    for expected in (
        "missing periodOfReport",
        "missing reportingOwnerRelationship",
        "invalid transactionDate",
        "invalid transactionShares",
        "non-finite transactionPricePerShare",
        "invalid directOrIndirectOwnership",
        "missing transactionAcquiredDisposedCode",
        "missing securityTitle",
        "missing transactionPricePerShare for code S",
        "missing transactionPricePerShare for code P",
    ):
        assert expected in joined


def test_malformed_xml_raises_parse_error() -> None:
    with pytest.raises(Form4ParseError, match="malformed Form 4 XML"):
        parse_form4_xml(
            (EDGE / "malformed.xml").read_text(encoding="utf-8"),
            accession_no="0000000001-26-000003",
        )


# ---------------------------------------------------------------------------
# Amendment resolution (Form 4/A)
# ---------------------------------------------------------------------------
def test_real_nvda_original_is_superseded_by_4a() -> None:
    provider = _provider()
    filings = provider.filings("NVDA", as_of=date(2026, 12, 31))
    assert [f.accession_no for f in filings] == [
        "0001696841-26-000022",
        "0002152188-26-000007",
        "0002152188-26-000005",
    ]
    resolved = resolve_form4_filings(filings)
    assert [f.accession_no for f in resolved.effective] == [
        "0001696841-26-000022",
        "0002152188-26-000007",
    ]
    assert [f.accession_no for f in resolved.superseded] == ["0002152188-26-000005"]
    assert [f.accession_no for f in effective_form4_filings(filings)] == [
        "0001696841-26-000022",
        "0002152188-26-000007",
    ]
    assert [f.accession_no for f in provider.effective_filings("NVDA", as_of=date(2026, 12, 31))] == [
        "0001696841-26-000022",
        "0002152188-26-000007",
    ]


def test_latest_amendment_wins_and_duplicate_accession_collapsed() -> None:
    original = parse_form4_raw(_envelope("0002152188-26-000005"))
    amendment = parse_form4_raw(_envelope("0002152188-26-000007"))
    first_amendment = amendment.model_copy(
        update={
            "accession_no": "0002152188-26-000006",
            "acceptance_datetime": datetime(2026, 10, 1, 12, 0, tzinfo=UTC),
        }
    )
    latest = amendment.model_copy(
        update={
            "accession_no": "0002152188-26-000008",
            "acceptance_datetime": datetime(2026, 10, 20, 12, 0, tzinfo=UTC),
        }
    )
    resolved = resolve_form4_filings([original, first_amendment, latest, latest])
    assert [f.accession_no for f in resolved.effective] == ["0002152188-26-000008"]
    assert [f.accession_no for f in resolved.superseded] == [
        "0002152188-26-000005",
        "0002152188-26-000006",
    ]


def test_different_owner_or_period_amendment_is_not_merged() -> None:
    original = parse_form4_raw(_envelope("0002152188-26-000005"))
    amendment = parse_form4_raw(_envelope("0002152188-26-000007"))
    different_owner = amendment.model_copy(
        update={
            "accession_no": "0002152188-26-000009",
            "reporting_owners": [
                amendment.reporting_owners[0].model_copy(
                    update={"cik": "0002152189", "name": "OTHER OWNER"}
                )
            ],
        }
    )
    different_period = amendment.model_copy(
        update={
            "accession_no": "0002152188-26-000010",
            "period_of_report": date(2026, 9, 10),
        }
    )
    resolved = resolve_form4_filings([original, different_owner, different_period])
    assert resolved.superseded == []
    assert [f.accession_no for f in resolved.effective] == [
        "0002152188-26-000005",
        "0002152188-26-000009",
        "0002152188-26-000010",
    ]


# ---------------------------------------------------------------------------
# Provider: offline snapshots, point-in-time filter, cache provenance
# ---------------------------------------------------------------------------
def test_offline_provider_reads_real_snapshots_with_provenance() -> None:
    provider = _provider()
    expected = {
        "NVDA": {
            "0001696841-26-000022",
            "0002152188-26-000005",
            "0002152188-26-000007",
        },
        "CAT": {"0001104659-26-127088"},
        "AAPL": {"0001140361-26-048649", "0001140361-26-044773"},
    }
    for ticker, accessions in expected.items():
        raw_filings = provider.raw_filings(ticker, as_of=date(2026, 12, 31))
        assert {r.accession_no for r in raw_filings} == accessions
        for raw in raw_filings:
            assert raw.ticker == ticker
            assert raw.sha256 == hashlib.sha256(raw.raw_xml.encode("utf-8")).hexdigest()
            assert raw.document_url.startswith("https://www.sec.gov/Archives/edgar/data/")
            assert raw.retrieved_at.tzinfo is not None
            assert f"/{int(raw.issuer_cik)}/" in raw.document_url
        parsed = provider.filings(ticker, as_of=date(2026, 12, 31))
        assert {f.accession_no for f in parsed} == accessions


def test_provider_acceptance_datetime_cutoff_is_strict() -> None:
    provider = _provider()
    accession = "0001696841-26-000022"  # accepted 2026-12-16T22:04:49Z
    before = provider.filings(
        "NVDA",
        as_of=datetime(2026, 12, 16, 22, 4, 48, tzinfo=UTC),
        since=date(2026, 12, 16),
    )
    at = provider.filings(
        "NVDA",
        as_of=datetime(2026, 12, 16, 22, 4, 49, tzinfo=UTC),
        since=date(2026, 12, 16),
    )
    after = provider.filings("NVDA", as_of=date(2026, 12, 16), since=date(2026, 12, 16))
    assert before == []
    # SEC acceptance is 22:04:49.000Z, so equality includes the filing.
    assert [f.accession_no for f in at] == [accession]
    assert [f.accession_no for f in after] == [accession]


def test_provider_acceptance_is_authoritative_not_transaction_date() -> None:
    provider = _provider()
    # The 4/A was accepted 2026-10-13 for transactions dated 2026-09-09.
    oct_first = provider.filings("NVDA", as_of=date(2026, 10, 1))
    oct_13 = provider.filings("NVDA", as_of=date(2026, 10, 13))
    assert [f.accession_no for f in oct_first] == ["0002152188-26-000005"]
    assert {f.accession_no for f in oct_13} == {
        "0002152188-26-000005",
        "0002152188-26-000007",
    }


def test_provider_offline_cache_integrity_and_missing_errors(tmp_path: Path) -> None:
    cache = tmp_path / "edgar"
    shutil.copytree(FIX_EDGAR, cache)
    provider = Form4Provider(EdgarClient(offline=True, cache_dir=cache))

    envelope_path = cache / "form4" / "form4_0001104659-26-127088.json"
    payload = json.loads(envelope_path.read_text(encoding="utf-8"))
    payload["raw_xml"] = payload["raw_xml"].replace("596.1", "596.2")
    envelope_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DataUnavailableError, match="SHA-256"):
        provider.filings("CAT", as_of=date(2026, 12, 31))

    envelope_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(DataUnavailableError, match="unreadable or failed SHA-256"):
        provider.filings("CAT", as_of=date(2026, 12, 31))

    envelope_path.unlink()
    with pytest.raises(DataUnavailableError, match="no cached Form 4 XML envelope"):
        provider.filings("CAT", as_of=date(2026, 12, 31))


def test_provider_online_fetch_writes_cache_and_reuses_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "edgar"
    shutil.copytree(FIX_EDGAR, cache)
    shutil.rmtree(cache / "form4")
    client = EdgarClient(offline=False, cache_dir=cache)
    provider = Form4Provider(client)
    envelope = _envelope("0001104659-26-127088")
    calls: list[str] = []

    def fake_filing_documents(cik: str, accession_no: str, refresh: bool = False) -> list[dict]:
        assert cik == "0000018230"
        assert accession_no == envelope.accession_no
        index_path = cache / f"index_CIK{cik}_{accession_no.replace('-', '')}.json"
        return list(json.loads(index_path.read_text(encoding="utf-8"))["directory"]["item"])

    def fake_fetch_bytes(url: str) -> bytes:
        calls.append(url)
        assert url == envelope.document_url
        return envelope.raw_xml.encode("utf-8")

    monkeypatch.setattr(client, "filing_documents", fake_filing_documents)
    monkeypatch.setattr(client, "fetch_bytes", fake_fetch_bytes)

    filings = provider.filings("CAT", as_of=date(2026, 12, 31))
    assert [f.accession_no for f in filings] == [envelope.accession_no]
    assert calls == [envelope.document_url]
    cached_path = cache / "form4" / "form4_0001104659-26-127088.json"
    assert cached_path.exists()
    cached = Form4RawFiling.model_validate_json(cached_path.read_text(encoding="utf-8"))
    assert cached.sha256 == envelope.sha256
    assert cached.document_url == envelope.document_url
    assert cached.raw_xml == envelope.raw_xml

    monkeypatch.setattr(
        client,
        "fetch_bytes",
        lambda url: (_ for _ in ()).throw(AssertionError("cache should be reused")),
    )
    again = provider.filings("CAT", as_of=date(2026, 12, 31))
    assert [f.accession_no for f in again] == [envelope.accession_no]


def test_resolve_form4_document_name_prefers_index_raw_xml() -> None:
    assert (
        resolve_form4_document_name(
            "xslF345X06/wk-form4_1797026626.xml",
            [{"name": "FilingSummary.xml"}, {"name": "wk-form4_1797026626.xml"}],
        )
        == "wk-form4_1797026626.xml"
    )
    assert (
        resolve_form4_document_name(
            None,
            [{"name": "FilingSummary.xml"}, {"name": "wk-form4_1.xml"}],
        )
        == "wk-form4_1.xml"
    )
    assert resolve_form4_document_name(None, [{"name": "ownership.xml"}]) == "ownership.xml"
    with pytest.raises(DataUnavailableError, match="no XML document"):
        resolve_form4_document_name(None, [{"name": "index.html"}])
    with pytest.raises(DataUnavailableError, match="ambiguous"):
        resolve_form4_document_name(None, [{"name": "a.xml"}, {"name": "b.xml"}])


# ---------------------------------------------------------------------------
# Deterministic insider.* metrics
# ---------------------------------------------------------------------------
def test_insider_metrics_hand_calculated_windows_ceo_cluster_and_pit() -> None:
    as_of = date(2026, 6, 30)
    f1 = _filing(
        "0000000001-26-000001",
        datetime(2026, 6, 25, 20, 0, tzinfo=UTC),
        [
            _txn("P", "A", date(2026, 6, 1), 100, 10),  # 1000, in 90d + 30d
            _txn("P", "A", date(2026, 5, 31), 50, 10),  # 500, 90d only (30d boundary)
            _txn("S", "D", date(2026, 6, 2), 40, 20),  # 800
            _txn("A", "A", date(2026, 6, 1), 1000, 0),  # grant excluded
            _txn("F", "D", date(2026, 6, 2), 100, 10),  # withholding excluded
            _txn("P", "A", date(2026, 6, 1), 100, 5, table="derivative"),  # excluded
            _txn("P", "D", date(2026, 6, 1), 100, 5),  # wrong direction excluded
        ],
        owner_cik="0000000002",
        officer_title="Chief Executive Officer",
    )
    f2 = _filing(
        "0000000001-26-000002",
        datetime(2026, 6, 20, 18, 0, tzinfo=UTC),
        [
            _txn("P", "A", date(2026, 6, 10), 200, 15),  # 3000
            _txn("S", "D", date(2026, 6, 15), 10, 50),  # 500
        ],
        owner_cik="0000000003",
    )
    f3 = _filing(
        "0000000001-26-000003",
        datetime(2026, 5, 1, 12, 0, tzinfo=UTC),
        [
            _txn("P", "A", date(2026, 4, 2), 10, 100),  # 1000, in 90d
            _txn("P", "A", date(2026, 4, 1), 10, 100),  # boundary excluded
        ],
        owner_cik="0000000004",
        officer_title="Chief Financial Officer",
    )
    f4 = _filing(
        "0000000001-26-000004",
        datetime(2026, 6, 30, 23, 59, 59, tzinfo=UTC),
        [_txn("P", "A", date(2026, 6, 29), 5, 100)],  # 500, accepted on as_of date
        owner_cik="0000000005",
    )
    f5_future_acceptance = _filing(
        "0000000001-26-000005",
        datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
        [_txn("P", "A", date(2026, 6, 30), 1000, 100)],
        owner_cik="0000000006",
    )

    result = compute_insider_metrics(
        [f3, f5_future_acceptance, f1, f4, f2],
        as_of=as_of,
    )

    assert result.metric_version == INSIDER_METRIC_VERSION == "insider_v1"
    assert result.metrics == {
        "insider.open_market_buy_count_90d": 5,
        "insider.open_market_sell_count_90d": 2,
        "insider.buy_value_90d": 6000.0,
        "insider.sell_value_90d": 1300.0,
        "insider.net_open_market_buy_value_90d": 4700.0,
        "insider.cluster_buyer_count_30d": 3,
        "insider.ceo_cfo_buy_value_90d": 2500.0,
        "insider.latest_buy_age_days": 1,
        "insider.buy_sell_value_ratio_90d": pytest.approx(6000 / 1300, rel=0, abs=1e-6),
    }
    assert result.accepted_filing_count == 4
    assert result.effective_filing_count == 4
    assert result.superseded_accessions == []
    assert result.metric_sources.keys() == result.metrics.keys()
    assert set(result.metrics) <= set(INSIDER_METRIC_IDS)
    assert result.metric_sources["insider.buy_value_90d"].startswith(
        "insider_v1; SEC Form 4 non-derivative open-market P/S"
    )
    assert "(2026-04-01, 2026-06-30]" in result.metric_sources["insider.buy_value_90d"]
    assert "0000000001-26-000006" not in str(result.effective_accessions)
    assert result.warnings == []


def test_insider_metrics_transaction_date_after_as_of_is_never_counted() -> None:
    filing = _filing(
        "0000000001-26-000011",
        datetime(2026, 6, 20, 12, 0, tzinfo=UTC),
        [_txn("P", "A", date(2026, 7, 5), 10, 10)],
    )
    result = compute_insider_metrics([filing], as_of=date(2026, 6, 30))
    assert result.metrics["insider.open_market_buy_count_90d"] == 0
    assert result.metrics["insider.buy_value_90d"] == 0.0
    assert "insider.latest_buy_age_days" not in result.metrics


def test_insider_metrics_amendment_supersedes_without_double_count() -> None:
    original = _filing(
        "0000000001-26-000021",
        datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
        [_txn("P", "A", date(2026, 5, 29), 100, 10)],
        period=date(2026, 5, 29),
    )
    amendment = _filing(
        "0000000001-26-000022",
        datetime(2026, 6, 5, 12, 0, tzinfo=UTC),
        [_txn("P", "A", date(2026, 5, 29), 150, 10)],
        period=date(2026, 5, 29),
        form="4/A",
    )
    result = compute_insider_metrics([original, amendment], as_of=date(2026, 6, 30))
    assert result.accepted_filing_count == 2
    assert result.effective_filing_count == 1
    assert result.effective_accessions == ["0000000001-26-000022"]
    assert result.superseded_accessions == ["0000000001-26-000021"]
    assert result.metrics["insider.open_market_buy_count_90d"] == 1
    assert result.metrics["insider.buy_value_90d"] == 1500.0

    before_amendment = compute_insider_metrics([original, amendment], as_of=date(2026, 6, 4))
    assert before_amendment.effective_accessions == ["0000000001-26-000021"]
    assert before_amendment.metrics["insider.buy_value_90d"] == 1000.0


def test_insider_metrics_omitted_metrics_distinct_from_zero() -> None:
    no_sell = _filing(
        "0000000001-26-000031",
        datetime(2026, 6, 10, 12, 0, tzinfo=UTC),
        [_txn("P", "A", date(2026, 6, 9), 10, 5)],
    )
    result = compute_insider_metrics([no_sell], as_of=date(2026, 6, 30))
    assert result.metrics["insider.open_market_buy_count_90d"] == 1
    assert result.metrics["insider.open_market_sell_count_90d"] == 0
    assert result.metrics["insider.buy_value_90d"] == 50.0
    assert result.metrics["insider.sell_value_90d"] == 0.0
    assert result.metrics["insider.net_open_market_buy_value_90d"] == 50.0
    assert result.metrics["insider.cluster_buyer_count_30d"] == 1
    assert result.metrics["insider.ceo_cfo_buy_value_90d"] == 0.0
    assert result.metrics["insider.latest_buy_age_days"] == 21
    assert "insider.buy_sell_value_ratio_90d" not in result.metrics
    assert "insider.buy_sell_value_ratio_90d" not in result.metric_sources
    assert any("ratio omitted" in w for w in result.warnings)

    only_grant = _filing(
        "0000000001-26-000032",
        datetime(2026, 6, 10, 12, 0, tzinfo=UTC),
        [_txn("A", "A", date(2026, 6, 9), 10, 0)],
    )
    grant_result = compute_insider_metrics([only_grant], as_of=date(2026, 6, 30))
    assert grant_result.metrics == {
        "insider.open_market_buy_count_90d": 0,
        "insider.open_market_sell_count_90d": 0,
        "insider.buy_value_90d": 0.0,
        "insider.sell_value_90d": 0.0,
        "insider.net_open_market_buy_value_90d": 0.0,
        "insider.cluster_buyer_count_30d": 0,
        "insider.ceo_cfo_buy_value_90d": 0.0,
    }
    assert grant_result.metric_sources.keys() == grant_result.metrics.keys()
    assert "insider.latest_buy_age_days" not in grant_result.metrics
    assert "insider.buy_sell_value_ratio_90d" not in grant_result.metrics

    empty = compute_insider_metrics([], as_of=date(2026, 6, 30))
    assert empty.metrics == {}
    assert empty.metric_sources == {}
    assert empty.accepted_filing_count == 0
    assert empty.warnings == ["no Form 4 filings accepted on or before the as_of cutoff"]


def test_insider_metrics_joint_owners_count_cluster_and_ceo_once_per_owner() -> None:
    joint = Form4Filing(
        ticker="TEST",
        accession_no="0000000001-26-000041",
        form="4",
        filing_date=date(2026, 6, 10),
        acceptance_datetime=datetime(2026, 6, 10, 12, 0, tzinfo=UTC),
        period_of_report=date(2026, 6, 9),
        issuer=Form4Issuer(cik="0000000001", name="TEST CORP", ticker="TEST"),
        reporting_owners=[
            Form4ReportingOwner(cik="0000000010", name="ALPHA", is_officer=True, officer_title="CEO"),
            Form4ReportingOwner(
                cik="0000000020", name="BETA", is_officer=True, officer_title="CFO"
            ),
        ],
        transactions=[_txn("P", "A", date(2026, 6, 9), 10, 10)],
    )
    result = compute_insider_metrics([joint], as_of=date(2026, 6, 30))
    assert result.metrics["insider.open_market_buy_count_90d"] == 1
    assert result.metrics["insider.buy_value_90d"] == 100.0
    assert result.metrics["insider.ceo_cfo_buy_value_90d"] == 100.0
    assert result.metrics["insider.cluster_buyer_count_30d"] == 2


def test_insider_metrics_missing_signal_price_warns_and_excludes() -> None:
    filing = parse_form4_xml(
        (EDGE / "missing_and_invalid.xml").read_text(encoding="utf-8"),
        ticker="BRKN",
        accession_no="0000000001-26-000051",
        acceptance_datetime=datetime(2026, 12, 18, 22, 0, tzinfo=UTC),
    )
    result = compute_insider_metrics([filing], as_of=date(2026, 12, 31))
    assert result.metrics["insider.open_market_buy_count_90d"] == 0
    assert result.metrics["insider.buy_value_90d"] == 0.0
    assert "insider.latest_buy_age_days" not in result.metrics
    joined = "\n".join(result.warnings)
    assert "missing/invalid pricePerShare; excluded from insider metrics" in joined
    assert "invalid transactionDate" in joined
