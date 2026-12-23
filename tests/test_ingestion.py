"""Offline ingestion tests: golden-statement replay, point-in-time, prices, news."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from datetime import time as dt_time
from pathlib import Path

import pandas as pd
import pytest

from copilot.config import DEFAULT_WATCHLIST
from copilot.ingest import edgar as edgar_mod
from copilot.ingest.base import MarketDataProvider, NewsProvider, StatementProvider
from copilot.ingest.edgar import (
    EdgarClient,
    EdgarProvider,
    classify_8k_items,
    is_event_filing,
    parse_full_text_hits,
)
from copilot.ingest.market_data import (
    CSVProvider,
    MarketDataError,
    YFinanceProvider,
    _auto_adjust_frame,
    _meta_session,
    _patch_last_close,
    normalize_prices,
)
from copilot.ingest.news import (
    NewsAggregator,
    NewsError,
    RSSClient,
    RSSFeed,
    parse_rss,
    to_utc,
)
from copilot.ingest.tag_map import DataUnavailableError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
FIX_EDGAR = FIXTURES / "edgar"
FIX_PRICES = FIXTURES / "prices"
GOLDEN_PATH = ROOT / "data" / "golden_cases.json"


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def offline_provider() -> EdgarProvider:
    return EdgarProvider(EdgarClient(offline=True, cache_dir=FIX_EDGAR))


def _offline_provider() -> EdgarProvider:
    return EdgarProvider(EdgarClient(offline=True, cache_dir=FIX_EDGAR))


# ---------------------------------------------------------------------------
# Golden statements (10 watchlist names)
# ---------------------------------------------------------------------------
def test_golden_cases_cover_exactly_the_watchlist(golden: dict) -> None:
    assert [c["ticker"] for c in golden["cases"]] == list(DEFAULT_WATCHLIST)


def test_golden_statements_replay_offline(golden: dict, offline_provider: EdgarProvider) -> None:
    failed: list[str] = []
    for case in golden["cases"]:
        ticker = case["ticker"]
        bundle = offline_provider.get_bundle(ticker, as_of=date.fromisoformat(case["as_of"]))
        st, audit, ratios = bundle.statement, bundle.audit, bundle.ratios

        assert bundle.cik == case["cik"], ticker
        assert st.period_end.isoformat() == case["period_end"], ticker
        assert st.period_start is not None and st.period_start.isoformat() == case["period_start"], ticker
        assert st.filed_date.isoformat() == case["filed_date"], ticker
        assert st.accession_no == case["accession_no"], ticker
        assert st.form_type == case["form_type"], ticker

        for field, expected in case["expected"].items():
            actual = getattr(st, field)
            if expected is None:
                assert actual is None, f"{ticker}.{field}: expected None got {actual}"
            else:
                assert actual == pytest.approx(expected, rel=1e-12, abs=1e-6), f"{ticker}.{field}"
        assert st.raw_tags == case["expected_raw_tags"], ticker

        missing = sorted(f for f, v in case["expected"].items() if v is None)
        assert missing == sorted(case["missing_fields"]), ticker

        if not audit.identities_passed or audit.passed_checks != case["passed_checks"]:
            failed.append(ticker)
        assert audit.identities_passed, f"{ticker}: {audit.warnings}"
        assert audit.balance_sheet_diff == pytest.approx(0.0, abs=1e-6), ticker
        assert audit.cash_flow_diff == pytest.approx(0.0, abs=1e-6), ticker
        assert audit.passed_checks == case["passed_checks"], ticker

        for ratio_field, expected in case["ratios"].items():
            actual = getattr(ratios, ratio_field)
            if expected is None:
                assert actual is None, f"{ticker}.{ratio_field}"
            else:
                assert actual == pytest.approx(expected, rel=1e-9), f"{ticker}.{ratio_field}"
    assert failed == []


def test_golden_pit_cases_replay_offline(golden: dict, offline_provider: EdgarProvider) -> None:
    for case in golden["cases"]:
        pit = case["pit_case"]
        assert pit is not None, case["ticker"]
        as_of = date.fromisoformat(pit["as_of"])
        bundle = offline_provider.get_bundle(case["ticker"], as_of=as_of)
        st = bundle.statement

        assert st.as_of_date == as_of
        assert st.period_end.isoformat() == pit["period_end"]
        assert st.period_end.isoformat() != case["period_end"], "PIT case must not see the later filing"
        assert st.filed_date.isoformat() == pit["filed_date"]
        assert st.accession_no == pit["accession_no"]
        assert st.form_type == pit["form_type"]
        assert st.filed_date <= as_of
        assert bundle.audit.identities_passed == pit["identities_passed"]
        assert bundle.audit.identities_passed

        for field, expected in pit["expected"].items():
            actual = getattr(st, field)
            if expected is None:
                assert actual is None, f"{case['ticker']} PIT.{field}"
            else:
                assert actual == pytest.approx(expected, rel=1e-12, abs=1e-6), f"{case['ticker']} PIT.{field}"


def test_all_ten_watchlist_identities_pass(offline_provider: EdgarProvider) -> None:
    as_of = date(2026, 12, 20)
    passed = 0
    for ticker in DEFAULT_WATCHLIST:
        bundle = offline_provider.get_bundle(ticker, as_of=as_of)
        assert bundle.audit.balance_sheet_diff == pytest.approx(0.0, abs=1e-6), ticker
        assert bundle.audit.cash_flow_diff == pytest.approx(0.0, abs=1e-6), ticker
        passed += int(bundle.audit.identities_passed)
    assert passed == len(DEFAULT_WATCHLIST) == 10


def test_xom_predecessor_cik_resolution_and_filing_merge(offline_provider: EdgarProvider) -> None:
    assert offline_provider.candidate_ciks("XOM") == ["0000034088", "0002115436"]
    bundle = offline_provider.get_bundle("XOM", as_of=date(2026, 12, 20))
    assert bundle.cik == "0000034088"
    assert bundle.statement.form_type == "10-K"
    assert bundle.audit.identities_passed

    # Filings from both CIKs are merged: the holding-company reorg 8-K lives under the old CIK.
    filings = offline_provider.filings(
        "XOM", forms=("8-K",), since=date(2026, 6, 1), until=date(2026, 12, 20)
    )
    reorg = [f for f in filings if f.filing_date == date(2026, 7, 1)]
    assert reorg, "expected the 2026-07-01 reorganisation 8-K"
    assert "2.01" in reorg[0].items
    assert is_event_filing(reorg[0])
    # Newest first ordering.
    dates = [f.filing_date for f in filings]
    assert dates == sorted(dates, reverse=True)


def test_offline_mode_without_cache_raises_data_unavailable(tmp_path: Path) -> None:
    provider = EdgarProvider(EdgarClient(offline=True, cache_dir=tmp_path))
    with pytest.raises(DataUnavailableError):
        provider.get_statement("NVDA", as_of=date(2026, 12, 20))


def test_filings_filter_by_form_since_until_limit(offline_provider: EdgarProvider) -> None:
    all_8k = offline_provider.filings(
        "NVDA", forms=("8-K",), since=date(2026, 1, 1), until=date(2026, 12, 20)
    )
    assert all_8k and all(f.form == "8-K" for f in all_8k)
    assert all(date(2026, 1, 1) <= f.filing_date <= date(2026, 12, 20) for f in all_8k)
    limited = offline_provider.filings(
        "NVDA", forms=("8-K",), since=date(2026, 1, 1), until=date(2026, 12, 20), limit=2
    )
    assert len(limited) == 2
    assert [f.accession_no for f in limited] == [f.accession_no for f in all_8k[:2]]
    assert all(f.url and "sec.gov/Archives/edgar/data" in f.url for f in all_8k)


# ---------------------------------------------------------------------------
# 8-K news
# ---------------------------------------------------------------------------
def test_eight_k_news_point_in_time(offline_provider: EdgarProvider) -> None:
    # The NVDA 2026-11-17 8-K (Item 2.02 earnings) must be hidden just before acceptance.
    before = datetime(2026, 11, 16, 23, 59, tzinfo=UTC)
    news_before = offline_provider.eight_k_news("NVDA", as_of=before, since=date(2026, 1, 1), limit=50)
    assert news_before
    assert all(n.published_at <= before for n in news_before)
    assert not any(n.published_at.date() == date(2026, 11, 17) for n in news_before)

    after = datetime(2026, 11, 18, 0, 0, tzinfo=UTC)
    news_after = offline_provider.eight_k_news("NVDA", as_of=after, since=date(2026, 1, 1), limit=50)
    earnings = [n for n in news_after if n.published_at.date() == date(2026, 11, 17)]
    assert len(earnings) == 1
    item = earnings[0]
    assert item.source == "SEC EDGAR 8-K"
    assert item.materiality == "high"
    assert item.form_type == "8-K"
    assert item.accession_no and item.accession_no in (item.id or "")
    assert "2.02" in item.title
    assert item.tickers == ["NVDA"]
    # Newest first
    published = [n.published_at for n in news_after]
    assert published == sorted(published, reverse=True)


def test_eight_k_news_accepts_plain_date_as_of_end_of_day(offline_provider: EdgarProvider) -> None:
    news = offline_provider.eight_k_news("NVDA", as_of=date(2026, 11, 17), since=date(2026, 11, 1), limit=50)
    assert any(n.published_at.date() == date(2026, 11, 17) for n in news)
    cutoff = datetime.combine(date(2026, 11, 17), dt_time(23, 59, 59), tzinfo=UTC)
    assert all(n.published_at <= cutoff for n in news)


def test_classify_8k_items_materiality() -> None:
    assert classify_8k_items(["2.02", "9.01"])[0] == "high"
    assert classify_8k_items(["5.02", "9.01"])[0] == "medium"
    assert classify_8k_items(["8.01"])[0] == "low"
    assert classify_8k_items([]) == ("medium", "Other event", "no recognized 8-K item codes")
    assert classify_8k_items(["9.99"])[0] == "medium"
    mat, title, reason = classify_8k_items(["5.02", "8.01"])
    assert mat == "medium" and "5.02" in title and "8.01" in title and "5.02" in reason


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
def test_csv_provider_loads_and_truncates_point_in_time() -> None:
    provider = CSVProvider(FIX_PRICES)
    full = provider.get_prices("NVDA")
    assert len(full) > 500
    assert list(full.columns[:4]) == ["open", "high", "low", "close"]
    assert isinstance(full.index, pd.DatetimeIndex)
    assert full.index.tz is None
    assert full.index.is_monotonic_increasing

    as_of = date(2026, 6, 15)
    cut = provider.get_prices("NVDA", as_of=as_of)
    assert cut.index.max() <= pd.Timestamp(as_of)
    assert cut.index.max() >= pd.Timestamp(as_of) - pd.Timedelta(days=4)
    assert len(cut) < len(full)
    # Values before as_of are identical (no recomputation / leakage).
    pd.testing.assert_frame_equal(cut, full.loc[full.index <= pd.Timestamp(as_of)])

    with pytest.raises(MarketDataError):
        provider.get_prices("NOPE")


def test_yfinance_provider_offline_falls_back_to_fixture_csvs(tmp_path: Path) -> None:
    provider = YFinanceProvider(cache_dir=tmp_path / "prices", offline=True, fallback_dir=FIX_PRICES)
    df = provider.get_prices("msft", as_of=date(2026, 12, 18))
    assert len(df) == 753
    assert df.index[-1] == pd.Timestamp("2026-12-18")
    bench = provider.get_prices("SPY", as_of=date(2026, 12, 18))
    assert bench.index[-1] == df.index[-1]

    short = provider.get_prices("MSFT", as_of=date(2025, 12, 31))
    assert short.index.max() <= pd.Timestamp("2025-12-31")

    with pytest.raises(MarketDataError):
        provider.get_prices("MISSING")


def test_yfinance_provider_uses_fresh_cache_without_network(tmp_path: Path) -> None:
    cache = tmp_path / "prices"
    cache.mkdir()
    (cache / "AAPL.csv").write_text((FIX_PRICES / "AAPL.csv").read_text(encoding="utf-8"), encoding="utf-8")
    provider = YFinanceProvider(cache_dir=cache, offline=False, cache_ttl_hours=999.0)
    df = provider.get_prices("AAPL")
    assert len(df) == 753
    assert provider.last_error is None  # fresh cache short-circuited the network


def test_normalize_prices_handles_raw_yfinance_shape() -> None:
    idx = pd.date_range("2025-01-02", periods=3, freq="B", tz="America/New_York")
    raw = pd.DataFrame(
        {
            "Open": [1.0, 2.0, 3.0],
            "High": [1.5, 2.5, 3.5],
            "Low": [0.5, 1.5, 2.5],
            "Close": [1.2, 2.2, 3.2],
            "Volume": [100.0, 200.0, 300.0],
            "Dividends": [0.0, 0.0, 0.0],
            "Stock Splits": [0.0, 0.0, 0.0],
        },
        index=idx,
    )
    out = normalize_prices(raw)
    assert list(out.columns) == ["open", "high", "low", "close", "volume"]
    assert out.index.tz is None
    assert str(out.index[0]) == "2025-01-02 00:00:00"

    dup = pd.concat([out, out.iloc[[0]].assign(close=99.0)])
    deduped = normalize_prices(dup)
    assert len(deduped) == 3
    assert deduped.loc[pd.Timestamp("2025-01-02"), "close"] == 99.0

    with pytest.raises(MarketDataError):
        normalize_prices(out.drop(columns=["high"]))


def test_patch_last_close_uses_quote_metadata_only_for_matching_session() -> None:
    idx = pd.to_datetime(["2026-12-21", "2026-12-22"])
    raw = pd.DataFrame(
        {
            "Open": [100.0, 101.0],
            "High": [101.0, 102.0],
            "Low": [99.0, 100.0],
            "Close": [100.5, float("nan")],
            "Adj Close": [100.5, float("nan")],
            "Volume": [10.0, 20.0],
        },
        index=idx,
    )
    meta = {
        "regularMarketPrice": 101.75,
        "regularMarketTime": pd.Timestamp("2026-12-22 16:00:00-0500", tz="America/New_York"),
        "exchangeTimezoneName": "America/New_York",
    }
    patched = _patch_last_close(raw, meta, patch_adj_close=True)
    assert patched is not None
    assert patched["Close"].iloc[-1] == 101.75
    assert patched["Adj Close"].iloc[-1] == 101.75
    assert _meta_session(meta) == date(2026, 12, 22)

    # A stale quote from a different session must never fill the new bar.
    stale = dict(
        meta,
        regularMarketTime=pd.Timestamp("2026-12-21 16:00:00-0500", tz="America/New_York"),
    )
    stale_result = _patch_last_close(raw, stale)
    assert stale_result is not None and pd.isna(stale_result["Close"].iloc[-1])

    # A row that already has a close is left untouched.
    complete = raw.copy()
    complete.iloc[-1, complete.columns.get_loc("Close")] = 101.5
    complete_result = _patch_last_close(complete, meta)
    assert complete_result is not None and complete_result["Close"].iloc[-1] == 101.5


def test_auto_adjust_frame_matches_adj_close_ratio() -> None:
    idx = pd.to_datetime(["2026-12-21", "2026-12-22"])
    raw = pd.DataFrame(
        {
            "Open": [100.0, 110.0],
            "High": [102.0, 112.0],
            "Low": [98.0, 108.0],
            "Close": [100.0, 110.0],
            "Adj Close": [50.0, 110.0],
            "Volume": [10.0, 20.0],
        },
        index=idx,
    )
    out = _auto_adjust_frame(raw)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert out["Open"].tolist() == [50.0, 110.0]
    assert out["Close"].tolist() == [50.0, 110.0]
    assert out["Volume"].tolist() == [10.0, 20.0]


# ---------------------------------------------------------------------------
# RSS / Atom news + aggregator
# ---------------------------------------------------------------------------
RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Test IR</title>
<item><title>NVDA announces Q3 results</title><link>https://example.com/1</link>
<guid>g1</guid><pubDate>Tue, 17 Nov 2026 21:05:00 GMT</pubDate>
<description>&lt;p&gt;Revenue &lt;b&gt;beat&lt;/b&gt; estimates.&lt;/p&gt;</description></item>
<item><title>Older item</title><link>https://example.com/2</link>
<pubDate>Mon, 16 Nov 2026 08:00:00 -0500</pubDate><description>old</description></item>
<item><title>No timestamp item</title><link>https://example.com/3</link></item>
</channel></rss>"""

ATOM_SAMPLE = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>IR Atom</title>
<entry><title>Dividend declared</title><link href="https://example.com/a1"/>
<id>tag:example.com,2026:a1</id><updated>2026-11-18T14:30:00Z</updated>
<summary type="html">Board declares dividend</summary></entry>
<entry><title>Undated entry</title><link href="https://example.com/a2"/></entry>
</feed>"""


def test_parse_rss_normalizes_to_utc_and_drops_undated_items() -> None:
    items = parse_rss(RSS_SAMPLE, source="Test IR", tickers=["nvda"])
    assert len(items) == 2
    newest, older = items
    assert newest.title == "NVDA announces Q3 results"
    assert newest.summary == "Revenue beat estimates."
    assert newest.published_at == datetime(2026, 11, 17, 21, 5, tzinfo=UTC)
    assert newest.published_at.tzinfo == UTC
    assert newest.tickers == ["NVDA"]
    assert newest.url == "https://example.com/1"
    assert newest.id.startswith("rss-")
    # -0500 offset converted to UTC
    assert older.published_at == datetime(2026, 11, 16, 13, 0, tzinfo=UTC)
    assert items == sorted(items, key=lambda i: i.published_at, reverse=True)

    atom = parse_rss(ATOM_SAMPLE, source="IR Atom", tickers=["MSFT"])
    assert len(atom) == 1
    assert atom[0].title == "Dividend declared"
    assert atom[0].url == "https://example.com/a1"
    assert atom[0].published_at == datetime(2026, 11, 18, 14, 30, tzinfo=UTC)
    assert atom[0].id.startswith("atom-")

    with pytest.raises(NewsError):
        parse_rss("<not-xml", source="bad")


def test_to_utc_variants() -> None:
    assert to_utc("2026-11-17T21:05:00Z") == datetime(2026, 11, 17, 21, 5, tzinfo=UTC)
    assert to_utc("Tue, 17 Nov 2026 21:05:00 GMT") == datetime(2026, 11, 17, 21, 5, tzinfo=UTC)
    assert to_utc("2026-11-17 21:05:00") == datetime(2026, 11, 17, 21, 5, tzinfo=UTC)
    assert to_utc(datetime(2026, 11, 17, 21, 5)) == datetime(2026, 11, 17, 21, 5, tzinfo=UTC)
    assert to_utc("not a date") is None
    assert to_utc(None) is None
    assert to_utc("") is None


def test_news_aggregator_rss_point_in_time_filter(tmp_path: Path) -> None:
    feed_url = "https://example.com/ir.rss"
    client = RSSClient(cache_dir=tmp_path, offline=True)
    cache_path = client._cache_path(feed_url)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(RSS_SAMPLE, encoding="utf-8")

    agg = NewsAggregator(
        edgar=None,
        rss_client=client,
        rss_feeds=[RSSFeed(name="Test IR", url=feed_url, tickers=["NVDA"])],
    )
    assert isinstance(agg, NewsProvider)

    # Cutoff just before the Q3 item: only the older item is visible.
    cutoff = datetime(2026, 11, 17, 12, 0, tzinfo=UTC)
    news = agg.get_news(["NVDA"], as_of=cutoff)
    assert [n.title for n in news] == ["Older item"]
    assert all(n.published_at <= cutoff for n in news)

    # After the Q3 item both are visible, newest first.
    later = datetime(2026, 11, 18, 0, 0, tzinfo=UTC)
    news2 = agg.get_news(["NVDA"], as_of=later)
    assert [n.title for n in news2] == ["NVDA announces Q3 results", "Older item"]

    # `since` lower bound is inclusive on the UTC calendar date.
    news3 = agg.get_news(["NVDA"], as_of=later, since=date(2026, 11, 17))
    assert [n.title for n in news3] == ["NVDA announces Q3 results"]

    # Feed tagged for another ticker is not included.
    assert agg.get_news(["MSFT"], as_of=later) == []

    # limit truncates after sorting.
    assert len(agg.get_news(["NVDA"], as_of=later, limit=1)) == 1


def test_news_aggregator_combines_edgar_and_rss_with_strict_cutoff(
    tmp_path: Path, offline_provider: EdgarProvider
) -> None:
    feed_url = "https://example.com/nvda.rss"
    xml = RSS_SAMPLE.replace("2026-11-17 21:05:00", "x")  # keep pubDate form; no change needed
    client = RSSClient(cache_dir=tmp_path, offline=True)
    cache_path = client._cache_path(feed_url)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(xml, encoding="utf-8")

    agg = NewsAggregator(
        edgar=offline_provider,
        rss_client=client,
        rss_feeds=[RSSFeed(name="Test IR", url=feed_url, tickers=["NVDA"])],
    )
    cutoff = datetime(2026, 11, 18, 0, 0, tzinfo=UTC)
    news = agg.get_news(["NVDA"], as_of=cutoff, since=date(2026, 11, 1))
    assert all(n.published_at <= cutoff for n in news)
    sources = {n.source for n in news}
    assert "SEC EDGAR 8-K" in sources and "Test IR" in sources
    # Newest first across sources.
    times = [n.published_at for n in news]
    assert times == sorted(times, reverse=True)
    # No duplicate IDs.
    ids = [n.id for n in news]
    assert len(ids) == len(set(ids))


def test_rss_client_offline_without_cache_raises(tmp_path: Path) -> None:
    client = RSSClient(cache_dir=tmp_path / "empty", offline=True)
    with pytest.raises(NewsError):
        client.fetch("https://example.com/missing.rss")


# ---------------------------------------------------------------------------
# EDGAR full-text search parsing
# ---------------------------------------------------------------------------
def test_parse_full_text_hits_normalizes_and_filters_until() -> None:
    payload = {
        "hits": {
            "total": {"value": 3},
            "hits": [
                {
                    "_id": "0001045810-26-000056:exhibit991.htm",
                    "_source": {
                        "ciks": ["0001045810"],
                        "display_names": ["NVIDIA CORP  (NVDA)  (CIK 0001045810)"],
                        "form": "8-K",
                        "file_date": "2026-11-17",
                        "adsh": "0001045810-26-000056",
                        "file_description": "EX-99.1",
                    },
                },
                {
                    "_id": "0000320193-26-000099:aapl-20261101.htm",
                    "_source": {
                        "ciks": ["0000320193"],
                        "display_names": ["Apple Inc.  (AAPL)"],
                        "form": "8-K",
                        "file_date": "2026-12-01",
                    },
                },
                {
                    "_id": "bad-entry",
                    "_source": {"ciks": ["1"], "form": "8-K", "file_date": ""},
                },
            ],
        }
    }
    hits = parse_full_text_hits(payload, until=date(2026, 11, 30))
    assert len(hits) == 1
    h = hits[0]
    assert h.accession_no == "0001045810-26-000056"
    assert h.cik == "0001045810"
    assert h.form == "8-K"
    assert h.file_date == date(2026, 11, 17)
    assert h.document == "exhibit991.htm"
    assert h.url == "https://www.sec.gov/Archives/edgar/data/1045810/000104581026000056/exhibit991.htm"
    assert h.description == "EX-1" or h.description == "EX-99.1"

    all_hits = parse_full_text_hits(payload, limit=5)
    assert len(all_hits) == 2
    assert len(parse_full_text_hits(payload, limit=1)) == 1


def test_edgar_client_full_text_search_uses_cache(offline_provider: EdgarProvider, tmp_path: Path) -> None:
    # No cached FTS payload in fixtures -> offline call must raise, never hit the network.
    with pytest.raises(DataUnavailableError):
        offline_provider.client.full_text_search("NVIDIA", end=date(2026, 11, 30))


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------
def test_providers_satisfy_protocols(offline_provider: EdgarProvider) -> None:
    assert isinstance(offline_provider, StatementProvider)
    assert isinstance(CSVProvider(FIX_PRICES), MarketDataProvider)
    assert isinstance(YFinanceProvider(offline=True), MarketDataProvider)
    assert isinstance(NewsAggregator(edgar=offline_provider), NewsProvider)
    assert edgar_mod.EdgarProvider is EdgarProvider
