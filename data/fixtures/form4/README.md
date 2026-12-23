# Form 4 fixture corpus

This corpus exercises the narrow, dependency-free Form 4 / 4/A ingestion path.
It contains real SEC public filings plus synthetic XML for malformed and
ambiguous edge cases. No live network access or third-party SEC library is
needed by tests.

## Real filing snapshots (`edgar/`)

Each snapshot is an offline cache tree for `Form4Provider`:
`company_tickers.json`, trimmed `submissions_CIK*.json`, one filing
`index_CIK*_*.json`, and a provenance envelope
`form4/form4_<accession>.json` containing the raw XML, source URL, retrieval
timestamp and SHA-256 of the raw XML text.

| Ticker | Accession | Form | Acceptance (UTC) | Why it is included |
| --- | --- | --- | --- | --- |
| NVDA | 0001696841-26-000022 | 4 | 2026-12-16T22:04:49Z | Multi-row open-market sales, weighted-average prices, footnotes, holdings row |
| CAT | 0001104659-26-127088 | 4 | 2026-11-13T21:21:28Z | Open-market purchase (`P`) with price |
| AAPL | 0001140361-26-048649 | 4 | 2026-12-17T23:33:55Z | Derivative option exercise (`M`) plus non-derivative `M`/`F`/`S` rows |
| AAPL | 0001140361-26-044773 | 4 | 2026-11-18T23:30:10Z | Open-market sales plus a gift (`G`) that must not count as a signal |
| NVDA | 0002152188-26-000005 | 4 | 2026-09-11T21:04:47Z | Original grant (`A`) amended later |
| NVDA | 0002152188-26-000007 | 4/A | 2026-10-13T21:09:29Z | Amendment restating the same owner/period; supersedes the original |

Sources are SEC EDGAR Archives, e.g.
`https://www.sec.gov/Archives/edgar/data/1045810/000169684126000022/index.json`.
Snapshots were captured for deterministic tests; timestamps in the cache
envelopes preserve the SEC acceptance datetimes.

## Synthetic edge cases (`edge_cases/`)

* `namespaced_buy.xml` — XML namespace, character references, comma/dollar
  formatted numbers, officer relationship, indirect ownership and footnote.
* `signal_direction_mismatch.xml` — `P`/`S` with the wrong acquired/disposed
  direction and a `P` inside the derivative table; all must be excluded from
  open-market signals with explicit warnings where applicable.
* `exempt_and_derivative.xml` — grants (`A`), tax withholding (`F`), gifts
  (`G`), option exercise (`M`) and derivative `M`/`P`/`S` rows alongside one
  genuine non-derivative open-market sale.
* `missing_and_invalid.xml` — missing relationship/fields, invalid CIK, date,
  numeric values, non-finite price, missing price for a signal code and invalid
  ownership direction; parser must emit warnings instead of crashing.
* `malformed.xml` — truncated XML that must raise `Form4ParseError`.

## Point-in-time rule

Eligibility is decided by SEC acceptance datetime (UTC end-of-day fallback when
acceptance is unavailable), never by `transactionDate` or `periodOfReport`.
Window calculations use the transaction date only after the filing is already
public under that acceptance cutoff.
