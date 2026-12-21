"""Build offline test fixtures + pinned golden cases from live caches.

Inputs (live caches):
  data/cache/edgar/facts_CIK*.json, company_tickers.json, submissions_CIK*.json
  data/cache/prices/<TICKER>.csv

Outputs (committed, small):
  data/fixtures/edgar/facts_CIK*.json          trimmed to mapped + probe XBRL tags
  data/fixtures/edgar/company_tickers.json     watchlist tickers only
  data/fixtures/edgar/submissions_CIK*.json    recent filing columns trimmed
  data/fixtures/prices/<TICKER>.csv            daily bars (3y, watchlist + untracked discovery leaders)
  data/golden_cases.json                       pinned statements + PIT cases for 10 names

Run from the repo root:  .venv/bin/python scripts/build_fixtures.py
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from copilot.config import BENCHMARK_TICKER, DEFAULT_WATCHLIST  # noqa: E402
from copilot.engines.screener import UNTRACKED_DISCOVERY_UNIVERSE  # noqa: E402
from copilot.ingest import tag_map as tm  # noqa: E402
from copilot.ingest.edgar import CIK_ALIASES, EdgarClient, EdgarProvider  # noqa: E402
from copilot.schemas.financials import MONETARY_FIELDS, RatioSet  # noqa: E402

CACHE_EDGAR = ROOT / "data" / "cache" / "edgar"
CACHE_PRICES = ROOT / "data" / "cache" / "prices"
FIX_EDGAR = ROOT / "data" / "fixtures" / "edgar"
FIX_PRICES = ROOT / "data" / "fixtures" / "prices"
GOLDEN_PATH = ROOT / "data" / "golden_cases.json"

AS_OF = date(2026, 12, 20)
MAX_SUBMISSION_ROWS = 400

SUBMISSION_COLUMNS = (
    "accessionNumber",
    "form",
    "filingDate",
    "acceptanceDateTime",
    "reportDate",
    "items",
    "primaryDocument",
    "primaryDocDescription",
)


def relevant_tags() -> set[str]:
    tags: set[str] = set()
    for names in tm.TAG_PREFERENCES.values():
        tags.update(names)
    tags.update(tm.CASH_FLOW_CASH_TAGS)
    tags.update(tm.DEBT_LONG_TERM_TOTAL_TAGS)
    tags.update(tm.DEBT_LONG_TERM_NONCURRENT_TAGS)
    tags.update(tm.DEBT_LONG_TERM_CURRENT_TAGS)
    tags.update(tm.DEBT_SHORT_TERM_TAGS)
    tags.update(tm.EQUITY_INCLUDING_NCI_TAGS)
    tags.update(tm.DA_COMPONENT_TAGS)
    # probe tags used by annual_period_ends
    tags.update(
        {
            "Assets",
            "NetCashProvidedByUsedInOperatingActivities",
            "NetIncomeLoss",
            "Revenues",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
        }
    )
    return tags


def trim_companyfacts(facts: dict[str, Any], keep_tags: set[str]) -> dict[str, Any]:
    gaap = facts.get("facts", {}).get("us-gaap", {})
    trimmed = {tag: node for tag, node in gaap.items() if tag in keep_tags}
    return {
        "cik": facts.get("cik"),
        "entityName": facts.get("entityName"),
        "facts": {"us-gaap": trimmed},
    }


def trim_submissions(sub: dict[str, Any]) -> dict[str, Any]:
    recent = sub.get("filings", {}).get("recent", {})
    out_cols: dict[str, list[Any]] = {}
    for col in SUBMISSION_COLUMNS:
        values = list(recent.get(col, []))
        out_cols[col] = values[:MAX_SUBMISSION_ROWS]
    return {
        "cik": sub.get("cik"),
        "name": sub.get("name"),
        "tickers": sub.get("tickers", []),
        "filings": {"recent": out_cols},
    }


def monetary_dump(st: Any) -> dict[str, float | None]:
    return {f: getattr(st, f) for f in MONETARY_FIELDS}


def ratios_dump(r: Any) -> dict[str, float | None]:
    fields = [f for f in RatioSet.model_fields if f not in {"ticker", "period_end"}]
    return {f: getattr(r, f) for f in fields}


def main() -> None:
    client = EdgarClient(offline=True, cache_dir=CACHE_EDGAR)
    provider = EdgarProvider(client)
    keep_tags = relevant_tags()

    # ---- company_tickers.json (watchlist only) ----
    raw_tickers = json.loads((CACHE_EDGAR / "company_tickers.json").read_text(encoding="utf-8"))
    watch_entries: dict[str, Any] = {}
    for k, v in raw_tickers.items():
        if str(v.get("ticker", "")).upper() in set(DEFAULT_WATCHLIST) | set(CIK_ALIASES):
            watch_entries[k] = v
    # ensure XOM maps to its current SEC CIK (the holding company) in fixtures too
    FIX_EDGAR.mkdir(parents=True, exist_ok=True)
    (FIX_EDGAR / "company_tickers.json").write_text(json.dumps(watch_entries, indent=1), encoding="utf-8")

    candidate_ciks: set[str] = set()
    for ticker in DEFAULT_WATCHLIST:
        candidate_ciks.update(provider.candidate_ciks(ticker))

    # ---- facts ----
    for cik in sorted(candidate_ciks):
        src = CACHE_EDGAR / f"facts_CIK{cik}.json"
        if not src.exists():
            print(f"[skip] no cached facts for CIK {cik}")
            continue
        facts = json.loads(src.read_text(encoding="utf-8"))
        trimmed = trim_companyfacts(facts, keep_tags)
        dst = FIX_EDGAR / f"facts_CIK{cik}.json"
        dst.write_text(json.dumps(trimmed), encoding="utf-8")
        print(f"facts CIK {cik}: {dst.stat().st_size / 1024:.0f} KB  ({trimmed['entityName']})")

    # ---- submissions ----
    for cik in sorted(candidate_ciks):
        src = CACHE_EDGAR / f"submissions_CIK{cik}.json"
        if not src.exists():
            print(f"[warn] no cached submissions for CIK {cik}")
            continue
        sub = json.loads(src.read_text(encoding="utf-8"))
        dst = FIX_EDGAR / f"submissions_CIK{cik}.json"
        dst.write_text(json.dumps(trim_submissions(sub)), encoding="utf-8")
        print(f"submissions CIK {cik}: {dst.stat().st_size / 1024:.0f} KB ({sub.get('name')})")

    # ---- prices ----
    # Watchlist + benchmark + untracked leaders so offline Discovery scans work
    # without touching the network (only fixtures are committed).
    FIX_PRICES.mkdir(parents=True, exist_ok=True)
    for ticker in (*DEFAULT_WATCHLIST, BENCHMARK_TICKER, *UNTRACKED_DISCOVERY_UNIVERSE):
        src = CACHE_PRICES / f"{ticker}.csv"
        if not src.exists():
            print(f"[warn] no cached prices for {ticker}")
            continue
        shutil.copyfile(src, FIX_PRICES / f"{ticker}.csv")
    print("prices copied:", sorted(p.name for p in FIX_PRICES.glob("*.csv")))

    # ---- golden cases (computed from the trimmed offline fixtures) ----
    fix_client = EdgarClient(offline=True, cache_dir=FIX_EDGAR)
    fix_provider = EdgarProvider(fix_client)
    cases: list[dict[str, Any]] = []
    for ticker in DEFAULT_WATCHLIST:
        bundle = fix_provider.get_bundle(ticker, as_of=AS_OF)
        st, audit, ratios = bundle.statement, bundle.audit, bundle.ratios
        missing = [f for f in MONETARY_FIELDS if getattr(st, f) is None]
        ends = bundle.available_period_ends
        pit: dict[str, Any] | None = None
        if len(ends) >= 2:
            pit_as_of = st.filed_date - timedelta(days=1)
            pit_bundle = fix_provider.get_bundle(ticker, as_of=pit_as_of)
            assert pit_bundle.statement.period_end == ends[1], (
                ticker,
                pit_bundle.statement.period_end,
                ends[1],
            )
            pit = {
                "as_of": pit_as_of.isoformat(),
                "period_end": pit_bundle.statement.period_end.isoformat(),
                "filed_date": pit_bundle.statement.filed_date.isoformat(),
                "accession_no": pit_bundle.statement.accession_no,
                "form_type": pit_bundle.statement.form_type,
                "expected": monetary_dump(pit_bundle.statement),
                "identities_passed": pit_bundle.audit.identities_passed,
            }
        cases.append(
            {
                "ticker": ticker,
                "cik": bundle.cik,
                "as_of": AS_OF.isoformat(),
                "period_end": st.period_end.isoformat(),
                "period_start": st.period_start.isoformat(),
                "filed_date": st.filed_date.isoformat(),
                "accession_no": st.accession_no,
                "form_type": st.form_type,
                "expected": monetary_dump(st),
                "expected_raw_tags": st.raw_tags,
                "identities_passed": audit.identities_passed,
                "balance_sheet_diff": audit.balance_sheet_diff,
                "cash_flow_diff": audit.cash_flow_diff,
                "passed_checks": audit.passed_checks,
                "warnings": audit.warnings,
                "missing_fields": missing,
                "ratios": ratios_dump(ratios),
                "pit_case": pit,
            }
        )
        print(
            f"case {ticker}: period_end={st.period_end} form={st.form_type} filed={st.filed_date} "
            f"identities={audit.identities_passed} missing={missing}"
        )

    golden = {
        "version": 1,
        "generated_at": AS_OF.isoformat(),
        "source": "SEC EDGAR companyfacts (10-K annual facts; 10-Q comparative fallback for a few instant fields) + yfinance daily bars, cached 2026-12-20",
        "as_of": AS_OF.isoformat(),
        "cases": cases,
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=1), encoding="utf-8")
    print(f"golden cases written: {GOLDEN_PATH} ({len(cases)} cases)")


if __name__ == "__main__":
    main()
