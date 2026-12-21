"""Fetch and report EDGAR fundamentals + price data for the watchlist (live connectivity check).

Run inside WSL from the repository root:

    .venv/bin/python scripts/fetch_watchlist.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from copilot.config import BENCHMARK_TICKER, DEFAULT_WATCHLIST  # noqa: E402
from copilot.ingest.edgar import EdgarClient, EdgarProvider  # noqa: E402
from copilot.ingest.market_data import YFinanceProvider  # noqa: E402
from copilot.schemas.financials import MONETARY_FIELDS  # noqa: E402


def main() -> None:
    as_of = date.today()
    provider = EdgarProvider(EdgarClient())
    print(f"=== EDGAR fundamentals as_of={as_of} ===")
    ok_identity = 0
    for ticker in DEFAULT_WATCHLIST:
        try:
            bundle = provider.get_bundle(ticker, as_of=as_of)
        except Exception as exc:  # noqa: BLE001
            print(f"{ticker}: ERROR {type(exc).__name__}: {exc}")
            continue
        st = bundle.statement
        audit = bundle.audit
        missing = [
            f for f in MONETARY_FIELDS if getattr(st, f) is None and f not in {"ebitda", "free_cash_flow"}
        ]
        bs = audit.balance_sheet_diff
        cf = audit.cash_flow_diff
        print(
            f"\n{ticker}: period_end={st.period_end} start={st.period_start} filed={st.filed_date} form={st.form_type}"
        )
        print(f"  accn={st.accession_no}  ends={[str(e) for e in bundle.available_period_ends[:4]]}")
        print(
            f"  identity_ok={audit.identities_passed}  bs_diff={(bs or 0) / 1e6:,.2f}M  "
            f"cf_diff={(cf if cf is not None else float('nan')) / 1e6:,.2f}M"
        )
        print(f"  passed={audit.passed_checks}")
        print(f"  missing={missing}")
        for w in audit.warnings:
            print(f"  WARN: {w}")
        if audit.identities_passed:
            ok_identity += 1

        def b(x: float | None) -> str:
            return "None" if x is None else f"{x / 1e9:,.3f}B"

        print(
            f"  revenue={b(st.revenue)} gross={b(st.gross_profit)} op={b(st.operating_income)} "
            f"ebitda={b(st.ebitda)} ni={b(st.net_income)}"
        )
        print(
            f"  ocf={b(st.operating_cash_flow)} capex={b(st.capex)} fcf={b(st.free_cash_flow)} "
            f"assets={b(st.total_assets)} liab={b(st.total_liabilities)} equity={b(st.total_equity)} "
            f"nci={b(st.noncontrolling_interest)} temp={b(st.temporary_equity)} debt={b(st.total_debt)}"
        )
        print(
            f"  cash_begin={b(st.cash_begin_of_period)} cash_end={b(st.cash_end_of_period)} "
            f"cfo={b(st.operating_cash_flow)} cfi={b(st.investing_cash_flow)} cff={b(st.financing_cash_flow)} "
            f"fx={b(st.fx_effect_on_cash)}"
        )
        r = bundle.ratios
        print(
            "  ratios: "
            + ", ".join(
                f"{k}={('None' if v is None else f'{v:.3f}')}"
                for k, v in (
                    ("current", r.current_ratio),
                    ("quick", r.quick_ratio),
                    ("D/E", r.debt_to_equity),
                    ("ND/EBITDA", r.net_debt_to_ebitda),
                    ("GM", r.gross_margin),
                    ("OM", r.operating_margin),
                    ("NM", r.net_margin),
                    ("ROE", r.roe),
                    ("OCF/NI", r.cash_conversion),
                )
            )
        )
        tags = st.raw_tags
        print(
            f"  tags: revenue={tags.get('revenue')} | ebitda={tags.get('ebitda')} | "
            f"debt={tags.get('total_debt')} | cash_end={tags.get('cash_end_of_period')} | "
            f"temp_eq={tags.get('temporary_equity')} | nci={tags.get('noncontrolling_interest')} | "
            f"da={tags.get('depreciation_and_amortization')} | capex={tags.get('capex')} | "
            f"rev_fallback_used={tags.get('revenue')}"
        )
    print(f"\n=== identity checks passed: {ok_identity}/{len(DEFAULT_WATCHLIST)} ===")

    print("\n=== Market data ===")
    md = YFinanceProvider()
    for ticker in (*DEFAULT_WATCHLIST, BENCHMARK_TICKER):
        try:
            df = md.get_prices(ticker)
            print(
                f"{ticker}: {len(df)} bars  {df.index[0].date()} .. {df.index[-1].date()}  last_close={df['close'].iloc[-1]:,.2f}"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"{ticker}: PRICE ERROR {type(exc).__name__}: {exc}")

    print("\n=== Recent 8-K filings (first 15 per ticker) ===")
    for ticker in DEFAULT_WATCHLIST[:3]:
        items = provider.eight_k_news(ticker, as_of=as_of, since=date(as_of.year - 2, 1, 1), limit=15)
        print(f"{ticker}: {len(items)} 8-K items since {as_of.year - 2}")
        for it in items[:5]:
            print(f"   {it.published_at.date()} [{it.materiality}] {it.title[:90]}")


if __name__ == "__main__":
    main()
