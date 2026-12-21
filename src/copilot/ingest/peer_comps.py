"""Point-in-time operating comparisons for a small, explicit POC peer map."""

from __future__ import annotations

from datetime import date
from typing import Any

from copilot.config import Settings, get_settings
from copilot.ingest.edgar import EdgarClient, EdgarProvider
from copilot.schemas.financials import CanonicalStatement

# Curated examples, not an automatically inferred industry classification.
PEER_TICKERS: dict[str, tuple[str, ...]] = {
    "NVDA": ("AMD", "AVGO"),
    "MSFT": ("ORCL", "GOOGL"),
    "AAPL": ("MSFT", "GOOGL"),
    "GOOGL": ("META", "MSFT"),
    "AMZN": ("WMT", "COST"),
    "JPM": ("BAC", "GS"),
    "XOM": ("CVX",),
    "JNJ": ("PFE", "MRK"),
    "WMT": ("COST", "TGT"),
    "CAT": ("DE", "CMI"),
}


def _row(ticker: str, statement: CanonicalStatement, prior: CanonicalStatement | None) -> dict[str, Any]:
    revenue = statement.revenue
    prior_revenue = prior.revenue if prior is not None else None
    return {
        "Ticker": ticker,
        "Period ended": statement.period_end.isoformat(),
        "Filed": statement.filed_date.isoformat(),
        "Revenue growth": (
            statement.revenue / prior_revenue - 1
            if statement.revenue is not None and prior_revenue is not None and prior_revenue > 0
            else None
        ),
        "Gross margin": statement.gross_profit / revenue if statement.gross_profit is not None and revenue and revenue > 0 else None,
        "Operating margin": statement.operating_income / revenue if statement.operating_income is not None and revenue and revenue > 0 else None,
        "FCF margin": statement.free_cash_flow / revenue if statement.free_cash_flow is not None and revenue and revenue > 0 else None,
        "SEC source": statement.source_ref or statement.accession_no or "SEC filing",
    }


def load_operating_peer_rows(
    ticker: str,
    as_of: date,
    *,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Load same-as-of annual SEC operating metrics for the ticker and curated peers."""
    settings = settings or get_settings()
    symbols = (ticker.upper(), *PEER_TICKERS.get(ticker.upper(), ()))
    provider = EdgarProvider(client=EdgarClient(settings=settings))
    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        try:
            bundle = provider.get_bundle(symbol, as_of=as_of)
            rows.append(_row(symbol, bundle.statement, bundle.prior))
        except Exception as exc:  # noqa: BLE001 — peer availability is optional
            rows.append({"Ticker": symbol, "Error": f"{type(exc).__name__}: {exc}"})
    return rows


__all__ = ["PEER_TICKERS", "load_operating_peer_rows"]
