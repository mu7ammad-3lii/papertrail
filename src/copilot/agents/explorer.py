"""Exploratory stock and trade discovery agent.

Takes ONLY the deterministic shortlist from :mod:`copilot.engines.screener`,
asks a cheap-tier LLM to classify setups and propose grounded research ideas,
and verifies that every cited ticker and metric ID belongs to the shortlist.

Discovery is for names that are NOT already tracked: tickers in
:data:`copilot.config.DEFAULT_WATCHLIST` (and any extra ``exclude_tickers`` such as
names that already have a weekly call) are removed before screening.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from copilot.agents.auditor import ungrounded_prose_numbers
from copilot.agents.llm import LLMClient
from copilot.config import DEFAULT_WATCHLIST
from copilot.engines.screener import ScreenerCandidate, screen_universe
from copilot.schemas.predictions import Direction

EXPLORER_PROMPT = (
    "You are an exploratory equity research & trade-setup analyst. Given ONLY the deterministic "
    "screener shortlist JSON below, select the 3 to 6 most interesting trade setups.\n"
    "Rules:\n"
    "- Only propose tickers present in `candidates`.\n"
    "- Do NOT invent prices, targets, or percentages. Use only numbers from the candidate's `metrics`.\n"
    "- Anchor `entry_reference` and `invalidation_level` to packet values such as `tech.daily.close`, "
    "`tech.support`, `tech.resistance`, or `risk.stop_1_5x`.\n"
    "- List the exact metric IDs you relied on in `cited_metrics`.\n"
    "- `memory` (when present) is your own resolved discovery track record from BEFORE this "
    "date: hit rate vs mean conviction, calibration gap and failure modes. Use it ONLY to temper "
    "`conviction` (be more conservative when conviction has run hot); never copy a past bias and "
    "never cite memory numbers as evidence.\n"
    "- Output a single JSON object matching the DiscoveryReport schema. Research setups only, never advice."
)


class TradeIdea(BaseModel):
    """One grounded exploratory trade setup derived from the deterministic screener."""

    ticker: str
    setup_type: str
    bias: Direction
    conviction: float = Field(ge=0.0, le=1.0)
    thesis: str
    entry_reference: str
    invalidation_level: str
    risk_note: str
    cited_metrics: list[str] = Field(default_factory=list)


class DiscoveryReport(BaseModel):
    """Structured output of one exploratory universe scan."""

    as_of_date: date
    universe_size: int = 0
    shortlist_count: int = 0
    market_regime_summary: str = ""
    ideas: list[TradeIdea] = Field(default_factory=list)
    model_meta: dict[str, Any] = Field(default_factory=dict)


class DiscoveryAudit(BaseModel):
    """Deterministic grounding check on a :class:`DiscoveryReport`."""

    passed: bool
    unknown_tickers: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)


def verify_discovery_report(
    report: DiscoveryReport,
    candidates: list[ScreenerCandidate],
) -> DiscoveryAudit:
    """Verify every proposed ticker, citation, and prose number exists in the shortlist.

    The numeric check is the same rounding-aware prose backstop used by the memo auditor:
    free-text fields (thesis, entry/invalidation references, risk note) may only mention
    numbers present in that candidate's deterministic metrics. An empty report (no ideas
    proposed) is not a grounding failure; callers surface "no candidates" separately.
    """
    by_ticker = {c.ticker.upper(): c for c in candidates}
    unknown_tickers: list[str] = []
    invalid_citations: list[str] = []
    ungrounded: list[str] = []

    for idea in report.ideas:
        tkr = idea.ticker.upper()
        cand = by_ticker.get(tkr)
        if cand is None:
            unknown_tickers.append(idea.ticker)
            continue
        for cid in idea.cited_metrics:
            if cid not in cand.metrics:
                invalid_citations.append(f"{tkr}:{cid}")
        ungrounded.extend(
            ungrounded_prose_numbers(
                [idea.thesis, idea.entry_reference, idea.invalidation_level, idea.risk_note],
                cand.metrics,
                known_ids=cand.metrics.keys(),
            )
        )

    ungrounded = list(dict.fromkeys(ungrounded))
    return DiscoveryAudit(
        passed=not unknown_tickers and not invalid_citations and not ungrounded,
        unknown_tickers=unknown_tickers,
        invalid_citations=invalid_citations,
        ungrounded_numbers=ungrounded,
    )


def _stub_discovery_report(
    candidates: list[ScreenerCandidate],
    as_of: date,
    universe_size: int,
) -> DiscoveryReport:
    """Deterministic offline discovery report built purely from screener candidates."""
    ideas: list[TradeIdea] = []
    for cand in candidates[:5]:
        if cand.score >= 1.5:
            bias = Direction.UP
        elif cand.score <= -1.0:
            bias = Direction.DOWN
        else:
            bias = Direction.FLAT

        conviction = round(min(0.85, max(0.40, 0.50 + 0.07 * abs(cand.score))), 2)
        stop_txt = (
            f"risk.stop_1_5x (${cand.stop_1_5x:,.2f})"
            if cand.stop_1_5x is not None
            else "tech.support"
        )
        shares_txt = (
            f"{cand.recommended_shares} shares (risk.recommended_shares)"
            if cand.recommended_shares is not None
            else "risk budget cap"
        )
        cited: list[str] = [
            k
            for k in (
                "tech.daily.close",
                "tech.daily.trend",
                "tech.daily.rsi_14",
                "risk.stop_1_5x",
                "risk.recommended_shares",
            )
            if k in cand.metrics
        ]
        ideas.append(
            TradeIdea(
                ticker=cand.ticker,
                setup_type=cand.setup_tag,
                bias=bias,
                conviction=conviction,
                thesis="; ".join(cand.reasons) if cand.reasons else f"Screened {cand.setup_tag} setup.",
                entry_reference=f"tech.daily.close (${cand.close:,.2f})",
                invalidation_level=stop_txt,
                risk_note=f"Illustrative sizing: {shares_txt}.",
                cited_metrics=cited,
            )
        )

    bulls = sum(1 for c in candidates if c.trend_daily == "up")
    bears = sum(1 for c in candidates if c.trend_daily == "down")
    regime = (
        f"Deterministic scan across {universe_size} ticker(s): "
        f"{bulls} shortlist name(s) in daily uptrend, {bears} in downtrend."
    )
    return DiscoveryReport(
        as_of_date=as_of,
        universe_size=universe_size,
        shortlist_count=len(candidates),
        market_regime_summary=regime,
        ideas=ideas,
        model_meta={"stub": True, "model": "stub"},
    )


def run_discovery(
    tickers: list[str] | tuple[str, ...],
    *,
    market_provider: Any,
    as_of: date,
    news_provider: Any | None = None,
    llm: LLMClient | None = None,
    top_n: int = 10,
    role: Literal["cheap", "strong"] = "cheap",
    exclude_tickers: Sequence[str] = (),
    memory: dict[str, Any] | None = None,
) -> tuple[DiscoveryReport, DiscoveryAudit, list[ScreenerCandidate], list[str]]:
    """Run deterministic screening followed by the exploratory discovery agent.

    The fixed watchlist is always excluded so Discovery never duplicates tracked
    coverage; any extra ``exclude_tickers`` (for example names that already have a
    weekly call) are removed as well. Excluded names are reported in ``warnings``.
    """
    excluded_set = {t.upper() for t in DEFAULT_WATCHLIST}
    excluded_set.update(str(t).strip().upper() for t in exclude_tickers if str(t).strip())
    requested: list[str] = []
    seen: set[str] = set()
    for raw in tickers:
        sym = str(raw).strip().upper()
        if not sym or sym in seen:
            continue
        seen.add(sym)
        requested.append(sym)
    excluded = [sym for sym in requested if sym in excluded_set]
    scanned = [sym for sym in requested if sym not in excluded_set]

    warnings: list[str] = []
    if excluded:
        warnings.append(f"excluded already-tracked ticker(s): {', '.join(excluded)}")
    if not scanned:
        empty = DiscoveryReport(
            as_of_date=as_of,
            universe_size=0,
            shortlist_count=0,
            market_regime_summary=(
                "No untracked tickers to scan — watchlist/tracked names are excluded from Discovery."
            ),
            ideas=[],
        )
        return empty, verify_discovery_report(empty, []), [], warnings

    candidates, screen_warnings = screen_universe(
        scanned,
        market_provider=market_provider,
        as_of=as_of,
        news_provider=news_provider,
        top_n=top_n,
    )
    warnings.extend(screen_warnings)
    if not candidates:
        empty = DiscoveryReport(
            as_of_date=as_of,
            universe_size=len(scanned),
            shortlist_count=0,
            market_regime_summary="No candidates had sufficient price data for screening.",
            ideas=[],
        )
        return empty, verify_discovery_report(empty, []), [], warnings

    client = llm or LLMClient()
    if client.stub:
        report = _stub_discovery_report(candidates, as_of, len(scanned))
    else:
        payload = {
            "as_of_date": as_of.isoformat(),
            "universe_size": len(scanned),
            "candidates": [c.model_dump(mode="json") for c in candidates],
        }
        if memory is not None:
            payload["memory"] = memory
        res = client.complete_json(
            system_prompt=EXPLORER_PROMPT,
            payload=payload,
            schema=DiscoveryReport,
            role=role,
            temperature=0.0,
        )
        report = res.parsed.model_copy(
            update={
                "as_of_date": as_of,
                "universe_size": len(scanned),
                "shortlist_count": len(candidates),
                "model_meta": {
                    "model": res.meta.model,
                    "generation_id": res.meta.generation_id,
                    "stub": res.meta.stub,
                    "cost_usd": res.meta.cost_usd,
                },
            }
        )

    audit = verify_discovery_report(report, candidates)
    return report, audit, candidates, warnings


__all__ = [
    "DiscoveryAudit",
    "DiscoveryReport",
    "EXPLORER_PROMPT",
    "TradeIdea",
    "run_discovery",
    "verify_discovery_report",
]
