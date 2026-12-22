"""LangGraph orchestration: prepare -> parallel workers -> optional debate -> CIO -> auditor.

Graph shape::

    START -> prepare -> {fundamental, technical, news, risk} -> join
    join -> CIO -> auditor -> (pass | attempts exhausted) -> END
                           \\-> (fail with attempts left) -> CIO (regenerate once)

* ``prepare`` builds the deterministic :class:`EvidencePacket` (or accepts a
  pre-built one in state, used by replay/eval).
* The four specialist workers run in parallel; each sees only its slice of the
  packet and returns a schema-validated :class:`WorkerAnalysis`.
* When ``debate_enabled`` the bull and bear advocates run in parallel over the
  same packet before the CIO synthesizes the :class:`AgentMemo`.
* The deterministic auditor verifies every numeric claim / prose number and
  every citation. On failure the feedback is fed back to the CIO so the memo
  can be regenerated (bounded by ``max_audit_attempts``, default 2 drafts).

None of the nodes perform arithmetic on packet values: the engines own all math.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from copilot.agents.auditor import (
    DEFAULT_MIN_PASS_RATE,
    apply_audit_to_memo,
    audit_feedback_lines,
    audit_memo,
)
from copilot.agents.debate_and_cio import collect_worker_analyses, run_cio, run_debater
from copilot.agents.llm import LLMClient
from copilot.agents.state import GraphState
from copilot.agents.workers import WORKERS, ingest_and_build_packet, run_worker
from copilot.config import BENCHMARK_TICKER
from copilot.schemas.agents import (
    AgentMemo,
    AuditResult,
    DebateArgument,
    EvidencePacket,
    WorkerAnalysis,
)


class ResearchResult(BaseModel):
    """Final output of one research-graph run."""

    ticker: str
    as_of_date: date
    packet: EvidencePacket
    memo: AgentMemo
    audit: AuditResult
    audit_attempts: int = 1
    worker_analyses: dict[str, WorkerAnalysis] = Field(default_factory=dict)
    bull_argument: DebateArgument | None = None
    bear_argument: DebateArgument | None = None


def build_research_graph(
    llm: LLMClient,
    *,
    statement_provider: Any | None = None,
    market_provider: Any | None = None,
    news_provider: Any | None = None,
    benchmark_prices: pd.DataFrame | None = None,
    debate_enabled: bool = False,
    max_audit_attempts: int = 2,
    min_pass_rate: float = DEFAULT_MIN_PASS_RATE,
    benchmark_ticker: str = BENCHMARK_TICKER,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
    market_label: str = "market data",
) -> Any:
    """Compile the research graph bound to ``llm`` and optional data providers.

    Input state: ``{"ticker": "NVDA", "as_of": "2026-12-18"}`` or
    ``{"packet": <EvidencePacket dict>}`` (pre-built deterministic packet).
    """
    if max_audit_attempts < 1:
        raise ValueError("max_audit_attempts must be >= 1")

    def prepare(state: GraphState) -> dict[str, Any]:
        if state.get("packet"):
            packet = EvidencePacket.model_validate(state["packet"])
            ticker = packet.ticker
            as_of = packet.as_of_date
        else:
            if not state.get("ticker"):
                raise ValueError("graph input requires either 'packet' or 'ticker'")
            ticker = str(state["ticker"]).upper()
            raw_as_of = state.get("as_of")
            if isinstance(raw_as_of, date):
                as_of = raw_as_of
            elif raw_as_of:
                as_of = date.fromisoformat(str(raw_as_of))
            else:
                as_of = date.today()
            packet = ingest_and_build_packet(
                ticker,
                as_of,
                statement_provider=statement_provider,
                market_provider=market_provider,
                news_provider=news_provider,
                benchmark_prices=benchmark_prices,
                benchmark_ticker=benchmark_ticker,
                account_equity=account_equity,
                risk_per_trade=risk_per_trade,
                max_position_pct=max_position_pct,
                market_label=market_label,
            )
        return {
            "ticker": ticker,
            "as_of": as_of.isoformat(),
            "packet": packet.model_dump(mode="json"),
            "memory": state.get("memory"),
            "memo": None,
            "audit": None,
            "audit_feedback": [],
            "audit_attempts": 0,
            "audit_max_attempts": int(max_audit_attempts),
            "bull_argument": None,
            "bear_argument": None,
        }

    def join(state: GraphState) -> dict[str, Any]:
        # Fan-in barrier: all four workers (and both debaters when enabled) have written.
        return {}

    def auditor(state: GraphState) -> dict[str, Any]:
        packet = EvidencePacket.model_validate(state["packet"])
        memo = AgentMemo.model_validate(state.get("memo") or {})
        audit = audit_memo(memo, packet, min_pass_rate=min_pass_rate)
        annotated = apply_audit_to_memo(memo, audit)
        attempts = int(state.get("audit_attempts") or 0) + 1
        max_attempts = int(state.get("audit_max_attempts") or max_audit_attempts)
        out: dict[str, Any] = {
            "memo": annotated.model_dump(mode="json"),
            "audit": audit.model_dump(mode="json"),
            "audit_attempts": attempts,
        }
        if audit.passed or attempts >= max_attempts:
            out["audit_feedback"] = []
        else:
            out["audit_feedback"] = audit_feedback_lines(annotated, packet, audit)
        return out

    def route_after_audit(state: GraphState) -> str:
        audit = state.get("audit") or {}
        if audit.get("passed"):
            return "done"
        max_attempts = int(state.get("audit_max_attempts") or max_audit_attempts)
        if int(state.get("audit_attempts") or 0) >= max_attempts:
            return "done"
        return "regenerate"

    graph: StateGraph[GraphState] = StateGraph(GraphState)
    graph.add_node("prepare", prepare)
    for worker in WORKERS:
        graph.add_node(worker, lambda state, _w=worker: run_worker(_w, state, llm))  # type: ignore[misc]
    graph.add_node("join", join)
    graph.add_node("cio", lambda state: run_cio(state, llm))
    graph.add_node("auditor", auditor)

    graph.add_edge(START, "prepare")
    for worker in WORKERS:
        graph.add_edge("prepare", worker)
        graph.add_edge(worker, "join")

    if debate_enabled:
        graph.add_node("bull", lambda state: run_debater("bull", state, llm))
        graph.add_node("bear", lambda state: run_debater("bear", state, llm))
        graph.add_edge("join", "bull")
        graph.add_edge("join", "bear")
        graph.add_edge("bull", "cio")
        graph.add_edge("bear", "cio")
    else:
        graph.add_edge("join", "cio")

    graph.add_edge("cio", "auditor")
    graph.add_conditional_edges(
        "auditor",
        route_after_audit,
        {"regenerate": "cio", "done": END},
    )
    return graph.compile()


def result_from_state(state: dict[str, Any]) -> ResearchResult:
    """Convert the final graph state into a validated :class:`ResearchResult`."""
    packet = EvidencePacket.model_validate(state["packet"])
    memo = AgentMemo.model_validate(state["memo"])
    audit = AuditResult.model_validate(state["audit"])
    analyses = collect_worker_analyses(state)
    bull_raw = state.get("bull_argument")
    bear_raw = state.get("bear_argument")
    return ResearchResult(
        ticker=packet.ticker,
        as_of_date=packet.as_of_date,
        packet=packet,
        memo=memo,
        audit=audit,
        audit_attempts=int(state.get("audit_attempts") or 1),
        worker_analyses={k: v for k, v in analyses.items()},
        bull_argument=DebateArgument.model_validate(bull_raw) if bull_raw else None,
        bear_argument=DebateArgument.model_validate(bear_raw) if bear_raw else None,
    )


def run_research(
    ticker: str | None = None,
    as_of: date | None = None,
    *,
    llm: LLMClient | None = None,
    packet: EvidencePacket | dict[str, Any] | None = None,
    graph: Any | None = None,
    progress_callback: Callable[[str], None] | None = None,
    memory: dict[str, Any] | None = None,
    **graph_kwargs: Any,
) -> ResearchResult:
    """Convenience one-shot run of the research graph.

    Either pass ``ticker`` (+ optional ``as_of``) to ingest via the configured
    providers, or pass a pre-built ``packet`` to skip ingestion. ``memory`` is an optional
    as-of-safe digest (see :mod:`copilot.predict.memory`) given to the CIO to temper confidence.
    """
    if graph is None:
        graph = build_research_graph(llm or LLMClient(), **graph_kwargs)
    if packet is not None:
        pkt = packet if isinstance(packet, EvidencePacket) else EvidencePacket.model_validate(packet)
        payload: dict[str, Any] = {"packet": pkt.model_dump(mode="json")}
    else:
        if not ticker:
            raise ValueError("run_research requires ticker or packet")
        payload = {"ticker": ticker.upper()}
        if as_of is not None:
            payload["as_of"] = as_of.isoformat()
    if memory is not None:
        payload["memory"] = memory
    if progress_callback is None:
        final_state = graph.invoke(payload)
    else:
        final_state = None
        previous_keys: set[str] = set()
        previous_attempts = 0
        for current_state in graph.stream(payload, stream_mode="values"):
            keys = set(current_state)
            if "packet" in keys and "packet" not in previous_keys:
                progress_callback("SEC filing, prices, and news loaded; calculating evidence metrics")
            if any(name in keys for name in ("fundamental_analysis", "technical_analysis", "risk_analysis", "news_analysis")):
                progress_callback("Analyzing fundamentals, technicals, risk, and news")
            attempts = int(current_state.get("audit_attempts") or 0)
            if current_state.get("memo") and attempts == 0:
                progress_callback("Writing the research summary")
            if attempts > previous_attempts:
                progress_callback(f"Checking figures and citations (audit {attempts})")
                if current_state.get("audit_feedback"):
                    progress_callback("Revising the draft to address audit feedback")
            previous_keys = keys
            previous_attempts = attempts
            final_state = current_state
        if final_state is None:
            raise RuntimeError("research graph returned no state")
    return result_from_state(final_state)


__all__ = [
    "ResearchResult",
    "build_research_graph",
    "result_from_state",
    "run_research",
]
