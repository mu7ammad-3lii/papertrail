"""Optional bull/bear debate + CIO memo synthesizer (strong model)."""

from __future__ import annotations

from typing import Any

from copilot.schemas.agents import AgentMemo, DebateArgument, EvidencePacket, WorkerAnalysis

BULL_PROMPT = (
    "You are the bull-case advocate in an adversarial research debate. Using ONLY the supplied "
    "EvidencePacket metrics and specialist worker analyses, make the strongest evidence-based "
    "constructive case for the ticker. Cite metric IDs in parentheses; never state a number that "
    "is not in the packet; do not give price targets or advice. Output JSON with side='bull'."
)

BEAR_PROMPT = (
    "You are the bear-case advocate in an adversarial research debate. Using ONLY the supplied "
    "EvidencePacket metrics and specialist worker analyses, make the strongest evidence-based "
    "skeptical case for the ticker. Cite metric IDs in parentheses; never state a number that is "
    "not in the packet; do not give price targets or advice. Output JSON with side='bear'."
)

CIO_PROMPT = (
    "You are the CIO synthesizer of a research copilot. Write a balanced research memo as JSON "
    "matching the AgentMemo schema, using ONLY the supplied EvidencePacket (metrics, news, warnings), "
    "specialist worker analyses, and optional debate.\n"
    "Rules:\n"
    "- Every number you mention must belong to a packet metric. Put structured entries in `claims` "
    "with the metric_id, claimed_value in the SAME UNIT as the packet (ratios/VaR/vol are fractions; "
    "fund.* are USD base units), and optional unit.\n"
    "- Preserve numeric signs exactly in prose. For negative cash flow, say '-$127.4B' (not '$127.4B' "
    "even if you call it an outflow); words such as outflow or decline do not replace the minus sign.\n"
    "- In prose, cite metric IDs in parentheses (e.g. ratio.net_margin) and news IDs (news.*). Do not "
    "introduce any digit string that is not a packet metric value (avoid dates, item numbers, years).\n"
    "- In prose, write negative metric values with their minus sign (e.g. trend.free_cash_flow_growth_yoy "
    "-0.1473 is '-14.7%'), never as a magnitude with words like 'decline'. Never write VaR confidence "
    "levels ('95%', '99%') as prose numbers; name the metric ID (e.g. risk.var_95_hist) instead.\n"
    "- `citations` must list every metric_id used in `claims` plus any metric IDs / news IDs referenced.\n"
    "- Keep `risk_limits` anchored to risk.* metrics; position sizes are illustrative research limits.\n"
    "- This is directional research evaluation for a prediction-scoring harness, not investment advice. "
    "Never give buy/sell instructions, price targets, or execution guidance.\n"
    "- Also set `directional_view` to your research-evaluation expectation for the next 5 trading-day "
    "horizon ('up', 'flat' or 'down', judged against typical 5-day volatility) and `view_confidence` "
    "in [0, 1] for that label. Use 'flat' when the evidence is balanced; keep confidence <= 0.95.\n"
    "- If `audit_feedback` is present, it lists errors from your previous draft: fix all of them.\n"
    "- `memory` (when present) is your own resolved track record from BEFORE this session: hit "
    "rate vs mean confidence, calibration gap, failure modes and a few past cases. Use it ONLY to "
    "temper `view_confidence` (lower it when confidence has run hot or this ticker has a poor hit "
    "rate); never copy a past direction, never cite memory numbers as evidence, and ignore it if "
    "`memory.available` is false or `n_resolved` is small.\n"
    "- Output only the JSON object."
)


def _analysis_list(state: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for worker in ("fundamental", "technical", "news", "risk"):
        analysis = state.get(f"{worker}_analysis")
        if analysis:
            out.append(analysis)
    return out


def _debate_payload(side: str, state: dict[str, Any]) -> dict[str, Any]:
    packet = EvidencePacket.model_validate(state["packet"])
    return {
        "ticker": packet.ticker,
        "as_of": packet.as_of_date.isoformat(),
        "side": side,
        "metrics": packet.metrics,
        "news": [{"id": n.id, "title": n.title, "materiality": n.materiality} for n in packet.news[:10]],
        "warnings": packet.warnings,
        "worker_analyses": _analysis_list(state),
    }


def run_debater(side: str, state: dict[str, Any], llm: Any) -> dict[str, Any]:
    """Run one side of the optional debate (cheap model)."""
    payload = _debate_payload(side, state)
    result = llm.complete_json(
        system_prompt=BULL_PROMPT if side == "bull" else BEAR_PROMPT,
        payload=payload,
        schema=DebateArgument,
        role="cheap",
        temperature=0.0,
    )
    argument: DebateArgument = result.parsed
    if argument.side != side:
        argument = argument.model_copy(update={"side": side})
    return {f"{side}_argument": argument.model_dump(mode="json")}


def cio_payload(state: dict[str, Any]) -> dict[str, Any]:
    packet = EvidencePacket.model_validate(state["packet"])
    compact_packet: dict[str, Any] = {
        "ticker": packet.ticker,
        "as_of_date": packet.as_of_date.isoformat(),
        "metrics": packet.metrics,
        "metric_sources": packet.metric_sources,
        "news": [
            {
                "id": n.id,
                "source": n.source,
                "published_at": n.published_at.isoformat(),
                "title": n.title,
                "summary": n.summary,
                "form_type": n.form_type,
                "materiality": n.materiality,
            }
            for n in packet.news
        ],
        "warnings": packet.warnings,
    }
    payload: dict[str, Any] = {
        "ticker": packet.ticker,
        "as_of": packet.as_of_date.isoformat(),
        "packet": compact_packet,
        "worker_analyses": _analysis_list(state),
        "audit_feedback": list(state.get("audit_feedback") or []),
    }
    debate: dict[str, Any] = {}
    if state.get("bull_argument"):
        debate["bull"] = state["bull_argument"]
    if state.get("bear_argument"):
        debate["bear"] = state["bear_argument"]
    payload["debate"] = debate or None
    if state.get("memory"):
        payload["memory"] = state["memory"]
    return payload


def run_cio(state: dict[str, Any], llm: Any) -> dict[str, Any]:
    """Synthesize the CIO memo (strong model, temperature 0, JSON-validated)."""
    payload = cio_payload(state)
    result = llm.complete_json(
        system_prompt=CIO_PROMPT,
        payload=payload,
        schema=AgentMemo,
        role="strong",
        temperature=0.0,
    )
    memo: AgentMemo = result.parsed
    meta = result.meta
    merged_meta = {
        **memo.model_meta,
        "model": meta.model,
        "generation_id": meta.generation_id,
        "prompt_version": meta.prompt_version,
        "stub": meta.stub,
        "cost_usd": meta.cost_usd,
    }
    memo = memo.model_copy(update={"model_meta": merged_meta})
    return {"memo": memo.model_dump(mode="json")}


def collect_worker_analyses(state: dict[str, Any]) -> dict[str, WorkerAnalysis]:
    out: dict[str, WorkerAnalysis] = {}
    for worker in ("fundamental", "technical", "news", "risk"):
        raw = state.get(f"{worker}_analysis")
        if raw:
            out[worker] = WorkerAnalysis.model_validate(raw)
    return out


__all__ = [
    "BEAR_PROMPT",
    "BULL_PROMPT",
    "CIO_PROMPT",
    "cio_payload",
    "collect_worker_analyses",
    "run_cio",
    "run_debater",
]
