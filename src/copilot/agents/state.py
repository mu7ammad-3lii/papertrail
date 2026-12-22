"""LangGraph state shared by the research-copilot nodes."""

from __future__ import annotations

from typing import Any, TypedDict


class GraphState(TypedDict, total=False):
    """State flowing through prepare → workers → optional debate → CIO → auditor.

    Every parallel worker writes only its own key (``<worker>_analysis``), so the
    fan-out needs no reducers. ``packet`` (EvidencePacket JSON) is the single
    deterministic source of numbers for every node.
    """

    ticker: str
    as_of: str  # ISO date
    packet: dict[str, Any]
    #: As-of-safe memory digest (prior resolved cases + calibration summary); may be None.
    memory: dict[str, Any] | None

    fundamental_analysis: dict[str, Any]
    technical_analysis: dict[str, Any]
    news_analysis: dict[str, Any]
    risk_analysis: dict[str, Any]

    bull_argument: dict[str, Any] | None
    bear_argument: dict[str, Any] | None

    memo: dict[str, Any] | None
    audit: dict[str, Any] | None
    audit_feedback: list[str]
    audit_attempts: int
    audit_max_attempts: int
