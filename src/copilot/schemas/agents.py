"""Evidence packet, memo, and numeric-claim schemas exchanged between graph nodes."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from copilot.schemas.financials import AuditReport, CanonicalStatement, RatioSet
from copilot.schemas.predictions import Direction


def _utcnow() -> datetime:
    return datetime.now(UTC)


class NewsItem(BaseModel):
    """A timestamped news / disclosure item (point-in-time filtered by published_at)."""

    id: str
    source: str
    url: str | None = None
    published_at: datetime
    tickers: list[str] = Field(default_factory=list)
    title: str
    summary: str | None = None
    form_type: str | None = None
    accession_no: str | None = None
    materiality: Literal["high", "medium", "low"] | None = None
    materiality_reason: str | None = None


class EvidencePacket(BaseModel):
    """Deterministic payload given to every agent. All numbers live in ``metrics``.

    Metric IDs follow ``<group>.<name>`` conventions, e.g.
    ``fund.revenue``, ``ratio.current_ratio``, ``tech.daily.rsi_14``,
    ``risk.var_95_hist``. Each metric maps to a provenance string in
    ``metric_sources`` (EDGAR accession number, market-data source, etc.).
    """

    ticker: str
    as_of_date: date
    generated_at: datetime = Field(default_factory=_utcnow)

    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    metric_sources: dict[str, str] = Field(default_factory=dict)
    news: list[NewsItem] = Field(default_factory=list)

    statement: CanonicalStatement | None = None
    prior_statement: CanonicalStatement | None = None
    ratios: RatioSet | None = None
    audit: AuditReport | None = None
    warnings: list[str] = Field(default_factory=list)

    def metric_ids(self) -> set[str]:
        return set(self.metrics)

    def citation_ids(self) -> set[str]:
        return set(self.metrics) | {n.id for n in self.news}


class NumericClaim(BaseModel):
    """A numeric claim extracted from memo prose and verified against the packet."""

    metric_id: str | None = None
    claimed_value: float
    unit: str | None = None
    supported: bool = True
    matched_metric_id: str | None = None
    note: str | None = None


class AgentMemo(BaseModel):
    ticker: str | None = None
    as_of_date: date | None = None

    thesis_summary: str = ""
    bull_case: list[str] = Field(default_factory=list)
    bear_case: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    risk_limits: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)

    claims: list[NumericClaim] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    audit_pass_rate: float | None = None
    audit_warnings: list[str] = Field(default_factory=list)
    model_meta: dict[str, Any] = Field(default_factory=dict)

    #: Directional expectation for research evaluation only (never investment advice).
    #: Consumed by ``copilot.predict.contract`` to create a scored Prediction record.
    directional_view: Direction | None = None
    view_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


#: Worker names in the parallel fan-out.
WorkerName = Literal["fundamental", "technical", "news", "risk"]


class WorkerAnalysis(BaseModel):
    """Structured interpretation emitted by one specialist worker (LLM, JSON-validated)."""

    worker: WorkerName
    summary: str = ""
    observations: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class DebateArgument(BaseModel):
    """One side of the optional bull/bear debate."""

    side: Literal["bull", "bear"]
    points: list[str] = Field(default_factory=list)
    rebuttals: list[str] = Field(default_factory=list)


class AuditResult(BaseModel):
    """Deterministic numeric-grounding / citation audit of an :class:`AgentMemo`."""

    passed: bool
    pass_rate: float = Field(description="Supported numeric checks / total numeric checks (0..1)")
    total_checked: int = 0
    n_supported: int = 0

    failed_claims: list[NumericClaim] = Field(default_factory=list)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_metrics: list[str] = Field(default_factory=list)
    missing_citations: bool = False
    metadata_ok: bool = False

    warnings: list[str] = Field(default_factory=list)
