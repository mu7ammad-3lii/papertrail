"""SQLite persistence: append-only predictions, outcomes and research-run snapshots.

Design
------
* ``predictions`` — append-only log. There is no update/delete API; a record is never
  rewritten after the fact (deadband, confidence, evidence and model metadata are frozen
  at prediction time). Re-inserting the same ``prediction_id`` raises
  :class:`DuplicateRecordError` so scheduled jobs are idempotent.
* ``outcomes`` — one row per ``(prediction_id, horizon_days)`` filled in by the resolution
  job once the exit session has closed. Also append-only.
* ``research_runs`` — the EvidencePacket + audited AgentMemo snapshot for every graph run
  (including runs whose memo was rejected by the auditor), for audit trails and the UI.

The database file defaults to ``Settings.db_path`` (``data/copilot.sqlite``).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from copilot.schemas.agents import AgentMemo, AuditResult, EvidencePacket
from copilot.schemas.predictions import Outcome, OutcomeReview, Prediction

SCHEMA_VERSION = 1


class StorageError(RuntimeError):
    """Base class for persistence errors."""


class DuplicateRecordError(StorageError):
    """Raised when appending a record whose primary key already exists."""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _dt(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _parse_dt(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


class ResearchRunRecord(BaseModel):
    """Snapshot of one research-graph run (used by the UI, audit trail, and tests)."""

    run_id: str
    ticker: str
    as_of_session: date
    series: str | None = None
    prediction_id: str | None = None
    status: str = ""
    created_at: datetime = Field(default_factory=_utcnow)

    audit_passed: bool
    audit_pass_rate: float | None = None
    audit_attempts: int | None = None
    model_slug: str | None = None
    generation_id: str | None = None
    cost_usd: float | None = None

    packet: EvidencePacket
    memo: AgentMemo
    audit: AuditResult
    worker_analyses: dict[str, Any] = Field(default_factory=dict)
    bull_argument: dict[str, Any] | None = None
    bear_argument: dict[str, Any] | None = None


class ResearchReviewRecord(BaseModel):
    """Human quality review attached to an immutable research-run snapshot."""

    review_id: str
    run_id: str
    reviewer: str = ""
    accuracy: int = Field(ge=0, le=10)
    logic: int = Field(ge=0, le=10)
    clarity: int = Field(ge=0, le=10)
    notes: str = ""
    created_at: datetime = Field(default_factory=_utcnow)


class ValuationScenarioRecord(BaseModel):
    """Saved deterministic DCF assumptions and results for one research run."""

    scenario_id: str
    run_id: str
    starting_free_cash_flow: float
    growth_rate: float
    discount_rate: float
    terminal_growth_rate: float
    years: int = 5
    enterprise_value: float
    present_value_explicit: float
    present_value_terminal: float
    tax_rate: float | None = None
    risk_free_rate: float | None = None
    equity_risk_premium: float | None = None
    pre_tax_cost_of_debt: float | None = None
    beta: float | None = None
    roic: float | None = None
    cost_of_equity: float | None = None
    illustrative_wacc: float | None = None
    created_at: datetime = Field(default_factory=_utcnow)


class DiscoveryIdeaRecord(BaseModel):
    """Append-only exploratory trade idea; audited ideas are also queued as ``series='discovery'`` predictions."""

    idea_id: str
    scan_id: str
    as_of_date: date
    ticker: str
    setup_type: str
    bias: str
    conviction: float = Field(ge=0.0, le=1.0)
    entry_close: float | None = None
    stop_1_5x: float | None = None
    recommended_shares: int | None = None
    thesis: str = ""
    entry_reference: str = ""
    invalidation_level: str = ""
    risk_note: str = ""
    model_slug: str | None = None
    audit_passed: bool = True
    created_at: datetime = Field(default_factory=_utcnow)


_DDL = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    as_of_utc TEXT NOT NULL,
    as_of_session TEXT NOT NULL,
    series TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence REAL NOT NULL,
    calibrated_confidence REAL,
    deadband REAL NOT NULL,
    secondary_deadband REAL,
    horizon_primary_days INTEGER NOT NULL,
    horizon_secondary_days INTEGER,
    trigger_news_ids TEXT NOT NULL DEFAULT '[]',
    rationale TEXT NOT NULL DEFAULT '',
    evidence_ids TEXT NOT NULL DEFAULT '[]',
    payload_hash TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model_slug TEXT,
    generation_id TEXT,
    cost_usd REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_series ON predictions(series, as_of_session);
CREATE INDEX IF NOT EXISTS idx_predictions_ticker ON predictions(ticker);

CREATE TABLE IF NOT EXISTS outcomes (
    prediction_id TEXT NOT NULL REFERENCES predictions(prediction_id),
    horizon_days INTEGER NOT NULL,
    entry_session TEXT NOT NULL,
    exit_session TEXT NOT NULL,
    entry_close REAL NOT NULL,
    exit_close REAL NOT NULL,
    return_frac REAL NOT NULL,
    deadband REAL NOT NULL,
    label TEXT NOT NULL,
    resolved_at TEXT NOT NULL,
    PRIMARY KEY (prediction_id, horizon_days)
);

CREATE TABLE IF NOT EXISTS outcome_reviews (
    prediction_id TEXT NOT NULL,
    horizon_days INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    series TEXT NOT NULL,
    as_of_session TEXT NOT NULL,
    exit_session TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence REAL NOT NULL,
    realized_label TEXT NOT NULL,
    return_frac REAL NOT NULL,
    deadband REAL NOT NULL,
    deadband_breach INTEGER NOT NULL,
    hit INTEGER NOT NULL,
    failure_mode TEXT NOT NULL,
    benchmark_return REAL,
    excess_return REAL,
    blamed_claims TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT NOT NULL,
    PRIMARY KEY (prediction_id, horizon_days)
);
CREATE INDEX IF NOT EXISTS idx_outcome_reviews_ticker ON outcome_reviews(ticker, as_of_session);

CREATE TABLE IF NOT EXISTS research_runs (
    run_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    as_of_session TEXT NOT NULL,
    series TEXT,
    prediction_id TEXT,
    status TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    audit_passed INTEGER NOT NULL,
    audit_pass_rate REAL,
    audit_attempts INTEGER,
    model_slug TEXT,
    generation_id TEXT,
    cost_usd REAL,
    packet_json TEXT NOT NULL,
    memo_json TEXT NOT NULL,
    audit_json TEXT NOT NULL,
    worker_analyses_json TEXT NOT NULL DEFAULT '{}',
    bull_json TEXT,
    bear_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_research_runs_created ON research_runs(created_at);

CREATE TABLE IF NOT EXISTS research_reviews (
    review_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES research_runs(run_id),
    reviewer TEXT NOT NULL DEFAULT '',
    accuracy INTEGER NOT NULL CHECK (accuracy BETWEEN 0 AND 10),
    logic INTEGER NOT NULL CHECK (logic BETWEEN 0 AND 10),
    clarity INTEGER NOT NULL CHECK (clarity BETWEEN 0 AND 10),
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_research_reviews_run ON research_reviews(run_id, created_at);

CREATE TABLE IF NOT EXISTS valuation_scenarios (
    scenario_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES research_runs(run_id),
    starting_free_cash_flow REAL NOT NULL,
    growth_rate REAL NOT NULL,
    discount_rate REAL NOT NULL,
    terminal_growth_rate REAL NOT NULL,
    years INTEGER NOT NULL,
    enterprise_value REAL NOT NULL,
    present_value_explicit REAL NOT NULL,
    present_value_terminal REAL NOT NULL,
    tax_rate REAL,
    risk_free_rate REAL,
    equity_risk_premium REAL,
    pre_tax_cost_of_debt REAL,
    beta REAL,
    roic REAL,
    cost_of_equity REAL,
    illustrative_wacc REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_valuation_scenarios_run ON valuation_scenarios(run_id, created_at);

CREATE TABLE IF NOT EXISTS discovery_ideas (
    idea_id TEXT PRIMARY KEY,
    scan_id TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    setup_type TEXT NOT NULL,
    bias TEXT NOT NULL,
    conviction REAL NOT NULL,
    entry_close REAL,
    stop_1_5x REAL,
    recommended_shares INTEGER,
    thesis TEXT NOT NULL DEFAULT '',
    entry_reference TEXT NOT NULL DEFAULT '',
    invalidation_level TEXT NOT NULL DEFAULT '',
    risk_note TEXT NOT NULL DEFAULT '',
    model_slug TEXT,
    audit_passed INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_discovery_ideas_date ON discovery_ideas(as_of_date, ticker);
"""


class CopilotStore:
    """SQLite store for predictions, outcomes and research-run snapshots."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(_DDL)
            pred_columns = {row["name"] for row in conn.execute("PRAGMA table_info(predictions)")}
            if "calibrated_confidence" not in pred_columns:
                conn.execute("ALTER TABLE predictions ADD COLUMN calibrated_confidence REAL")
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(valuation_scenarios)")}
            for column in (
                "tax_rate", "risk_free_rate", "equity_risk_premium", "pre_tax_cost_of_debt",
                "beta", "roic", "cost_of_equity", "illustrative_wacc",
            ):
                if column not in existing:
                    conn.execute(f"ALTER TABLE valuation_scenarios ADD COLUMN {column} REAL")

    # ------------------------------------------------------------------ #
    # Predictions (append-only)
    # ------------------------------------------------------------------ #
    def save_prediction(self, prediction: Prediction) -> None:
        """Append a prediction. Raises :class:`DuplicateRecordError` on an existing id."""
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO predictions (
                        prediction_id, ticker, as_of_utc, as_of_session, series, direction,
                        confidence, calibrated_confidence, deadband, secondary_deadband,
                        horizon_primary_days, horizon_secondary_days, trigger_news_ids, rationale,
                        evidence_ids, payload_hash, prompt_version, model_slug, generation_id,
                        cost_usd, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prediction.prediction_id,
                        prediction.ticker,
                        _dt(prediction.as_of_utc),
                        prediction.as_of_session.isoformat(),
                        prediction.series,
                        prediction.direction.value,
                        prediction.confidence,
                        prediction.calibrated_confidence,
                        prediction.deadband,
                        prediction.secondary_deadband,
                        prediction.horizon_primary_days,
                        prediction.horizon_secondary_days,
                        json.dumps(prediction.trigger_news_ids),
                        prediction.rationale,
                        json.dumps(prediction.evidence_ids),
                        prediction.payload_hash,
                        prediction.prompt_version,
                        prediction.model_slug,
                        prediction.generation_id,
                        prediction.cost_usd,
                        _dt(prediction.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(
                    f"prediction {prediction.prediction_id!r} already recorded"
                ) from exc

    @staticmethod
    def _row_to_prediction(row: sqlite3.Row) -> Prediction:
        return Prediction(
            prediction_id=row["prediction_id"],
            ticker=row["ticker"],
            as_of_utc=_parse_dt(row["as_of_utc"]),
            as_of_session=date.fromisoformat(row["as_of_session"]),
            series=row["series"],
            direction=row["direction"],
            confidence=row["confidence"],
            calibrated_confidence=(
                row["calibrated_confidence"] if "calibrated_confidence" in row.keys() else None
            ),
            deadband=row["deadband"],
            secondary_deadband=row["secondary_deadband"],
            horizon_primary_days=row["horizon_primary_days"],
            horizon_secondary_days=row["horizon_secondary_days"],
            trigger_news_ids=json.loads(row["trigger_news_ids"] or "[]"),
            rationale=row["rationale"] or "",
            evidence_ids=json.loads(row["evidence_ids"] or "[]"),
            payload_hash=row["payload_hash"],
            prompt_version=row["prompt_version"],
            model_slug=row["model_slug"],
            generation_id=row["generation_id"],
            cost_usd=row["cost_usd"],
            created_at=_parse_dt(row["created_at"]),
        )

    def get_prediction(self, prediction_id: str) -> Prediction | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
        return self._row_to_prediction(row) if row is not None else None

    def list_predictions(
        self,
        *,
        series: str | None = None,
        ticker: str | None = None,
        limit: int | None = None,
    ) -> list[Prediction]:
        """All predictions (oldest first), optionally filtered by series/ticker."""
        clauses: list[str] = []
        params: list[Any] = []
        if series is not None:
            clauses.append("series = ?")
            params.append(series)
        if ticker is not None:
            clauses.append("ticker = ?")
            params.append(ticker.upper())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM predictions {where} ORDER BY as_of_session ASC, ticker ASC, prediction_id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_prediction(row) for row in rows]

    def count_predictions(self, *, series: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM predictions"
        params: list[Any] = []
        if series is not None:
            sql += " WHERE series = ?"
            params.append(series)
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return int(row["n"])

    # ------------------------------------------------------------------ #
    # Outcomes (append-only)
    # ------------------------------------------------------------------ #
    def save_outcome(self, outcome: Outcome) -> None:
        with self._connect() as conn:
            parent = conn.execute(
                "SELECT 1 FROM predictions WHERE prediction_id = ?", (outcome.prediction_id,)
            ).fetchone()
            if parent is None:
                raise StorageError(f"cannot record outcome for unknown prediction {outcome.prediction_id!r}")
            try:
                conn.execute(
                    """
                    INSERT INTO outcomes (
                        prediction_id, horizon_days, entry_session, exit_session, entry_close,
                        exit_close, return_frac, deadband, label, resolved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        outcome.prediction_id,
                        outcome.horizon_days,
                        outcome.entry_session.isoformat(),
                        outcome.exit_session.isoformat(),
                        outcome.entry_close,
                        outcome.exit_close,
                        outcome.return_frac,
                        outcome.deadband,
                        outcome.label.value,
                        _dt(outcome.resolved_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(
                    f"outcome ({outcome.prediction_id!r}, {outcome.horizon_days}) already recorded"
                ) from exc

    @staticmethod
    def _row_to_outcome(row: sqlite3.Row) -> Outcome:
        return Outcome(
            prediction_id=row["prediction_id"],
            horizon_days=row["horizon_days"],
            entry_session=date.fromisoformat(row["entry_session"]),
            exit_session=date.fromisoformat(row["exit_session"]),
            entry_close=row["entry_close"],
            exit_close=row["exit_close"],
            return_frac=row["return_frac"],
            deadband=row["deadband"],
            label=row["label"],
            resolved_at=_parse_dt(row["resolved_at"]),
        )

    def list_outcomes(self, *, horizon_days: int | None = None) -> list[Outcome]:
        sql = "SELECT * FROM outcomes"
        params: list[Any] = []
        if horizon_days is not None:
            sql += " WHERE horizon_days = ?"
            params.append(int(horizon_days))
        sql += " ORDER BY entry_session ASC, prediction_id ASC, horizon_days ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_outcome(row) for row in rows]

    def get_outcome(self, prediction_id: str, horizon_days: int) -> Outcome | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM outcomes WHERE prediction_id = ? AND horizon_days = ?",
                (prediction_id, int(horizon_days)),
            ).fetchone()
        return self._row_to_outcome(row) if row is not None else None

    # ------------------------------------------------------------------ #
    # Outcome reviews (append-only post-mortems)
    # ------------------------------------------------------------------ #
    def save_outcome_review(self, review: OutcomeReview) -> None:
        """Append a deterministic post-mortem; raises on an existing (prediction, horizon)."""
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO outcome_reviews (
                        prediction_id, horizon_days, ticker, series, as_of_session, exit_session,
                        direction, confidence, realized_label, return_frac, deadband,
                        deadband_breach, hit, failure_mode, benchmark_return, excess_return,
                        blamed_claims, note, reviewed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        review.prediction_id,
                        review.horizon_days,
                        review.ticker,
                        review.series,
                        review.as_of_session.isoformat(),
                        review.exit_session.isoformat(),
                        review.direction,
                        review.confidence,
                        review.realized_label,
                        review.return_frac,
                        review.deadband,
                        int(review.deadband_breach),
                        int(review.hit),
                        review.failure_mode,
                        review.benchmark_return,
                        review.excess_return,
                        json.dumps(review.blamed_claims),
                        review.note,
                        _dt(review.reviewed_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(
                    f"outcome review ({review.prediction_id!r}, {review.horizon_days}) already recorded"
                ) from exc

    @staticmethod
    def _row_to_outcome_review(row: sqlite3.Row) -> OutcomeReview:
        return OutcomeReview(
            prediction_id=row["prediction_id"],
            horizon_days=row["horizon_days"],
            ticker=row["ticker"],
            series=row["series"],
            as_of_session=date.fromisoformat(row["as_of_session"]),
            exit_session=date.fromisoformat(row["exit_session"]),
            direction=row["direction"],
            confidence=row["confidence"],
            realized_label=row["realized_label"],
            return_frac=row["return_frac"],
            deadband=row["deadband"],
            deadband_breach=bool(row["deadband_breach"]),
            hit=bool(row["hit"]),
            failure_mode=row["failure_mode"],
            benchmark_return=row["benchmark_return"],
            excess_return=row["excess_return"],
            blamed_claims=json.loads(row["blamed_claims"] or "[]"),
            note=row["note"] or "",
            reviewed_at=_parse_dt(row["reviewed_at"]),
        )

    def get_outcome_review(self, prediction_id: str, horizon_days: int) -> OutcomeReview | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM outcome_reviews WHERE prediction_id = ? AND horizon_days = ?",
                (prediction_id, int(horizon_days)),
            ).fetchone()
        return self._row_to_outcome_review(row) if row is not None else None

    def list_outcome_reviews(
        self, *, ticker: str | None = None, series: str | None = None
    ) -> list[OutcomeReview]:
        """All post-mortems (oldest exit session first), optionally filtered."""
        clauses: list[str] = []
        params: list[Any] = []
        if ticker is not None:
            clauses.append("ticker = ?")
            params.append(ticker.upper())
        if series is not None:
            clauses.append("series = ?")
            params.append(series)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM outcome_reviews {where} ORDER BY exit_session ASC, prediction_id ASC, horizon_days ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_outcome_review(row) for row in rows]

    # ------------------------------------------------------------------ #
    # Research-run snapshots
    # ------------------------------------------------------------------ #
    def save_research_run(self, run: ResearchRunRecord) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO research_runs (
                        run_id, ticker, as_of_session, series, prediction_id, status, created_at,
                        audit_passed, audit_pass_rate, audit_attempts, model_slug, generation_id,
                        cost_usd, packet_json, memo_json, audit_json, worker_analyses_json,
                        bull_json, bear_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.run_id,
                        run.ticker,
                        run.as_of_session.isoformat(),
                        run.series,
                        run.prediction_id,
                        run.status,
                        _dt(run.created_at),
                        int(run.audit_passed),
                        run.audit_pass_rate,
                        run.audit_attempts,
                        run.model_slug,
                        run.generation_id,
                        run.cost_usd,
                        run.packet.model_dump_json(),
                        run.memo.model_dump_json(),
                        run.audit.model_dump_json(),
                        json.dumps(run.worker_analyses, default=str),
                        json.dumps(run.bull_argument) if run.bull_argument is not None else None,
                        json.dumps(run.bear_argument) if run.bear_argument is not None else None,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"research run {run.run_id!r} already recorded") from exc

    def list_research_runs(self, *, ticker: str | None = None, limit: int = 50) -> list[ResearchRunRecord]:
        """Most recent research runs first."""
        sql = "SELECT * FROM research_runs"
        params: list[Any] = []
        if ticker is not None:
            sql += " WHERE ticker = ?"
            params.append(ticker.upper())
        sql += " ORDER BY created_at DESC, run_id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[ResearchRunRecord] = []
        for row in rows:
            out.append(
                ResearchRunRecord(
                    run_id=row["run_id"],
                    ticker=row["ticker"],
                    as_of_session=date.fromisoformat(row["as_of_session"]),
                    series=row["series"],
                    prediction_id=row["prediction_id"],
                    status=row["status"],
                    created_at=_parse_dt(row["created_at"]),
                    audit_passed=bool(row["audit_passed"]),
                    audit_pass_rate=row["audit_pass_rate"],
                    audit_attempts=row["audit_attempts"],
                    model_slug=row["model_slug"],
                    generation_id=row["generation_id"],
                    cost_usd=row["cost_usd"],
                    packet=EvidencePacket.model_validate_json(row["packet_json"]),
                    memo=AgentMemo.model_validate_json(row["memo_json"]),
                    audit=AuditResult.model_validate_json(row["audit_json"]),
                    worker_analyses=json.loads(row["worker_analyses_json"] or "{}"),
                    bull_argument=json.loads(row["bull_json"]) if row["bull_json"] else None,
                    bear_argument=json.loads(row["bear_json"]) if row["bear_json"] else None,
                )
            )
        return out

    def save_research_review(self, review: ResearchReviewRecord) -> None:
        """Append an analyst quality review; reviews never alter the original run."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO research_reviews (
                    review_id, run_id, reviewer, accuracy, logic, clarity, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    review.review_id, review.run_id, review.reviewer, review.accuracy,
                    review.logic, review.clarity, review.notes, _dt(review.created_at),
                ),
            )

    def list_research_reviews(self, run_id: str) -> list[ResearchReviewRecord]:
        """Return the human reviews attached to one research run, oldest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM research_reviews WHERE run_id = ? ORDER BY created_at, review_id",
                (run_id,),
            ).fetchall()
        return [
            ResearchReviewRecord(
                review_id=row["review_id"], run_id=row["run_id"], reviewer=row["reviewer"],
                accuracy=row["accuracy"], logic=row["logic"], clarity=row["clarity"],
                notes=row["notes"], created_at=_parse_dt(row["created_at"]),
            )
            for row in rows
        ]

    def save_valuation_scenario(self, scenario: ValuationScenarioRecord) -> None:
        """Append DCF assumptions and outputs without changing the research snapshot."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO valuation_scenarios (
                    scenario_id, run_id, starting_free_cash_flow, growth_rate, discount_rate,
                    terminal_growth_rate, years, enterprise_value, present_value_explicit,
                    present_value_terminal, tax_rate, risk_free_rate, equity_risk_premium,
                    pre_tax_cost_of_debt, beta, roic, cost_of_equity, illustrative_wacc, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    scenario.scenario_id, scenario.run_id, scenario.starting_free_cash_flow,
                    scenario.growth_rate, scenario.discount_rate, scenario.terminal_growth_rate,
                    scenario.years, scenario.enterprise_value, scenario.present_value_explicit,
                    scenario.present_value_terminal, scenario.tax_rate, scenario.risk_free_rate,
                    scenario.equity_risk_premium, scenario.pre_tax_cost_of_debt, scenario.beta,
                    scenario.roic, scenario.cost_of_equity, scenario.illustrative_wacc,
                    _dt(scenario.created_at),
                ),
            )

    def list_valuation_scenarios(self, run_id: str) -> list[ValuationScenarioRecord]:
        """Return saved DCF scenarios for one immutable research run."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM valuation_scenarios WHERE run_id = ? ORDER BY created_at DESC, scenario_id DESC",
                (run_id,),
            ).fetchall()
        return [
            ValuationScenarioRecord(
                scenario_id=row["scenario_id"], run_id=row["run_id"],
                starting_free_cash_flow=row["starting_free_cash_flow"], growth_rate=row["growth_rate"],
                discount_rate=row["discount_rate"], terminal_growth_rate=row["terminal_growth_rate"],
                years=row["years"], enterprise_value=row["enterprise_value"],
                present_value_explicit=row["present_value_explicit"],
                present_value_terminal=row["present_value_terminal"], created_at=_parse_dt(row["created_at"]),
                tax_rate=row["tax_rate"], risk_free_rate=row["risk_free_rate"],
                equity_risk_premium=row["equity_risk_premium"],
                pre_tax_cost_of_debt=row["pre_tax_cost_of_debt"], beta=row["beta"],
                roic=row["roic"], cost_of_equity=row["cost_of_equity"],
                illustrative_wacc=row["illustrative_wacc"],
            )
            for row in rows
        ]


    def save_discovery_idea(self, idea: DiscoveryIdeaRecord) -> None:
        """Append one exploratory discovery idea (idempotent on existing ``idea_id``)."""
        with self._connect() as conn:
            conn.execute(
                """INSERT OR IGNORE INTO discovery_ideas (
                    idea_id, scan_id, as_of_date, ticker, setup_type, bias, conviction,
                    entry_close, stop_1_5x, recommended_shares, thesis, entry_reference,
                    invalidation_level, risk_note, model_slug, audit_passed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    idea.idea_id, idea.scan_id, idea.as_of_date.isoformat(), idea.ticker.upper(),
                    idea.setup_type, idea.bias, idea.conviction, idea.entry_close,
                    idea.stop_1_5x, idea.recommended_shares, idea.thesis,
                    idea.entry_reference, idea.invalidation_level, idea.risk_note,
                    idea.model_slug, int(idea.audit_passed), _dt(idea.created_at),
                ),
            )

    def list_discovery_ideas(self, *, limit: int = 100, ticker: str | None = None) -> list[DiscoveryIdeaRecord]:
        """Return saved exploratory discovery ideas, newest first."""
        sql = "SELECT * FROM discovery_ideas"
        params: list[Any] = []
        if ticker:
            sql += " WHERE ticker = ?"
            params.append(ticker.upper())
        sql += " ORDER BY as_of_date DESC, created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            DiscoveryIdeaRecord(
                idea_id=row["idea_id"], scan_id=row["scan_id"],
                as_of_date=date.fromisoformat(row["as_of_date"]), ticker=row["ticker"],
                setup_type=row["setup_type"], bias=row["bias"], conviction=row["conviction"],
                entry_close=row["entry_close"], stop_1_5x=row["stop_1_5x"],
                recommended_shares=row["recommended_shares"], thesis=row["thesis"],
                entry_reference=row["entry_reference"], invalidation_level=row["invalidation_level"],
                risk_note=row["risk_note"], model_slug=row["model_slug"],
                audit_passed=bool(row["audit_passed"]), created_at=_parse_dt(row["created_at"]),
            )
            for row in rows
        ]


__all__ = [
    "SCHEMA_VERSION",
    "CopilotStore",
    "DiscoveryIdeaRecord",
    "DuplicateRecordError",
    "ResearchRunRecord",
    "ResearchReviewRecord",
    "ValuationScenarioRecord",
    "StorageError",
]
