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

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from copilot.schemas.agents import AgentMemo, AuditResult, EvidencePacket
from copilot.schemas.paper import (
    CallAttemptRecord,
    PaperClose,
    PaperFill,
    PaperOrder,
    PaperOrderSkip,
    PaperPosition,
    PaperSnapshot,
    PoolScanRecord,
)
from copilot.schemas.predictions import (
    MEMORY_SCHEMA_VERSION,
    MemoryCase,
    Outcome,
    OutcomeReview,
    Prediction,
)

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


def memory_digest_hash(digest: dict[str, Any]) -> str:
    """Canonical SHA-256 of an as-of memory digest snapshot (key-order independent)."""
    canonical = json.dumps(digest, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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

CREATE TABLE IF NOT EXISTS pool_scans (
    scan_id TEXT PRIMARY KEY,
    as_of_session TEXT NOT NULL,
    pool_name TEXT NOT NULL,
    pool_size INTEGER NOT NULL,
    call_slots INTEGER NOT NULL,
    screened INTEGER NOT NULL,
    selected_json TEXT NOT NULL,
    ranking_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pool_scans_session ON pool_scans(as_of_session, pool_name);

CREATE TABLE IF NOT EXISTS call_attempts (
    attempt_id TEXT PRIMARY KEY,
    as_of_session TEXT NOT NULL,
    ticker TEXT NOT NULL,
    series TEXT NOT NULL,
    status TEXT NOT NULL,
    prediction_id TEXT,
    audit_passed INTEGER,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_call_attempts_session ON call_attempts(as_of_session, series);

CREATE TABLE IF NOT EXISTS paper_orders (
    order_id TEXT PRIMARY KEY,
    cohort TEXT NOT NULL,
    prediction_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    signal_session TEXT NOT NULL,
    planned_entry_session TEXT NOT NULL,
    planned_exit_session TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    ref_price REAL NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paper_orders_cohort ON paper_orders(cohort, planned_entry_session);

CREATE TABLE IF NOT EXISTS paper_order_skips (
    order_id TEXT PRIMARY KEY,
    reason TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_fills (
    fill_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    cohort TEXT NOT NULL,
    prediction_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    session TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    price REAL NOT NULL,
    commission REAL NOT NULL,
    slippage_cost REAL NOT NULL,
    notional REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_fills_order ON paper_fills(order_id);

CREATE TABLE IF NOT EXISTS paper_positions (
    position_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    fill_id TEXT NOT NULL,
    cohort TEXT NOT NULL,
    prediction_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    entry_session TEXT NOT NULL,
    entry_price REAL NOT NULL,
    entry_commission REAL NOT NULL,
    planned_exit_session TEXT NOT NULL,
    opened_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_positions_order ON paper_positions(order_id);

CREATE TABLE IF NOT EXISTS paper_closes (
    close_id TEXT PRIMARY KEY,
    position_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    prediction_id TEXT NOT NULL,
    cohort TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    exit_session TEXT NOT NULL,
    exit_price REAL NOT NULL,
    exit_commission REAL NOT NULL,
    exit_slippage_cost REAL NOT NULL,
    gross_pnl REAL NOT NULL,
    net_pnl REAL NOT NULL,
    return_pct REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_closes_position ON paper_closes(position_id);

CREATE TABLE IF NOT EXISTS paper_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    cohort TEXT NOT NULL,
    session TEXT NOT NULL,
    cash REAL NOT NULL,
    positions_value REAL NOT NULL,
    nav REAL NOT NULL,
    gross_exposure REAL NOT NULL,
    net_exposure REAL NOT NULL,
    realized_pnl_cum REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    drawdown REAL NOT NULL,
    costs_cum REAL NOT NULL,
    turnover_cum REAL NOT NULL,
    benchmark_close REAL,
    open_positions INTEGER NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_snapshots_session ON paper_snapshots(cohort, session);

CREATE TABLE IF NOT EXISTS memory_cases (
    prediction_id TEXT NOT NULL REFERENCES predictions(prediction_id),
    horizon_days INTEGER NOT NULL,
    ticker TEXT NOT NULL,
    series TEXT NOT NULL,
    as_of_session TEXT NOT NULL,
    entry_session TEXT NOT NULL,
    exit_session TEXT NOT NULL,
    direction TEXT NOT NULL,
    confidence REAL NOT NULL,
    deadband REAL NOT NULL,
    realized_label TEXT NOT NULL,
    return_frac REAL NOT NULL,
    benchmark_return REAL,
    excess_return REAL,
    deadband_breach INTEGER NOT NULL,
    hit INTEGER NOT NULL,
    failure_mode TEXT NOT NULL,
    blamed_claims TEXT NOT NULL DEFAULT '[]',
    note TEXT NOT NULL DEFAULT '',
    model_slug TEXT,
    payload_hash TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (prediction_id, horizon_days)
);
CREATE INDEX IF NOT EXISTS idx_memory_cases_asof
    ON memory_cases(series, horizon_days, exit_session, ticker);
CREATE INDEX IF NOT EXISTS idx_memory_cases_ticker
    ON memory_cases(series, horizon_days, ticker, exit_session);

CREATE TABLE IF NOT EXISTS prediction_memory (
    prediction_id TEXT PRIMARY KEY REFERENCES predictions(prediction_id),
    schema_version INTEGER NOT NULL,
    digest_hash TEXT NOT NULL,
    digest_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

#: Tables whose rows are written once and must never be rewritten or deleted.
#: ``call_attempts`` is intentionally excluded: the bounded LLM-503 retry path
#: replaces a single ``error`` attempt row in place, with its own narrower trigger.
_APPEND_ONLY_TABLES: tuple[str, ...] = (
    "predictions",
    "outcomes",
    "outcome_reviews",
    "research_runs",
    "research_reviews",
    "valuation_scenarios",
    "discovery_ideas",
    "pool_scans",
    "paper_orders",
    "paper_order_skips",
    "paper_fills",
    "paper_positions",
    "paper_closes",
    "paper_snapshots",
    "memory_cases",
    "prediction_memory",
)


def install_append_only_triggers(conn: sqlite3.Connection) -> None:
    """Install SQLite triggers that enforce append-only immutability at the DB layer.

    Application methods already expose no update/delete APIs for these tables; the triggers
    make that guarantee hold even if a future code path or ad-hoc SQL tries to rewrite an
    audit-log row. ``call_attempts`` allows only the intentional ``error`` -> retry update.
    """
    for table in _APPEND_ONLY_TABLES:
        conn.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS "{table}_no_update"
            BEFORE UPDATE ON "{table}"
            BEGIN
                SELECT RAISE(ABORT, '{table} is append-only: UPDATE not allowed');
            END
            """
        )
        conn.execute(
            f"""
            CREATE TRIGGER IF NOT EXISTS "{table}_no_delete"
            BEFORE DELETE ON "{table}"
            BEGIN
                SELECT RAISE(ABORT, '{table} is append-only: DELETE not allowed');
            END
            """
        )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS "call_attempts_no_delete"
        BEFORE DELETE ON "call_attempts"
        BEGIN
            SELECT RAISE(ABORT, 'call_attempts is append-only: DELETE not allowed');
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS "call_attempts_update_error_only"
        BEFORE UPDATE ON "call_attempts"
        WHEN OLD.status <> 'error'
            OR NEW.attempt_id IS NOT OLD.attempt_id
            OR NEW.as_of_session IS NOT OLD.as_of_session
            OR NEW.ticker IS NOT OLD.ticker
            OR NEW.series IS NOT OLD.series
        BEGIN
            SELECT RAISE(
                ABORT,
                'call_attempts is append-only except replacing an error attempt'
            );
        END
        """
    )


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
            install_append_only_triggers(conn)

    # ------------------------------------------------------------------ #
    # Predictions (append-only)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _insert_prediction(conn: sqlite3.Connection, prediction: Prediction) -> None:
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
    def _insert_prediction_memory(
        conn: sqlite3.Connection,
        prediction: Prediction,
        memory_digest: dict[str, Any] | None,
    ) -> None:
        """Persist the exact as-of memory digest the model saw (never for stub calls)."""
        if memory_digest is None or prediction.model_slug == "stub":
            return
        canonical = json.dumps(memory_digest, sort_keys=True, separators=(",", ":"), default=str)
        conn.execute(
            """
            INSERT OR IGNORE INTO prediction_memory (
                prediction_id, schema_version, digest_hash, digest_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                prediction.prediction_id,
                MEMORY_SCHEMA_VERSION,
                memory_digest_hash(memory_digest),
                canonical,
                _dt(_utcnow()),
            ),
        )

    def save_prediction(
        self,
        prediction: Prediction,
        *,
        memory_digest: dict[str, Any] | None = None,
    ) -> None:
        """Append a prediction (plus optional memory-digest snapshot) atomically.

        Raises :class:`DuplicateRecordError` on an existing id.
        """
        with self._connect() as conn:
            self._insert_prediction(conn, prediction)
            self._insert_prediction_memory(conn, prediction, memory_digest)

    def save_prediction_with_research_run(
        self,
        prediction: Prediction,
        run: ResearchRunRecord,
        *,
        memory_digest: dict[str, Any] | None = None,
    ) -> tuple[str, ResearchRunRecord]:
        """Atomically append a prediction plus its research-run audit snapshot.

        If the prediction already exists the snapshot is still appended with
        ``status="duplicate"``; otherwise both rows commit in one SQLite transaction so a
        crash or snapshot failure cannot leave a prediction without its evidence trail.
        The optional memory digest snapshot is stored in ``prediction_memory`` in the same
        transaction (stub calls are excluded).
        """
        with self._connect() as conn:
            try:
                self._insert_prediction(conn, prediction)
            except DuplicateRecordError:
                status = "duplicate"
            else:
                status = "recorded"
            persisted = run.model_copy(
                update={"status": status, "prediction_id": prediction.prediction_id}
            )
            self._insert_research_run(conn, persisted)
            self._insert_prediction_memory(conn, prediction, memory_digest)
        return status, persisted

    def get_prediction_memory(self, prediction_id: str) -> dict[str, Any] | None:
        """Return the persisted memory-digest snapshot for one prediction, if any."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM prediction_memory WHERE prediction_id = ?", (prediction_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "prediction_id": row["prediction_id"],
            "schema_version": row["schema_version"],
            "digest_hash": row["digest_hash"],
            "digest": json.loads(row["digest_json"]),
            "created_at": row["created_at"],
        }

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
    # Memory cases (append-only derived case cards)
    # ------------------------------------------------------------------ #
    def save_memory_case(self, case: MemoryCase) -> None:
        """Append one resolved case card; raises on an existing (prediction, horizon)."""
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO memory_cases (
                        prediction_id, horizon_days, ticker, series, as_of_session, entry_session,
                        exit_session, direction, confidence, deadband, realized_label, return_frac,
                        benchmark_return, excess_return, deadband_breach, hit, failure_mode,
                        blamed_claims, note, model_slug, payload_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case.prediction_id,
                        case.horizon_days,
                        case.ticker,
                        case.series,
                        case.as_of_session.isoformat(),
                        case.entry_session.isoformat(),
                        case.exit_session.isoformat(),
                        case.direction,
                        case.confidence,
                        case.deadband,
                        case.realized_label,
                        case.return_frac,
                        case.benchmark_return,
                        case.excess_return,
                        int(case.deadband_breach),
                        int(case.hit),
                        case.failure_mode,
                        json.dumps(case.blamed_claims),
                        case.note,
                        case.model_slug,
                        case.payload_hash,
                        _dt(case.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(
                    f"memory case ({case.prediction_id!r}, {case.horizon_days}) already recorded"
                ) from exc

    @staticmethod
    def _row_to_memory_case(row: sqlite3.Row) -> MemoryCase:
        return MemoryCase(
            prediction_id=row["prediction_id"],
            horizon_days=row["horizon_days"],
            ticker=row["ticker"],
            series=row["series"],
            as_of_session=date.fromisoformat(row["as_of_session"]),
            entry_session=date.fromisoformat(row["entry_session"]),
            exit_session=date.fromisoformat(row["exit_session"]),
            direction=row["direction"],
            confidence=row["confidence"],
            deadband=row["deadband"],
            realized_label=row["realized_label"],
            return_frac=row["return_frac"],
            benchmark_return=row["benchmark_return"],
            excess_return=row["excess_return"],
            deadband_breach=bool(row["deadband_breach"]),
            hit=bool(row["hit"]),
            failure_mode=row["failure_mode"],
            blamed_claims=json.loads(row["blamed_claims"] or "[]"),
            note=row["note"] or "",
            model_slug=row["model_slug"],
            payload_hash=row["payload_hash"],
            created_at=_parse_dt(row["created_at"]),
        )

    def list_memory_cases(
        self,
        *,
        series: str | None = None,
        horizon_days: int | None = None,
        ticker: str | None = None,
        as_of_session: date | None = None,
        exclude_stub: bool = True,
        limit: int | None = None,
    ) -> list[MemoryCase]:
        """Resolved case cards in chronological exit order.

        When ``as_of_session`` is given, only cases whose prediction session and outcome exit
        session are both strictly earlier than it are returned (the look-ahead guard).
        """
        clauses: list[str] = []
        params: list[Any] = []
        if series is not None:
            clauses.append("series = ?")
            params.append(series)
        if horizon_days is not None:
            clauses.append("horizon_days = ?")
            params.append(int(horizon_days))
        if ticker is not None:
            clauses.append("ticker = ?")
            params.append(ticker.upper())
        if as_of_session is not None:
            clauses.append("as_of_session < ?")
            clauses.append("exit_session < ?")
            params.extend([as_of_session.isoformat(), as_of_session.isoformat()])
        if exclude_stub:
            clauses.append("(model_slug IS NULL OR model_slug <> 'stub')")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM memory_cases {where} "
            "ORDER BY exit_session ASC, prediction_id ASC, horizon_days ASC"
        )
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_memory_case(row) for row in rows]

    def list_memory_case_keys(self) -> set[tuple[str, int]]:
        """Existing ``(prediction_id, horizon_days)`` keys for idempotent case syncing."""
        with self._connect() as conn:
            rows = conn.execute("SELECT prediction_id, horizon_days FROM memory_cases").fetchall()
        return {(row["prediction_id"], int(row["horizon_days"])) for row in rows}

    # ------------------------------------------------------------------ #
    # Research-run snapshots
    # ------------------------------------------------------------------ #
    @staticmethod
    def _insert_research_run(conn: sqlite3.Connection, run: ResearchRunRecord) -> None:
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

    def save_research_run(self, run: ResearchRunRecord) -> None:
        with self._connect() as conn:
            self._insert_research_run(conn, run)

    @staticmethod
    def _row_to_research_run(row: sqlite3.Row) -> ResearchRunRecord:
        return ResearchRunRecord(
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
        return [self._row_to_research_run(row) for row in rows]

    def get_research_run(self, run_id: str) -> ResearchRunRecord | None:
        """Fetch one full research-run snapshot by id (``None`` when absent)."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM research_runs WHERE run_id = ?", (run_id,)).fetchone()
        return self._row_to_research_run(row) if row is not None else None

    def list_research_run_summaries(self, *, limit: int = 500) -> list[dict[str, Any]]:
        """Lightweight research-run rows for list views (no full packet/memo validation).

        Returns plain dicts with the summary columns plus the small audit facts the HUD's
        engine-quality panel needs. ``packet_json`` is only mined for the tiny
        ``audit.passed_checks`` list via SQLite JSON1, never loaded as a full model.
        """
        sql = (
            "SELECT run_id, ticker, as_of_session, series, prediction_id, status, created_at, "
            "audit_passed, audit_pass_rate, audit_attempts, model_slug, cost_usd, audit_json, "
            "json_extract(memo_json, '$.model_meta.stub') AS memo_stub, "
            "json_extract(packet_json, '$.audit.passed_checks') AS packet_audit_checks "
            "FROM research_runs ORDER BY created_at DESC, run_id DESC LIMIT ?"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, (int(limit),)).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                audit_raw = json.loads(row["audit_json"] or "{}")
            except (TypeError, ValueError):
                audit_raw = {}
            try:
                passed_checks = json.loads(row["packet_audit_checks"] or "null")
            except (TypeError, ValueError):
                passed_checks = None
            identity_ok: bool | None
            if isinstance(passed_checks, list):
                identity_ok = (
                    "balance_sheet_identity" in passed_checks and "cash_flow_identity" in passed_checks
                )
            else:
                identity_ok = None
            out.append(
                {
                    "run_id": row["run_id"],
                    "ticker": row["ticker"],
                    "as_of_session": row["as_of_session"],
                    "series": row["series"],
                    "prediction_id": row["prediction_id"],
                    "status": row["status"],
                    "created_at": _parse_dt(row["created_at"]).isoformat(timespec="seconds"),
                    "audit_passed": bool(row["audit_passed"]),
                    "audit_pass_rate": row["audit_pass_rate"],
                    "audit_attempts": row["audit_attempts"],
                    "model_slug": row["model_slug"],
                    "cost_usd": row["cost_usd"],
                    "is_stub": row["model_slug"] == "stub" or bool(row["memo_stub"]),
                    "audit": {
                        "passed": bool(audit_raw.get("passed", bool(row["audit_passed"]))),
                        "pass_rate": float(audit_raw.get("pass_rate") or 0.0),
                        "missing_citations": bool(audit_raw.get("missing_citations")),
                        "invalid_citations": bool(audit_raw.get("invalid_citations")),
                        "metadata_ok": bool(audit_raw.get("metadata_ok")),
                        "warnings": list(audit_raw.get("warnings") or []),
                    },
                    "identities_passed": identity_ok,
                }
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


    # ------------------------------------------------------------------ #
    # Trading-loop scans & call attempts (append-only)
    # ------------------------------------------------------------------ #
    def save_pool_scan(self, scan: PoolScanRecord) -> None:
        """Append one deterministic pool-scan snapshot; duplicate scan ids raise."""
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO pool_scans (
                        scan_id, as_of_session, pool_name, pool_size, call_slots, screened,
                        selected_json, ranking_json, warnings_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scan.scan_id,
                        scan.as_of_session.isoformat(),
                        scan.pool_name,
                        scan.pool_size,
                        scan.call_slots,
                        scan.screened,
                        json.dumps(scan.selected),
                        json.dumps(scan.ranking),
                        json.dumps(scan.warnings),
                        _dt(scan.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"pool scan {scan.scan_id!r} already recorded") from exc

    @staticmethod
    def _row_to_pool_scan(row: sqlite3.Row) -> PoolScanRecord:
        return PoolScanRecord(
            scan_id=row["scan_id"],
            as_of_session=date.fromisoformat(row["as_of_session"]),
            pool_name=row["pool_name"],
            pool_size=row["pool_size"],
            call_slots=row["call_slots"],
            screened=row["screened"],
            selected=json.loads(row["selected_json"] or "[]"),
            ranking=json.loads(row["ranking_json"] or "[]"),
            warnings=json.loads(row["warnings_json"] or "[]"),
            created_at=_parse_dt(row["created_at"]),
        )

    def get_pool_scan(self, as_of_session: date) -> PoolScanRecord | None:
        """Latest pool scan for one session (if a scan completed)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pool_scans WHERE as_of_session = ? ORDER BY created_at DESC, scan_id DESC LIMIT 1",
                (as_of_session.isoformat(),),
            ).fetchone()
        return self._row_to_pool_scan(row) if row is not None else None

    def list_pool_scans(self, *, limit: int = 100) -> list[PoolScanRecord]:
        """Most recent pool scans first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM pool_scans ORDER BY as_of_session DESC, created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_pool_scan(row) for row in rows]

    def save_call_attempt(self, attempt: CallAttemptRecord) -> None:
        """Append one call-attempt outcome; duplicate attempt ids raise."""
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO call_attempts (
                        attempt_id, as_of_session, ticker, series, status, prediction_id,
                        audit_passed, error, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        attempt.attempt_id,
                        attempt.as_of_session.isoformat(),
                        attempt.ticker.upper(),
                        attempt.series,
                        attempt.status,
                        attempt.prediction_id,
                        None if attempt.audit_passed is None else int(attempt.audit_passed),
                        attempt.error,
                        _dt(attempt.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"call attempt {attempt.attempt_id!r} already recorded") from exc

    def replace_error_call_attempt(self, attempt: CallAttemptRecord) -> bool:
        """Replace a failed ``error`` attempt after a bounded retry (never other statuses).

        Returns ``True`` when an error row was replaced. Recorded, duplicate, audit-rejected,
        contract-rejected and missing-price rows are immutable through this method.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE call_attempts
                   SET status = ?, prediction_id = ?, audit_passed = ?, error = ?, created_at = ?
                 WHERE attempt_id = ? AND status = 'error'
                """,
                (
                    attempt.status,
                    attempt.prediction_id,
                    None if attempt.audit_passed is None else int(attempt.audit_passed),
                    attempt.error,
                    _dt(attempt.created_at),
                    attempt.attempt_id,
                ),
            )
            return cursor.rowcount > 0

    @staticmethod
    def _row_to_call_attempt(row: sqlite3.Row) -> CallAttemptRecord:
        return CallAttemptRecord(
            attempt_id=row["attempt_id"],
            as_of_session=date.fromisoformat(row["as_of_session"]),
            ticker=row["ticker"],
            series=row["series"],
            status=row["status"],
            prediction_id=row["prediction_id"],
            audit_passed=None if row["audit_passed"] is None else bool(row["audit_passed"]),
            error=row["error"],
            created_at=_parse_dt(row["created_at"]),
        )

    def get_call_attempt(self, attempt_id: str) -> CallAttemptRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM call_attempts WHERE attempt_id = ?", (attempt_id,)).fetchone()
        return self._row_to_call_attempt(row) if row is not None else None

    def list_call_attempts(
        self, *, as_of_session: date | None = None, series: str | None = None, limit: int = 500
    ) -> list[CallAttemptRecord]:
        """Call attempts (oldest first), optionally filtered by session/series."""
        clauses: list[str] = []
        params: list[Any] = []
        if as_of_session is not None:
            clauses.append("as_of_session = ?")
            params.append(as_of_session.isoformat())
        if series is not None:
            clauses.append("series = ?")
            params.append(series)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM call_attempts {where} ORDER BY as_of_session ASC, ticker ASC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_call_attempt(row) for row in rows]

    # ------------------------------------------------------------------ #
    # Virtual paper-trading ledger (append-only)
    # ------------------------------------------------------------------ #
    def save_paper_order(self, order: PaperOrder) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO paper_orders (
                        order_id, cohort, prediction_id, ticker, side, signal_session,
                        planned_entry_session, planned_exit_session, quantity, ref_price,
                        reason, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order.order_id,
                        order.cohort,
                        order.prediction_id,
                        order.ticker.upper(),
                        order.side,
                        order.signal_session.isoformat(),
                        order.planned_entry_session.isoformat(),
                        order.planned_exit_session.isoformat(),
                        order.quantity,
                        order.ref_price,
                        order.reason,
                        _dt(order.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"paper order {order.order_id!r} already recorded") from exc

    @staticmethod
    def _row_to_paper_order(row: sqlite3.Row) -> PaperOrder:
        return PaperOrder(
            order_id=row["order_id"],
            cohort=row["cohort"],
            prediction_id=row["prediction_id"],
            ticker=row["ticker"],
            side=row["side"],
            signal_session=date.fromisoformat(row["signal_session"]),
            planned_entry_session=date.fromisoformat(row["planned_entry_session"]),
            planned_exit_session=date.fromisoformat(row["planned_exit_session"]),
            quantity=row["quantity"],
            ref_price=row["ref_price"],
            reason=row["reason"],
            created_at=_parse_dt(row["created_at"]),
        )

    def get_paper_order(self, order_id: str) -> PaperOrder | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM paper_orders WHERE order_id = ?", (order_id,)).fetchone()
        return self._row_to_paper_order(row) if row is not None else None

    def list_paper_orders(
        self, *, cohort: str | None = None, signal_session: date | None = None, limit: int = 2000
    ) -> list[PaperOrder]:
        clauses: list[str] = []
        params: list[Any] = []
        if cohort is not None:
            clauses.append("cohort = ?")
            params.append(cohort)
        if signal_session is not None:
            clauses.append("signal_session = ?")
            params.append(signal_session.isoformat())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM paper_orders {where} "
            "ORDER BY signal_session ASC, ticker ASC, order_id ASC LIMIT ?"
        )
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_paper_order(row) for row in rows]

    def save_paper_order_skip(self, skip: PaperOrderSkip) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    "INSERT INTO paper_order_skips (order_id, reason, recorded_at) VALUES (?, ?, ?)",
                    (skip.order_id, skip.reason, _dt(skip.recorded_at)),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"paper order skip {skip.order_id!r} already recorded") from exc

    def list_paper_order_skips(self) -> list[PaperOrderSkip]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_order_skips ORDER BY recorded_at ASC, order_id ASC"
            ).fetchall()
        return [
            PaperOrderSkip(
                order_id=row["order_id"],
                reason=row["reason"],
                recorded_at=_parse_dt(row["recorded_at"]),
            )
            for row in rows
        ]

    def get_paper_order_skip(self, order_id: str) -> PaperOrderSkip | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM paper_order_skips WHERE order_id = ?", (order_id,)
            ).fetchone()
        if row is None:
            return None
        return PaperOrderSkip(
            order_id=row["order_id"],
            reason=row["reason"],
            recorded_at=_parse_dt(row["recorded_at"]),
        )

    def save_paper_fill(self, fill: PaperFill) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO paper_fills (
                        fill_id, order_id, cohort, prediction_id, ticker, side, session,
                        quantity, price, commission, slippage_cost, notional, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fill.fill_id,
                        fill.order_id,
                        fill.cohort,
                        fill.prediction_id,
                        fill.ticker.upper(),
                        fill.side,
                        fill.session.isoformat(),
                        fill.quantity,
                        fill.price,
                        fill.commission,
                        fill.slippage_cost,
                        fill.notional,
                        _dt(fill.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"paper fill {fill.fill_id!r} already recorded") from exc

    @staticmethod
    def _row_to_paper_fill(row: sqlite3.Row) -> PaperFill:
        return PaperFill(
            fill_id=row["fill_id"],
            order_id=row["order_id"],
            cohort=row["cohort"],
            prediction_id=row["prediction_id"],
            ticker=row["ticker"],
            side=row["side"],
            session=date.fromisoformat(row["session"]),
            quantity=row["quantity"],
            price=row["price"],
            commission=row["commission"],
            slippage_cost=row["slippage_cost"],
            notional=row["notional"],
            created_at=_parse_dt(row["created_at"]),
        )

    def list_paper_fills(self, *, cohort: str | None = None, limit: int = 4000) -> list[PaperFill]:
        sql = "SELECT * FROM paper_fills"
        params: list[Any] = []
        if cohort is not None:
            sql += " WHERE cohort = ?"
            params.append(cohort)
        sql += " ORDER BY session ASC, ticker ASC, fill_id ASC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_paper_fill(row) for row in rows]

    def save_paper_position(self, position: PaperPosition) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO paper_positions (
                        position_id, order_id, fill_id, cohort, prediction_id, ticker, side,
                        quantity, entry_session, entry_price, entry_commission,
                        planned_exit_session, opened_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        position.position_id,
                        position.order_id,
                        position.fill_id,
                        position.cohort,
                        position.prediction_id,
                        position.ticker.upper(),
                        position.side,
                        position.quantity,
                        position.entry_session.isoformat(),
                        position.entry_price,
                        position.entry_commission,
                        position.planned_exit_session.isoformat(),
                        _dt(position.opened_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"paper position {position.position_id!r} already recorded") from exc

    @staticmethod
    def _row_to_paper_position(row: sqlite3.Row) -> PaperPosition:
        return PaperPosition(
            position_id=row["position_id"],
            order_id=row["order_id"],
            fill_id=row["fill_id"],
            cohort=row["cohort"],
            prediction_id=row["prediction_id"],
            ticker=row["ticker"],
            side=row["side"],
            quantity=row["quantity"],
            entry_session=date.fromisoformat(row["entry_session"]),
            entry_price=row["entry_price"],
            entry_commission=row["entry_commission"],
            planned_exit_session=date.fromisoformat(row["planned_exit_session"]),
            opened_at=_parse_dt(row["opened_at"]),
        )

    def list_paper_positions(
        self, *, cohort: str | None = None, limit: int = 4000
    ) -> list[PaperPosition]:
        sql = "SELECT * FROM paper_positions"
        params: list[Any] = []
        if cohort is not None:
            sql += " WHERE cohort = ?"
            params.append(cohort)
        sql += " ORDER BY entry_session ASC, ticker ASC, position_id ASC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_paper_position(row) for row in rows]

    def get_paper_position(self, position_id: str) -> PaperPosition | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM paper_positions WHERE position_id = ?", (position_id,)
            ).fetchone()
        return self._row_to_paper_position(row) if row is not None else None

    def save_paper_close(self, close: PaperClose) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO paper_closes (
                        close_id, position_id, order_id, prediction_id, cohort, ticker, side,
                        quantity, exit_session, exit_price, exit_commission, exit_slippage_cost,
                        gross_pnl, net_pnl, return_pct, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        close.close_id,
                        close.position_id,
                        close.order_id,
                        close.prediction_id,
                        close.cohort,
                        close.ticker.upper(),
                        close.side,
                        close.quantity,
                        close.exit_session.isoformat(),
                        close.exit_price,
                        close.exit_commission,
                        close.exit_slippage_cost,
                        close.gross_pnl,
                        close.net_pnl,
                        close.return_pct,
                        _dt(close.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"paper close {close.close_id!r} already recorded") from exc

    @staticmethod
    def _row_to_paper_close(row: sqlite3.Row) -> PaperClose:
        return PaperClose(
            close_id=row["close_id"],
            position_id=row["position_id"],
            order_id=row["order_id"],
            prediction_id=row["prediction_id"],
            cohort=row["cohort"],
            ticker=row["ticker"],
            side=row["side"],
            quantity=row["quantity"],
            exit_session=date.fromisoformat(row["exit_session"]),
            exit_price=row["exit_price"],
            exit_commission=row["exit_commission"],
            exit_slippage_cost=row["exit_slippage_cost"],
            gross_pnl=row["gross_pnl"],
            net_pnl=row["net_pnl"],
            return_pct=row["return_pct"],
            created_at=_parse_dt(row["created_at"]),
        )

    def list_paper_closes(
        self, *, cohort: str | None = None, limit: int = 4000
    ) -> list[PaperClose]:
        sql = "SELECT * FROM paper_closes"
        params: list[Any] = []
        if cohort is not None:
            sql += " WHERE cohort = ?"
            params.append(cohort)
        sql += " ORDER BY exit_session ASC, ticker ASC, close_id ASC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_paper_close(row) for row in rows]

    def get_paper_close_for_position(self, position_id: str) -> PaperClose | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM paper_closes WHERE position_id = ?", (position_id,)
            ).fetchone()
        return self._row_to_paper_close(row) if row is not None else None

    def save_paper_snapshot(self, snapshot: PaperSnapshot) -> None:
        with self._connect() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO paper_snapshots (
                        snapshot_id, cohort, session, cash, positions_value, nav,
                        gross_exposure, net_exposure, realized_pnl_cum, unrealized_pnl,
                        drawdown, costs_cum, turnover_cum, benchmark_close, open_positions,
                        details_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot.snapshot_id,
                        snapshot.cohort,
                        snapshot.session.isoformat(),
                        snapshot.cash,
                        snapshot.positions_value,
                        snapshot.nav,
                        snapshot.gross_exposure,
                        snapshot.net_exposure,
                        snapshot.realized_pnl_cum,
                        snapshot.unrealized_pnl,
                        snapshot.drawdown,
                        snapshot.costs_cum,
                        snapshot.turnover_cum,
                        snapshot.benchmark_close,
                        snapshot.open_positions,
                        json.dumps(snapshot.details),
                        _dt(snapshot.created_at),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRecordError(f"paper snapshot {snapshot.snapshot_id!r} already recorded") from exc

    @staticmethod
    def _row_to_paper_snapshot(row: sqlite3.Row) -> PaperSnapshot:
        return PaperSnapshot(
            snapshot_id=row["snapshot_id"],
            cohort=row["cohort"],
            session=date.fromisoformat(row["session"]),
            cash=row["cash"],
            positions_value=row["positions_value"],
            nav=row["nav"],
            gross_exposure=row["gross_exposure"],
            net_exposure=row["net_exposure"],
            realized_pnl_cum=row["realized_pnl_cum"],
            unrealized_pnl=row["unrealized_pnl"],
            drawdown=row["drawdown"],
            costs_cum=row["costs_cum"],
            turnover_cum=row["turnover_cum"],
            benchmark_close=row["benchmark_close"],
            open_positions=row["open_positions"],
            details=json.loads(row["details_json"] or "{}"),
            created_at=_parse_dt(row["created_at"]),
        )

    def get_paper_snapshot(self, cohort: str, session: date) -> PaperSnapshot | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM paper_snapshots WHERE cohort = ? AND session = ?",
                (cohort, session.isoformat()),
            ).fetchone()
        return self._row_to_paper_snapshot(row) if row is not None else None

    def list_paper_snapshots(
        self, *, cohort: str | None = None, limit: int = 1000
    ) -> list[PaperSnapshot]:
        """Snapshots oldest first (then callers can slice recent)."""
        sql = "SELECT * FROM paper_snapshots"
        params: list[Any] = []
        if cohort is not None:
            sql += " WHERE cohort = ?"
            params.append(cohort)
        sql += " ORDER BY session ASC, cohort ASC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_paper_snapshot(row) for row in rows]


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
