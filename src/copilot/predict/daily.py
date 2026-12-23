"""Autonomous daily research calls over the fixed pre-registered trading pool.

The pool is :data:`copilot.engines.screener.DAILY_TRADING_POOL` (the 10 watchlist names
plus the 151 pre-registered US large caps outside the watchlist, 161 names total).
Selection is frozen before the calls are made:

1. Rank every pool member deterministically from point-in-time technicals/risk using the
   same rule as :func:`copilot.engines.screener.screen_universe`:
   ``(-abs(score), -score, ticker)``. Unavailable names are logged with an exclusion reason.
2. Optionally take the top 25 ranked names as the audited LLM call slate.
3. Run the research graph for each selected ticker as of the session close, require the
   deterministic auditor to pass, freeze the **1-day** deadband and append a
   ``series='daily_primary'`` prediction.
4. Persist the complete ranking snapshot (``pool_scans``) and one attempt row per selected
   ticker (``call_attempts``). Rejected/missing-price attempts count as coverage misses and
   are never backfilled later. Transient LLM HTTP 503 failures may be retried in a spaced
   post-scan pass (one minute between retries), but only for the same fixed slate.

No look-ahead: ranking uses only bars dated ``<= session``; the research graph and memory
digest are as-of ``session``; the prediction contract freezes deadbands from that history.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from copilot.agents.llm import LLMClient
from copilot.config import BENCHMARK_TICKER, Settings, get_settings
from copilot.engines.screener import (
    DAILY_TRADING_POOL,
    DAILY_TRADING_POOL_VERSION,
    ScreenerCandidate,
    screen_ticker,
)
from copilot.graph import build_research_graph, run_research
from copilot.predict.contract import (
    DAILY_SERIES,
    HORIZON_DAILY_DAYS,
    daily_prediction_id,
    latest_session,
)
from copilot.predict.memory import build_memory_digest
from copilot.predict.runner import Providers, _audit_gate_and_save
from copilot.schemas.paper import CallAttemptRecord, PoolScanRecord
from copilot.storage import CopilotStore, DuplicateRecordError

#: Pre-registered call slate per session: top 25 ranked pool names.
DAILY_CALL_SLOTS = 25
#: Max virtual daily positions queued from one session's audited calls.
DAILY_MAX_POSITIONS = 10
#: Default gap between 503 retry jobs (seconds), one minute per operator requirement.
RETRY_503_DELAY_SECONDS = 60.0
_HTTP_503_RE = re.compile(r"\b503\b")


def pool_scan_id(as_of_session: date) -> str:
    """Deterministic id of the pool-scan snapshot for one session."""
    return f"pool-{as_of_session.isoformat()}"


def daily_call_attempt_id(as_of_session: date, ticker: str) -> str:
    """Deterministic id of one ticker's daily call attempt on one session."""
    return f"attempt-{DAILY_SERIES}-{as_of_session.isoformat()}-{ticker.upper()}"


def rank_pool(
    pool: Sequence[str] = DAILY_TRADING_POOL,
    *,
    market_provider: Any,
    as_of: date,
    account_equity: float = 100_000.0,
    risk_per_trade: float = 0.01,
    max_position_pct: float = 0.10,
    call_slots: int = DAILY_CALL_SLOTS,
) -> tuple[list[dict[str, Any]], list[str], int, list[str]]:
    """Deterministically rank ``pool`` at ``as_of`` and mark the top ``call_slots``.

    Returns ``(ranking, selected, screened, warnings)``. ``ranking`` contains one entry for
    every unique pool ticker (ranked candidates first, then unavailable names sorted by
    ticker) with ``selected`` and ``exclusion_reason`` so the full audit trail is explicit.
    """
    prefetch = getattr(market_provider, "prefetch", None)
    if callable(prefetch):
        try:
            prefetch([*pool, BENCHMARK_TICKER])
        except Exception:  # noqa: BLE001 — warm-up only, per-ticker fetch still runs
            pass

    warnings: list[str] = []
    benchmark_prices: pd.DataFrame | None = None
    try:
        benchmark_prices = market_provider.get_prices(BENCHMARK_TICKER, as_of=as_of)
    except Exception as exc:  # noqa: BLE001 — benchmark is optional for ranking
        warnings.append(f"benchmark {BENCHMARK_TICKER} unavailable: {exc}")

    excluded: list[dict[str, Any]] = []
    candidates: list[ScreenerCandidate] = []
    seen: set[str] = set()
    for raw in pool:
        ticker = str(raw).strip().upper()
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        try:
            prices = market_provider.get_prices(ticker, as_of=as_of)
        except Exception as exc:  # noqa: BLE001 — skip unavailable names cleanly
            excluded.append(
                {
                    "ticker": ticker,
                    "rank": None,
                    "selected": False,
                    "exclusion_reason": f"prices_unavailable: {type(exc).__name__}",
                    "reasons": [],
                }
            )
            continue
        cand = screen_ticker(
            ticker,
            prices,
            as_of=as_of,
            benchmark_prices=benchmark_prices,
            news=None,
            account_equity=account_equity,
            risk_per_trade=risk_per_trade,
            max_position_pct=max_position_pct,
        )
        if cand is None:
            excluded.append(
                {
                    "ticker": ticker,
                    "rank": None,
                    "selected": False,
                    "exclusion_reason": "insufficient_price_history",
                    "reasons": [],
                }
            )
            continue
        candidates.append(cand)

    # Frozen ranking rule (identical to screener.screen_universe): conviction then score.
    candidates.sort(key=lambda c: (-abs(c.score), -c.score, c.ticker))
    slots = max(1, int(call_slots))
    selected: list[str] = []
    ranking: list[dict[str, Any]] = []
    for pos, cand in enumerate(candidates, start=1):
        is_selected = pos <= slots
        if is_selected:
            selected.append(cand.ticker)
        ranking.append(
            {
                "ticker": cand.ticker,
                "rank": pos,
                "selected": is_selected,
                "exclusion_reason": None if is_selected else "rank_beyond_call_slots",
                "score": cand.score,
                "setup_tag": cand.setup_tag,
                "close": cand.close,
                "trend_daily": cand.trend_daily,
                "trend_weekly": cand.trend_weekly,
                "rsi_14": cand.rsi_14,
                "macd_hist": cand.macd_hist,
                "atr_pct": cand.atr_pct,
                "annualized_vol": cand.annualized_vol,
                "beta": cand.beta,
                "stop_1_5x": cand.stop_1_5x,
                "recommended_shares": cand.recommended_shares,
                "reasons": list(cand.reasons),
                "metrics": dict(cand.metrics),
            }
        )
    excluded.sort(key=lambda row: row["ticker"])
    ranking.extend(excluded)
    return ranking, selected, len(candidates), warnings


def is_llm_503_attempt(attempt: CallAttemptRecord) -> bool:
    """True when an attempt failed specifically with a transient LLM HTTP 503 error."""
    if attempt.status != "error":
        return False
    error = attempt.error or ""
    return "LLMError" in error and bool(_HTTP_503_RE.search(error))


def _execute_daily_attempt(
    store: CopilotStore,
    *,
    session: date,
    ticker: str,
    providers: Providers,
    graph: Any,
    now: datetime,
    progress_callback: Callable[[str], None] | None = None,
) -> CallAttemptRecord:
    """Run one selected ticker's audited 1-day call and return its (unsaved) attempt row.

    Predictions and research runs are persisted by the deterministic audit gate; the
    caller decides whether to insert a fresh attempt row or replace a retried 503 row.
    """
    attempt_id = daily_call_attempt_id(session, ticker)
    prediction_id = daily_prediction_id(ticker, session)
    existing_pred = store.get_prediction(prediction_id)
    if existing_pred is not None:
        return CallAttemptRecord(
            attempt_id=attempt_id,
            as_of_session=session,
            ticker=ticker,
            series=DAILY_SERIES,
            status="duplicate",
            prediction_id=prediction_id,
            audit_passed=True,
            error=None,
            created_at=now,
        )

    # Fail fast and cleanly on a missing session bar rather than calling the LLM.
    try:
        prices = providers.market.get_prices(ticker, as_of=session)
    except Exception as exc:  # noqa: BLE001 — missing data is a coverage miss
        return CallAttemptRecord(
            attempt_id=attempt_id,
            as_of_session=session,
            ticker=ticker,
            series=DAILY_SERIES,
            status="missing_price",
            prediction_id=None,
            audit_passed=None,
            error=f"prices unavailable: {type(exc).__name__}: {exc}",
            created_at=now,
        )
    if latest_session(prices, session) != session:
        return CallAttemptRecord(
            attempt_id=attempt_id,
            as_of_session=session,
            ticker=ticker,
            series=DAILY_SERIES,
            status="missing_price",
            prediction_id=None,
            audit_passed=None,
            error=f"no price bar on session {session.isoformat()}",
            created_at=now,
        )

    try:
        if progress_callback:
            progress_callback(f"Loading {ticker} filings, market prices, and news")
        memory = build_memory_digest(
            store,
            ticker=ticker,
            series=DAILY_SERIES,
            as_of_session=session,
            horizon_days=HORIZON_DAILY_DAYS,
        )
        result = run_research(
            ticker,
            session,
            graph=graph,
            memory=memory,
            progress_callback=progress_callback,
        )
    except Exception as exc:  # noqa: BLE001 — one bad ticker must not abort the slate
        return CallAttemptRecord(
            attempt_id=attempt_id,
            as_of_session=session,
            ticker=ticker,
            series=DAILY_SERIES,
            status="error",
            prediction_id=None,
            audit_passed=None,
            error=f"{type(exc).__name__}: {exc}",
            created_at=now,
        )

    status, prediction, error = _audit_gate_and_save(
        store,
        result,
        series=DAILY_SERIES,
        session=session,
        now=now,
        providers=providers,
        horizon_primary_days=HORIZON_DAILY_DAYS,
        horizon_secondary_days=None,
        memory=memory,
    )
    mapped_status = status if status in {"recorded", "duplicate"} else status
    if mapped_status not in {
        "recorded",
        "duplicate",
        "rejected_audit",
        "rejected_contract",
    }:
        mapped_status = "error"
    return CallAttemptRecord(
        attempt_id=attempt_id,
        as_of_session=session,
        ticker=ticker,
        series=DAILY_SERIES,
        status=mapped_status,  # type: ignore[arg-type]
        prediction_id=prediction.prediction_id if prediction is not None else None,
        audit_passed=result.audit.passed,
        error=error,
        created_at=now,
    )


def retry_daily_503_attempts(
    store: CopilotStore,
    *,
    session: date,
    providers: Providers,
    llm: LLMClient,
    now_utc: datetime | None = None,
    max_audit_attempts: int = 2,
    debate_enabled: bool = False,
    delay_seconds: float = RETRY_503_DELAY_SECONDS,
    sleep_fn: Callable[[float], None] = time.sleep,
    progress_callback: Callable[[str], None] | None = None,
) -> list[CallAttemptRecord]:
    """Rescan one session's slate and retry only LLM HTTP 503 error attempts.

    Retries stay inside the fixed selected slate and are spaced by ``delay_seconds``
    (default 60s) between tickers so the shared key pool can recover. Audit rejections,
    contract failures, missing-price rows and non-503 errors are intentionally untouched:
    an audit rejection is a deterministic verdict, not a transient infrastructure fault.
    A retry that finishes replaces the old ``error`` attempt row; the diagnostic 503 text
    stays in the research/LLM logs, and accepted predictions remain append-only.
    """
    scan = store.get_pool_scan(session)
    if scan is None:
        return []
    selected = set(scan.selected)
    targets = [
        a
        for a in store.list_call_attempts(as_of_session=session, series=DAILY_SERIES)
        if a.ticker in selected and is_llm_503_attempt(a)
    ]
    if not targets:
        return []
    targets.sort(key=lambda a: a.ticker)
    now = now_utc or datetime.now(UTC)
    gap = max(0.0, float(delay_seconds))
    graph = build_research_graph(
        llm,
        statement_provider=providers.statement,
        market_provider=providers.market,
        news_provider=providers.news,
        debate_enabled=debate_enabled,
        max_audit_attempts=max_audit_attempts,
        market_label=providers.market_label,
    )
    if progress_callback:
        tickers = ", ".join(a.ticker for a in targets)
        progress_callback(
            f"Rescanning {session.isoformat()}: retrying {len(targets)} LLM 503 failure(s) "
            f"with {gap:g}s spacing -> {tickers}"
        )

    updated: list[CallAttemptRecord] = []
    for index, prior in enumerate(targets):
        if index > 0 and gap > 0:
            if progress_callback:
                progress_callback(f"Waiting {gap:g}s before retrying {prior.ticker}")
            sleep_fn(gap)
        current = store.get_call_attempt(prior.attempt_id)
        if current is None or not is_llm_503_attempt(current):
            continue
        if progress_callback:
            progress_callback(f"Retrying {prior.ticker} after LLM 503")
        result = _execute_daily_attempt(
            store,
            session=session,
            ticker=prior.ticker,
            providers=providers,
            graph=graph,
            now=now,
            progress_callback=progress_callback,
        )
        if not store.replace_error_call_attempt(result):
            result = store.get_call_attempt(prior.attempt_id) or result
        updated.append(result)
        if progress_callback:
            detail = f" ({result.error})" if result.error else ""
            progress_callback(f"Retry {prior.ticker}: {result.status}{detail}")
    return updated


def scan_daily_pool(
    store: CopilotStore,
    *,
    session: date,
    providers: Providers,
    llm: LLMClient,
    settings: Settings | None = None,
    now_utc: datetime | None = None,
    pool: Sequence[str] = DAILY_TRADING_POOL,
    call_slots: int = DAILY_CALL_SLOTS,
    max_audit_attempts: int = 2,
    debate_enabled: bool = False,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[PoolScanRecord, list[CallAttemptRecord]]:
    """Rank the fixed pool, run audited 1-day calls for the slate, persist scan + attempts.

    Re-running the same session is idempotent: an existing ``pool_scans`` snapshot is
    returned untouched and per-ticker attempts already recorded are never retried.
    """
    settings = settings or get_settings()
    now = now_utc or datetime.now(UTC)
    existing_scan = store.get_pool_scan(session)
    if existing_scan is not None:
        existing_attempts = [
            a
            for a in store.list_call_attempts(as_of_session=session, series=DAILY_SERIES)
            if a.ticker in set(existing_scan.selected)
        ]
        return existing_scan, existing_attempts

    ranking, selected, screened, warnings = rank_pool(
        pool,
        market_provider=providers.market,
        as_of=session,
        account_equity=settings.account_equity,
        risk_per_trade=settings.risk_per_trade,
        max_position_pct=settings.max_position_pct,
        call_slots=call_slots,
    )
    graph = build_research_graph(
        llm,
        statement_provider=providers.statement,
        market_provider=providers.market,
        news_provider=providers.news,
        debate_enabled=debate_enabled,
        max_audit_attempts=max_audit_attempts,
        market_label=providers.market_label,
    )

    attempts: list[CallAttemptRecord] = []
    for ticker in selected:
        attempt_id = daily_call_attempt_id(session, ticker)
        prior = store.get_call_attempt(attempt_id)
        if prior is not None:
            attempts.append(prior)
            continue
        attempt = _execute_daily_attempt(
            store,
            session=session,
            ticker=ticker,
            providers=providers,
            graph=graph,
            now=now,
            progress_callback=progress_callback,
        )
        store.save_call_attempt(attempt)
        attempts.append(attempt)

    scan = PoolScanRecord(
        scan_id=pool_scan_id(session),
        as_of_session=session,
        pool_name=DAILY_TRADING_POOL_VERSION,
        pool_size=len(set(pool)),
        call_slots=int(call_slots),
        screened=screened,
        selected=selected,
        ranking=ranking,
        warnings=warnings,
        created_at=now,
    )
    try:
        store.save_pool_scan(scan)
    except DuplicateRecordError:  # pragma: no cover - concurrent writer
        existing = store.get_pool_scan(session)
        if existing is not None:
            return existing, attempts
        raise
    return scan, attempts


__all__ = [
    "DAILY_CALL_SLOTS",
    "DAILY_MAX_POSITIONS",
    "RETRY_503_DELAY_SECONDS",
    "daily_call_attempt_id",
    "is_llm_503_attempt",
    "pool_scan_id",
    "rank_pool",
    "retry_daily_503_attempts",
    "scan_daily_pool",
]
