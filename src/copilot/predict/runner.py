"""Prediction runner: weekly fixed-cadence calls, event-triggered calls, and outcome resolution.

Cron-ready entry point::

    python -m copilot.predict.runner --mode weekly
    python -m copilot.predict.runner --mode event
    python -m copilot.predict.runner --mode resolve
    python -m copilot.predict.runner --mode weekly --offline --as-of 2026-12-18 --db data/demo.sqlite

Modes
-----
* ``weekly`` — for each watchlist name, if no ``weekly_primary`` prediction exists for the
  target session (the latest trading session on/before the most recent Friday, or an explicit
  ``--as-of`` date), run the research graph (which is point-in-time as of that session),
  require the deterministic auditor to pass, freeze the deadbands, and append a Prediction.
  Re-running the same session is idempotent: existing predictions are skipped without any
  LLM call.
* ``event`` — scan recent news/disclosures for high-materiality items (e.g. 8-K Item 2.02
  earnings) that have not yet triggered a call. The entry session is the first trading
  session whose close comes after the publication timestamp; the call is tagged
  ``series="event"`` and kept out of the primary series.
* ``resolve`` — fill in outcomes for closed horizons (5d and 1d for weekly/event; 5d only for
  ``discovery``) and print the scorecards (N, 95% CI clustered by prediction date, Brier, log
  loss, calibration bins, baselines including ``momentum_20d``).

Every research run (including auditor-rejected ones) is snapshotted in ``research_runs``.
The wording guardrail applies everywhere: predictions are directional expectations for
research evaluation only — never investment advice or execution instructions.
"""

from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from copilot.agents.auditor import audit_memo
from copilot.agents.llm import LLMClient
from copilot.config import BENCHMARK_TICKER, DEFAULT_WATCHLIST, Settings, get_settings
from copilot.graph import ResearchResult, build_research_graph, run_research
from copilot.ingest.edgar import EdgarClient, EdgarProvider
from copilot.ingest.market_data import CSVProvider, MarketDataError, YFinanceProvider
from copilot.ingest.news import NewsAggregator, RSSClient, google_news_feeds
from copilot.predict.attribution import review_pending_outcomes
from copilot.predict.calibration import calibrated_confidence_for
from copilot.predict.contract import (
    EVENT_SERIES,
    HORIZON_PRIMARY_DAYS,
    HORIZON_SECONDARY_DAYS,
    PRIMARY_SERIES,
    WEEKLY_CADENCE_WEEKDAY,
    PredictionContractError,
    ResolutionError,
    event_entry_session,
    event_prediction_id,
    latest_session,
    most_recent_weekday,
    prediction_from_memo,
    prediction_horizons,
    resolve_prediction,
    sessions_until,
    weekly_prediction_id,
)
from copilot.predict.memory import build_memory_digest
from copilot.predict.scoring import scorecards
from copilot.schemas.agents import NewsItem
from copilot.schemas.predictions import Outcome, Prediction, Scorecard
from copilot.storage import CopilotStore, DuplicateRecordError, ResearchRunRecord

DEFAULT_EVENT_LOOKBACK_DAYS = 5


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #
@dataclass
class Providers:
    """Data providers used by the runner (all point-in-time aware)."""

    statement: Any
    market: Any
    news: Any

    @property
    def market_label(self) -> str:
        return "CSV fixture" if isinstance(self.market, CSVProvider) else "yfinance"


def default_providers(
    *,
    offline: bool = False,
    tickers: Sequence[str] = DEFAULT_WATCHLIST,
    settings: Settings | None = None,
) -> Providers:
    """Build live or offline providers.

    Offline mode reads the trimmed fixtures (``data/fixtures/edgar``, ``data/fixtures/prices``)
    and never touches the network. Live mode uses the configured EDGAR cache/API, yfinance
    and Google News RSS feeds for the tickers.
    """
    settings = settings or get_settings()
    market: Any
    if offline:
        fixtures = settings.fixtures_dir
        edgar = EdgarProvider(EdgarClient(settings=settings, offline=True, cache_dir=fixtures / "edgar"))
        market = CSVProvider(fixtures / "prices")
        news = NewsAggregator(
            edgar=edgar,
            rss_client=RSSClient(settings=settings, offline=True),
            rss_feeds=[],
        )
        return Providers(statement=edgar, market=market, news=news)
    edgar = EdgarProvider(EdgarClient(settings=settings))
    market = YFinanceProvider(settings=settings)
    news = NewsAggregator(
        edgar=edgar, rss_client=RSSClient(settings=settings), rss_feeds=google_news_feeds(list(tickers))
    )
    return Providers(statement=edgar, market=market, news=news)


def _make_llm(settings: Settings, *, offline: bool, stub_llm: bool, llm: LLMClient | None) -> LLMClient:
    if llm is not None:
        return llm
    return LLMClient(settings, stub=True if (offline or stub_llm) else None)


def _run_record(
    result: ResearchResult,
    *,
    series: str,
    status: str,
    prediction_id: str | None,
    session: date,
    now: datetime,
) -> ResearchRunRecord:
    meta = result.memo.model_meta or {}

    def _opt_float(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    return ResearchRunRecord(
        run_id=f"run-{result.ticker}-{series}-{session.isoformat()}-{uuid.uuid4().hex[:10]}",
        ticker=result.ticker,
        as_of_session=session,
        series=series,
        prediction_id=prediction_id,
        status=status,
        created_at=now,
        audit_passed=result.audit.passed,
        audit_pass_rate=result.audit.pass_rate,
        audit_attempts=result.audit_attempts,
        model_slug=meta.get("model"),
        generation_id=meta.get("generation_id"),
        cost_usd=_opt_float(meta.get("cost_usd")),
        packet=result.packet,
        memo=result.memo,
        audit=result.audit,
        worker_analyses={k: v.model_dump(mode="json") for k, v in result.worker_analyses.items()},
        bull_argument=result.bull_argument.model_dump(mode="json") if result.bull_argument else None,
        bear_argument=result.bear_argument.model_dump(mode="json") if result.bear_argument else None,
    )


def _audit_gate_and_save(
    store: CopilotStore,
    result: ResearchResult,
    *,
    series: str,
    session: date,
    now: datetime,
    providers: Providers,
    trigger_news_ids: Sequence[str] = (),
    horizon_primary_days: int = HORIZON_PRIMARY_DAYS,
    horizon_secondary_days: int | None = HORIZON_SECONDARY_DAYS,
    memory: dict[str, Any] | None = None,
) -> tuple[str, Prediction | None, str | None]:
    """Enforce the deterministic-audit gate, freeze the prediction, snapshot the run.

    Returns ``(status, prediction_or_None, error_or_None)`` where status is one of
    ``recorded``, ``duplicate``, ``rejected_audit``, ``rejected_contract``.

    The grounding audit is recomputed here from ``result.memo`` + ``result.packet`` rather
    than trusting ``result.audit.passed`` from upstream: a stale or tampered passed flag can
    never write a prediction. The recomputed audit replaces ``result.audit`` for snapshots,
    summaries, and the caller's attempt row. Accepted predictions and their research-run
    snapshot are committed in one SQLite transaction.
    """
    audit = audit_memo(result.memo, result.packet)
    result.audit = audit
    if not audit.passed:
        audit_error = "; ".join(audit.warnings) or "memo failed deterministic audit"
        store.save_research_run(
            _run_record(
                result,
                series=series,
                status="rejected_audit",
                prediction_id=None,
                session=session,
                now=now,
            )
        )
        return "rejected_audit", None, audit_error

    prediction: Prediction | None = None
    error: str | None = None
    try:
        prices = providers.market.get_prices(result.ticker, as_of=session)
        raw_confidence = result.memo.view_confidence
        calibrated = (
            calibrated_confidence_for(
                store,
                series=series,
                raw_confidence=float(raw_confidence),
                as_of_session=session,
                horizon_days=horizon_primary_days,
            )
            if raw_confidence is not None
            else None
        )
        prediction = prediction_from_memo(
            ticker=result.ticker,
            as_of_session=session,
            as_of_utc=now,
            memo=result.memo,
            packet=result.packet,
            prices=prices,
            series=series,  # type: ignore[arg-type]
            trigger_news_ids=list(trigger_news_ids),
            horizon_primary_days=horizon_primary_days,
            horizon_secondary_days=horizon_secondary_days,
            calibrated_confidence=calibrated,
        )
    except (PredictionContractError, MarketDataError) as exc:
        status = "rejected_contract"
        error = str(exc)
        store.save_research_run(
            _run_record(
                result,
                series=series,
                status=status,
                prediction_id=None,
                session=session,
                now=now,
            )
        )
        return status, prediction, error

    run = _run_record(
        result,
        series=series,
        status="recorded",
        prediction_id=prediction.prediction_id,
        session=session,
        now=now,
    )
    status, _ = store.save_prediction_with_research_run(
        prediction, run, memory_digest=memory
    )
    return status, prediction, error


def _summary(
    ticker: str,
    status: str,
    session: date,
    prediction: Prediction | None = None,
    result: ResearchResult | None = None,
    error: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ticker": ticker,
        "status": status,
        "session": session.isoformat(),
        "prediction_id": prediction.prediction_id if prediction is not None else None,
        "direction": prediction.direction.value if prediction is not None else None,
        "confidence": prediction.confidence if prediction is not None else None,
        "calibrated_confidence": (
            prediction.calibrated_confidence if prediction is not None else None
        ),
        "audit_passed": result.audit.passed if result is not None else None,
        "audit_pass_rate": result.audit.pass_rate if result is not None else None,
        "audit_attempts": result.audit_attempts if result is not None else None,
        "error": error,
    }
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------- #
# Weekly mode
# --------------------------------------------------------------------------- #
def run_weekly(
    store: CopilotStore,
    *,
    as_of: date | None = None,
    tickers: Sequence[str] = DEFAULT_WATCHLIST,
    llm: LLMClient | None = None,
    providers: Providers | None = None,
    offline: bool = False,
    stub_llm: bool = False,
    now_utc: datetime | None = None,
    debate_enabled: bool = False,
    max_audit_attempts: int = 2,
    settings: Settings | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Record the weekly primary calls for ``tickers`` at the target session.

    Fixed weekly cadence: the target is the most recent Friday on/before ``as_of``
    (or on/before today when ``as_of`` is omitted), then the latest trading session
    on/before that Friday. Passing a Monday-Thursday date therefore still resolves to
    the same Friday session, so ad-hoc deep-analysis runs cannot create a second
    ``weekly_primary`` call in the same weekly cycle. A ticker that already has a
    ``weekly_primary`` prediction for the session is skipped (idempotent).
    """
    settings = settings or get_settings()
    tickers = [t.upper() for t in tickers]
    now = now_utc or datetime.now(UTC)
    providers = providers or default_providers(offline=offline, tickers=tickers, settings=settings)
    llm = _make_llm(settings, offline=offline, stub_llm=stub_llm, llm=llm)

    target = most_recent_weekday(as_of or now.date(), WEEKLY_CADENCE_WEEKDAY)
    calendar_prices = providers.market.get_prices(BENCHMARK_TICKER, as_of=target)
    session = latest_session(calendar_prices, target)
    if session is None:
        raise ValueError(f"no trading session on or before {target.isoformat()}")

    graph = build_research_graph(
        llm,
        statement_provider=providers.statement,
        market_provider=providers.market,
        news_provider=providers.news,
        debate_enabled=debate_enabled,
        max_audit_attempts=max_audit_attempts,
        market_label=providers.market_label,
    )

    summaries: list[dict[str, Any]] = []
    for ticker in tickers:
        existing = store.get_prediction(weekly_prediction_id(ticker, session))
        if existing is not None:
            summaries.append(_summary(ticker, "duplicate", session, existing))
            continue
        try:
            if progress_callback:
                progress_callback(f"Loading {ticker} filings, market prices, and news")
            # As-of-safe memory: only outcomes resolved strictly before ``session`` are included.
            memory = build_memory_digest(
                store, ticker=ticker, series=PRIMARY_SERIES, as_of_session=session
            )
            result = run_research(
                ticker, session, graph=graph, progress_callback=progress_callback, memory=memory
            )
        except Exception as exc:  # noqa: BLE001 — one bad ticker must not abort the batch
            summaries.append(_summary(ticker, "error", session, error=f"{type(exc).__name__}: {exc}"))
            continue
        status, prediction, error = _audit_gate_and_save(
            store,
            result,
            series=PRIMARY_SERIES,
            session=session,
            now=now,
            providers=providers,
            memory=memory,
        )
        if progress_callback:
            progress_callback("Saving accepted forecast" if prediction else f"Forecast not saved: {status}")
        summaries.append(_summary(ticker, status, session, prediction, result, error))
    return summaries


# --------------------------------------------------------------------------- #
# Event mode
# --------------------------------------------------------------------------- #
def run_events(
    store: CopilotStore,
    *,
    as_of: date | None = None,
    tickers: Sequence[str] = DEFAULT_WATCHLIST,
    llm: LLMClient | None = None,
    providers: Providers | None = None,
    offline: bool = False,
    stub_llm: bool = False,
    now_utc: datetime | None = None,
    lookback_days: int = DEFAULT_EVENT_LOOKBACK_DAYS,
    debate_enabled: bool = False,
    max_audit_attempts: int = 2,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Record event-triggered calls for fresh high-materiality disclosures.

    A disclosure is "fresh" when no ``event`` prediction for the ticker already references
    its news id. Fresh disclosures for one ticker are batched; the entry session is the
    first trading session whose close comes after the latest fresh publication. If that
    session's price bar is not available yet the call is deferred to a later run.
    """
    settings = settings or get_settings()
    tickers = [t.upper() for t in tickers]
    now = now_utc or datetime.now(UTC)
    target = as_of or now.date()
    providers = providers or default_providers(offline=offline, tickers=tickers, settings=settings)
    llm = _make_llm(settings, offline=offline, stub_llm=stub_llm, llm=llm)

    calendar_prices = providers.market.get_prices(BENCHMARK_TICKER, as_of=target)
    sessions = sessions_until(calendar_prices, target)
    cutoff = datetime.combine(target, time(23, 59, 59), tzinfo=UTC)
    window_start = target - timedelta(days=lookback_days)

    graph = build_research_graph(
        llm,
        statement_provider=providers.statement,
        market_provider=providers.market,
        news_provider=providers.news,
        debate_enabled=debate_enabled,
        max_audit_attempts=max_audit_attempts,
        market_label=providers.market_label,
    )

    summaries: list[dict[str, Any]] = []
    for ticker in tickers:
        try:
            news = providers.news.get_news([ticker], as_of=cutoff, since=window_start, limit=200)
        except Exception as exc:  # noqa: BLE001 — news is best-effort here
            summaries.append(_summary(ticker, "error", target, error=f"news: {type(exc).__name__}: {exc}"))
            continue
        high = [n for n in news if n.materiality == "high"]
        used_ids = {
            news_id
            for p in store.list_predictions(series=EVENT_SERIES, ticker=ticker)
            for news_id in p.trigger_news_ids
        }
        fresh: list[NewsItem] = sorted(
            (n for n in high if n.id not in used_ids), key=lambda n: n.published_at
        )
        if not fresh:
            summaries.append(_summary(ticker, "no_event", target))
            continue

        entry = event_entry_session(fresh[-1].published_at, sessions)
        if entry is None or entry > target:
            summaries.append(
                _summary(
                    ticker, "awaiting_session", target, extra={"trigger_news_ids": [n.id for n in fresh]}
                )
            )
            continue
        trigger_ids = [n.id for n in fresh]
        try:
            ticker_prices = providers.market.get_prices(ticker, as_of=entry)
        except Exception as exc:  # noqa: BLE001
            summaries.append(_summary(ticker, "error", entry, error=f"prices: {type(exc).__name__}: {exc}"))
            continue
        if pd.Timestamp(entry) not in ticker_prices.index:
            summaries.append(
                _summary(ticker, "awaiting_price", entry, extra={"trigger_news_ids": trigger_ids})
            )
            continue

        existing = store.get_prediction(event_prediction_id(ticker, entry, trigger_ids))
        if existing is not None and set(trigger_ids) <= set(existing.trigger_news_ids):
            summaries.append(
                _summary(ticker, "duplicate", entry, existing, extra={"trigger_news_ids": trigger_ids})
            )
            continue
        try:
            memory = build_memory_digest(
                store, ticker=ticker, series=EVENT_SERIES, as_of_session=entry
            )
            result = run_research(ticker, entry, graph=graph, memory=memory)
        except Exception as exc:  # noqa: BLE001 — one bad ticker must not abort the batch
            summaries.append(_summary(ticker, "error", entry, error=f"{type(exc).__name__}: {exc}"))
            continue
        status, prediction, error = _audit_gate_and_save(
            store,
            result,
            series=EVENT_SERIES,
            session=entry,
            now=now,
            providers=providers,
            trigger_news_ids=trigger_ids,
            memory=memory,
        )
        summaries.append(
            _summary(
                ticker, status, entry, prediction, result, error, extra={"trigger_news_ids": trigger_ids}
            )
        )
    return summaries


# --------------------------------------------------------------------------- #
# Resolve mode
# --------------------------------------------------------------------------- #
def resolve_pending(
    store: CopilotStore,
    *,
    tickers: Sequence[str] | None = None,
    market_provider: Any | None = None,
    now_utc: datetime | None = None,
    settings: Settings | None = None,
    as_of_session: date | None = None,
) -> list[Outcome]:
    """Resolve all closed horizons that do not yet have an outcome row. Idempotent.

    With ``as_of_session`` set, only predictions and prices dated on/before that session
    are used, so historical replays cannot resolve future outcomes.
    """
    settings = settings or get_settings()
    now = now_utc or datetime.now(UTC)
    market_provider = market_provider or YFinanceProvider(settings=settings)
    allowed = {t.upper() for t in tickers} if tickers else None
    existing = {(o.prediction_id, o.horizon_days) for o in store.list_outcomes()}
    price_cache: dict[str, pd.DataFrame | None] = {}
    newly: list[Outcome] = []

    for prediction in store.list_predictions():
        if allowed is not None and prediction.ticker not in allowed:
            continue
        if as_of_session is not None and prediction.as_of_session > as_of_session:
            continue
        pending = [
            (h, _db)
            for h, _db in prediction_horizons(prediction)
            if (prediction.prediction_id, h) not in existing
        ]
        if not pending:
            continue
        if prediction.ticker not in price_cache:
            try:
                price_cache[prediction.ticker] = market_provider.get_prices(
                    prediction.ticker, as_of=as_of_session
                )
            except Exception:  # noqa: BLE001 — leave unresolved, retry on the next run
                price_cache[prediction.ticker] = None
        prices = price_cache[prediction.ticker]
        if prices is None:
            continue
        try:
            outcomes = resolve_prediction(prediction, prices, resolved_at=now)
        except ResolutionError:
            continue
        for outcome in outcomes:
            if as_of_session is not None and outcome.exit_session > as_of_session:
                continue
            key = (outcome.prediction_id, outcome.horizon_days)
            if key in existing:
                continue
            try:
                store.save_outcome(outcome)
            except DuplicateRecordError:  # pragma: no cover - concurrent writer
                continue
            existing.add(key)
            newly.append(outcome)

    # Deterministic post-mortems for every resolved outcome (idempotent; benchmarks optional).
    try:
        benchmark_prices = market_provider.get_prices(BENCHMARK_TICKER, as_of=as_of_session)
    except Exception:  # noqa: BLE001 — benchmark is optional context for post-mortems
        benchmark_prices = None
    review_pending_outcomes(
        store,
        benchmark_prices=benchmark_prices,
        reviewed_at=now,
        as_of_session=as_of_session,
    )
    return newly


def scorecards_from_store(
    store: CopilotStore,
    *,
    market_provider: Any | None = None,
    settings: Settings | None = None,
    offline: bool = False,
) -> list[Scorecard]:
    """Load the log and build all six scorecard slices (momentum baseline when prices load)."""
    settings = settings or get_settings()
    predictions = store.list_predictions()
    outcomes = store.list_outcomes()
    if market_provider is None and offline:
        market_provider = CSVProvider(settings.fixtures_dir / "prices")
    elif market_provider is None:
        market_provider = YFinanceProvider(settings=settings)
    resolved_ids = {o.prediction_id for o in outcomes}
    tickers = sorted({p.ticker for p in predictions if p.prediction_id in resolved_ids})
    prices_by_ticker: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        try:
            prices_by_ticker[ticker] = market_provider.get_prices(ticker)
        except Exception:  # noqa: BLE001 — momentum baseline is optional
            continue
    return scorecards(predictions, outcomes, prices_by_ticker=prices_by_ticker)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_tickers(value: str | None) -> list[str]:
    if not value:
        return list(DEFAULT_WATCHLIST)
    return [t.strip().upper() for t in value.split(",") if t.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m copilot.predict.runner",
        description="Weekly / event-triggered research prediction log and resolver.",
    )
    parser.add_argument("--mode", choices=("weekly", "event", "resolve"), required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="target date (YYYY-MM-DD)")
    parser.add_argument("--tickers", default=None, help="comma-separated tickers (default: watchlist)")
    parser.add_argument("--db", default=None, help="SQLite path (default: settings.db_path)")
    parser.add_argument("--offline", action="store_true", help="use fixtures + stub LLM (no network)")
    parser.add_argument("--stub-llm", action="store_true", help="force deterministic stub LLM")
    parser.add_argument("--debate", action="store_true", help="enable bull/bear debate (extra LLM calls)")
    parser.add_argument(
        "--event-lookback-days",
        type=int,
        default=DEFAULT_EVENT_LOOKBACK_DAYS,
        help="event news lookback window",
    )
    parser.add_argument("--max-audit-attempts", type=int, default=2)
    return parser


def _print_summary(rows: Sequence[dict[str, Any]]) -> None:
    for row in rows:
        bits = [f"{row['ticker']:<5}", f"{row['status']:<18}", f"session={row['session']}"]
        if row.get("prediction_id"):
            bits.append(str(row["prediction_id"]))
        if row.get("direction"):
            bits.append(f"dir={row['direction']}")
        if row.get("confidence") is not None:
            bits.append(f"conf={row['confidence']:.2f}")
        if row.get("audit_pass_rate") is not None:
            bits.append(f"audit={row['audit_pass_rate']:.0%}/{row['audit_attempts']} attempt(s)")
        if row.get("trigger_news_ids"):
            bits.append(f"triggers={len(row['trigger_news_ids'])}")
        if row.get("error"):
            bits.append(f"error={row['error']}")
        print("  " + "  ".join(bits))


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    tickers = _parse_tickers(args.tickers)
    db_path = Path(args.db) if args.db else settings.db_path
    store = CopilotStore(db_path)

    if args.mode == "weekly":
        providers = default_providers(offline=args.offline, tickers=tickers, settings=settings)
        rows = run_weekly(
            store,
            as_of=args.as_of,
            tickers=tickers,
            providers=providers,
            offline=args.offline,
            stub_llm=args.stub_llm,
            debate_enabled=args.debate,
            max_audit_attempts=args.max_audit_attempts,
            settings=settings,
        )
        print(f"weekly primary calls -> {db_path}")
        _print_summary(rows)
        return 0

    if args.mode == "event":
        providers = default_providers(offline=args.offline, tickers=tickers, settings=settings)
        rows = run_events(
            store,
            as_of=args.as_of,
            tickers=tickers,
            providers=providers,
            offline=args.offline,
            stub_llm=args.stub_llm,
            lookback_days=args.event_lookback_days,
            debate_enabled=args.debate,
            max_audit_attempts=args.max_audit_attempts,
            settings=settings,
        )
        print(f"event-triggered calls -> {db_path}")
        _print_summary(rows)
        return 0

    # resolve
    market = (
        CSVProvider(settings.fixtures_dir / "prices") if args.offline else YFinanceProvider(settings=settings)
    )
    newly = resolve_pending(
        store, tickers=tickers if args.tickers else None, market_provider=market, settings=settings
    )
    print(f"resolved {len(newly)} new outcome(s) -> {db_path}")
    for outcome in newly:
        print(
            f"  {outcome.prediction_id}  h={outcome.horizon_days}d  "
            f"{outcome.entry_session}->{outcome.exit_session}  ret={outcome.return_frac:+.2%}  "
            f"deadband={outcome.deadband:.2%}  label={outcome.label.value}"
        )
    from copilot.predict.scoring import format_scorecards

    cards = scorecards_from_store(store, market_provider=market, settings=settings, offline=args.offline)
    print()
    print(format_scorecards(cards))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = [
    "DEFAULT_EVENT_LOOKBACK_DAYS",
    "Providers",
    "build_parser",
    "default_providers",
    "main",
    "resolve_pending",
    "run_events",
    "run_weekly",
    "scorecards_from_store",
]
