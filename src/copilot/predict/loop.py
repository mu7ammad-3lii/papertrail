"""Autonomous post-close daily/weekly paper-trading research loop (virtual only).

One idempotent invocation for a trading session:

1. Resolve the NYSE session for ``--as-of`` (holiday-aware); prefetch market data and fail
   loudly if the benchmark session bar is not yet available (rather than recording a slate
   of missing-price calls).
2. Settle the virtual ledger at today's close: fill yesterday's queued orders at today's
   open with explicit slippage/commission, close positions due today at today's close, and
   mark both paper cohorts to market.
3. Rank the fixed pre-registered 161-name pool with the frozen deterministic screener,
   select the top 25, run audited ``daily_primary`` research calls (1-day horizon), log the
   full scan and every call attempt, and queue up to 10 passing non-flat calls as virtual
   daily trades for the next open.
4. On the last session of a week, also run the watchlist ``weekly_primary`` calls and queue
   up to 10 passing non-flat calls into the separate weekly paper cohort (signal Friday
   close -> next open -> fifth-session close).
5. Resolve due outcomes/post-mortems as of the session and write deterministic daily (and,
   at week end, weekly) Markdown/JSON/PDF reports.

There is no broker integration and no order execution path anywhere in the package. A
stub/offline run is refused against the live database.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from copilot.agents.llm import LLMClient
from copilot.config import BENCHMARK_TICKER, DEFAULT_WATCHLIST, Settings, get_settings
from copilot.engines.screener import DAILY_TRADING_POOL
from copilot.ingest.market_data import CSVProvider, YFinanceProvider
from copilot.predict.contract import latest_session
from copilot.predict.daily import (
    DAILY_CALL_SLOTS,
    RETRY_503_DELAY_SECONDS,
    retry_daily_503_attempts,
    scan_daily_pool,
)
from copilot.predict.paper import (
    DAILY_COHORT,
    DAILY_MAX_POSITIONS,
    WEEKLY_COHORT,
    WEEKLY_MAX_POSITIONS,
    is_last_session_of_week,
    latest_completed_session,
    latest_expected_session,
    paper_summary,
    process_paper_session,
    queue_orders_for_session,
)
from copilot.predict.reports import (
    write_daily_report,
    write_weekly_report,
)
from copilot.predict.runner import (
    default_providers,
    resolve_pending,
    run_weekly,
)
from copilot.storage import CopilotStore


class LoopSafetyError(RuntimeError):
    """Raised when a stub/offline run is attempted against the live database."""


def is_live_database(db_path: Path | str, settings: Settings) -> bool:
    """True when ``db_path`` resolves to the configured live database path."""
    try:
        return Path(db_path).resolve() == Path(settings.db_path).resolve()
    except OSError:  # pragma: no cover - defensive path handling
        return False


def _prefetch(providers: Any, tickers: Sequence[str]) -> None:
    prefetch = getattr(providers.market, "prefetch", None)
    if not callable(prefetch):
        return
    symbols = list(dict.fromkeys([*tickers, BENCHMARK_TICKER]))
    try:
        prefetch(symbols, refresh=True)
    except TypeError:
        try:
            prefetch(symbols)
        except Exception:  # noqa: BLE001 — per-ticker fallback still handles data issues
            return
    except Exception:  # noqa: BLE001 — per-ticker fallback still handles data issues
        return


def assert_session_data_ready(providers: Any, session: date) -> None:
    """Fail loudly when the benchmark has no bar on ``session`` yet.

    This prevents an early/stale-data run from recording a whole slate of ``missing_price``
    coverage misses that cannot be backfilled later.
    """
    try:
        benchmark = providers.market.get_prices(BENCHMARK_TICKER, as_of=session)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"market data not ready: cannot load {BENCHMARK_TICKER} for {session.isoformat()} "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if latest_session(benchmark, session) != session:
        raise RuntimeError(
            f"market data not ready: {BENCHMARK_TICKER} has no close bar for session "
            f"{session.isoformat()} yet; refusing to record calls until data is available"
        )


def run_daily_loop(
    store: CopilotStore,
    *,
    as_of: date | None = None,
    providers: Any | None = None,
    llm: LLMClient | None = None,
    settings: Settings | None = None,
    offline: bool = False,
    stub_llm: bool = False,
    now_utc: datetime | None = None,
    pool: Sequence[str] = DAILY_TRADING_POOL,
    run_weekly_calls: bool = True,
    write_reports: bool = True,
    report_dir: Path | str | None = None,
    debate_enabled: bool = False,
    max_audit_attempts: int = 2,
    retry_503_delay_seconds: float = RETRY_503_DELAY_SECONDS,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the full idempotent post-close loop for one trading session."""
    settings = settings or get_settings()
    if (offline or stub_llm) and is_live_database(store.db_path, settings):
        raise LoopSafetyError(
            "refusing to run a stub/offline research loop against the live database; "
            "use a scratch/demo --db path for stub runs"
        )
    now = now_utc or datetime.now(UTC)
    anchor = as_of or latest_completed_session(now)
    session = latest_expected_session(anchor)
    pool_tickers = [t.upper() for t in pool]
    providers = providers or default_providers(
        offline=offline, tickers=list(dict.fromkeys([*pool_tickers, *DEFAULT_WATCHLIST])), settings=settings
    )
    if llm is None:
        llm = LLMClient(settings, stub=True if (offline or stub_llm) else None)

    def emit(message: str) -> None:
        if progress_callback:
            progress_callback(message)

    # 1) Market data readiness (never poison coverage with stale/missing bars).
    emit(f"Prefetching market data for {len(pool_tickers)} pool names + benchmark")
    _prefetch(providers, pool_tickers)
    assert_session_data_ready(providers, session)

    # 2) Settle today's virtual fills/exits/mark-to-market BEFORE creating today's signals.
    emit(f"Settling virtual paper ledger at {session.isoformat()} close")
    paper_session = process_paper_session(
        store,
        session=session,
        market_provider=providers.market,
        now_utc=now,
    )

    # 3) Daily pool scan + audited 1-day calls (idempotent per session).
    emit(f"Scanning fixed pool and running audited daily calls for {session.isoformat()}")
    scan, attempts = scan_daily_pool(
        store,
        session=session,
        providers=providers,
        llm=llm,
        settings=settings,
        now_utc=now,
        pool=pool_tickers,
        call_slots=DAILY_CALL_SLOTS,
        max_audit_attempts=max_audit_attempts,
        debate_enabled=debate_enabled,
        progress_callback=progress_callback,
    )
    # 3b) Post-scan rescan: retry only transient LLM HTTP 503 attempts, spaced out by
    # one minute by default so the key pool can recover. Audit rejections are final.
    retried = retry_daily_503_attempts(
        store,
        session=session,
        providers=providers,
        llm=llm,
        now_utc=now,
        max_audit_attempts=max_audit_attempts,
        debate_enabled=debate_enabled,
        delay_seconds=retry_503_delay_seconds,
        progress_callback=progress_callback,
    )
    if retried:
        by_id = {a.attempt_id: a for a in attempts}
        by_id.update({a.attempt_id: a for a in retried})
        attempts = list(by_id.values())
    daily_orders = queue_orders_for_session(
        store,
        cohort=DAILY_COHORT,
        signal_session=session,
        market_provider=providers.market,
        max_positions=DAILY_MAX_POSITIONS,
        now_utc=now,
    )

    # 4) Weekly cohort only on the last session of the week (Friday/open holiday-aware).
    weekly_rows: list[dict[str, Any]] = []
    weekly_orders = []
    if run_weekly_calls and is_last_session_of_week(session):
        emit(f"Running weekly_primary calls and weekly paper cohort for {session.isoformat()}")
        weekly_rows = run_weekly(
            store,
            as_of=session,
            tickers=DEFAULT_WATCHLIST,
            llm=llm,
            providers=providers,
            offline=offline,
            stub_llm=stub_llm,
            now_utc=now,
            debate_enabled=debate_enabled,
            max_audit_attempts=max_audit_attempts,
            settings=settings,
            progress_callback=progress_callback,
        )
        weekly_orders = queue_orders_for_session(
            store,
            cohort=WEEKLY_COHORT,
            signal_session=session,
            market_provider=providers.market,
            max_positions=WEEKLY_MAX_POSITIONS,
            now_utc=now,
        )

    # 5) Resolve closed research horizons and write deterministic post-mortems as of session.
    emit(f"Resolving due outcomes as of {session.isoformat()}")
    newly_resolved = resolve_pending(
        store,
        market_provider=providers.market,
        now_utc=now,
        settings=settings,
        as_of_session=session,
    )

    report_paths: dict[str, dict[str, str]] = {}
    if write_reports:
        emit(f"Writing deterministic reports for {session.isoformat()}")
        out_dir = Path(report_dir) if report_dir is not None else settings.data_dir / "reports"
        daily_paths = write_daily_report(
            store,
            session=session,
            market_provider=providers.market,
            output_dir=out_dir,
            settings=settings,
            now_utc=now,
        )
        report_paths["daily"] = {k: str(v) for k, v in daily_paths.items()}
        if is_last_session_of_week(session):
            weekly_paths = write_weekly_report(
                store,
                week_end=session,
                market_provider=providers.market,
                output_dir=out_dir,
                settings=settings,
                now_utc=now,
            )
            report_paths["weekly"] = {k: str(v) for k, v in weekly_paths.items()}

    attempt_counts = Counter(a.status for a in attempts)
    warnings: list[str] = []
    warnings.extend(scan.warnings)
    warnings.extend(paper_session.get("warnings") or [])
    for row in weekly_rows:
        if row.get("status") not in {"recorded", "duplicate"}:
            warnings.append(f"weekly {row.get('ticker')}: {row.get('status')} {row.get('error') or ''}".strip())
    for attempt in attempts:
        if attempt.status not in {"recorded", "duplicate"}:
            warnings.append(
                f"daily {attempt.ticker}: {attempt.status} {attempt.error or ''}".strip()
            )

    return {
        "session": session.isoformat(),
        "as_of": anchor.isoformat(),
        "paper_only": True,
        "scan_id": scan.scan_id,
        "pool_name": scan.pool_name,
        "pool_size": scan.pool_size,
        "selected": list(scan.selected),
        "call_slots": scan.call_slots,
        "attempt_counts": dict(attempt_counts),
        "attempts": [a.model_dump(mode="json") for a in attempts],
        "retry_503_attempted": len(retried),
        "retry_503_recovered": sum(1 for a in retried if a.status in {"recorded", "duplicate"}),
        "daily_orders_created": len(daily_orders),
        "weekly_ran": bool(weekly_rows),
        "weekly_call_statuses": dict(Counter(str(r.get("status")) for r in weekly_rows)),
        "weekly_orders_created": len(weekly_orders),
        "paper_session": paper_session,
        "paper": paper_summary(store),
        "resolved_new": len(newly_resolved),
        "resolved_ids": [o.prediction_id for o in newly_resolved],
        "reports": report_paths,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _report_provider(settings: Settings, *, offline: bool) -> Any:
    return CSVProvider(settings.fixtures_dir / "prices") if offline else YFinanceProvider(settings=settings)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m copilot.predict.loop",
        description="Autonomous daily/weekly virtual paper-trading research loop and reports.",
    )
    parser.add_argument(
        "--mode",
        choices=("run", "daily-report", "weekly-report"),
        default="run",
        help="run the post-close loop, or regenerate a deterministic report only",
    )
    parser.add_argument("--as-of", type=date.fromisoformat, default=None, help="trading/report date (YYYY-MM-DD)")
    parser.add_argument("--db", default=None, help="SQLite path (default: settings.db_path)")
    parser.add_argument("--offline", action="store_true", help="use fixtures + stub LLM (scratch DB only)")
    parser.add_argument("--stub-llm", action="store_true", help="force deterministic stub LLM (scratch DB only)")
    parser.add_argument("--no-weekly", action="store_true", help="skip weekly calls/cohort on week-end sessions")
    parser.add_argument("--no-reports", action="store_true", help="skip report file generation")
    parser.add_argument("--report-dir", default=None, help="override report output directory")
    parser.add_argument("--debate", action="store_true", help="enable bull/bear debate (extra LLM calls)")
    parser.add_argument("--max-audit-attempts", type=int, default=2)
    parser.add_argument(
        "--retry-503-delay",
        type=float,
        default=RETRY_503_DELAY_SECONDS,
        help="seconds to wait between post-scan retries of LLM 503 failures (default: 60)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()
    db_path = Path(args.db) if args.db else settings.db_path
    store = CopilotStore(db_path)
    now = datetime.now(UTC)
    report_dir = Path(args.report_dir) if args.report_dir else settings.data_dir / "reports"

    if args.mode in {"daily-report", "weekly-report"}:
        provider = _report_provider(settings, offline=args.offline)
        if args.mode == "daily-report":
            session = latest_expected_session(args.as_of or latest_completed_session(now))
            paths = write_daily_report(
                store,
                session=session,
                market_provider=provider,
                output_dir=report_dir,
                settings=settings,
                now_utc=now,
            )
            print(f"daily report {session.isoformat()} -> {paths['markdown']}")
        else:
            paths = write_weekly_report(
                store,
                as_of=args.as_of or now.date(),
                market_provider=provider,
                output_dir=report_dir,
                settings=settings,
                now_utc=now,
            )
            print(f"weekly report -> {paths['markdown']}")
        return 0

    try:
        summary = run_daily_loop(
            store,
            as_of=args.as_of,
            settings=settings,
            offline=args.offline,
            stub_llm=args.stub_llm,
            now_utc=now,
            run_weekly_calls=not args.no_weekly,
            write_reports=not args.no_reports,
            report_dir=report_dir,
            debate_enabled=args.debate,
            max_audit_attempts=args.max_audit_attempts,
            retry_503_delay_seconds=args.retry_503_delay,
            progress_callback=lambda msg: print(f"[loop] {msg}", flush=True),
        )
    except LoopSafetyError as exc:
        print(f"SAFETY ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 — unattended job must exit nonzero and loudly
        print(f"LOOP FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"session {summary['session']} -> {db_path}")
    print(
        f"  scan={summary['scan_id']} selected={len(summary['selected'])} "
        f"attempts={summary['attempt_counts']}"
    )
    print(
        f"  daily_orders={summary['daily_orders_created']} "
        f"retry_503={summary['retry_503_attempted']}/{summary['retry_503_recovered']} "
        f"weekly_ran={summary['weekly_ran']} "
        f"weekly_statuses={summary['weekly_call_statuses']} "
        f"weekly_orders={summary['weekly_orders_created']} "
        f"new_outcomes={summary['resolved_new']}"
    )
    for name, paths in (summary.get("reports") or {}).items():
        print(f"  {name} report: {paths.get('markdown')}")
    for warning in summary.get("warnings") or []:
        print(f"  WARNING: {warning}")
    return 0


__all__ = [
    "LoopSafetyError",
    "assert_session_data_ready",
    "build_parser",
    "is_live_database",
    "main",
    "run_daily_loop",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
