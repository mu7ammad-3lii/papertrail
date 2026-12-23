"""Persist Discovery ideas as ``series='discovery'`` prediction-log records.

A discovery scan (``agents/explorer.py``) produces grounded ``TradeIdea`` records from the
deterministic screener shortlist.  This module mirrors each audited idea into SQLite so the
regular prediction loop scores it automatically:

* ``discovery_ideas`` — the append-only exploratory log (always written, idempotent by
  ``idea_id``), with the candidate's entry close, stop and sizing snapshot.
* ``predictions`` — one row per ticker/entry-session with ``series="discovery"``, the idea's
  bias and conviction, and a frozen 5-trading-day volatility deadband.  No secondary horizon
  is attached, so ``resolve_pending`` fills exactly the 5-day outcome once that session closes
  and the ``discovery`` scorecard slice reports accuracy/Brier/log loss against the
  ``momentum_20d`` baseline.

The deterministic grounding audit is enforced as a gate: ideas from a scan whose audit did
not pass remain in the exploratory log but never become predictions.  Prediction IDs are
deterministic (``pred-<TICKER>-discovery-<entry-session>``), so re-running a scan on the same
session is idempotent.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from copilot.agents.auditor import ungrounded_prose_numbers
from copilot.agents.explorer import DiscoveryAudit, DiscoveryReport, TradeIdea, verify_discovery_report
from copilot.agents.llm import PROMPT_VERSION, payload_hash
from copilot.config import DEFAULT_WATCHLIST, get_settings
from copilot.engines.screener import ScreenerCandidate
from copilot.predict.calibration import calibrated_confidence_for
from copilot.predict.contract import (
    DISCOVERY_SERIES,
    HORIZON_PRIMARY_DAYS,
    PRIMARY_SERIES,
    PredictionContractError,
    compute_deadband,
    discovery_prediction_id,
    latest_session,
)
from copilot.schemas.predictions import Direction, Prediction
from copilot.storage import CopilotStore, DiscoveryIdeaRecord, DuplicateRecordError

DISCOVERY_PROMPT_VERSION = f"{PROMPT_VERSION}-discovery"


def tracked_tickers(store: CopilotStore | None = None) -> tuple[str, ...]:
    """Current tracked-stock list: the fixed watchlist first, then Discovery additions.

    Clicking **Deep Analyze** on a Discovery idea records a ``weekly_primary``
    call for that ticker (the prediction log is append-only), so the ticker is
    automatically part of the tracked stocks from then on. When a store is
    supplied, every ticker with a weekly call is appended in sorted order;
    the fixed watchlist keeps its canonical order at the front.
    """
    tracked = [t.upper() for t in DEFAULT_WATCHLIST]
    if store is not None:
        seen = set(tracked)
        extras = sorted(
            {p.ticker.upper() for p in store.list_predictions(series=PRIMARY_SERIES)} - seen
        )
        tracked.extend(extras)
    return tuple(tracked)


def discovery_excluded_tickers(store: CopilotStore | None = None) -> tuple[str, ...]:
    """Tickers Discovery must never screen: the watchlist plus any weekly-tracked name.

    The fixed watchlist is always tracked. When a store is supplied, any ticker that
    already has a ``weekly_primary`` call (for example a discovered name the user sent
    to full deep analysis) is also treated as tracked, so Discovery keeps surfacing
    genuinely new ideas instead of re-predicting names already in the log.
    """
    return tuple(sorted(tracked_tickers(store)))


def prediction_from_discovery_idea(
    idea: TradeIdea,
    *,
    as_of_session: date,
    prices: pd.DataFrame,
    as_of_utc: datetime | None = None,
    model_slug: str | None = None,
    generation_id: str | None = None,
    cost_usd: float | None = None,
    scan_id: str | None = None,
    prompt_version: str = DISCOVERY_PROMPT_VERSION,
    calibrated_confidence: float | None = None,
) -> Prediction:
    """Freeze one grounded discovery idea into a 5-day ``series='discovery'`` prediction.

    Raises:
        PredictionContractError: if the entry session is absent from ``prices``, the price
            history is empty, or the idea bias is not one of ``{up, flat, down}``.
    """
    ticker = idea.ticker.upper()
    if prices is None or len(prices) == 0 or "close" not in prices.columns:
        raise PredictionContractError(f"{ticker}: empty price history for discovery prediction")
    if pd.Timestamp(as_of_session) not in prices.index:
        raise PredictionContractError(f"{ticker}: no price bar on entry session {as_of_session}")
    try:
        direction = Direction(idea.bias)
    except ValueError as exc:
        raise PredictionContractError(f"{ticker}: invalid discovery bias {idea.bias!r}") from exc
    confidence = float(min(1.0, max(0.0, float(idea.conviction))))
    deadband = compute_deadband(prices, as_of_session, HORIZON_PRIMARY_DAYS)
    evidence_ids = list(dict.fromkeys(str(c) for c in idea.cited_metrics))
    rationale = f"{idea.setup_type}: {idea.thesis}".strip().rstrip(":")
    payload = {
        "ticker": ticker,
        "as_of_session": as_of_session.isoformat(),
        "series": DISCOVERY_SERIES,
        "direction": direction.value,
        "confidence": confidence,
        "deadband": deadband,
        "horizons": [HORIZON_PRIMARY_DAYS, None],
        "setup_type": idea.setup_type,
        "entry_reference": idea.entry_reference,
        "invalidation_level": idea.invalidation_level,
        "risk_note": idea.risk_note,
        "thesis": idea.thesis,
        "cited_metrics": evidence_ids,
        "scan_id": scan_id,
        "model_slug": model_slug,
        "prompt_version": prompt_version,
    }
    if calibrated_confidence is not None:
        payload["calibrated_confidence"] = calibrated_confidence
    digest = payload_hash(payload)
    return Prediction(
        prediction_id=discovery_prediction_id(ticker, as_of_session),
        ticker=ticker,
        as_of_utc=as_of_utc or datetime.now(UTC),
        as_of_session=as_of_session,
        series=DISCOVERY_SERIES,
        direction=direction,
        confidence=confidence,
        calibrated_confidence=calibrated_confidence,
        deadband=deadband,
        secondary_deadband=None,
        horizon_primary_days=HORIZON_PRIMARY_DAYS,
        horizon_secondary_days=None,
        trigger_news_ids=[],
        rationale=rationale,
        evidence_ids=evidence_ids,
        payload_hash=digest,
        prompt_version=prompt_version,
        model_slug=model_slug,
        generation_id=generation_id,
        cost_usd=cost_usd,
    )


def persist_discovery_scan(
    store: CopilotStore,
    report: DiscoveryReport,
    audit: DiscoveryAudit,
    candidates: Sequence[ScreenerCandidate],
    *,
    market_provider: Any,
    scan_id: str,
    now_utc: datetime | None = None,
    memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a discovery scan to ``discovery_ideas`` and queue audited ideas as predictions.

    Returns counts plus per-idea rows so callers (HUD/Streamlit) can report exactly what was
    logged, queued, deduplicated, or rejected by the audit/contract gate.
    """
    now = now_utc or datetime.now(UTC)
    # Recompute the deterministic grounding audit at the persistence boundary; never trust
    # a caller-supplied passed flag (a stale or forged audit must not become a prediction).
    audit = verify_discovery_report(report, list(candidates))
    meta = report.model_meta or {}
    model_slug = str(meta.get("model") or ("stub" if meta.get("stub") else "unknown"))
    raw_generation_id = meta.get("generation_id")
    generation_id = str(raw_generation_id) if raw_generation_id else None
    raw_cost = meta.get("cost_usd")
    cost_usd = (
        float(raw_cost) if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool) else None
    )
    by_ticker = {c.ticker.upper(): c for c in candidates}

    idea_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    seen_prediction_ids: set[str] = set()
    audit_error = "; ".join(
        [
            *audit.unknown_tickers,
            *audit.invalid_citations,
            *(f"ungrounded number: {n}" for n in audit.ungrounded_numbers),
        ]
    ) or "discovery grounding audit failed"

    for idea in report.ideas:
        ticker = idea.ticker.upper()
        cand = by_ticker.get(ticker)
        idea_id = f"disc-{ticker}-{report.as_of_date.isoformat()}-{model_slug}-{idea.setup_type}"
        store.save_discovery_idea(
            DiscoveryIdeaRecord(
                idea_id=idea_id,
                scan_id=scan_id,
                as_of_date=report.as_of_date,
                ticker=ticker,
                setup_type=idea.setup_type,
                bias=Direction(idea.bias).value,
                conviction=idea.conviction,
                entry_close=cand.close if cand else None,
                stop_1_5x=cand.stop_1_5x if cand else None,
                recommended_shares=cand.recommended_shares if cand else None,
                thesis=idea.thesis,
                entry_reference=idea.entry_reference,
                invalidation_level=idea.invalidation_level,
                risk_note=idea.risk_note,
                model_slug=model_slug,
                audit_passed=audit.passed,
                created_at=now,
            )
        )
        idea_rows.append({"idea_id": idea_id, "ticker": ticker, "status": "saved"})

        if not audit.passed:
            prediction_rows.append(
                {
                    "ticker": ticker,
                    "idea_id": idea_id,
                    "prediction_id": None,
                    "session": None,
                    "status": "rejected_audit",
                    "error": audit_error,
                }
            )
            continue
        if cand is None:
            prediction_rows.append(
                {
                    "ticker": ticker,
                    "idea_id": idea_id,
                    "prediction_id": None,
                    "session": None,
                    "status": "rejected_contract",
                    "error": f"{ticker}: not present in the screener shortlist",
                }
            )
            continue
        try:
            prices = market_provider.get_prices(ticker, as_of=cand.as_of_date)
        except Exception as exc:  # noqa: BLE001 — missing prices is a clean rejection, not a crash
            prediction_rows.append(
                {
                    "ticker": ticker,
                    "idea_id": idea_id,
                    "prediction_id": None,
                    "session": None,
                    "status": "rejected_contract",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        session = latest_session(prices, cand.as_of_date)
        if session is None:
            prediction_rows.append(
                {
                    "ticker": ticker,
                    "idea_id": idea_id,
                    "prediction_id": None,
                    "session": None,
                    "status": "rejected_contract",
                    "error": f"{ticker}: no trading session on or before {cand.as_of_date.isoformat()}",
                }
            )
            continue
        prediction_id = discovery_prediction_id(ticker, session)
        if prediction_id in seen_prediction_ids or store.get_prediction(prediction_id) is not None:
            prediction_rows.append(
                {
                    "ticker": ticker,
                    "idea_id": idea_id,
                    "prediction_id": prediction_id,
                    "session": session.isoformat(),
                    "status": "duplicate",
                    "error": None,
                }
            )
            continue
        try:
            calibrated = calibrated_confidence_for(
                store,
                series=DISCOVERY_SERIES,
                raw_confidence=float(idea.conviction),
                as_of_session=session,
                horizon_days=HORIZON_PRIMARY_DAYS,
            )
            prediction = prediction_from_discovery_idea(
                idea,
                as_of_session=session,
                prices=prices,
                as_of_utc=now,
                model_slug=model_slug,
                generation_id=generation_id,
                cost_usd=cost_usd,
                scan_id=scan_id,
                calibrated_confidence=calibrated,
            )
        except PredictionContractError as exc:
            prediction_rows.append(
                {
                    "ticker": ticker,
                    "idea_id": idea_id,
                    "prediction_id": prediction_id,
                    "session": session.isoformat(),
                    "status": "rejected_contract",
                    "error": str(exc),
                }
            )
            continue
        try:
            store.save_prediction(prediction, memory_digest=memory)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            status = "duplicate"
        else:
            status = "recorded"
            seen_prediction_ids.add(prediction_id)
        prediction_rows.append(
            {
                "ticker": ticker,
                "idea_id": idea_id,
                "prediction_id": prediction_id,
                "session": session.isoformat(),
                "status": status,
                "direction": prediction.direction.value,
                "confidence": prediction.confidence,
                "deadband": prediction.deadband,
                "error": None,
            }
        )

    return {
        "scan_id": scan_id,
        "ideas_saved": len(idea_rows),
        "idea_rows": idea_rows,
        "predictions_recorded": sum(1 for r in prediction_rows if r["status"] == "recorded"),
        "predictions_duplicate": sum(1 for r in prediction_rows if r["status"] == "duplicate"),
        "predictions_rejected": sum(
            1 for r in prediction_rows if str(r["status"]).startswith("rejected")
        ),
        "prediction_rows": prediction_rows,
    }


def _stored_idea_ungrounded_numbers(record: DiscoveryIdeaRecord) -> list[str]:
    """Re-audit persisted discovery prose against the deterministic snapshot columns.

    Legacy ``discovery_ideas`` rows did not store the full candidate metric map, so the
    backfill gate can only verify numbers against the frozen entry/stop/sizing values.
    Anything else in the prose is treated as ungrounded and the row stays exploratory.
    """
    metrics: dict[str, float | int] = {}
    if record.entry_close is not None:
        metrics["tech.daily.close"] = record.entry_close
    if record.stop_1_5x is not None:
        metrics["risk.stop_1_5x"] = record.stop_1_5x
    if record.recommended_shares is not None:
        metrics["risk.recommended_shares"] = record.recommended_shares
    return ungrounded_prose_numbers(
        [record.thesis, record.entry_reference, record.invalidation_level, record.risk_note],
        metrics,
        known_ids=metrics.keys(),
    )


def _trade_idea_from_record(record: DiscoveryIdeaRecord) -> TradeIdea:
    """Rebuild the minimal :class:`TradeIdea` needed to queue a stored discovery idea."""
    cited: list[str] = []
    for ref in (record.entry_reference, record.invalidation_level):
        ref = (ref or "").strip()
        if ref and " " not in ref and "$" not in ref and ref not in cited:
            cited.append(ref)
    return TradeIdea(
        ticker=record.ticker.upper(),
        setup_type=record.setup_type,
        bias=Direction(record.bias),
        conviction=record.conviction,
        thesis=record.thesis,
        entry_reference=record.entry_reference,
        invalidation_level=record.invalidation_level,
        risk_note=record.risk_note,
        cited_metrics=cited,
    )


def backfill_discovery_predictions(
    store: CopilotStore,
    *,
    market_provider: Any,
    limit: int = 1000,
) -> dict[str, Any]:
    """Queue previously logged audited discovery ideas that have no ``discovery`` prediction yet.

    Older scans wrote only to ``discovery_ideas``.  This helper turns those rows into
    ``series='discovery'`` predictions keyed by the entry session derived from the stored
    ``as_of_date`` and price history.  Idempotent: existing predictions are reported as
    duplicates and never overwritten.
    """
    rows: list[dict[str, Any]] = []
    recorded = duplicates = rejected = 0
    for record in store.list_discovery_ideas(limit=limit):
        ticker = record.ticker.upper()
        base: dict[str, Any] = {
            "idea_id": record.idea_id,
            "ticker": ticker,
            "as_of_date": record.as_of_date.isoformat(),
        }
        if not record.audit_passed:
            rejected += 1
            rows.append({**base, "status": "rejected_audit", "prediction_id": None, "error": None})
            continue
        ungrounded = _stored_idea_ungrounded_numbers(record)
        if ungrounded:
            rejected += 1
            rows.append(
                {
                    **base,
                    "status": "rejected_audit",
                    "prediction_id": None,
                    "error": f"ungrounded number(s): {', '.join(ungrounded)}",
                }
            )
            continue
        try:
            prices = market_provider.get_prices(ticker, as_of=record.as_of_date)
        except Exception as exc:  # noqa: BLE001 — missing prices is a clean skip
            rejected += 1
            rows.append(
                {
                    **base,
                    "status": "rejected_contract",
                    "prediction_id": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        session = latest_session(prices, record.as_of_date)
        if session is None:
            rejected += 1
            rows.append(
                {
                    **base,
                    "status": "rejected_contract",
                    "prediction_id": None,
                    "error": f"no trading session on or before {record.as_of_date.isoformat()}",
                }
            )
            continue
        prediction_id = discovery_prediction_id(ticker, session)
        if store.get_prediction(prediction_id) is not None:
            duplicates += 1
            rows.append(
                {**base, "status": "duplicate", "prediction_id": prediction_id, "error": None}
            )
            continue
        try:
            prediction = prediction_from_discovery_idea(
                _trade_idea_from_record(record),
                as_of_session=session,
                prices=prices,
                as_of_utc=record.created_at,
                model_slug=record.model_slug,
                scan_id=record.scan_id,
            )
        except (PredictionContractError, ValueError) as exc:
            rejected += 1
            rows.append(
                {
                    **base,
                    "status": "rejected_contract",
                    "prediction_id": prediction_id,
                    "error": str(exc),
                }
            )
            continue
        try:
            store.save_prediction(prediction)
        except DuplicateRecordError:  # pragma: no cover - concurrent writer
            duplicates += 1
            status = "duplicate"
        else:
            recorded += 1
            status = "recorded"
        rows.append(
            {
                **base,
                "status": status,
                "prediction_id": prediction_id,
                "session": session.isoformat(),
                "direction": prediction.direction.value,
                "confidence": prediction.confidence,
                "deadband": prediction.deadband,
                "error": None,
            }
        )
    return {
        "recorded": recorded,
        "duplicate": duplicates,
        "rejected": rejected,
        "rows": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Queue any legacy ``discovery_ideas`` rows as ``series='discovery'`` predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backfill", action="store_true", help="queue stored discovery ideas")
    parser.add_argument("--offline", action="store_true", help="read cached/fixture prices only")
    parser.add_argument("--db", type=Path, default=None, help="SQLite path (default: settings)")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args(argv)
    if not args.backfill:
        parser.print_help()
        return 2
    from copilot.ingest.market_data import YFinanceProvider

    settings = get_settings()
    store = CopilotStore(Path(args.db) if args.db else settings.db_path)
    provider: Any = YFinanceProvider(settings=settings, offline=args.offline)
    result = backfill_discovery_predictions(store, market_provider=provider, limit=args.limit)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rows"},
            indent=2,
        )
    )
    for row in result["rows"]:
        print(
            f"  {row['status']:<18} {row['ticker']:<6} "
            f"{row.get('prediction_id') or '-'} {row.get('error') or ''}".rstrip()
        )
    return 0


__all__ = [
    "DISCOVERY_PROMPT_VERSION",
    "backfill_discovery_predictions",
    "discovery_excluded_tickers",
    "main",
    "persist_discovery_scan",
    "prediction_from_discovery_idea",
    "tracked_tickers",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
