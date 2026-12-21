"""Golden point-in-time replay and evaluation scorecard.

Runs the pinned cases in ``data/golden_cases.json`` completely offline (fixtures + deterministic
stub LLM) and produces a scorecard covering the POC acceptance targets:

* **Statement extraction & identity checks** — every pinned field, raw tag, ratio, identity check
  set and identity result must match the golden case; the pass rate must be >= 95%.
* **Numeric grounding (auditor)** — the deterministic auditor verifies every numeric claim and
  prose number in each generated memo against the EvidencePacket; micro-averaged supported /
  checked must be >= 99% and every memo must pass. A planted-flaw stress run confirms the
  auditor actually flags a fabricated ``12.34%`` (sensitivity, not just specificity).
* **Citation & as_of completeness** — every memo must cite at least one valid EvidencePacket ID
  with no invalid citations, and ``as_of_date`` must be consistent across packet, statement and
  memo, with every cited datum known on or before ``as_of``; must be 100%.
* **Point-in-time replay log** — an explicit line-by-line log showing facts ``filed <= as_of``,
  prices truncated at ``as_of``, news ``published_at <= as_of``, and for each case a replay at an
  earlier date where the next year's 10-K did not exist yet.

Usage::

    python -m copilot.eval.golden_runner --cases data/golden_cases.json
    python -m copilot.eval.golden_runner --out data/reports/golden_eval.json \
        --replay-log data/reports/pit_replay.log

Exit status is 0 when every target is met, 1 when a target is missed, 2 on bad input.

The evaluation uses the deterministic stub LLM so it needs no API keys and produces identical
results on every run. It validates the *harness* (ingest → engines → graph → auditor → memo);
it does not measure live-model quality or alpha.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from copilot.agents.llm import LLMClient
from copilot.agents.workers import ingest_and_build_packet
from copilot.graph import ResearchResult, build_research_graph, run_research
from copilot.ingest.edgar import EdgarClient, EdgarProvider, StatementBundle
from copilot.ingest.market_data import CSVProvider
from copilot.ingest.news import NewsAggregator, RSSClient
from copilot.schemas.agents import EvidencePacket

# --------------------------------------------------------------------------- #
# Acceptance targets
# --------------------------------------------------------------------------- #
TARGET_STATEMENT_PASS_RATE = 0.95
TARGET_NUMERIC_GROUNDING = 0.99
TARGET_MEMO_AUDIT_PASS_RATE = 0.99
TARGET_CITATION_COMPLETENESS = 1.0
TARGET_AS_OF_COMPLETENESS = 1.0
TARGET_PIT_PASS_RATE = 1.0
TARGET_PLANTED_FLAW_DETECTION = 1.0

TARGETS: dict[str, float] = {
    "statement_pass_rate": TARGET_STATEMENT_PASS_RATE,
    "numeric_grounding_pass_rate": TARGET_NUMERIC_GROUNDING,
    "memo_audit_pass_rate": TARGET_MEMO_AUDIT_PASS_RATE,
    "citation_completeness": TARGET_CITATION_COMPLETENESS,
    "as_of_completeness": TARGET_AS_OF_COMPLETENESS,
    "pit_pass_rate": TARGET_PIT_PASS_RATE,
    "planted_flaw_detection_rate": TARGET_PLANTED_FLAW_DETECTION,
}

TARGET_LABELS: dict[str, str] = {
    "statement_pass_rate": "Statement extraction & identity checks",
    "numeric_grounding_pass_rate": "Numeric grounding (auditor pass rate)",
    "memo_audit_pass_rate": "Memos passing deterministic audit",
    "citation_completeness": "Citation completeness",
    "as_of_completeness": "as_of_date completeness",
    "pit_pass_rate": "Point-in-time replay (no look-ahead)",
    "planted_flaw_detection_rate": "Planted-flaw detection (auditor sensitivity)",
}

DEFAULT_CASES_PATH = Path("data/golden_cases.json")
DEFAULT_FIXTURES_DIR = Path("data/fixtures")
PLANTED_FLAW_TOKEN = "12.34%"


# --------------------------------------------------------------------------- #
# Result models
# --------------------------------------------------------------------------- #
class PitCheck(BaseModel):
    """One explicit point-in-time check (rendered as a ``[PASS]`` / ``[FAIL]`` log line)."""

    name: str
    passed: bool
    detail: str


class PitReplay(BaseModel):
    """Point-in-time replay evidence for one ticker (full as_of + earlier pit_case)."""

    ticker: str
    as_of: date
    passed: bool
    checks: list[PitCheck] = Field(default_factory=list)
    pit_as_of: date | None = None
    pit_accession_no: str | None = None
    pit_expected_accession_no: str | None = None
    pit_period_end: str | None = None
    pit_filed_date: str | None = None
    pit_revenue: float | None = None
    pit_expected_revenue: float | None = None


class StatementEval(BaseModel):
    """Golden-case comparison of the deterministic canonical statement and its checks."""

    ticker: str
    passed: bool
    fields_matched: int
    fields_total: int
    field_mismatches: list[str] = Field(default_factory=list)
    tags_matched: int
    tags_total: int
    tag_mismatches: list[str] = Field(default_factory=list)
    ratios_matched: int
    ratios_total: int
    ratio_mismatches: list[str] = Field(default_factory=list)
    metadata_mismatches: list[str] = Field(default_factory=list)
    identities_passed: bool
    checks_matched: bool
    warnings_matched: bool
    missing_fields_matched: bool
    expected_accession_no: str
    accession_no: str | None = None
    period_end: str | None = None
    period_start: str | None = None
    filed_date: str | None = None
    form_type: str | None = None


class MemoEval(BaseModel):
    """Audited CIO memo vs the EvidencePacket for one golden case (stub LLM, offline)."""

    ticker: str
    passed: bool
    audit_passed: bool
    pass_rate: float
    total_checked: int
    n_supported: int
    audit_attempts: int
    ungrounded_numbers: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    uncited_metrics: list[str] = Field(default_factory=list)
    missing_citations: bool = False
    citations_total: int = 0
    citations_valid: int = 0
    citation_complete: bool = False
    as_of_ok: bool = False
    as_of_issues: list[str] = Field(default_factory=list)
    direction: str | None = None
    confidence: float | None = None


class FlawStressResult(BaseModel):
    """Result of a planted-flaw CIO draft meant to be rejected by the auditor."""

    ticker: str
    detected: bool
    audit_passed: bool
    pass_rate: float
    ungrounded_numbers: list[str] = Field(default_factory=list)


class GoldenCaseResult(BaseModel):
    ticker: str
    as_of: date
    statement: StatementEval
    pit: PitReplay
    memo: MemoEval
    flaw_stress: FlawStressResult | None = None


class GoldenScorecard(BaseModel):
    """Aggregate evaluation scorecard across all golden cases."""

    cases_path: str
    fixtures_dir: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    n_cases: int
    n_statement_passed: int
    statement_pass_rate: float
    statement_field_accuracy: float
    identity_pass_rate: float
    numeric_grounding_pass_rate: float | None
    n_checks_total: int = 0
    n_checks_supported: int = 0
    memo_audit_pass_rate: float
    citation_completeness: float
    as_of_completeness: float
    pit_pass_rate: float
    n_memos_passed: int = 0
    n_memos_complete_citations: int = 0
    n_memos_as_of_ok: int = 0
    n_pit_passed: int = 0
    planted_flaw_detection_rate: float | None = None
    targets: dict[str, float] = Field(default_factory=dict)
    targets_met: bool
    targets_not_met: list[str] = Field(default_factory=list)
    cases: list[GoldenCaseResult] = Field(default_factory=list)
    replay_log: list[str] = Field(default_factory=list)
    note: str = ""


# --------------------------------------------------------------------------- #
# Comparison helpers
# --------------------------------------------------------------------------- #
def _values_equal(actual: Any, expected: Any) -> bool:
    if expected is None:
        return actual is None
    if actual is None:
        return False
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        return abs(float(actual) - float(expected)) <= max(1e-6, 1e-9 * abs(float(expected)))
    return actual == expected


def compare_fields(
    statement_any: Any, expected: dict[str, Any], *, prefix: str = ""
) -> tuple[int, int, list[str]]:
    """Compare a statement-like object's attributes against expected values.

    Returns ``(matched, total, mismatches)`` where each mismatch is a readable string such as
    ``"revenue: expected 215938000000.0, got 130497000000.0"``.
    """
    matched = 0
    mismatches: list[str] = []
    for field, expected_value in expected.items():
        actual = getattr(statement_any, field, None)
        if _values_equal(actual, expected_value):
            matched += 1
        else:
            label = f"{prefix}{field}"
            mismatches.append(f"{label}: expected {expected_value!r}, got {actual!r}")
    return matched, len(expected), mismatches


def _eod_utc(day: date) -> datetime:
    return datetime.combine(day, time(23, 59, 59, 999999), tzinfo=UTC)


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


# --------------------------------------------------------------------------- #
# Statement evaluation
# --------------------------------------------------------------------------- #
def evaluate_statement(bundle: StatementBundle, case: dict[str, Any]) -> StatementEval:
    """Compare an ingested :class:`StatementBundle` against one golden case."""
    ticker = case["ticker"]
    st, audit, ratios = bundle.statement, bundle.audit, bundle.ratios

    fields_matched, fields_total, field_mismatches = compare_fields(st, case["expected"])

    expected_tags: dict[str, str] = case["expected_raw_tags"]
    tags_matched = 0
    tag_mismatches: list[str] = []
    for field, expected_tag in expected_tags.items():
        actual_tag = st.raw_tags.get(field)
        if actual_tag == expected_tag:
            tags_matched += 1
        else:
            tag_mismatches.append(f"{field}: expected tag {expected_tag!r}, got {actual_tag!r}")

    ratios_matched, ratios_total, ratio_mismatches = compare_fields(ratios, case["ratios"], prefix="ratios.")

    metadata_mismatches: list[str] = []
    for label, actual, expected in (
        ("cik", bundle.cik, case["cik"]),
        ("period_end", st.period_end.isoformat(), case["period_end"]),
        ("period_start", st.period_start.isoformat() if st.period_start else None, case["period_start"]),
        ("filed_date", st.filed_date.isoformat(), case["filed_date"]),
        ("accession_no", st.accession_no, case["accession_no"]),
        ("form_type", st.form_type, case["form_type"]),
    ):
        if actual != expected:
            metadata_mismatches.append(f"{label}: expected {expected!r}, got {actual!r}")

    identities_passed = bool(audit.identities_passed) and bool(
        audit.identities_passed == case["identities_passed"]
    )
    checks_matched = audit.passed_checks == case["passed_checks"]
    warnings_matched = sorted(audit.warnings) == sorted(case["warnings"])
    actual_missing = sorted(f for f, v in case["expected"].items() if v is None)
    missing_fields_matched = actual_missing == sorted(case["missing_fields"])

    passed = (
        not field_mismatches
        and not tag_mismatches
        and not ratio_mismatches
        and not metadata_mismatches
        and identities_passed
        and checks_matched
        and warnings_matched
        and missing_fields_matched
    )
    return StatementEval(
        ticker=ticker,
        passed=passed,
        fields_matched=fields_matched,
        fields_total=fields_total,
        field_mismatches=field_mismatches,
        tags_matched=tags_matched,
        tags_total=len(expected_tags),
        tag_mismatches=tag_mismatches,
        ratios_matched=ratios_matched,
        ratios_total=ratios_total,
        ratio_mismatches=ratio_mismatches,
        metadata_mismatches=metadata_mismatches,
        identities_passed=identities_passed,
        checks_matched=checks_matched,
        warnings_matched=warnings_matched,
        missing_fields_matched=missing_fields_matched,
        expected_accession_no=case["accession_no"],
        accession_no=st.accession_no,
        period_end=st.period_end.isoformat(),
        period_start=st.period_start.isoformat() if st.period_start else None,
        filed_date=st.filed_date.isoformat(),
        form_type=st.form_type,
    )


# --------------------------------------------------------------------------- #
# Point-in-time replay
# --------------------------------------------------------------------------- #
def _check(name: str, passed: bool, detail: str, *, label: str) -> PitCheck:
    status = "PASS" if passed else "FAIL"
    return PitCheck(name=name, passed=passed, detail=f"{label} {name}: {detail} [{status}]")


def evaluate_point_in_time(
    case: dict[str, Any],
    bundle: StatementBundle,
    packet: EvidencePacket,
    *,
    edgar: EdgarProvider,
    market: CSVProvider,
    news: NewsAggregator,
) -> PitReplay:
    """Replay one case point-in-time and emit explicit no-look-ahead checks."""
    ticker = case["ticker"]
    as_of = date.fromisoformat(case["as_of"])
    st = bundle.statement
    checks: list[PitCheck] = []

    # 1. Facts & filings known on/before as_of.
    checks.append(
        _check(
            "facts_filed_on_or_before_as_of",
            st.filed_date <= as_of,
            f"{st.form_type} filed {st.filed_date.isoformat()} <= as_of {as_of.isoformat()}",
            label=f"{ticker} full",
        )
    )
    accn_ok = st.accession_no == case["accession_no"]
    checks.append(
        _check(
            "filing_matches_pinned_accession",
            accn_ok,
            f"accession {st.accession_no} {'==' if accn_ok else '!='} pinned {case['accession_no']}",
            label=f"{ticker} full",
        )
    )

    # 2. Prices truncated strictly at as_of (ticker + benchmark).
    prices = market.get_prices(ticker, as_of=as_of)
    last_price = prices.index.max().date() if len(prices) else None
    prices_ok = len(prices) > 0 and last_price is not None and last_price <= as_of
    checks.append(
        _check(
            "prices_truncated_at_as_of",
            prices_ok,
            f"{len(prices)} bars, last session {last_price} (<= as_of {as_of.isoformat()})",
            label=f"{ticker} full",
        )
    )
    bench = market.get_prices("SPY", as_of=as_of)
    bench_last = bench.index.max().date() if len(bench) else None
    bench_ok = len(bench) > 0 and bench_last is not None and bench_last <= as_of
    checks.append(
        _check(
            "benchmark_prices_truncated_at_as_of",
            bench_ok,
            f"SPY {len(bench)} bars, last session {bench_last} (<= as_of {as_of.isoformat()})",
            label=f"{ticker} full",
        )
    )

    # 3. News strictly point-in-time (packet items + direct provider query).
    cutoff = _eod_utc(as_of)
    news_bad = [n.id for n in packet.news if _utc(n.published_at) > cutoff]
    newest = max((_utc(n.published_at) for n in packet.news), default=None)
    checks.append(
        _check(
            "news_published_on_or_before_as_of",
            not news_bad,
            f"{len(packet.news)} items, newest {newest.date().isoformat() if newest else 'none'} "
            f"(<= as_of {as_of.isoformat()})",
            label=f"{ticker} full",
        )
    )
    direct_news = news.get_news([ticker], as_of=as_of, limit=200)
    direct_bad = [n.id for n in direct_news if _utc(n.published_at) > cutoff]
    checks.append(
        _check(
            "news_query_respects_as_of",
            not direct_bad,
            f"NewsAggregator returned {len(direct_news)} items, {len(direct_bad)} after as_of",
            label=f"{ticker} full",
        )
    )

    # 4. Packet consistency.
    packet_ok = (
        packet.as_of_date == as_of
        and packet.statement is not None
        and packet.statement.as_of_date == as_of
        and st.filed_date <= as_of
    )
    checks.append(
        _check(
            "packet_as_of_consistent",
            packet_ok,
            f"packet.as_of_date={packet.as_of_date.isoformat()}, "
            f"statement.as_of_date={packet.statement.as_of_date.isoformat() if packet.statement else None}",
            label=f"{ticker} full",
        )
    )

    # 5. Earlier-date PIT replay: the next year's 10-K must not be visible yet.
    pit = case.get("pit_case")
    pit_fields: dict[str, Any] = {
        "pit_as_of": None,
        "pit_accession_no": None,
        "pit_expected_accession_no": None,
        "pit_period_end": None,
        "pit_filed_date": None,
        "pit_revenue": None,
        "pit_expected_revenue": None,
    }
    if pit:
        pit_as_of = date.fromisoformat(pit["as_of"])
        pit_bundle = edgar.get_bundle(ticker, as_of=pit_as_of)
        pst, paudit = pit_bundle.statement, pit_bundle.audit
        label = f"{ticker} pit"
        pit_expected = pit["expected"]
        pit_fields = {
            "pit_as_of": pit_as_of,
            "pit_accession_no": pst.accession_no,
            "pit_expected_accession_no": pit["accession_no"],
            "pit_period_end": pst.period_end.isoformat(),
            "pit_filed_date": pst.filed_date.isoformat(),
            "pit_revenue": pst.revenue,
            "pit_expected_revenue": pit_expected.get("revenue"),
        }

        earlier = pit_as_of < date.fromisoformat(case["filed_date"])
        checks.append(
            _check(
                "pit_as_of_precedes_later_filing",
                earlier,
                f"pit as_of {pit_as_of.isoformat()} < golden filed_date {case['filed_date']}",
                label=label,
            )
        )
        checks.append(
            _check(
                "pit_facts_filed_on_or_before_as_of",
                pst.filed_date <= pit_as_of,
                f"{pst.form_type} filed {pst.filed_date.isoformat()} <= pit as_of {pit_as_of.isoformat()}",
                label=label,
            )
        )
        pit_accn_ok = pst.accession_no == pit["accession_no"] and pst.accession_no != case["accession_no"]
        checks.append(
            _check(
                "pit_selects_earlier_filing_not_later_one",
                pit_accn_ok,
                f"accession {pst.accession_no} (expected {pit['accession_no']}); "
                f"later golden filing {case['accession_no']} not visible",
                label=label,
            )
        )
        pit_meta_ok = (
            pst.period_end.isoformat() == pit["period_end"]
            and pst.filed_date.isoformat() == pit["filed_date"]
            and pst.form_type == pit["form_type"]
            and pst.as_of_date == pit_as_of
        )
        checks.append(
            _check(
                "pit_period_end_filed_date_form_match",
                pit_meta_ok,
                f"period_end {pst.period_end.isoformat()}, filed {pst.filed_date.isoformat()}, "
                f"form {pst.form_type}, as_of_date {pst.as_of_date.isoformat()}",
                label=label,
            )
        )
        _, _, pit_mismatches = compare_fields(pst, pit_expected, prefix="pit.")
        rev_detail = f"{pst.revenue:,.0f}" if isinstance(pst.revenue, (int, float)) else str(pst.revenue)
        checks.append(
            _check(
                "pit_facts_match_expected_prior_year",
                not pit_mismatches,
                f"revenue {rev_detail} vs expected {pit_expected.get('revenue')}; "
                f"{len(pit_mismatches)} mismatch(es)"
                + (f": {'; '.join(pit_mismatches[:3])}" if pit_mismatches else ""),
                label=label,
            )
        )
        pit_identities_ok = bool(paudit.identities_passed) == bool(pit["identities_passed"])
        checks.append(
            _check(
                "pit_identities_passed",
                pit_identities_ok and bool(paudit.identities_passed),
                f"identities_passed={paudit.identities_passed} (expected {pit['identities_passed']})",
                label=label,
            )
        )
        pit_prices = market.get_prices(ticker, as_of=pit_as_of)
        pit_last = pit_prices.index.max().date() if len(pit_prices) else None
        checks.append(
            _check(
                "pit_prices_truncated_at_as_of",
                len(pit_prices) > 0 and pit_last is not None and pit_last <= pit_as_of,
                f"{len(pit_prices)} bars, last session {pit_last} (<= pit as_of {pit_as_of.isoformat()})",
                label=label,
            )
        )
        pit_news = news.get_news([ticker], as_of=pit_as_of, limit=200)
        pit_news_bad = [n.id for n in pit_news if _utc(n.published_at) > _eod_utc(pit_as_of)]
        checks.append(
            _check(
                "pit_news_published_on_or_before_as_of",
                not pit_news_bad,
                f"{len(pit_news)} items returned, {len(pit_news_bad)} after pit as_of",
                label=label,
            )
        )

    return PitReplay(
        ticker=ticker,
        as_of=as_of,
        passed=all(c.passed for c in checks),
        checks=checks,
        **pit_fields,
    )


# --------------------------------------------------------------------------- #
# Memo evaluation
# --------------------------------------------------------------------------- #
def evaluate_memo(result: ResearchResult, packet: EvidencePacket, case: dict[str, Any]) -> MemoEval:
    """Evaluate an audited CIO memo against its deterministic EvidencePacket."""
    ticker = case["ticker"]
    as_of = date.fromisoformat(case["as_of"])
    memo, audit = result.memo, result.audit

    valid_ids = packet.citation_ids()
    citations = list(memo.citations)
    valid = [c for c in citations if c in valid_ids]
    invalid = sorted(set(audit.invalid_citations) | {c for c in citations if c not in valid_ids})
    citation_complete = bool(citations) and not invalid and not audit.missing_citations

    issues: list[str] = []
    if memo.ticker != ticker:
        issues.append(f"memo.ticker {memo.ticker!r} != {ticker!r}")
    if memo.as_of_date != as_of:
        issues.append(f"memo.as_of_date {memo.as_of_date} != {as_of}")
    if packet.as_of_date != as_of:
        issues.append(f"packet.as_of_date {packet.as_of_date} != {as_of}")
    if packet.statement is None:
        issues.append("packet has no canonical statement")
    else:
        if packet.statement.as_of_date != as_of:
            issues.append(f"statement.as_of_date {packet.statement.as_of_date} != {as_of}")
        if packet.statement.filed_date > as_of:
            issues.append(f"statement filed {packet.statement.filed_date} after as_of {as_of}")
    missing_sources = sorted(set(packet.metrics) - set(packet.metric_sources))
    if missing_sources:
        issues.append(f"metrics without provenance: {missing_sources[:5]}")
    cutoff = _eod_utc(as_of)
    late_news = [n.id for n in packet.news if _utc(n.published_at) > cutoff]
    if late_news:
        issues.append(f"news after as_of: {late_news[:5]}")
    if memo.directional_view is None or memo.view_confidence is None:
        issues.append("memo missing directional_view / view_confidence")

    as_of_ok = not issues
    passed = bool(
        audit.passed
        and not audit.ungrounded_numbers
        and audit.pass_rate >= TARGET_NUMERIC_GROUNDING
        and citation_complete
        and as_of_ok
    )
    return MemoEval(
        ticker=ticker,
        passed=passed,
        audit_passed=audit.passed,
        pass_rate=audit.pass_rate,
        total_checked=audit.total_checked,
        n_supported=audit.n_supported,
        audit_attempts=result.audit_attempts,
        ungrounded_numbers=list(audit.ungrounded_numbers),
        invalid_citations=invalid,
        uncited_metrics=list(audit.uncited_metrics),
        missing_citations=audit.missing_citations,
        citations_total=len(citations),
        citations_valid=len(valid),
        citation_complete=citation_complete,
        as_of_ok=as_of_ok,
        as_of_issues=issues,
        direction=memo.directional_view.value if memo.directional_view is not None else None,
        confidence=memo.view_confidence,
    )


def evaluate_flaw_stress(result: ResearchResult) -> FlawStressResult:
    """A planted-flaw draft (wrong claim + fabricated ``12.34%``) must be rejected by the auditor."""
    audit = result.audit
    detected = (
        not audit.passed
        and PLANTED_FLAW_TOKEN in audit.ungrounded_numbers
        and audit.pass_rate < TARGET_NUMERIC_GROUNDING
    )
    return FlawStressResult(
        ticker=result.ticker,
        detected=detected,
        audit_passed=audit.passed,
        pass_rate=audit.pass_rate,
        ungrounded_numbers=list(audit.ungrounded_numbers),
    )


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def load_cases(cases_path: Path | str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load the golden cases JSON; returns ``(metadata, cases)``."""
    raw = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return {"cases": raw}, raw
    return raw, list(raw.get("cases") or [])


def _build_graph(
    llm: LLMClient,
    *,
    edgar: EdgarProvider,
    market: CSVProvider,
    news: NewsAggregator,
    max_audit_attempts: int = 2,
) -> Any:
    return build_research_graph(
        llm,
        statement_provider=edgar,
        market_provider=market,
        news_provider=news,
        max_audit_attempts=max_audit_attempts,
        market_label="CSV fixture",
    )


def run_golden_eval(
    cases_path: Path | str = DEFAULT_CASES_PATH,
    fixtures_dir: Path | str = DEFAULT_FIXTURES_DIR,
    *,
    tickers: Sequence[str] | None = None,
    check_planted_flaws: bool = True,
) -> GoldenScorecard:
    """Replay every golden case offline and return the aggregate evaluation scorecard."""
    cases_path = Path(cases_path)
    fixtures_dir = Path(fixtures_dir)
    meta, all_cases = load_cases(cases_path)
    if tickers:
        wanted = [t.upper() for t in tickers]
        cases = [c for c in all_cases if c["ticker"].upper() in wanted]
    else:
        cases = list(all_cases)
    if not cases:
        raise ValueError(f"no golden cases selected from {cases_path}")

    edgar = EdgarProvider(EdgarClient(offline=True, cache_dir=fixtures_dir / "edgar"))
    market = CSVProvider(fixtures_dir / "prices")
    news = NewsAggregator(edgar=edgar, rss_client=RSSClient(offline=True), rss_feeds=[])

    stub = LLMClient(stub=True)
    graph = _build_graph(stub, edgar=edgar, market=market, news=news)
    flaw_graph = (
        _build_graph(
            LLMClient(stub=True, stub_flaw=True), edgar=edgar, market=market, news=news, max_audit_attempts=1
        )
        if check_planted_flaws
        else None
    )

    results: list[GoldenCaseResult] = []
    replay_log: list[str] = []
    for case in cases:
        ticker = case["ticker"].upper()
        as_of = date.fromisoformat(case["as_of"])

        bundle = edgar.get_bundle(ticker, as_of=as_of)
        statement_eval = evaluate_statement(bundle, case)
        packet = ingest_and_build_packet(
            ticker,
            as_of,
            statement_provider=edgar,
            market_provider=market,
            news_provider=news,
            market_label="CSV fixture",
        )
        pit_replay = evaluate_point_in_time(case, bundle, packet, edgar=edgar, market=market, news=news)
        research = run_research(None, packet=packet, graph=graph)
        memo_eval = evaluate_memo(research, packet, case)
        flaw_result: FlawStressResult | None = None
        if flaw_graph is not None:
            flaw_research = run_research(None, packet=packet, graph=flaw_graph)
            flaw_result = evaluate_flaw_stress(flaw_research)

        results.append(
            GoldenCaseResult(
                ticker=ticker,
                as_of=as_of,
                statement=statement_eval,
                pit=pit_replay,
                memo=memo_eval,
                flaw_stress=flaw_result,
            )
        )
        replay_log.extend(check.detail for check in pit_replay.checks)
        status = "PASS" if statement_eval.passed else "FAIL"
        replay_log.append(
            f"{ticker} statement-extraction: {statement_eval.fields_matched}/{statement_eval.fields_total} "
            f"fields, {statement_eval.tags_matched}/{statement_eval.tags_total} tags, "
            f"{statement_eval.ratios_matched}/{statement_eval.ratios_total} ratios, "
            f"identities_passed={statement_eval.identities_passed} [{status}]"
        )

    n = len(results)
    n_statement_passed = sum(1 for r in results if r.statement.passed)
    fields_total = sum(r.statement.fields_total for r in results)
    fields_matched = sum(r.statement.fields_matched for r in results)
    statement_pass_rate = n_statement_passed / n
    statement_field_accuracy = fields_matched / fields_total if fields_total else 0.0
    identity_pass_rate = sum(1 for r in results if r.statement.identities_passed) / n

    checks_total = sum(r.memo.total_checked for r in results)
    checks_supported = sum(r.memo.n_supported for r in results)
    numeric_grounding = checks_supported / checks_total if checks_total else None
    n_memos_passed = sum(1 for r in results if r.memo.audit_passed)
    memo_audit_pass_rate = n_memos_passed / n
    n_memos_complete_citations = sum(1 for r in results if r.memo.citation_complete)
    citation_completeness = n_memos_complete_citations / n
    n_memos_as_of_ok = sum(1 for r in results if r.memo.as_of_ok)
    as_of_completeness = n_memos_as_of_ok / n
    n_pit_passed = sum(1 for r in results if r.pit.passed)
    pit_pass_rate = n_pit_passed / n

    flaw_rate: float | None = None
    if check_planted_flaws:
        stresses = [r.flaw_stress for r in results if r.flaw_stress is not None]
        flaw_rate = sum(1 for s in stresses if s.detected) / len(stresses) if stresses else None

    metrics: dict[str, float | None] = {
        "statement_pass_rate": statement_pass_rate,
        "numeric_grounding_pass_rate": numeric_grounding,
        "memo_audit_pass_rate": memo_audit_pass_rate,
        "citation_completeness": citation_completeness,
        "as_of_completeness": as_of_completeness,
        "pit_pass_rate": pit_pass_rate,
    }
    targets = {k: v for k, v in TARGETS.items() if k != "planted_flaw_detection_rate" or check_planted_flaws}
    if flaw_rate is not None:
        metrics["planted_flaw_detection_rate"] = flaw_rate
    targets_not_met = [
        key
        for key, target in targets.items()
        if metrics.get(key) is None or float(metrics[key]) + 1e-12 < target  # type: ignore[arg-type]
    ]

    note = (
        "Offline deterministic replay with the stub LLM: validates the harness (ingestion, engines, "
        "graph, auditor, memo consistency), not live-model quality and not alpha. "
        "Predictions and memos are for research evaluation only and are not investment advice."
    )
    return GoldenScorecard(
        cases_path=str(cases_path),
        fixtures_dir=str(fixtures_dir),
        n_cases=n,
        n_statement_passed=n_statement_passed,
        statement_pass_rate=statement_pass_rate,
        statement_field_accuracy=statement_field_accuracy,
        identity_pass_rate=identity_pass_rate,
        numeric_grounding_pass_rate=numeric_grounding,
        n_checks_total=checks_total,
        n_checks_supported=checks_supported,
        memo_audit_pass_rate=memo_audit_pass_rate,
        citation_completeness=citation_completeness,
        as_of_completeness=as_of_completeness,
        pit_pass_rate=pit_pass_rate,
        n_memos_passed=n_memos_passed,
        n_memos_complete_citations=n_memos_complete_citations,
        n_memos_as_of_ok=n_memos_as_of_ok,
        n_pit_passed=n_pit_passed,
        planted_flaw_detection_rate=flaw_rate,
        targets=targets,
        targets_met=not targets_not_met,
        targets_not_met=targets_not_met,
        cases=results,
        replay_log=replay_log,
        note=note,
    )


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_scorecard(sc: GoldenScorecard) -> str:
    """Readable multi-line scorecard including the per-case summary and replay log."""
    lines: list[str] = []
    lines.append("Golden point-in-time replay scorecard (offline fixtures + stub LLM)")
    lines.append(f"  cases: {sc.cases_path}   fixtures: {sc.fixtures_dir}   N={sc.n_cases}")
    lines.append("")
    lines.append("Acceptance targets")

    def row(key: str, recorded: str) -> str:
        target = sc.targets.get(key)
        if target is None:
            return f"  {TARGET_LABELS[key]:<48} {recorded:<34} (not run)"
        ok = key not in sc.targets_not_met
        return (
            f"  {TARGET_LABELS[key]:<48} {recorded:<34}  target >= {target * 100:.1f}%   "
            f"[{'PASS' if ok else 'FAIL'}]"
        )

    lines.append(
        row(
            "statement_pass_rate",
            f"{sc.n_statement_passed}/{sc.n_cases} cases ({_pct(sc.statement_pass_rate)}); "
            f"fields {sc.statement_field_accuracy * 100:.1f}%; identities {_pct(sc.identity_pass_rate)}",
        )
    )
    grounding = (
        f"{sc.n_checks_supported}/{sc.n_checks_total} checks ({_pct(sc.numeric_grounding_pass_rate)})"
        if sc.n_checks_total
        else "no checks"
    )
    lines.append(row("numeric_grounding_pass_rate", grounding))
    lines.append(
        row(
            "memo_audit_pass_rate",
            f"{sc.n_memos_passed}/{sc.n_cases} memos passed ({_pct(sc.memo_audit_pass_rate)})",
        )
    )
    lines.append(
        row(
            "citation_completeness",
            f"{sc.n_memos_complete_citations}/{sc.n_cases} memos complete ({_pct(sc.citation_completeness)})",
        )
    )
    lines.append(
        row(
            "as_of_completeness",
            f"{sc.n_memos_as_of_ok}/{sc.n_cases} memos consistent ({_pct(sc.as_of_completeness)})",
        )
    )
    lines.append(row("pit_pass_rate", f"{sc.n_pit_passed}/{sc.n_cases} cases ({_pct(sc.pit_pass_rate)})"))
    if sc.planted_flaw_detection_rate is not None:
        n_detected = sum(1 for r in sc.cases if r.flaw_stress is not None and r.flaw_stress.detected)
        lines.append(
            row(
                "planted_flaw_detection_rate",
                f"{n_detected}/{sc.n_cases} planted flaws flagged ({_pct(sc.planted_flaw_detection_rate)})",
            )
        )
    else:
        lines.append(row("planted_flaw_detection_rate", "not run"))
    lines.append(
        f"  OVERALL: {'ALL TARGETS MET' if sc.targets_met else 'TARGETS MISSED: ' + ', '.join(sc.targets_not_met)}"
    )
    lines.append("")
    lines.append("Per-case summary")
    for case in sc.cases:
        st = case.statement
        me = case.memo
        flaw = case.flaw_stress
        parts = [
            f"  {case.ticker:<5} as_of={case.as_of.isoformat()}",
            f"statement={'PASS' if st.passed else 'FAIL'} "
            f"({st.fields_matched}/{st.fields_total} fields, {st.tags_matched}/{st.tags_total} tags, "
            f"{st.ratios_matched}/{st.ratios_total} ratios, identities={st.identities_passed}, "
            f"checks={st.checks_matched})",
            f"memo={'PASS' if me.passed else 'FAIL'} audit={me.pass_rate:.3f} "
            f"({me.n_supported}/{me.total_checked}) citations={me.citations_valid}/{me.citations_total}",
            f"PIT={'PASS' if case.pit.passed else 'FAIL'}",
        ]
        if flaw is not None:
            parts.append(f"flaw={'DETECTED' if flaw.detected else 'MISSED'}")
        lines.append(" | ".join(parts))
        for mismatch in (
            st.field_mismatches
            + st.tag_mismatches
            + st.ratio_mismatches
            + st.metadata_mismatches
            + me.as_of_issues
        ):
            lines.append(f"        mismatch: {mismatch}")
        if me.ungrounded_numbers or me.invalid_citations:
            lines.append(
                f"        audit flags: ungrounded={me.ungrounded_numbers} invalid_citations={me.invalid_citations}"
            )
        if flaw is not None and not flaw.detected:
            lines.append(
                f"        planted flaw missed: audit_passed={flaw.audit_passed} "
                f"ungrounded={flaw.ungrounded_numbers}"
            )
    lines.append("")
    lines.append("Point-in-time replay log")
    lines.extend(f"  {line}" for line in sc.replay_log)
    lines.append("")
    lines.append(f"Note: {sc.note}")
    return "\n".join(lines)


def format_replay_log(sc: GoldenScorecard) -> str:
    """Plain-text replay log (one check per line, ``[PASS]`` / ``[FAIL]`` suffix)."""
    return "\n".join(sc.replay_log) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m copilot.eval.golden_runner",
        description="Offline golden point-in-time replay and numeric-grounding scorecard.",
    )
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="golden cases JSON")
    parser.add_argument(
        "--fixtures", default=str(DEFAULT_FIXTURES_DIR), help="fixtures directory (edgar/ + prices/)"
    )
    parser.add_argument("--tickers", default=None, help="comma-separated subset of tickers")
    parser.add_argument("--out", default=None, help="write the full JSON scorecard to this path")
    parser.add_argument("--replay-log", default=None, help="write the PIT replay log text to this path")
    parser.add_argument(
        "--skip-auditor-stress",
        action="store_true",
        help="skip the planted-flaw auditor sensitivity run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases_path = Path(args.cases)
    fixtures_dir = Path(args.fixtures)
    if not cases_path.exists():
        print(f"error: golden cases file not found: {cases_path}", file=sys.stderr)
        return 2
    if not (fixtures_dir / "edgar").is_dir() or not (fixtures_dir / "prices").is_dir():
        print(f"error: fixtures directory must contain edgar/ and prices/: {fixtures_dir}", file=sys.stderr)
        return 2
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] if args.tickers else None
    try:
        sc = run_golden_eval(
            cases_path,
            fixtures_dir,
            tickers=tickers,
            check_planted_flaws=not args.skip_auditor_stress,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(sc.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if args.replay_log:
        log_path = Path(args.replay_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(format_replay_log(sc), encoding="utf-8")

    print(format_scorecard(sc))
    return 0 if sc.targets_met else 1


__all__ = [
    "DEFAULT_CASES_PATH",
    "DEFAULT_FIXTURES_DIR",
    "PLANTED_FLAW_TOKEN",
    "TARGETS",
    "TARGET_AS_OF_COMPLETENESS",
    "TARGET_CITATION_COMPLETENESS",
    "TARGET_MEMO_AUDIT_PASS_RATE",
    "TARGET_NUMERIC_GROUNDING",
    "TARGET_PIT_PASS_RATE",
    "TARGET_PLANTED_FLAW_DETECTION",
    "TARGET_STATEMENT_PASS_RATE",
    "FlawStressResult",
    "GoldenCaseResult",
    "GoldenScorecard",
    "MemoEval",
    "PitCheck",
    "PitReplay",
    "StatementEval",
    "build_parser",
    "compare_fields",
    "evaluate_flaw_stress",
    "evaluate_memo",
    "evaluate_point_in_time",
    "evaluate_statement",
    "format_replay_log",
    "format_scorecard",
    "load_cases",
    "main",
    "run_golden_eval",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
