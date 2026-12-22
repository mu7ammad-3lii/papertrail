"""Unit tests for the deterministic memo auditor (numeric grounding + citations)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from copilot.agents.auditor import (
    apply_audit_to_memo,
    audit_feedback_lines,
    audit_memo,
    extract_prose_numbers,
    mask_citation_ids,
    verify_claim,
)
from copilot.schemas.agents import AgentMemo, EvidencePacket, NewsItem, NumericClaim

AS_OF = date(2026, 11, 20)
NEWS_ID = "news.edgar.0001045810-26-000056"


def make_packet() -> EvidencePacket:
    news = NewsItem(
        id=NEWS_ID,
        source="SEC EDGAR 8-K",
        url="https://www.sec.gov/Archives/edgar/data/1045810/000104581026000056/nvda-20261117.htm",
        published_at=datetime(2026, 11, 17, 21, 5, tzinfo=UTC),
        tickers=["NVDA"],
        title="NVDA 8-K: Item 2.02 Results of Operations; Item 9.01 Exhibits",
        summary="Third quarter revenue was $57.0 billion, up 62% year over year.",
        form_type="8-K",
        accession_no="0001045810-26-000056",
        materiality="high",
    )
    return EvidencePacket(
        ticker="NVDA",
        as_of_date=AS_OF,
        metrics={
            "fund.revenue": 215_938_000_000.0,
            "fund.net_income": 120_067_000_000.0,
            "fund.period_end": "2026-01-25",
            "ratio.net_margin": 0.556,
            "ratio.current_ratio": 4.27,
            "ratio.roe": 1.073,
            "risk.annualized_vol": 0.5123,
            "risk.max_drawdown": -0.2134,
            "risk.var_95_hist": 0.0412,
            "risk.beta": 1.73,
            "risk.recommended_shares": 41,
            "tech.daily.rsi_14": 55.2,
            "tech.daily.trend": "bullish",
            "news.count_90d": 3,
        },
        metric_sources={"fund.revenue": "SEC EDGAR 10-K 0001045810-26-000010"},
        news=[news],
    )


def make_good_memo() -> AgentMemo:
    return AgentMemo(
        ticker="NVDA",
        as_of_date=AS_OF,
        thesis_summary=(
            "NVDA research snapshot: trailing annualized volatility (risk.annualized_vol) is 51.2%, "
            "net margin (ratio.net_margin) is 55.6% and revenue (fund.revenue) was $215.94B."
        ),
        bull_case=["Liquidity (ratio.current_ratio) of 4.27 and ROE (ratio.roe) of 107.3% support the case."],
        bear_case=["Drawdown (risk.max_drawdown) of -21.3% and beta (risk.beta) of 1.73 bound the downside."],
        conflicts=["Daily RSI (tech.daily.rsi_14) of 55.2 is neutral."],
        risk_limits=["Illustrative sizing (risk.recommended_shares) suggests 41 shares at most."],
        citations=[
            "risk.annualized_vol",
            "ratio.net_margin",
            "fund.revenue",
            "ratio.current_ratio",
            "ratio.roe",
            "risk.max_drawdown",
            "risk.beta",
            "tech.daily.rsi_14",
            "risk.recommended_shares",
        ],
        claims=[
            NumericClaim(metric_id="fund.revenue", claimed_value=215_938_000_000.0),
            NumericClaim(metric_id="ratio.net_margin", claimed_value=0.556),
            NumericClaim(metric_id="risk.annualized_vol", claimed_value=51.2, unit="%"),
        ],
    )


# --------------------------------------------------------------------------- #
# Prose number extraction
# --------------------------------------------------------------------------- #
def test_extract_prose_numbers_skips_identifiers_and_dates() -> None:
    text = (
        "Per the 10-K (filed 2026-02-15) and the 8-K item 2.02, FY2024 revenue rose; "
        "Q3 figures, 8-K/A, rsi_14 and tech.daily.rsi_14 are identifiers."
    )
    tokens = extract_prose_numbers(text)
    # Only the 8-K item number "2.02" survives; years, dates, 10-K, Q3 etc. are skipped.
    assert [t.raw for t in tokens] == ["2.02"]


def test_extract_prose_numbers_parses_money_percent_and_negatives() -> None:
    text = "Revenue of $215.94B fell -3.5% while RSI is 55.2 and shares cost $1,234.50 (or 41K units)."
    tokens = extract_prose_numbers(text)
    by_raw = {t.raw: t for t in tokens}
    assert by_raw["$215.94B"].value == 215.94
    assert by_raw["$215.94B"].multiplier == 1e9
    assert by_raw["-3.5%"].value == -3.5 and by_raw["-3.5%"].is_percent
    assert by_raw["55.2"].value == 55.2
    assert by_raw["$1,234.50"].value == 1234.50 and by_raw["$1,234.50"].multiplier == 1.0
    assert by_raw["41K"].value * by_raw["41K"].multiplier == 41_000


@pytest.mark.parametrize("text", ["", "no numbers here", "FY2024 and 10-K only", "see 2026-12-20"])
def test_extract_prose_numbers_empty_cases(text: str) -> None:
    assert extract_prose_numbers(text) == []


# --------------------------------------------------------------------------- #
# Structured claims
# --------------------------------------------------------------------------- #
def test_verify_claim_direct_rounding_and_percent_forms() -> None:
    packet = make_packet()
    ok, metric, _ = verify_claim(NumericClaim(metric_id="risk.annualized_vol", claimed_value=0.5123), packet)
    assert ok and metric == "risk.annualized_vol"

    # Rounded to 3 decimals is accepted (half-unit in last displayed digit).
    ok, _, _ = verify_claim(NumericClaim(metric_id="risk.annualized_vol", claimed_value=0.512), packet)
    assert ok

    # Percent form without explicit unit (51.2 == 0.5123 * 100 rounded to 1 dp).
    ok, _, note = verify_claim(NumericClaim(metric_id="risk.annualized_vol", claimed_value=51.2), packet)
    assert ok and note == "matched percent"

    # Explicit % unit uses percent form only.
    ok, _, _ = verify_claim(
        NumericClaim(metric_id="risk.annualized_vol", claimed_value=51.2, unit="%"), packet
    )
    assert ok
    ok, _, _ = verify_claim(
        NumericClaim(metric_id="risk.annualized_vol", claimed_value=0.5123, unit="%"), packet
    )
    assert not ok

    # Unit-scaled claim: 215.94 billion.
    ok, _, note = verify_claim(NumericClaim(metric_id="fund.revenue", claimed_value=215.94, unit="B"), packet)
    assert ok and note == "matched unit_scaled"
    ok, _, _ = verify_claim(NumericClaim(metric_id="fund.revenue", claimed_value=120.07, unit="B"), packet)
    assert not ok


def test_verify_claim_rejects_wrong_unknown_and_non_numeric() -> None:
    packet = make_packet()
    ok, metric, note = verify_claim(NumericClaim(metric_id="ratio.net_margin", claimed_value=0.70), packet)
    assert not ok and metric is None and "does not match" in note

    ok, _, note = verify_claim(NumericClaim(metric_id="ratio.does_not_exist", claimed_value=1.0), packet)
    assert not ok and "unknown metric" in note

    ok, _, note = verify_claim(NumericClaim(metric_id="tech.daily.trend", claimed_value=1.0), packet)
    assert not ok and "not numeric" in note

    # No metric id: accepted only when the value equals some packet metric.
    ok, metric, _ = verify_claim(NumericClaim(claimed_value=1.73), packet)
    assert ok and metric == "risk.beta"
    ok, _, _ = verify_claim(NumericClaim(claimed_value=999.99), packet)
    assert not ok

    # A period-end label is a string (YYYY-MM-DD); it is never treated as a numeric metric.
    ok, _, note = verify_claim(NumericClaim(metric_id="fund.period_end", claimed_value=2026), packet)
    assert not ok and "not numeric" in note


# --------------------------------------------------------------------------- #
# Memo audit
# --------------------------------------------------------------------------- #
def test_clean_memo_passes_with_full_grounding() -> None:
    packet = make_packet()
    memo = make_good_memo()
    audit = audit_memo(memo, packet)
    assert audit.passed
    assert audit.pass_rate == 1.0
    assert audit.total_checked == audit.n_supported > 0
    assert audit.failed_claims == []
    assert audit.ungrounded_numbers == []
    assert audit.invalid_citations == []
    assert audit.uncited_metrics == []
    assert not audit.missing_citations
    assert audit.metadata_ok
    assert audit.warnings == []

    annotated = apply_audit_to_memo(memo, audit)
    assert annotated.audit_pass_rate == 1.0
    assert annotated.ungrounded_numbers == []
    # Original memo is not mutated.
    assert memo.audit_pass_rate is None


def test_audit_flags_wrong_structured_claim() -> None:
    packet = make_packet()
    memo = make_good_memo()
    memo.claims[0] = NumericClaim(metric_id="fund.revenue", claimed_value=300_000_000_000.0)
    audit = audit_memo(memo, packet)
    assert not audit.passed
    assert len(audit.failed_claims) == 1
    failed = audit.failed_claims[0]
    assert failed.metric_id == "fund.revenue"
    assert failed.supported is False
    assert "does not match fund.revenue" in (failed.note or "")
    assert audit.pass_rate < 1.0
    lines = audit_feedback_lines(memo, packet, audit)
    assert any("fund.revenue" in line and "failed" in line for line in lines)


def test_audit_flags_ungrounded_prose_number_but_grounded_rounding_passes() -> None:
    packet = make_packet()
    memo = make_good_memo()
    memo.thesis_summary += " A fabricated margin of 12.34% is included."
    audit = audit_memo(memo, packet)
    assert not audit.passed
    assert audit.ungrounded_numbers == ["12.34%"]
    assert audit.failed_claims == []
    assert audit.pass_rate < 1.0
    lines = audit_feedback_lines(memo, packet, audit)
    assert any("12.34%" in line for line in lines)

    # Rounded prose (1 dp) is accepted: 51.2% == 0.5123, 55.6% == 0.556, 215.94B == 215.938e9.
    clean = make_good_memo()
    clean.thesis_summary = (
        "Volatility (risk.annualized_vol) is 51.2%; net margin (ratio.net_margin) is 55.6%; "
        "revenue (fund.revenue) was $215.94 billion."
    )
    assert audit_memo(clean, packet).passed


def test_audit_accepts_numbers_from_news_disclosures_only() -> None:
    packet = make_packet()
    memo = AgentMemo(
        ticker="NVDA",
        as_of_date=AS_OF,
        thesis_summary=(
            "Per the 8-K Item 2.02 release (NVDA) third quarter revenue was $57.0 billion, up 62% year over year; "
            "our packet net margin (ratio.net_margin) is 55.6%."
        ),
        citations=[NEWS_ID, "ratio.net_margin"],
        claims=[NumericClaim(metric_id="ratio.net_margin", claimed_value=0.556)],
    )
    audit = audit_memo(memo, packet)
    assert audit.passed, audit.warnings
    # A number that appears ONLY in the disclosure text is not a packet metric but is accepted when cited.
    bad = memo.model_copy(update={"thesis_summary": memo.thesis_summary + " Margins hit 77.7%."})
    audit_bad = audit_memo(bad, packet)
    assert not audit_bad.passed and audit_bad.ungrounded_numbers == ["77.7%"]

    # When the news item is NOT cited, its disclosure-only numbers must not whitelist prose claims.
    uncited_news = memo.model_copy(update={"citations": ["ratio.net_margin"]})
    audit_uncited = audit_memo(uncited_news, packet)
    assert not audit_uncited.passed
    assert "62%" in audit_uncited.ungrounded_numbers
    assert "$57.0 billion" in audit_uncited.ungrounded_numbers


def test_audit_citation_and_metadata_failures() -> None:
    packet = make_packet()

    # Invalid citation (not a metric or news id).
    memo = make_good_memo()
    memo.citations.append("made.up.metric")
    audit = audit_memo(memo, packet)
    assert not audit.passed and audit.invalid_citations == ["made.up.metric"]

    # Claim metric missing from citations (ratio.net_margin backs a structured claim).
    memo = make_good_memo()
    memo.citations = [c for c in memo.citations if c != "ratio.net_margin"]
    audit = audit_memo(memo, packet)
    assert not audit.passed and audit.uncited_metrics == ["ratio.net_margin"]

    # No citations at all.
    memo = make_good_memo()
    memo.citations = []
    audit = audit_memo(memo, packet)
    assert not audit.passed and audit.missing_citations and len(audit.uncited_metrics) == 3

    # Ticker / as_of mismatches.
    memo = make_good_memo().model_copy(update={"ticker": "MSFT"})
    audit = audit_memo(memo, packet)
    assert not audit.passed and not audit.metadata_ok
    memo = make_good_memo().model_copy(update={"as_of_date": date(2026, 11, 21)})
    audit = audit_memo(memo, packet)
    assert not audit.passed and not audit.metadata_ok

    # News ids are valid citations.
    memo = make_good_memo()
    memo.citations.append(NEWS_ID)
    assert audit_memo(memo, packet).passed


def test_audit_empty_memo_fails_with_warning() -> None:
    packet = make_packet()
    audit = audit_memo(AgentMemo(ticker="NVDA", as_of_date=AS_OF), packet)
    assert not audit.passed
    assert audit.total_checked == 0 and audit.pass_rate == 0.0
    assert audit.missing_citations
    assert any("no numeric claims" in w for w in audit.warnings)
    lines = audit_feedback_lines(AgentMemo(ticker="NVDA", as_of_date=AS_OF), packet, audit)
    assert any("NumericClaim" in line for line in lines)


def test_audit_min_pass_rate_is_configurable() -> None:
    packet = make_packet()
    memo = make_good_memo().model_copy(
        update={"thesis_summary": make_good_memo().thesis_summary + " Fabricated 12.34%."}
    )
    audit = audit_memo(memo, packet)
    assert not audit.passed
    assert 0.9 < audit.pass_rate < 1.0  # 12 of 13 checks grounded
    assert audit.ungrounded_numbers == ["12.34%"]


def test_prose_citation_id_digits_are_not_ungrounded_numbers() -> None:
    packet = make_packet()
    sec_id = "sec-8k-0001628280-26-077948"
    extra_news = packet.news[0].model_copy(
        update={
            "id": sec_id,
            "source": "SEC EDGAR 8-K",
            "title": "8-K: Item 5.02 Departure/Election of Directors or Principal Officers",
            "summary": "",
        }
    )
    packet = packet.model_copy(update={"news": [*packet.news, extra_news]})
    memo = make_good_memo().model_copy(
        update={
            "bear_case": [
                *make_good_memo().bear_case,
                f"Officer departure disclosed in {sec_id}.",
            ],
            "citations": [*make_good_memo().citations, sec_id],
        }
    )
    audit = audit_memo(memo, packet)
    assert audit.passed, audit.warnings
    assert audit.ungrounded_numbers == []


def test_mask_citation_ids_preserves_length_and_still_flags_invented_ids() -> None:
    sec_id = "sec-8k-0001628280-26-077948"
    text = f"Filed {sec_id} and fabricated 11.11%."
    masked = mask_citation_ids(text, [sec_id])
    assert len(masked) == len(text)
    assert sec_id not in masked
    assert masked.endswith("and fabricated 11.11%.")
    # An id that is not in the packet is still audited as prose numbers.
    packet = make_packet()
    memo = make_good_memo().model_copy(
        update={"bear_case": [*make_good_memo().bear_case, f"See {sec_id}."]}
    )
    audit = audit_memo(memo, packet)
    assert not audit.passed
    assert audit.ungrounded_numbers == ["077948"]
