"""Deterministic memo auditor: numeric grounding + citation/metadata completeness.

No LLM is involved here. The auditor checks an :class:`AgentMemo` against the
:class:`EvidencePacket` it was supposed to be derived from:

1. **Structured claims** (``memo.claims``) — each ``NumericClaim`` must name a
   numeric metric present in ``packet.metrics`` and its ``claimed_value`` must
   equal the packet value within a rounding-aware tolerance. Percent-form
   claims (``unit="%"`` or a bare percent number) and scaled units (B/M/K) are
   accepted when they are exact rescalings of the packet value.
2. **Prose backstop** — numbers mentioned anywhere in the memo prose
   (``thesis_summary``, ``bull_case``, ``bear_case``, ``conflicts``,
   ``risk_limits``) are extracted with a regex and matched against the same
   metric set (rounding-aware, percent form, ``$331.84B``-style suffixes).
   Tokens such as ``10-K``, ``FY2024``, ``Q3``, ``rsi_14`` or ISO dates are not
   treated as numeric claims, and digits inside a packet citation id (e.g. the
   accession number in ``sec-8k-0001628280-26-077948``) are masked before
   extraction. A number that only appears in a cited news title/summary is
   accepted as disclosure text. Anything else is flagged as ungrounded.
3. **Citations & metadata** — citations must all exist in the packet
   (metric IDs and news IDs), must not be empty, every claim's metric must be
   cited, and the memo's ``ticker`` / ``as_of_date`` must equal the packet's.

``pass_rate`` = supported numeric checks / total numeric checks. The memo
passes only when ``pass_rate >= min_pass_rate``, there are no ungrounded prose
numbers, and citations/metadata are complete.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from copilot.schemas.agents import AgentMemo, AuditResult, EvidencePacket, NumericClaim

DEFAULT_MIN_PASS_RATE = 0.99

#: A number token in prose: optional sign / $ prefix, digits with optional thousands
#: separators and decimals, optional suffix (``%``, ``B``/``M``/``K`` or a word such
#: as ``billion``). Not preceded by an identifier character (so ``FY2024``, ``Q3``,
#: ``rsi_14`` are skipped). A token directly followed by ``-<alnum>`` (``10-K``,
#: ``8-K``, ``3-5%``) is rejected in code, as are ISO dates.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<sign>[-\u2212])?\$?(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<suffix>%|[BMK](?![A-Za-z0-9_])|(?:\s?(?i:billion|billions|million|millions|thousand|thousands|bn|mn))\b)?"
    r"(?![A-Za-z0-9_])"
)

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")

_UNIT_MULTIPLIERS: dict[str, float] = {
    "B": 1e9,
    "M": 1e6,
    "K": 1e3,
    "bn": 1e9,
    "b": 1e9,
    "billions": 1e9,
    "billion": 1e9,
    "mn": 1e6,
    "mm": 1e6,
    "m": 1e6,
    "millions": 1e6,
    "million": 1e6,
    "k": 1e3,
    "thousands": 1e3,
    "thousand": 1e3,
}
_PERCENT_UNITS = frozenset({"%", "percent", "pct", "percentage"})


@dataclass
class NumberToken:
    raw: str
    number_text: str
    value: float  # signed numeric value incl. thousands separators removed
    decimals: int
    suffix: str | None
    start: int
    end: int

    @property
    def is_percent(self) -> bool:
        return self.suffix == "%"

    @property
    def multiplier(self) -> float:
        if not self.suffix:
            return 1.0
        return _UNIT_MULTIPLIERS.get(self.suffix) or _UNIT_MULTIPLIERS.get(self.suffix.lower(), 1.0)


def _decimals(num_text: str) -> int:
    return len(num_text.split(".")[1]) if "." in num_text else 0


def _rounding_tol(decimals: int, target: float, multiplier: float = 1.0) -> float:
    """Half a unit in the last displayed digit, scaled, plus tiny relative slack."""
    return max(0.5 * (10.0**-decimals) * multiplier, 1e-4 * abs(target), 1e-9)


def extract_prose_numbers(text: str) -> list[NumberToken]:
    """Extract numeric tokens from memo prose, skipping identifiers/dates like ``10-K``."""
    tokens: list[NumberToken] = []
    date_spans = [(m.start(), m.end()) for m in _ISO_DATE_RE.finditer(text or "")]
    for match in NUMBER_RE.finditer(text or ""):
        end = match.end()
        # Reject tokens glued to a following hyphen+alnum: 10-K, 8-K, 3-5%.
        if end < len(text) and text[end] == "-" and end + 1 < len(text) and text[end + 1].isalnum():
            continue
        # ISO dates (2026-12-20) are labels, not numeric claims.
        if any(match.start() < d_end and d_start < end for d_start, d_end in date_spans):
            continue
        num_text = match.group("num")
        # Reject malformed thousands groups like "12,34" (regex would only match "34" after comma;
        # the comma is not an identifier char so the lookbehind allows it — accept as-is).
        sign = -1.0 if match.group("sign") else 1.0
        try:
            value = sign * float(num_text.replace(",", ""))
        except ValueError:  # pragma: no cover - regex guarantees digits
            continue
        raw_suffix = match.group("suffix")
        suffix = raw_suffix.strip() if raw_suffix else None
        tokens.append(
            NumberToken(
                raw=match.group(0),
                number_text=num_text,
                value=value,
                decimals=_decimals(num_text),
                suffix=suffix,
                start=match.start(),
                end=end,
            )
        )
    return tokens


def mask_citation_ids(text: str, citation_ids: Iterable[str]) -> str:
    """Blank out known packet citation ids so digits inside them are not audited.

    A model may name a packet reference in prose (e.g. ``sec-8k-0001628280-26-077948``
    or ``news.edgar.0001045810-26-000056``). The accession digits are part of the
    identifier, not numeric claims; masking keeps offsets intact for extraction.
    """
    masked = text or ""
    for ident in sorted({i for i in citation_ids if i}, key=len, reverse=True):
        if ident in masked:
            masked = masked.replace(ident, " " * len(ident))
    return masked


def _matches_scaled(
    claimed: float,
    decimals: int | None,
    actual: float,
    *,
    multiplier: float = 1.0,
    allow_percent_form: bool = True,
) -> tuple[bool, str | None]:
    """Compare a claimed (possibly percent-form / unit-scaled) number to ``actual``.

    Returns ``(matched, kind)`` where ``kind`` is ``"direct"``, ``"percent"`` or
    ``"unit_scaled"``.
    """
    if not (
        isinstance(actual, (int, float)) and not isinstance(actual, bool) and math.isfinite(float(actual))
    ):
        return False, None
    actual = float(actual)
    half = 0.5 * (10.0 ** -(decimals if decimals is not None else 2))

    # 1) Direct comparison, scaled by an explicit unit (e.g. billions) when given.
    scaled = claimed * multiplier
    tol = max(half * multiplier, 1e-4 * abs(actual), 1e-9)
    if abs(scaled - actual) <= tol:
        return True, ("unit_scaled" if multiplier != 1.0 else "direct")

    # 2) Percent form: the claim is "actual * 100" (e.g. 36.4 for 0.364).
    if allow_percent_form and multiplier == 1.0:
        target_pct = actual * 100.0
        tol_pct = max(half, 1e-4 * abs(target_pct), 1e-9)
        if abs(claimed - target_pct) <= tol_pct:
            return True, "percent"
    return False, None


def _numeric_metrics_from_mapping(metrics: Mapping[str, Any]) -> dict[str, float]:
    """Finite numeric entries of any metric mapping (packet, screener candidate, stored snapshot)."""
    return {
        k: float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
    }


def _numeric_metrics(packet: EvidencePacket) -> dict[str, float]:
    return _numeric_metrics_from_mapping(packet.metrics)


def ungrounded_prose_numbers(
    texts: Iterable[str],
    metrics: Mapping[str, Any],
    *,
    known_ids: Iterable[str] = (),
) -> list[str]:
    """Return prose numbers in ``texts`` that do not match any numeric metric.

    Used by both the memo auditor and the discovery gate so free-text fields cannot carry
    ungrounded numbers while their structured metric citations look valid.
    """
    numeric = _numeric_metrics_from_mapping(metrics)
    ids = tuple(known_ids)
    ungrounded: list[str] = []
    for text in texts:
        for token in extract_prose_numbers(mask_citation_ids(text or "", ids)):
            ok, _, _ = _match_prose_token(token, numeric)
            if not ok:
                ungrounded.append(token.raw)
    return list(dict.fromkeys(ungrounded))


def _claim_decimals(value: float) -> int:
    dec = Decimal(str(value))
    exponent = dec.as_tuple().exponent
    return max(0, -int(exponent)) if isinstance(exponent, int) else 0


def verify_claim(claim: NumericClaim, packet: EvidencePacket) -> tuple[bool, str | None, str]:
    """Verify one structured numeric claim against the packet.

    Returns ``(supported, matched_metric_id, note)``.
    """
    metrics = _numeric_metrics(packet)
    unit = (claim.unit or "").strip().lower()
    decimals = _claim_decimals(claim.claimed_value)
    claimed = float(claim.claimed_value)

    multiplier = (
        (_UNIT_MULTIPLIERS.get(unit) or _UNIT_MULTIPLIERS.get(unit.lower(), 1.0))
        if unit and unit not in _PERCENT_UNITS
        else 1.0
    )
    explicit_percent = unit in _PERCENT_UNITS

    def check(actual: float) -> tuple[bool, str | None]:
        if explicit_percent:
            # claimed value is a percent number (36.4 == 0.364); do not also allow direct matches.
            target_pct = actual * 100.0
            tol_pct = max(0.5 * (10.0**-decimals), 1e-4 * abs(target_pct), 1e-9)
            return (abs(claimed - target_pct) <= tol_pct), "percent" if abs(
                claimed - target_pct
            ) <= tol_pct else None
        if multiplier != 1.0:
            return _matches_scaled(claimed, decimals, actual, multiplier=multiplier, allow_percent_form=False)
        return _matches_scaled(claimed, decimals, actual, allow_percent_form=True)

    if claim.metric_id:
        if claim.metric_id not in packet.metrics:
            return False, None, f"unknown metric id {claim.metric_id!r}"
        if claim.metric_id not in metrics:
            return False, None, f"metric {claim.metric_id!r} is not numeric"
        actual = metrics[claim.metric_id]
        ok, kind = check(actual)
        if ok:
            return True, claim.metric_id, f"matched {kind}"
        return (
            False,
            None,
            f"claimed {claimed:g} does not match {claim.metric_id}={actual:g} (packet value)",
        )

    # No metric id: accept if the value matches exactly one (or more) packet metrics.
    for key, actual in metrics.items():
        ok, kind = check(actual)
        if ok:
            return True, key, f"matched {kind} against {key}"
    return False, None, f"claimed {claimed:g} does not match any packet metric"


def _match_prose_token(token: NumberToken, metrics: dict[str, float]) -> tuple[bool, str | None, str]:
    """Match a prose number token against the packet metrics (or disclosure text is handled outside)."""
    for key, actual in metrics.items():
        if token.is_percent:
            target_pct = actual * 100.0
            tol = max(0.5 * (10.0**-token.decimals), 1e-4 * abs(target_pct), 1e-9)
            if abs(token.value - target_pct) <= tol:
                return True, key, "percent"
            continue
        scaled = token.value * token.multiplier
        tol = max(0.5 * (10.0**-token.decimals) * token.multiplier, 1e-4 * abs(actual), 1e-9)
        if abs(scaled - actual) <= tol:
            return True, key, "unit_scaled" if token.multiplier != 1.0 else "direct"
        # Bare percent-form numbers without a % sign (e.g. "volatility 36.4").
        target_pct = actual * 100.0
        tol_pct = max(0.5 * (10.0**-token.decimals), 1e-4 * abs(target_pct), 1e-9)
        if token.multiplier == 1.0 and abs(token.value - target_pct) <= tol_pct:
            return True, key, "percent"
    return False, None, ""


def _news_corpus(packet: EvidencePacket, cited_ids: set[str] | None = None) -> str:
    """Build disclosure text corpus from cited news items only (matching module contract)."""
    parts: list[str] = []
    for item in packet.news:
        if cited_ids is not None and item.id not in cited_ids:
            continue
        parts.append(item.title or "")
        if item.summary:
            parts.append(item.summary)
        if item.form_type:
            parts.append(item.form_type)
        if item.materiality_reason:
            parts.append(item.materiality_reason)
    return " ".join(parts)


def _in_news_corpus(token: NumberToken, corpus: str) -> bool:
    if not corpus:
        return False
    candidates = {token.number_text, token.raw.lstrip("$").rstrip("%")}
    # e.g. "2.02" in "Item 2.02"; require a non-digit boundary on both sides.
    for cand in candidates:
        if not cand:
            continue
        for m in re.finditer(re.escape(cand), corpus):
            before = corpus[m.start() - 1] if m.start() > 0 else " "
            after = corpus[m.end()] if m.end() < len(corpus) else " "
            if not before.isdigit() and not after.isdigit():
                return True
    return False


def audit_memo(
    memo: AgentMemo,
    packet: EvidencePacket,
    *,
    min_pass_rate: float = DEFAULT_MIN_PASS_RATE,
) -> AuditResult:
    """Deterministically verify numeric grounding, citations and metadata."""
    metrics = _numeric_metrics(packet)
    warnings: list[str] = []

    # ---- structured claims ----
    failed_claims: list[NumericClaim] = []
    supported_claims = 0
    for claim in memo.claims:
        ok, matched, note = verify_claim(claim, packet)
        if ok:
            supported_claims += 1
        else:
            failed_claims.append(
                claim.model_copy(update={"supported": False, "matched_metric_id": matched, "note": note})
            )

    # ---- prose backstop ----
    prose_fields: list[str] = [
        memo.thesis_summary,
        *memo.bull_case,
        *memo.bear_case,
        *memo.conflicts,
        *memo.risk_limits,
    ]
    cited_set = set(memo.citations)
    corpus = _news_corpus(packet, cited_ids=cited_set)
    prose_total = 0
    prose_supported = 0
    ungrounded: list[str] = []
    known_ids = packet.citation_ids()
    for text in prose_fields:
        for token in extract_prose_numbers(mask_citation_ids(text, known_ids)):
            prose_total += 1
            ok, _, _ = _match_prose_token(token, metrics)
            if ok or _in_news_corpus(token, corpus):
                prose_supported += 1
            else:
                ungrounded.append(token.raw)
    ungrounded = list(dict.fromkeys(ungrounded))

    total_checked = len(memo.claims) + prose_total
    n_supported = supported_claims + prose_supported
    pass_rate = (n_supported / total_checked) if total_checked > 0 else 0.0
    if total_checked == 0:
        warnings.append("memo contains no numeric claims or prose numbers to verify")

    # ---- citations & metadata ----
    allowed_citations = packet.citation_ids()
    invalid_citations = [c for c in memo.citations if c not in allowed_citations]
    missing_citations = len(memo.citations) == 0
    claim_metric_ids = [c.metric_id for c in memo.claims if c.metric_id]
    uncited_metrics = [m for m in dict.fromkeys(claim_metric_ids) if m not in memo.citations]
    metadata_ok = memo.ticker == packet.ticker and memo.as_of_date == packet.as_of_date
    if not metadata_ok:
        warnings.append(
            f"memo metadata mismatch: ticker/as_of ({memo.ticker}, {memo.as_of_date}) != packet ({packet.ticker}, {packet.as_of_date})"
        )
    if missing_citations:
        warnings.append("memo has no citations")
    if invalid_citations:
        warnings.append(f"invalid citation ids not in EvidencePacket: {', '.join(invalid_citations)}")
    if uncited_metrics:
        warnings.append(f"claim metric ids missing from citations: {', '.join(uncited_metrics)}")
    if failed_claims:
        warnings.append(f"{len(failed_claims)} structured claim(s) failed grounding")
    if ungrounded:
        warnings.append(f"{len(ungrounded)} ungrounded number(s) in prose: {', '.join(ungrounded)}")

    passed = (
        total_checked > 0
        and pass_rate >= min_pass_rate
        and not ungrounded
        and not invalid_citations
        and not uncited_metrics
        and not missing_citations
        and metadata_ok
    )

    return AuditResult(
        passed=passed,
        pass_rate=pass_rate,
        total_checked=total_checked,
        n_supported=n_supported,
        failed_claims=failed_claims,
        ungrounded_numbers=ungrounded,
        invalid_citations=invalid_citations,
        uncited_metrics=uncited_metrics,
        missing_citations=missing_citations,
        metadata_ok=metadata_ok,
        warnings=warnings,
    )


def apply_audit_to_memo(memo: AgentMemo, audit: AuditResult) -> AgentMemo:
    """Return a copy of the memo annotated with the audit outcome."""
    return memo.model_copy(
        update={
            "audit_pass_rate": audit.pass_rate,
            "ungrounded_numbers": list(audit.ungrounded_numbers),
            "audit_warnings": list(audit.warnings),
        }
    )


def audit_feedback_lines(memo: AgentMemo, packet: EvidencePacket, audit: AuditResult) -> list[str]:
    """Human-readable feedback for a regeneration attempt (fed back to the CIO model)."""
    lines: list[str] = []
    for claim in audit.failed_claims:
        lines.append(
            f"Use only EvidencePacket values: structured claim {claim.metric_id or '<no metric id>'}="
            f"{claim.claimed_value:g} failed ({claim.note or 'value mismatch'})."
        )
    for raw in audit.ungrounded_numbers:
        lines.append(
            f"Remove or ground the prose number {raw!r}: it does not match any EvidencePacket "
            "metric within tolerance. Use signed metric values exactly (write a negative growth "
            "rate as '-14.7%', never '14.7% decline'), and never write VaR confidence levels "
            "(95%/99%) as prose numbers — name the metric ID (e.g. risk.var_95_hist) instead."
        )
    for cid in audit.invalid_citations:
        lines.append(
            f"Remove invalid citation {cid!r}; cite only metric IDs and news IDs present in the packet."
        )
    for mid in audit.uncited_metrics:
        lines.append(f"Add {mid!r} to citations because it is used in a structured claim.")
    if audit.missing_citations:
        lines.append("Citations must be non-empty: list every metric/news id used.")
    if not audit.metadata_ok:
        lines.append(
            f"Set ticker={packet.ticker!r} and as_of_date={packet.as_of_date.isoformat()!r} to match the packet."
        )
    if audit.total_checked == 0:
        lines.append("Provide at least one structured NumericClaim grounded in the EvidencePacket.")
    return lines


__all__ = [
    "DEFAULT_MIN_PASS_RATE",
    "NumberToken",
    "apply_audit_to_memo",
    "audit_feedback_lines",
    "audit_memo",
    "extract_prose_numbers",
    "mask_citation_ids",
    "ungrounded_prose_numbers",
    "verify_claim",
]
