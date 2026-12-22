"""LLM client wrapper: OpenRouter via the OpenAI SDK, with stub mode + call logging.

Design rules
------------
* LLMs only *interpret* structured JSON. Every number they see comes from the
  deterministic :class:`~copilot.schemas.agents.EvidencePacket`.
* Requests ask for JSON objects, validate against a Pydantic schema, and retry
  with the validation error fed back to the model (bounded retries).
* The OpenRouter request sets ``provider.data_collection = "deny"`` (privacy
  guardrail) unless disabled in settings.
* Each call records model slug, prompt version, generation id, token usage and
  cost. Live calls are appended as JSONL to ``<data_dir>/logs/llm_calls.jsonl``.
* Client-side throttling keeps each API key under configurable RPM/TPM/RPD
  limits (defaults fit the Gemini free tier) and rotates across multiple keys
  (``GEMINI_API_KEYS``). HTTP 429 responses cool that key down (honoring
  ``Retry-After`` and daily quotas) and retry on another key.
* Pool counters are persisted to ``<data_dir>/llm_key_pool.json`` so rotation
  and budget tracking are shared by the HUD, Streamlit, CLI batches and
  scheduled jobs (fingerprints/masked suffixes only; never raw keys).
* In stub mode (no API key, ``LLM_STUB_MODE=true``, or ``stub=True``) responses
  are produced deterministically from the payload, so the entire graph runs in
  offline tests without any keys or network access.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Generic, Literal, TypeGuard, TypeVar

from pydantic import BaseModel, ValidationError

from copilot.agents.rate_limit import (
    DEFAULT_429_COOLDOWN_SECONDS,
    KeyPool,
    KeyPoolError,
    is_rate_limit_error,
    pacific_date,
    rate_limit_details,
)
from copilot.config import Settings, get_settings
from copilot.schemas.agents import (
    AgentMemo,
    DebateArgument,
    NumericClaim,
    WorkerAnalysis,
)

PROMPT_VERSION = "v1"
ModelRole = Literal["cheap", "strong"]
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the LLM cannot produce a schema-valid response."""


def llm_state_path(settings: Settings | None = None) -> Path:
    """Shared key-pool state file (counters, cooldowns, masked suffixes only)."""
    settings = settings or get_settings()
    return settings.data_dir / "llm_key_pool.json"


def _usage_log_records(settings: Settings) -> list[tuple[float, int, int]]:
    """Today's completed live calls from the usage log, for one-time seeding."""
    log_path = settings.data_dir / "logs" / "llm_calls.jsonl"
    if not log_path.is_file():
        return []
    today = pacific_date(datetime.now(UTC))
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    records: list[tuple[float, int, int]] = []
    for line in lines:
        try:
            rec = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(rec, dict) or rec.get("stub"):
            continue
        raw_created = rec.get("created_at")
        if not isinstance(raw_created, str):
            continue
        try:
            created = datetime.fromisoformat(raw_created.replace("Z", "+00:00"))
        except ValueError:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        if pacific_date(created) != today:
            continue
        raw_index = rec.get("key_index")
        key_index = (
            raw_index if isinstance(raw_index, int) and not isinstance(raw_index, bool) else 0
        )
        raw_tokens = rec.get("prompt_tokens")
        tokens = (
            int(raw_tokens)
            if isinstance(raw_tokens, (int, float)) and not isinstance(raw_tokens, bool)
            else 0
        )
        records.append((created.timestamp(), key_index, tokens))
    return records


def _seed_pool_from_usage_log(pool: KeyPool, settings: Settings) -> None:
    """Seed a brand-new pool state file so earlier calls today still count."""
    if pool.state_path is None or pool.state_path.exists():
        return
    records = _usage_log_records(settings)
    if records:
        pool.bootstrap_from_records(records)


def llm_budget_status(settings: Settings | None = None) -> dict[str, Any]:
    """Current key, per-key status and remaining client-side budget (JSON-ready)."""
    settings = settings or get_settings()
    provider = settings.active_llm_provider
    keys = settings.active_llm_keys
    model = settings.gemini_model_cheap if provider == "google" else settings.openrouter_model_cheap
    provider_name = "Google AI Studio" if provider == "google" else "OpenRouter"
    payload: dict[str, Any] = {
        "provider": provider,
        "provider_name": provider_name,
        "model": model,
        "stub_mode": bool(settings.llm_stub_mode),
        "live_ready": bool(keys) and not settings.llm_stub_mode,
        "pool_size": len(keys),
        "active_key": None,
        "next_key": None,
        "keys": [],
        "totals": {
            "rpm": {"used": 0, "limit": None, "remaining": None},
            "tpm": {"used": 0, "limit": None, "remaining": None},
            "rpd": {"used": 0, "limit": None, "remaining": None},
        },
        "shared_state": False,
        "message": "",
    }
    if not keys:
        payload["message"] = "No API key configured in .env"
        return payload
    pool = KeyPool(
        keys,
        rpm_limit=settings.llm_rpm_limit,
        tpm_limit=settings.llm_tpm_limit,
        rpd_limit=settings.llm_rpd_limit,
        max_wait_seconds=settings.llm_max_wait_seconds,
        state_path=llm_state_path(settings),
        provider=provider,
    )
    if not settings.llm_stub_mode:
        _seed_pool_from_usage_log(pool, settings)
    payload.update(pool.budget_status())
    payload["model"] = model
    payload["provider_name"] = provider_name
    payload["stub_mode"] = bool(settings.llm_stub_mode)
    payload["live_ready"] = not settings.llm_stub_mode
    if settings.llm_stub_mode:
        payload["message"] = "LLM_STUB_MODE=true (offline stub)"
    return payload


def _strip_json_fences(raw_text: str) -> str:
    """Strip surrounding ```json ... ``` markdown fences if a model emits them."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def payload_hash(payload: Any) -> str:
    """Stable SHA-256 hash of a JSON-serializable payload (for replay/audit logs)."""
    blob = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class LLMCallMeta:
    role: str
    model: str
    prompt_version: str
    stub: bool
    generation_id: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    temperature: float | None = None
    attempts: int = 1
    payload_hash: str | None = None
    schema: str | None = None
    #: Which pooled API key served the request (index only; never the key itself).
    key_index: int | None = None
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LLMResult(Generic[T]):
    parsed: T
    meta: LLMCallMeta
    raw_text: str = ""


class LLMClient:
    """Structured-output wrapper for OpenRouter, Google AI Studio, and deterministic stubs."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        stub: bool | None = None,
        stub_flaw: bool = False,
        usage_log_path: Path | str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._keys: tuple[str, ...] = tuple(self.settings.active_llm_keys)
        if stub is None:
            stub = bool(self.settings.llm_stub_mode) or not bool(self._keys)
        self.stub = bool(stub)
        #: When True, stub memo output plants one wrong claim + one ungrounded number
        #: (used to exercise the auditor's regenerate loop in tests).
        self.stub_flaw = stub_flaw
        self.calls: list[LLMCallMeta] = []
        if usage_log_path is not None:
            self.usage_log_path: Path | None = Path(usage_log_path)
        elif not self.stub:
            self.usage_log_path = self.settings.data_dir / "logs" / "llm_calls.jsonl"
        else:
            self.usage_log_path = None
        #: Single injected client (tests/legacy); normally one lazy client per pooled key.
        self._client: Any | None = None
        self._clients: dict[int, Any] = {}
        self._clients_lock = threading.Lock()
        self._pool: KeyPool | None = None
        if self._keys:
            self._pool = KeyPool(
                self._keys,
                rpm_limit=self.settings.llm_rpm_limit,
                tpm_limit=self.settings.llm_tpm_limit,
                rpd_limit=self.settings.llm_rpd_limit,
                max_wait_seconds=self.settings.llm_max_wait_seconds,
                state_path=llm_state_path(self.settings),
                provider=self.settings.active_llm_provider,
            )
            if not self.stub:
                _seed_pool_from_usage_log(self._pool, self.settings)

    # ------------------------------------------------------------------ #
    def _client_for(self, key_index: int) -> Any:
        if self._client is not None:
            return self._client
        with self._clients_lock:
            client = self._clients.get(key_index)
            if client is None:
                from openai import OpenAI  # lazy import: not needed in stub mode

                google = self.settings.active_llm_provider == "google"
                if not self._keys or key_index >= len(self._keys):
                    key_name = (
                        "GEMINI_API_KEY / GEMINI_API_KEYS"
                        if google
                        else "OPENROUTER_API_KEY / OPENROUTER_API_KEYS"
                    )
                    raise LLMError(
                        f"{key_name} is not configured (set LLM_STUB_MODE=true for offline runs)"
                    )
                base_url = self.settings.gemini_base_url if google else self.settings.openrouter_base_url
                # max_retries=0: the SDK's hidden retry would reuse the same rate-limited
                # key; retries, key rotation and 429 cooldowns are handled in complete_json.
                client = OpenAI(
                    api_key=self._keys[key_index],
                    base_url=base_url,
                    timeout=self.settings.llm_timeout_seconds,
                    max_retries=0,
                )
                self._clients[key_index] = client
            return client

    def _model_for(self, role: ModelRole) -> str:
        if self.settings.active_llm_provider == "google":
            model = self.settings.gemini_model_strong if role == "strong" else self.settings.gemini_model_cheap
        else:
            model = self.settings.openrouter_model_strong if role == "strong" else self.settings.openrouter_model_cheap
        if not model:
            provider_label = "Google" if self.settings.active_llm_provider == "google" else "OpenRouter"
            raise LLMError(f"no {provider_label} model slug configured for role {role!r}")
        return model

    def _record(self, meta: LLMCallMeta) -> None:
        self.calls.append(meta)
        if self.usage_log_path is not None:
            try:
                self.usage_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.usage_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(meta.to_dict()) + "\n")
            except OSError:
                pass  # logging must never break a research run

    # ------------------------------------------------------------------ #
    def complete_json(
        self,
        *,
        system_prompt: str,
        payload: dict[str, Any],
        schema: type[T],
        role: ModelRole = "cheap",
        temperature: float = 0.0,
        prompt_version: str = PROMPT_VERSION,
        max_retries: int = 2,
    ) -> LLMResult[T]:
        """Request a JSON object matching ``schema``; validate; retry with feedback."""
        p_hash = payload_hash(payload)
        if self.stub:
            parsed = stub_complete(schema, payload, flaw=self.stub_flaw)
            meta = LLMCallMeta(
                role=role,
                model="stub",
                prompt_version=prompt_version,
                stub=True,
                generation_id=f"stub-{p_hash[:12]}",
                prompt_tokens=0,
                completion_tokens=0,
                cost_usd=0.0,
                latency_ms=0.0,
                temperature=temperature,
                payload_hash=p_hash,
                schema=schema.__name__,
            )
            self._record(meta)
            return LLMResult(parsed=parsed, meta=meta, raw_text=parsed.model_dump_json())

        model = self._model_for(role)
        pool = self._pool
        if pool is None:
            raise LLMError(
                "No live API key configured (set GEMINI_API_KEY / GEMINI_API_KEYS or "
                "LLM_STUB_MODE=true for offline runs)"
            )
        schema_text = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": f"{system_prompt}\n\nRespond with a single JSON object matching this JSON schema:\n{schema_text}",
            },
            {"role": "user", "content": json.dumps(payload, sort_keys=True, default=str)},
        ]
        extra_body: dict[str, Any] = {}
        if self.settings.active_llm_provider == "openrouter":
            extra_body["usage"] = {"include": True}
            if self.settings.llm_deny_data_collection:
                extra_body["provider"] = {"data_collection": "deny"}

        # Conservative input-token estimate for the TPM window (reconciled with usage).
        est_prompt_tokens = max(1, sum(len(m["content"]) for m in messages) // 3)
        provider_label = "Google" if self.settings.active_llm_provider == "google" else "OpenRouter"
        last_error = ""
        api_attempts = 0
        error_attempts = 0
        rate_limit_hits = 0
        max_rate_limit_hits = max(0, int(self.settings.llm_rate_limit_retries))

        while True:
            try:
                key_index = pool.acquire(est_prompt_tokens)
            except KeyPoolError as exc:
                raise LLMError(f"{provider_label} throttle: {exc}") from exc
            api_attempts += 1
            t0 = time.monotonic()
            extra_kwargs: dict[str, Any] = {}
            if self.settings.llm_max_tokens is not None:
                extra_kwargs["max_tokens"] = self.settings.llm_max_tokens
            if self.settings.llm_reasoning_effort:
                extra_kwargs["reasoning_effort"] = self.settings.llm_reasoning_effort
            elif self.settings.active_llm_provider == "google":
                extra_kwargs["reasoning_effort"] = "low"
            if extra_body:
                extra_kwargs["extra_body"] = extra_body
            try:
                client = self._client_for(key_index)
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    **extra_kwargs,
                )
            except Exception as exc:  # noqa: BLE001 — SDK/network errors → retry/rotate
                if is_rate_limit_error(exc):
                    rate_limit_hits += 1
                    retry_after, daily = rate_limit_details(exc)
                    last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                    pool.reconcile(key_index, est_prompt_tokens, 0)
                    if daily:
                        pool.mark_daily_exhausted(key_index)
                    pool.mark_cooldown(
                        key_index,
                        retry_after if retry_after is not None else DEFAULT_429_COOLDOWN_SECONDS,
                    )
                    if rate_limit_hits > max_rate_limit_hits:
                        raise LLMError(
                            f"{provider_label} rate limit persisted after {rate_limit_hits} hit(s) "
                            f"for {model}: {last_error}"
                        ) from exc
                    continue
                error_attempts += 1
                last_error = f"{type(exc).__name__}: {exc}"
                if error_attempts <= max_retries:
                    time.sleep(min(2.0 ** (error_attempts - 1) * 0.5, 4.0))
                    continue
                raise LLMError(f"{provider_label} request failed for {model}: {last_error}") from exc
            latency_ms = (time.monotonic() - t0) * 1000.0
            raw_text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            usage = getattr(resp, "usage", None)
            cost = getattr(usage, "cost", None)
            if cost is None and usage is not None:
                extra = getattr(usage, "model_extra", None) or {}
                cost = extra.get("cost")
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            pool.reconcile(
                key_index,
                est_prompt_tokens,
                prompt_tokens if isinstance(prompt_tokens, int) else None,
            )
            meta = LLMCallMeta(
                role=role,
                model=model,
                prompt_version=prompt_version,
                stub=False,
                generation_id=getattr(resp, "id", None),
                prompt_tokens=prompt_tokens,
                completion_tokens=getattr(usage, "completion_tokens", None),
                cost_usd=float(cost) if cost is not None else None,
                latency_ms=latency_ms,
                temperature=temperature,
                attempts=api_attempts,
                payload_hash=p_hash,
                schema=schema.__name__,
                key_index=key_index,
            )
            try:
                data = json.loads(_strip_json_fences(raw_text))
                parsed = schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                error_attempts += 1
                last_error = f"{type(exc).__name__}: {exc}"
                meta.attempts = api_attempts
                self._record(meta)
                if error_attempts <= max_retries:
                    messages.append({"role": "assistant", "content": raw_text or "{}"})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your previous response was invalid: {last_error}. Return only a corrected JSON object.",
                        }
                    )
                    continue
                raise LLMError(
                    f"LLM output failed validation after {error_attempts} attempt(s): {last_error}"
                ) from exc
            self._record(meta)
            return LLMResult(parsed=parsed, meta=meta, raw_text=raw_text)


# --------------------------------------------------------------------------- #
# Deterministic stub responses (offline tests / demos without keys)
# --------------------------------------------------------------------------- #
_STUB_CITATION_PRIORITY: tuple[str, ...] = (
    "fund.revenue",
    "fund.net_income",
    "ratio.net_margin",
    "ratio.roe",
    "ratio.current_ratio",
    "ratio.net_debt_to_ebitda",
    "risk.annualized_vol",
    "risk.max_drawdown",
    "risk.beta",
    "tech.daily.rsi_14",
    "tech.daily.close",
)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _stub_worker_analysis(payload: dict[str, Any]) -> WorkerAnalysis:
    worker = str(payload.get("worker", "fundamental"))
    metrics: dict[str, Any] = payload.get("metrics", {}) or {}
    warnings: list[str] = list(payload.get("warnings", []) or [])
    numeric = [(k, v) for k, v in metrics.items() if _is_number(v)]
    numeric.sort(key=lambda kv: kv[0])
    observations = [f"{k} = {v:.4g} (see EvidencePacket)" for k, v in numeric[:8]]
    if not observations:
        observations = ["No quantitative metrics were available for this worker; treat as a data gap."]
    summary = (
        f"{payload.get('ticker', '?')} {worker} snapshot with {len(metrics)} deterministic metric(s); "
        f"{len(warnings)} data warning(s). Interpretation is strictly bounded by the EvidencePacket."
    )
    flags = warnings[:5]
    return WorkerAnalysis(
        worker=worker,  # type: ignore[arg-type]
        summary=summary,
        observations=observations,
        flags=flags,
    )


def _stub_debate_argument(payload: dict[str, Any]) -> DebateArgument:
    side = str(payload.get("side", "bull"))
    metrics: dict[str, Any] = payload.get("metrics", {}) or {}
    if side == "bull":
        points = [
            "Fundamental quality metrics (ratio.net_margin, ratio.roe) support the constructive case."
            if "ratio.net_margin" in metrics
            else "Balance-sheet liquidity (ratio.current_ratio) limits downside risk."
            if "ratio.current_ratio" in metrics
            else "Deterministic signals are mixed; the constructive case rests on data coverage.",
            "Trend and momentum metrics in tech.* are interpreted with the risk limits (risk.stop_1_5x).",
        ]
        rebuttals = ["Acknowledge that volatility (risk.annualized_vol) can compress the risk budget."]
    else:
        points = [
            "Valuation and cyclicality are not evidenced in the packet beyond the reported fundamentals."
            if "fund.revenue" in metrics
            else "The packet lacks sufficient fundamental anchors; treat conclusions as low-confidence.",
            "Risk metrics (risk.max_drawdown, risk.annualized_vol) show the downside is non-trivial.",
        ]
        rebuttals = [
            "Acknowledge that cash conversion (ratio.cash_conversion) can mitigate balance-sheet concerns."
        ]
    return DebateArgument(side="bull" if side == "bull" else "bear", points=points, rebuttals=rebuttals)


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def _stub_directional_view(metrics: dict[str, Any]) -> tuple[str, float]:
    """Deterministic stub stance: a simple, documented technical composite (stub mode only).

    ``score`` adds +1/-1 for an up/down daily trend, +1/-1 for an up/down weekly trend,
    +0.5 if RSI(14) >= 55 (-0.5 if <= 45) and +0.5 if close > EMA200 (-0.5 otherwise).
    ``score >= 1`` -> up, ``score <= -1`` -> down, else flat. Confidence = 0.5 + 0.1*|score|
    (capped at 0.9); 0.4 for flat when no technical metrics exist.
    """
    score = 0.0
    terms = 0
    for key in ("tech.daily.trend", "tech.weekly.trend"):
        trend = metrics.get(key)
        if trend in ("up", "down"):
            score += 1.0 if trend == "up" else -1.0
            terms += 1
    rsi = metrics.get("tech.daily.rsi_14")
    if _is_number(rsi):
        terms += 1
        if rsi >= 55:
            score += 0.5
        elif rsi <= 45:
            score -= 0.5
    close = metrics.get("tech.daily.close")
    ema200 = metrics.get("tech.daily.ema_200")
    if _is_number(close) and _is_number(ema200):
        terms += 1
        score += 0.5 if close > ema200 else -0.5
    if terms == 0:
        return "flat", 0.4
    if score >= 1.0:
        direction = "up"
    elif score <= -1.0:
        direction = "down"
    else:
        direction = "flat"
    return direction, round(min(0.9, 0.5 + 0.1 * abs(score)), 2)


def _stub_memo(payload: dict[str, Any], *, flaw: bool) -> AgentMemo:
    packet: dict[str, Any] = payload.get("packet", {}) or {}
    metrics: dict[str, Any] = packet.get("metrics", {}) or {}
    news: list[dict[str, Any]] = packet.get("news", []) or []
    ticker = str(payload.get("ticker") or packet.get("ticker") or "UNKNOWN")
    as_of = payload.get("as_of") or packet.get("as_of_date")
    feedback: list[str] = payload.get("audit_feedback", []) or []

    available = [
        (k, float(metrics[k])) for k in _STUB_CITATION_PRIORITY if k in metrics and _is_number(metrics[k])
    ]
    chosen = available[:5]
    claims: list[NumericClaim] = []
    for metric_id, value in chosen:
        claims.append(NumericClaim(metric_id=metric_id, claimed_value=round(value, 2)))

    vol = metrics.get("risk.annualized_vol")
    thesis = f"{ticker} research snapshot (directional research evaluation only, not investment advice)."
    if _is_number(vol):
        thesis += f" Trailing annualized volatility (risk.annualized_vol) is {float(vol) * 100:.1f}%."
    thesis += (
        " The deterministic packet combines EDGAR fundamentals, multi-timeframe technicals, "
        "risk limits and timestamped disclosures; conclusions are bounded by those inputs."
    )

    bull_case = [
        f"Fundamental anchors in fund.* and ratio.* describe the earnings and balance-sheet profile of {ticker}.",
        "Technical context (tech.daily.*, tech.weekly.*) and support/resistance levels frame the entry zone.",
    ]
    bear_case = [
        "Risk metrics (risk.annualized_vol, risk.max_drawdown) bound how much adverse movement is tolerable.",
        "Disclosures and news flow (news.*) can invalidate the directional expectation quickly.",
    ]

    rsi = metrics.get("tech.daily.rsi_14")
    conflicts: list[str] = []
    if _is_number(rsi) and (float(rsi) >= 70.0 or float(rsi) <= 30.0):
        conflicts.append("Daily momentum (tech.daily.rsi_14) is stretched relative to its recent range.")
    if not conflicts:
        conflicts.append("No material conflict flagged by the deterministic screens; monitor data warnings.")

    risk_limits: list[str] = [
        "Position sizing is an illustrative research cap derived from risk.stop_1_5x and risk.recommended_shares.",
        "Directional expectations are research-evaluation labels only; no order execution or advice is implied.",
    ]
    if "risk.position_pct" in metrics and _is_number(metrics["risk.position_pct"]):
        risk_limits.append(
            "Illustrative position share is bounded by the configured max position percentage."
        )

    news_ids = [str(n.get("id")) for n in news[:2] if n.get("id")]
    citation_candidates: list[str | None] = [
        *[k for k, _ in chosen],
        "risk.annualized_vol" if _is_number(vol) else None,
        *news_ids,
    ]
    citations: list[str] = list(dict.fromkeys(c for c in citation_candidates if c))

    if flaw and not feedback:
        # Planted errors for auditor tests: one wrong structured claim + one ungrounded prose number.
        if claims:
            first = claims[0]
            claims[0] = first.model_copy(
                update={"claimed_value": round(first.claimed_value * 1.5 + 0.1234, 2)}
            )
        thesis += " A fabricated margin of 12.34% is included for testing."

    as_of_date: date | None = None
    if as_of:
        try:
            as_of_date = date.fromisoformat(str(as_of)[:10])
        except ValueError:
            as_of_date = None

    view, view_confidence = _stub_directional_view(metrics)

    return AgentMemo(
        ticker=ticker,
        as_of_date=as_of_date,
        thesis_summary=thesis,
        bull_case=bull_case,
        bear_case=bear_case,
        conflicts=conflicts,
        risk_limits=risk_limits,
        citations=citations,
        claims=claims,
        directional_view=view,  # type: ignore[arg-type]
        view_confidence=view_confidence,
        model_meta={
            "stub": True,
            "flawed": bool(flaw and not feedback),
            "audit_feedback_applied": bool(feedback),
            "directional_view": view,
        },
    )


def stub_complete(schema: type[T], payload: dict[str, Any], *, flaw: bool = False) -> T:
    """Deterministic schema-valid response derived purely from ``payload``."""
    name = schema.__name__
    if schema is WorkerAnalysis or name == "WorkerAnalysis":
        return _stub_worker_analysis(payload)  # type: ignore[return-value]
    if schema is DebateArgument or name == "DebateArgument":
        return _stub_debate_argument(payload)  # type: ignore[return-value]
    if schema is AgentMemo or name == "AgentMemo":
        return _stub_memo(payload, flaw=flaw)  # type: ignore[return-value]
    raise LLMError(f"stub_complete has no canned response for schema {name}")


__all__ = [
    "LLMCallMeta",
    "LLMClient",
    "LLMError",
    "LLMResult",
    "PROMPT_VERSION",
    "payload_hash",
    "stub_complete",
]
