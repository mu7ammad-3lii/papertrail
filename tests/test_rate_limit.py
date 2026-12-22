"""Tests for client-side throttling, key rotation and HTTP 429 handling."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from copilot.agents.llm import LLMClient, LLMError
from copilot.agents.rate_limit import (
    KeyPool,
    KeyPoolError,
    is_rate_limit_error,
    rate_limit_details,
)
from copilot.config import Settings
from copilot.schemas.agents import WorkerAnalysis


class FakeClock:
    def __init__(self, start_utc: datetime | None = None) -> None:
        self.now = 1000.0
        self.utc = start_utc or datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds
        self.utc += timedelta(seconds=seconds)

    def utc_now(self) -> datetime:
        return self.utc

    def advance(self, seconds: float) -> None:
        self.now += seconds
        self.utc += timedelta(seconds=seconds)


def _pool(keys: list[str], clock: FakeClock, **kwargs: Any) -> KeyPool:
    return KeyPool(
        keys,
        clock=clock.monotonic,
        sleep=clock.sleep,
        utc_now=clock.utc_now,
        **kwargs,
    )


def _valid_worker_json() -> str:
    return json.dumps({"worker": "fundamental", "summary": "ok", "observations": ["ratio.roe"], "flags": []})


def _response(content: str, *, gen_id: str = "gen-1", prompt_tokens: int = 100) -> Any:
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=20, cost=None)
    return SimpleNamespace(
        id=gen_id,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


class FakeRateLimit(Exception):
    def __init__(self, message: str = "429 RESOURCE_EXHAUSTED", retry_after: str | None = None) -> None:
        super().__init__(message)
        self.status_code = 429
        headers = {"retry-after": retry_after} if retry_after is not None else {}
        self.response = SimpleNamespace(status_code=429, headers=headers, text=message)


class FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        item = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, responses: list[Any]) -> None:
        self.completions = FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_provider": "google",
        "gemini_api_key": "key-one",
        "gemini_model_cheap": "gemini-3.5-flash-lite",
        "gemini_model_strong": "gemini-3.5-flash-lite",
        "data_dir": tmp_path,
        "llm_stub_mode": False,
        "llm_rpm_limit": 14,
        "llm_tpm_limit": 240_000,
        "llm_rpd_limit": 495,
        "llm_rate_limit_retries": 8,
        "llm_max_wait_seconds": 90.0,
    }
    base.update(overrides)
    return Settings(**base)


# --------------------------------------------------------------------------- #
# Settings / key pool parsing
# --------------------------------------------------------------------------- #
def test_extra_keys_parse_and_enable_live_mode(tmp_path: Path) -> None:
    cfg = Settings(
        llm_provider="google",
        gemini_api_key="key-one",
        gemini_api_keys=" key-two, key-three\nkey-two ;",
        data_dir=tmp_path,
    )
    assert cfg.gemini_key_pool == ["key-one", "key-two", "key-three"]
    assert cfg.active_llm_keys == ["key-one", "key-two", "key-three"]
    assert cfg.has_llm_key

    only_pool = Settings(
        llm_provider="auto",
        gemini_api_key=None,
        gemini_api_keys="k1,k2",
        data_dir=tmp_path,
    )
    assert only_pool.active_llm_provider == "google"
    assert only_pool.has_llm_key
    client = LLMClient(only_pool)
    assert client.stub is False and len(client._keys) == 2

    none_cfg = Settings(
        llm_provider="auto",
        gemini_api_key=None,
        gemini_api_keys="",
        openrouter_api_key=None,
        openrouter_api_keys="",
        data_dir=tmp_path,
    )
    assert none_cfg.active_llm_keys == []
    assert not none_cfg.has_llm_key


# --------------------------------------------------------------------------- #
# KeyPool: RPM / TPM / RPD / cooldown
# --------------------------------------------------------------------------- #
def test_pool_round_robin_rotates_and_waits_for_rpm_slot() -> None:
    clock = FakeClock()
    pool = _pool(["k1", "k2"], clock, rpm_limit=2, max_wait_seconds=120)
    assert len(pool) == 2
    picks = [pool.acquire(10) for _ in range(4)]
    assert picks == [0, 1, 0, 1]
    assert clock.slept == []
    assert [s["rpm_used"] for s in pool.snapshot()] == [2, 2]

    # 5th request: both keys at 2 RPM; waits ~60s for the oldest slot, then rotates.
    fifth = pool.acquire(10)
    assert fifth == 0
    assert len(clock.slept) == 1 and clock.slept[0] >= 60.0
    assert clock.now >= 1060.0


def test_pool_token_window_blocks_until_oldest_event_expires() -> None:
    clock = FakeClock()
    pool = _pool(["k1"], clock, rpm_limit=10, tpm_limit=1000, max_wait_seconds=120)
    assert pool.acquire(600) == 0
    clock.advance(10)
    # 600 + 600 > 1000, so the second call waits until the first token event falls out.
    assert pool.acquire(600) == 0
    assert len(clock.slept) == 1 and clock.slept[0] >= 50.0
    snap = pool.snapshot()[0]
    assert snap["tpm_used"] == 600  # first event expired, second remains

    # Reconcile replaces the reservation estimate with actual usage.
    pool.reconcile(0, 600, 100)
    assert pool.snapshot()[0]["tpm_used"] == 100


def test_pool_daily_limit_exhaustion_and_pacific_reset() -> None:
    clock = FakeClock(datetime(2026, 12, 22, 12, 0, tzinfo=UTC))  # 04:00 PT
    pool = _pool(["k1"], clock, rpd_limit=2, max_wait_seconds=30)
    assert pool.acquire(1) == 0
    assert pool.acquire(1) == 0
    with pytest.raises(KeyPoolError, match="daily request limit"):
        pool.acquire(1)
    assert clock.slept == []

    # Next Pacific day resets the counter.
    clock.utc = datetime(2026, 12, 23, 9, 0, tzinfo=UTC)  # 01:00 PT next day
    assert pool.acquire(1) == 0
    assert pool.snapshot()[0]["day_requests"] == 1


def test_pool_mark_daily_exhausted_skips_key_until_next_day() -> None:
    clock = FakeClock(datetime(2026, 12, 22, 12, 0, tzinfo=UTC))
    pool = _pool(["k1", "k2"], clock, rpm_limit=15, max_wait_seconds=30)
    pool.acquire(1)
    pool.mark_daily_exhausted(0)
    # Key 0 is out for the day, so two more calls both use key 1 without sleeping.
    assert pool.acquire(1) == 1
    assert pool.acquire(1) == 1
    assert clock.slept == []
    assert pool.snapshot()[0]["exhausted_today"] is True

    clock.utc += timedelta(days=1)
    assert pool.acquire(1) == 0  # key 1 was used more recently / key 0 is back


def test_pool_cooldown_and_max_wait_error() -> None:
    clock = FakeClock()
    pool = _pool(["k1", "k2"], clock, rpm_limit=15, max_wait_seconds=10)
    assert pool.acquire(1) == 0
    pool.mark_cooldown(0, 30)
    assert pool.acquire(1) == 1  # rotated immediately, no sleep
    assert clock.slept == []
    pool.mark_cooldown(1, 30)
    with pytest.raises(KeyPoolError, match="beyond the 10s max wait"):
        pool.acquire(1)


def test_429_detection_and_retry_after_parsing() -> None:
    err = FakeRateLimit("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", retry_after="12")
    assert is_rate_limit_error(err)
    assert rate_limit_details(err) == (12.0, False)

    gemini = FakeRateLimit(
        'RESOURCE_EXHAUSTED {"error": {"details": [{"retryDelay": "34s"}]}}', retry_after=None
    )
    assert is_rate_limit_error(gemini)
    assert rate_limit_details(gemini) == (34.0, False)

    daily = FakeRateLimit("GenerateRequestsPerDayPerProjectPerModel-FreeTier quota exceeded")
    assert rate_limit_details(daily) == (None, True)
    assert not is_rate_limit_error(RuntimeError("connection reset"))


# --------------------------------------------------------------------------- #
# LLMClient integration: rotation, Retry-After, persistent 429
# --------------------------------------------------------------------------- #
def _wire(tmp_path: Path, settings: Settings, clock: FakeClock, fake_clients: dict[int, FakeClient]):
    client = LLMClient(settings, stub=False, usage_log_path=tmp_path / "llm_calls.jsonl")
    client._pool = KeyPool(
        settings.active_llm_keys,
        rpm_limit=settings.llm_rpm_limit,
        tpm_limit=settings.llm_tpm_limit,
        rpd_limit=settings.llm_rpd_limit,
        max_wait_seconds=settings.llm_max_wait_seconds,
        clock=clock.monotonic,
        sleep=clock.sleep,
        utc_now=clock.utc_now,
    )
    client._clients = fake_clients
    return client


def test_429_on_first_key_rotates_to_second_key_without_sleeping(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path, gemini_api_key="secret-one", gemini_api_keys="secret-two")
    fake0 = FakeClient([FakeRateLimit("429 RESOURCE_EXHAUSTED", retry_after="30")])
    fake1 = FakeClient([_response(_valid_worker_json(), gen_id="gen-two")])
    client = _wire(tmp_path, settings, clock, {0: fake0, 1: fake1})

    res = client.complete_json(
        system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis
    )
    assert res.meta.generation_id == "gen-two"
    assert res.meta.key_index == 1 and res.meta.attempts == 2
    assert len(fake0.completions.requests) == 1 and len(fake1.completions.requests) == 1
    assert clock.slept == []
    snap = client._pool.snapshot()  # type: ignore[union-attr]
    assert snap[0]["cooldown_remaining"] == pytest.approx(30.0)
    assert snap[1]["day_requests"] == 1
    logged = (tmp_path / "llm_calls.jsonl").read_text(encoding="utf-8")
    assert "secret-one" not in logged and "secret-two" not in logged


def test_daily_quota_429_sidelines_key_and_uses_second(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path, gemini_api_key="k1", gemini_api_keys="k2")
    fake0 = FakeClient(
        [FakeRateLimit("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel")]
    )
    fake1 = FakeClient([_response(_valid_worker_json(), gen_id="gen-ok")])
    client = _wire(tmp_path, settings, clock, {0: fake0, 1: fake1})

    res = client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
    assert res.meta.key_index == 1
    assert client._pool.snapshot()[0]["exhausted_today"] is True  # type: ignore[union-attr]
    assert clock.slept == []


def test_single_key_429_honors_retry_after_then_succeeds(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path, gemini_api_key="only-key")
    fake0 = FakeClient(
        [
            FakeRateLimit("429 RESOURCE_EXHAUSTED", retry_after="5"),
            _response(_valid_worker_json(), gen_id="gen-retry"),
        ]
    )
    client = _wire(tmp_path, settings, clock, {0: fake0})

    res = client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
    assert res.meta.generation_id == "gen-retry"
    assert res.meta.key_index == 0 and res.meta.attempts == 2
    assert len(fake0.completions.requests) == 2
    assert len(clock.slept) == 1 and clock.slept[0] >= 5.0


def test_persistent_429_raises_after_rate_limit_budget(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path, llm_rate_limit_retries=2, gemini_api_key="k1", gemini_api_keys="k2")
    fake0 = FakeClient([FakeRateLimit("429 RESOURCE_EXHAUSTED", retry_after="1")])
    fake1 = FakeClient([FakeRateLimit("429 RESOURCE_EXHAUSTED", retry_after="1")])
    client = _wire(tmp_path, settings, clock, {0: fake0, 1: fake1})

    with pytest.raises(LLMError, match="rate limit persisted after 3 hit"):
        client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
    # Hits: key0, key1, then after 1s cooldown key0 again → 3 hits > budget of 2.
    assert len(fake0.completions.requests) + len(fake1.completions.requests) == 3
    assert sum(clock.slept) >= 1.0


def test_all_keys_exhausted_raises_clear_llm_error(tmp_path: Path) -> None:
    clock = FakeClock()
    settings = _settings(tmp_path, gemini_api_key="k1", gemini_api_keys="k2", llm_rpd_limit=1)
    client = _wire(tmp_path, settings, clock, {0: FakeClient([]), 1: FakeClient([])})
    client._pool.mark_daily_exhausted(0)  # type: ignore[union-attr]
    client._pool.mark_daily_exhausted(1)  # type: ignore[union-attr]
    with pytest.raises(LLMError, match="daily request limit"):
        client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
