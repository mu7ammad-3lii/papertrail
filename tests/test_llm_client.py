"""LLM client tests with a fake OpenAI-compatible transport (no network, no keys)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from copilot.agents.llm import LLMClient, LLMError, payload_hash
from copilot.config import Settings
from copilot.schemas.agents import WorkerAnalysis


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


def _response(content: str, *, gen_id: str = "gen-123", cost: float | None = 0.00042) -> Any:
    usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30, cost=cost)
    return SimpleNamespace(
        id=gen_id,
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_provider": "openrouter",
        "openrouter_api_key": "test-key",
        "openrouter_model_cheap": "vendor/cheap-model",
        "openrouter_model_strong": "vendor/strong-model",
        "data_dir": tmp_path,
        "llm_stub_mode": False,
        "llm_deny_data_collection": True,
    }
    base.update(overrides)
    return Settings(**base)


def _valid_worker_json() -> str:
    return json.dumps({"worker": "fundamental", "summary": "ok", "observations": ["ratio.roe"], "flags": []})


def test_payload_hash_is_stable_and_order_independent() -> None:
    a = {"ticker": "NVDA", "metrics": {"b": 1, "a": 2}}
    b = {"metrics": {"a": 2, "b": 1}, "ticker": "NVDA"}
    assert payload_hash(a) == payload_hash(b)
    assert payload_hash(a) != payload_hash({**a, "ticker": "MSFT"})


def test_stub_auto_selected_without_api_key() -> None:
    client = LLMClient(Settings(llm_provider="openrouter", openrouter_api_key=None, gemini_api_key=None))
    assert client.stub is True
    assert client.usage_log_path is None
    res = client.complete_json(system_prompt="s", payload={"worker": "risk"}, schema=WorkerAnalysis)
    assert res.meta.stub and res.meta.model == "stub" and res.parsed.worker == "risk"


def test_live_request_shape_privacy_guardrail_and_metadata_logging(tmp_path: Path) -> None:
    fake = FakeClient([_response(_valid_worker_json())])
    client = LLMClient(_settings(tmp_path), stub=False)
    client._client = fake

    res = client.complete_json(
        system_prompt="Interpret only the JSON.",
        payload={"ticker": "NVDA", "metrics": {"ratio.roe": 1.07}, "worker": "fundamental"},
        schema=WorkerAnalysis,
        role="strong",
        temperature=0.0,
    )

    assert not res.meta.stub
    assert res.meta.model == "vendor/strong-model"
    assert res.meta.generation_id == "gen-123"
    assert res.meta.prompt_tokens == 120 and res.meta.completion_tokens == 30
    assert res.meta.cost_usd == pytest.approx(0.00042)
    assert res.meta.prompt_version == "v1" and res.meta.schema == "WorkerAnalysis"
    assert res.meta.attempts == 1
    assert res.meta.payload_hash == payload_hash(
        {"ticker": "NVDA", "metrics": {"ratio.roe": 1.07}, "worker": "fundamental"}
    )
    assert res.parsed.worker == "fundamental"

    (request,) = fake.completions.requests
    assert request["model"] == "vendor/strong-model"
    assert request["temperature"] == 0.0
    assert request["response_format"] == {"type": "json_object"}
    # Privacy guardrail: OpenRouter must not train on / retain the data.
    assert request["extra_body"]["provider"] == {"data_collection": "deny"}
    assert request["extra_body"]["usage"] == {"include": True}
    system_msg, user_msg = request["messages"]
    assert "JSON schema" in system_msg["content"] and "Interpret only the JSON." in system_msg["content"]
    assert json.loads(user_msg["content"])["ticker"] == "NVDA"

    # Usage log appended as JSONL under <data_dir>/logs/llm_calls.jsonl.
    log_file = tmp_path / "logs" / "llm_calls.jsonl"
    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    rec = records[0]
    assert rec["model"] == "vendor/strong-model" and rec["generation_id"] == "gen-123"
    assert rec["cost_usd"] == pytest.approx(0.00042) and rec["prompt_version"] == "v1"
    assert "test-key" not in log_file.read_text(encoding="utf-8")


def test_cheap_role_uses_cheap_model_and_guardrail_can_be_disabled(tmp_path: Path) -> None:
    fake = FakeClient([_response(_valid_worker_json())])
    client = LLMClient(_settings(tmp_path, llm_deny_data_collection=False), stub=False)
    client._client = fake
    client.complete_json(
        system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis, role="cheap"
    )
    request = fake.completions.requests[0]
    assert request["model"] == "vendor/cheap-model"
    assert "provider" not in request["extra_body"]


def test_invalid_json_is_retried_with_feedback_then_succeeds(tmp_path: Path) -> None:
    fake = FakeClient(
        [
            _response("not json at all", gen_id="gen-bad"),
            _response(_valid_worker_json(), gen_id="gen-good"),
        ]
    )
    client = LLMClient(_settings(tmp_path), stub=False)
    client._client = fake
    res = client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)

    assert res.meta.attempts == 2 and res.meta.generation_id == "gen-good"
    assert len(fake.completions.requests) == 2
    second_messages = fake.completions.requests[1]["messages"]
    # The assistant's invalid reply plus a corrective user turn are appended.
    assert second_messages[-2] == {"role": "assistant", "content": "not json at all"}
    assert second_messages[-1]["role"] == "user" and "invalid" in second_messages[-1]["content"]
    # Every API call is logged (failed drafts included, because their tokens/cost were incurred).
    assert len(client.calls) == 2
    assert [c.attempts for c in client.calls] == [1, 2]
    assert [c.generation_id for c in client.calls] == ["gen-bad", "gen-good"]


def test_schema_validation_error_is_retried_and_exhaustion_raises(tmp_path: Path) -> None:
    bad = json.dumps({"summary": "missing required worker field"})
    fake = FakeClient([_response(bad), _response(bad), _response(bad)])
    client = LLMClient(_settings(tmp_path), stub=False)
    client._client = fake
    with pytest.raises(LLMError, match="failed validation after 3 attempt"):
        client.complete_json(
            system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis, max_retries=2
        )
    assert len(fake.completions.requests) == 3


def test_transport_errors_are_retried_then_raised(tmp_path: Path) -> None:
    fake = FakeClient([ConnectionError("boom"), ConnectionError("boom2"), _response(_valid_worker_json())])
    client = LLMClient(_settings(tmp_path), stub=False)
    client._client = fake
    res = client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
    assert res.meta.attempts == 3

    always_bad = FakeClient([RuntimeError("down")])
    client2 = LLMClient(_settings(tmp_path), stub=False)
    client2._client = always_bad
    with pytest.raises(LLMError, match="OpenRouter request failed"):
        client2.complete_json(
            system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis, max_retries=1
        )
    assert len(always_bad.completions.requests) == 2


def test_missing_model_slug_and_missing_key_raise(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    cfg.openrouter_model_strong = ""
    client = LLMClient(cfg, stub=False)
    client._client = FakeClient([_response(_valid_worker_json())])
    with pytest.raises(LLMError, match="no OpenRouter model slug"):
        client.complete_json(
            system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis, role="strong"
        )

    class Dummy(BaseModel):
        x: int = 0

    with pytest.raises(LLMError, match="no canned response"):
        LLMClient(Settings(llm_provider="openrouter", openrouter_api_key=None, gemini_api_key=None)).complete_json(
            system_prompt="s", payload={}, schema=Dummy
        )


def test_cost_falls_back_to_usage_model_extra(tmp_path: Path) -> None:
    resp = _response(_valid_worker_json(), cost=None)
    resp.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, model_extra={"cost": 0.001})
    fake = FakeClient([resp])
    client = LLMClient(_settings(tmp_path), stub=False)
    client._client = fake
    res = client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
    assert res.meta.cost_usd == pytest.approx(0.001)


def test_markdown_fenced_json_is_stripped_and_settings_wired(tmp_path: Path) -> None:
    fenced = f"```json\n{_valid_worker_json()}\n```"
    fake = FakeClient([_response(fenced)])
    client = LLMClient(
        _settings(tmp_path, llm_max_tokens=512, llm_reasoning_effort="medium"),
        stub=False,
    )
    client._client = fake
    res = client.complete_json(system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis)
    assert res.parsed.worker == "fundamental"
    req = fake.completions.requests[0]
    assert req["max_tokens"] == 512
    assert req["reasoning_effort"] == "medium"


def test_google_provider_error_messages(tmp_path: Path) -> None:
    client = LLMClient(
        _settings(
            tmp_path,
            llm_provider="google",
            gemini_api_key="g-key",
            gemini_model_strong="",
        ),
        stub=False,
    )
    client._client = FakeClient([_response(_valid_worker_json())])
    with pytest.raises(LLMError, match="no Google model slug"):
        client.complete_json(
            system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis, role="strong"
        )

    client2 = LLMClient(
        _settings(
            tmp_path,
            llm_provider="google",
            gemini_api_key="g-key",
            gemini_model_cheap="gemini-test",
        ),
        stub=False,
    )
    client2._client = FakeClient([RuntimeError("down")])
    with pytest.raises(LLMError, match="Google request failed"):
        client2.complete_json(
            system_prompt="s", payload={"worker": "fundamental"}, schema=WorkerAnalysis, max_retries=0
        )
