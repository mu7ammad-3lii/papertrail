"""Application configuration (pydantic-settings, loaded from environment / .env)."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed POC watchlist (cross-sector, all 10-K/10-Q filers).
DEFAULT_WATCHLIST: tuple[str, ...] = (
    "NVDA",
    "MSFT",
    "AAPL",
    "GOOGL",
    "AMZN",
    "JPM",
    "XOM",
    "JNJ",
    "WMT",
    "CAT",
)

BENCHMARK_TICKER = "SPY"
TRADING_DAYS_PER_YEAR = 252


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.environ.get("COPILOT_ENV_FILE", ".env").strip() or None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- OpenRouter / LLM ----
    openrouter_api_key: str | None = None
    #: Optional extra OpenRouter keys (comma/whitespace separated), rotated per request.
    openrouter_api_keys: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model_cheap: str = "openrouter/free"
    openrouter_model_strong: str = "openrouter/free"
    llm_provider: str = "google"
    gemini_api_key: str | None = None
    #: Optional extra Gemini keys (comma/whitespace separated), rotated per request.
    #: Each key gets its own client-side throttle window; a 429 cools that key down.
    gemini_api_keys: str | None = None
    gemini_model_cheap: str = "gemini-3.5-flash-lite"
    gemini_model_strong: str = "gemini-3.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_deny_data_collection: bool = True
    llm_stub_mode: bool = False
    llm_timeout_seconds: int = 60
    llm_reasoning_effort: str | None = None
    llm_max_tokens: int | None = None
    debate_enabled: bool = False

    # ---- LLM throttling (per API key; 0 disables a dimension) ----
    # Defaults leave headroom under the Gemini free tier (15 RPM / 250K TPM / 500 RPD).
    llm_rpm_limit: int = 14
    llm_tpm_limit: int = 240_000
    llm_rpd_limit: int = 495
    #: How many HTTP 429 responses one call may ride through (rotating keys / waiting).
    llm_rate_limit_retries: int = 8
    #: Longest client-side throttle wait for an RPM/TPM slot before failing the call.
    llm_max_wait_seconds: float = 90.0

    # ---- SEC EDGAR ----
    sec_user_agent: str = "dual-market-copilot research contact@example.com"

    # ---- Storage ----
    data_dir: Path = Path("data")
    db_path: Path = Path("data/copilot.sqlite")

    # ---- Risk sizing defaults ----
    account_equity: float = 100_000.0
    risk_per_trade: float = 0.01
    max_position_pct: float = 0.10

    @field_validator("openrouter_model_cheap", "openrouter_model_strong", mode="before")
    @classmethod
    def default_free_model(cls, value: str | None) -> str:
        """Use OpenRouter's maintained free router when a model is left blank."""
        return value.strip() if value and value.strip() else "openrouter/free"

    @property
    def gemini_key_pool(self) -> list[str]:
        """All configured Gemini keys, deduplicated, primary key first."""
        keys = [self.gemini_api_key or "", *_split_keys(self.gemini_api_keys)]
        return list(dict.fromkeys(k.strip() for k in keys if k and k.strip()))

    @property
    def openrouter_key_pool(self) -> list[str]:
        """All configured OpenRouter keys, deduplicated, primary key first."""
        keys = [self.openrouter_api_key or "", *_split_keys(self.openrouter_api_keys)]
        return list(dict.fromkeys(k.strip() for k in keys if k and k.strip()))

    @property
    def active_llm_keys(self) -> list[str]:
        return self.gemini_key_pool if self.active_llm_provider == "google" else self.openrouter_key_pool

    @property
    def has_llm_key(self) -> bool:
        return bool(self.active_llm_keys)

    @property
    def active_llm_provider(self) -> str:
        if self.llm_provider.lower() == "google":
            return "google"
        if self.llm_provider.lower() == "openrouter":
            return "openrouter"
        return "google" if self.gemini_key_pool else "openrouter"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def fixtures_dir(self) -> Path:
        return self.data_dir / "fixtures"


def _split_keys(raw: str | None) -> list[str]:
    """Split a comma/whitespace-separated key list."""
    return [part for part in re.split(r"[\s,;]+", raw or "") if part]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
