"""Application configuration (pydantic-settings, loaded from environment / .env)."""

from __future__ import annotations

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
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- OpenRouter / LLM ----
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model_cheap: str = "openrouter/free"
    openrouter_model_strong: str = "openrouter/free"
    llm_provider: str = "google"
    gemini_api_key: str | None = None
    gemini_model_cheap: str = "gemini-3.5-flash-lite"
    gemini_model_strong: str = "gemini-3.5-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_deny_data_collection: bool = True
    llm_stub_mode: bool = False
    llm_timeout_seconds: int = 60
    llm_reasoning_effort: str | None = None
    llm_max_tokens: int | None = None
    debate_enabled: bool = False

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
    def active_llm_provider(self) -> str:
        if self.llm_provider.lower() == "google":
            return "google"
        if self.llm_provider.lower() == "openrouter":
            return "openrouter"
        return "google" if self.gemini_api_key else "openrouter"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def fixtures_dir(self) -> Path:
        return self.data_dir / "fixtures"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
