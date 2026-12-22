"""Client-side rate limiting and API-key rotation for the LLM client.

Each API key gets its own sliding-window counters for requests/minute,
input-tokens/minute and requests/day (reset at midnight America/Los_Angeles,
matching Gemini's quota reset). Keys are picked least-recently-used so
concurrent workers spread across the pool. A key that returns HTTP 429 is put
on cooldown (or marked exhausted for the day when the provider reports a daily
quota) and the request is retried on the next available key.

This module is deterministic and network-free; tests drive it with a fake
clock. Limits of ``0`` disable that dimension.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any

try:  # pragma: no branch - tzdata is present on Ubuntu/WSL
    from zoneinfo import ZoneInfo

    _PACIFIC: Any = ZoneInfo("America/Los_Angeles")
except Exception:  # noqa: BLE001 - minimal environment without tz database
    _PACIFIC = None

WINDOW_SECONDS = 60.0
DEFAULT_429_COOLDOWN_SECONDS = 20.0


class KeyPoolError(RuntimeError):
    """Raised when no API key can serve a request within the allowed wait."""


def pacific_date(now_utc: datetime) -> date:
    """Calendar date in America/Los_Angeles (Gemini daily quotas reset at midnight PT)."""
    if _PACIFIC is not None:
        return now_utc.astimezone(_PACIFIC).date()
    return (now_utc - timedelta(hours=8)).date()


@dataclass
class _KeyState:
    index: int
    requests: deque[float] = field(default_factory=deque)
    #: ``(monotonic_timestamp, token_delta)`` events in the last 60 seconds.
    tokens: deque[tuple[float, int]] = field(default_factory=deque)
    day: date = field(default_factory=lambda: date(1970, 1, 1))
    day_requests: int = 0
    exhausted_day: date | None = None
    cooldown_until: float = 0.0
    last_used: float = float("-inf")


class KeyPool:
    """Thread-safe per-key rate limiter + least-recently-used key selector."""

    def __init__(
        self,
        keys: Sequence[str],
        *,
        rpm_limit: int = 0,
        tpm_limit: int = 0,
        rpd_limit: int = 0,
        max_wait_seconds: float = 90.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        utc_now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        cleaned = tuple(dict.fromkeys(k.strip() for k in keys if k and k.strip()))
        if not cleaned:
            raise ValueError("KeyPool requires at least one API key")
        self._keys = cleaned
        self.rpm_limit = max(0, int(rpm_limit))
        self.tpm_limit = max(0, int(tpm_limit))
        self.rpd_limit = max(0, int(rpd_limit))
        self.max_wait_seconds = max(0.0, float(max_wait_seconds))
        self._clock = clock
        self._sleep = sleep
        self._utc_now = utc_now
        self._lock = threading.Lock()
        self._states = [_KeyState(index=i) for i in range(len(self._keys))]

    def __len__(self) -> int:
        return len(self._states)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _roll_day(state: _KeyState, today: date) -> None:
        if state.day != today:
            state.day = today
            state.day_requests = 0

    @staticmethod
    def _prune(state: _KeyState, now: float) -> None:
        while state.requests and now - state.requests[0] >= WINDOW_SECONDS:
            state.requests.popleft()
        while state.tokens and now - state.tokens[0][0] >= WINDOW_SECONDS:
            state.tokens.popleft()

    def _wait_for(self, state: _KeyState, now: float, estimated_tokens: int) -> float:
        """Seconds until ``state`` may serve a request of ``estimated_tokens`` (0 = now)."""
        self._prune(state, now)
        wait = max(0.0, state.cooldown_until - now)
        if self.rpm_limit and len(state.requests) >= self.rpm_limit:
            oldest_needed = state.requests[len(state.requests) - self.rpm_limit]
            wait = max(wait, oldest_needed + WINDOW_SECONDS - now)
        if self.tpm_limit:
            used = sum(tok for _, tok in state.tokens)
            if used + estimated_tokens > self.tpm_limit:
                for ts, tok in state.tokens:
                    used -= tok
                    if used + estimated_tokens <= self.tpm_limit:
                        wait = max(wait, ts + WINDOW_SECONDS - now)
                        break
                # If one request alone exceeds the TPM limit, allow it rather than
                # spinning forever (the provider decides; typically it just accepts it).
        return max(0.0, wait)

    # ------------------------------------------------------------------ #
    def acquire(self, estimated_tokens: int = 0) -> int:
        """Reserve a request slot on the best key and return its index.

        Sleeps (at most ``max_wait_seconds``) when the next slot is a short
        RPM/TPM/cooldown wait. Raises :class:`KeyPoolError` when all keys are
        out of daily quota or the wait would exceed ``max_wait_seconds``.
        """
        estimated_tokens = max(0, int(estimated_tokens))
        started = self._clock()
        while True:
            now = self._clock()
            today = pacific_date(self._utc_now())
            with self._lock:
                ready: list[_KeyState] = []
                waits: list[float] = []
                for state in self._states:
                    self._roll_day(state, today)
                    if state.exhausted_day == today:
                        continue
                    if self.rpd_limit and state.day_requests >= self.rpd_limit:
                        continue
                    wait = self._wait_for(state, now, estimated_tokens)
                    if wait <= 0.0:
                        ready.append(state)
                    else:
                        waits.append(wait)
                if ready:
                    chosen = min(ready, key=lambda s: (s.last_used, s.index))
                    chosen.requests.append(now)
                    if self.tpm_limit:
                        chosen.tokens.append((now, estimated_tokens))
                    chosen.day_requests += 1
                    chosen.last_used = now
                    return chosen.index
                if not waits:
                    raise KeyPoolError(
                        f"all {len(self._states)} API key(s) reached the daily request limit "
                        f"({self.rpd_limit or 'provider'} requests/day); quota resets at midnight Pacific"
                    )
                next_wait = min(waits)
                if now + next_wait > started + self.max_wait_seconds:
                    raise KeyPoolError(
                        f"LLM throttle: next slot is {next_wait:.1f}s away, beyond the "
                        f"{self.max_wait_seconds:.0f}s max wait (all usable keys cooling or at RPM/TPM cap)"
                    )
            self._sleep(next_wait + 0.01)

    # ------------------------------------------------------------------ #
    def reconcile(self, key_index: int, estimated_tokens: int, actual_tokens: int | None) -> None:
        """Replace the token estimate recorded at acquire time with actual usage."""
        if actual_tokens is None or not self.tpm_limit:
            return
        delta = int(actual_tokens) - int(estimated_tokens)
        if delta == 0:
            return
        with self._lock:
            self._states[key_index].tokens.append((self._clock(), delta))

    def mark_cooldown(self, key_index: int, seconds: float) -> None:
        """Take a key out of rotation for ``seconds`` (e.g. after a 429 with Retry-After)."""
        seconds = max(0.0, float(seconds))
        if seconds <= 0.0:
            return
        with self._lock:
            state = self._states[key_index]
            state.cooldown_until = max(state.cooldown_until, self._clock() + seconds)

    def mark_daily_exhausted(self, key_index: int) -> None:
        """Exclude a key until the next Pacific day (provider reported a daily quota)."""
        with self._lock:
            self._states[key_index].exhausted_day = pacific_date(self._utc_now())

    def snapshot(self) -> list[dict[str, Any]]:
        """Per-key counters for diagnostics/tests (never includes key material)."""
        now = self._clock()
        today = pacific_date(self._utc_now())
        with self._lock:
            out: list[dict[str, Any]] = []
            for state in self._states:
                self._roll_day(state, today)
                self._prune(state, now)
                out.append(
                    {
                        "index": state.index,
                        "day_requests": state.day_requests,
                        "rpm_used": len(state.requests),
                        "tpm_used": sum(tok for _, tok in state.tokens),
                        "cooldown_remaining": max(0.0, state.cooldown_until - now),
                        "exhausted_today": state.exhausted_day == today,
                    }
                )
            return out


# --------------------------------------------------------------------------- #
# 429 detection / metadata helpers
# --------------------------------------------------------------------------- #
def is_rate_limit_error(exc: BaseException) -> bool:
    """True when an exception looks like an HTTP 429 / rate-limit / quota response."""
    if getattr(exc, "status_code", None) == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    if "ratelimit" in type(exc).__name__.lower() or "toomanyrequests" in type(exc).__name__.lower():
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("429", "resource_exhausted", "rate limit", "rate-limit", "too many requests")
    )


def _retry_after_header(response: Any) -> float | None:
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, float(str(raw).strip()))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(str(raw))
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        return max(0.0, (when - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


def rate_limit_details(exc: BaseException) -> tuple[float | None, bool]:
    """Extract ``(retry_after_seconds_or_None, is_daily_quota)`` from a 429 error."""
    response = getattr(exc, "response", None)
    retry_after = _retry_after_header(response)
    body = ""
    if response is not None:
        try:
            body = str(getattr(response, "text", "") or "")
        except Exception:  # noqa: BLE001 - best-effort error parsing
            body = ""
    text = f"{exc} {body}"
    if retry_after is None:
        match = re.search(r'"retryDelay"\s*:\s*"?([0-9.]+)s"?', text)
        if match is None:
            match = re.search(r"retry[- ]after[^0-9]{0,8}([0-9.]+)", text, re.IGNORECASE)
        if match is not None:
            try:
                retry_after = max(0.0, float(match.group(1)))
            except ValueError:
                retry_after = None
    daily = bool(re.search(r"per\s*day|perday|daily|requestsperday", text, re.IGNORECASE))
    return retry_after, daily


__all__ = [
    "DEFAULT_429_COOLDOWN_SECONDS",
    "KeyPool",
    "KeyPoolError",
    "WINDOW_SECONDS",
    "is_rate_limit_error",
    "pacific_date",
    "rate_limit_details",
]
