"""Client-side rate limiting, API-key rotation and shared budget state.

Each API key gets its own sliding-window counters for requests/minute,
input-tokens/minute and requests/day (reset at midnight America/Los_Angeles,
matching Gemini's quota reset). Keys are picked least-recently-used so
concurrent workers and repeated UI actions spread across the pool
automatically. A key that returns HTTP 429 is put on cooldown (or marked
exhausted for the day when the provider reports a daily quota) and the request
is retried on the next available key.

When ``state_path`` is given, counters/cooldowns are persisted atomically under
a process-shared file lock, so the HUD, Streamlit, CLI batches and scheduled
jobs all draw from and display the same budget. Only key fingerprints and
masked suffixes are stored; raw API keys never touch the state file.

Limits of ``0`` disable that dimension.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

try:  # pragma: no branch - tzdata is present on Ubuntu/WSL
    from zoneinfo import ZoneInfo

    _PACIFIC: Any = ZoneInfo("America/Los_Angeles")
except Exception:  # noqa: BLE001 - minimal environment without tz database
    _PACIFIC = None

WINDOW_SECONDS = 60.0
DEFAULT_429_COOLDOWN_SECONDS = 20.0
STATE_VERSION = 1


class KeyPoolError(RuntimeError):
    """Raised when no API key can serve a request within the allowed wait."""


def pacific_date(now_utc: datetime) -> date:
    """Calendar date in America/Los_Angeles (Gemini daily quotas reset at midnight PT)."""
    if _PACIFIC is not None:
        return now_utc.astimezone(_PACIFIC).date()
    return (now_utc - timedelta(hours=8)).date()


def key_fingerprint(key: str) -> str:
    """Stable non-reversible identifier for a key (safe to persist/display)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def mask_key(key: str) -> str:
    """Masked key suffix for the UI (never reveals enough to use the key)."""
    tail = key[-4:] if len(key) >= 4 else key[-2:]
    return f"…{tail}"


def _as_aware_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _iso_or_none(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, tz=UTC).isoformat()


@dataclass
class _KeyState:
    index: int
    fingerprint: str
    mask: str
    requests: deque[float] = field(default_factory=deque)
    #: ``(epoch_seconds, token_delta)`` events in the last 60 seconds.
    tokens: deque[tuple[float, int]] = field(default_factory=deque)
    day: date = field(default_factory=lambda: date(1970, 1, 1))
    day_requests: int = 0
    exhausted_day: date | None = None
    cooldown_until: float = 0.0
    last_used: float | None = None


@contextmanager
def _file_lock(lock_path: Path) -> Iterator[None]:
    """Cross-process advisory lock (POSIX ``flock``; falls back to no-op)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as handle:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX fallback
            yield
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class KeyPool:
    """Thread/process-safe per-key rate limiter + least-recently-used selector."""

    def __init__(
        self,
        keys: Sequence[str],
        *,
        rpm_limit: int = 0,
        tpm_limit: int = 0,
        rpd_limit: int = 0,
        max_wait_seconds: float = 90.0,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        utc_now: Callable[[], datetime] = lambda: datetime.now(UTC),
        state_path: Path | str | None = None,
        provider: str = "google",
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
        self.provider = provider
        self._state_path: Path | None = Path(state_path) if state_path is not None else None
        self._lock = threading.RLock()
        self._active_index: int | None = None
        self._states: list[_KeyState] = [self._fresh_state(i) for i in range(len(cleaned))]

    def __len__(self) -> int:
        return len(self._states)

    @property
    def masks(self) -> list[str]:
        return [state.mask for state in self._states]

    @property
    def state_path(self) -> Path | None:
        return self._state_path

    @property
    def active_index(self) -> int | None:
        return self._active_index

    # ------------------------------------------------------------------ #
    # Time / state helpers
    # ------------------------------------------------------------------ #
    def _now_utc(self) -> datetime:
        return _as_aware_utc(self._utc_now())

    def _now(self) -> float:
        return self._now_utc().timestamp()

    def _fresh_state(self, index: int) -> _KeyState:
        key = self._keys[index]
        return _KeyState(index=index, fingerprint=key_fingerprint(key), mask=mask_key(key))

    def _reset_states(self) -> None:
        self._states = [self._fresh_state(i) for i in range(len(self._keys))]
        self._active_index = None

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

    def _choose_ready(self, states: Sequence[_KeyState]) -> _KeyState:
        """Least-recently-used ready key (never-used keys first, then index)."""
        return min(
            states,
            key=lambda s: (s.last_used is not None, s.last_used or 0.0, s.index),
        )

    def _select_next_index(self, now: float, today: date, estimated_tokens: int = 1) -> int | None:
        ready: list[_KeyState] = []
        for state in self._states:
            self._roll_day(state, today)
            self._prune(state, now)
            if state.exhausted_day == today:
                continue
            if self.rpd_limit and state.day_requests >= self.rpd_limit:
                continue
            if self._wait_for(state, now, estimated_tokens) <= 0.0:
                ready.append(state)
        return self._choose_ready(ready).index if ready else None

    # ------------------------------------------------------------------ #
    # Persistence (atomic JSON + advisory lock; no raw keys)
    # ------------------------------------------------------------------ #
    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock:
            if self._state_path is None:
                yield
                return
            lock_path = self._state_path.with_name(self._state_path.name + ".lock")
            with _file_lock(lock_path):
                self._load_persisted()
                yield

    def _load_persisted(self) -> None:
        self._reset_states()
        path = self._state_path
        if path is None or not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        if raw.get("provider") not in (None, self.provider):
            return
        entries = raw.get("keys")
        if isinstance(entries, list):
            for state in self._states:
                if state.index >= len(entries):
                    continue
                entry = entries[state.index]
                if not isinstance(entry, dict) or entry.get("fingerprint") != state.fingerprint:
                    continue
                try:
                    state.mask = str(entry.get("mask") or state.mask)
                    state.requests = deque(
                        float(item)
                        for item in entry.get("requests", [])
                        if isinstance(item, (int, float)) and not isinstance(item, bool)
                    )
                    state.tokens = deque(
                        (float(item[0]), int(item[1]))
                        for item in entry.get("tokens", [])
                        if isinstance(item, (list, tuple))
                        and len(item) == 2
                        and isinstance(item[0], (int, float))
                    )
                    if isinstance(entry.get("day"), str):
                        state.day = date.fromisoformat(entry["day"])
                    state.day_requests = max(0, int(entry.get("day_requests") or 0))
                    exhausted = entry.get("exhausted_day")
                    state.exhausted_day = (
                        date.fromisoformat(exhausted) if isinstance(exhausted, str) else None
                    )
                    state.cooldown_until = float(entry.get("cooldown_until") or 0.0)
                    last_used = entry.get("last_used")
                    state.last_used = (
                        float(last_used)
                        if isinstance(last_used, (int, float)) and not isinstance(last_used, bool)
                        else None
                    )
                except (TypeError, ValueError):
                    self._states[state.index] = self._fresh_state(state.index)
        active = raw.get("active_index")
        if isinstance(active, int) and not isinstance(active, bool) and 0 <= active < len(self._states):
            self._active_index = active

    def _save_persisted(self) -> None:
        path = self._state_path
        if path is None:
            return
        payload = {
            "version": STATE_VERSION,
            "provider": self.provider,
            "updated_at": self._now_utc().isoformat(),
            "active_index": self._active_index,
            "keys": [
                {
                    "index": state.index,
                    "fingerprint": state.fingerprint,
                    "mask": state.mask,
                    "day": state.day.isoformat(),
                    "day_requests": state.day_requests,
                    "requests": [round(ts, 3) for ts in state.requests],
                    "tokens": [[round(ts, 3), int(tok)] for ts, tok in state.tokens],
                    "exhausted_day": state.exhausted_day.isoformat() if state.exhausted_day else None,
                    "cooldown_until": round(state.cooldown_until, 3),
                    "last_used": round(state.last_used, 3) if state.last_used is not None else None,
                }
                for state in self._states
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)

    def bootstrap_from_records(self, records: Sequence[tuple[float, int, int]]) -> bool:
        """One-time seed from usage log records ``(epoch_seconds, key_index, prompt_tokens)``.

        Only applies when persistence is enabled and no state file exists yet, so
        today's earlier calls (e.g. before a restart) still count in the budget.
        Returns True when the state file was seeded.
        """
        if self._state_path is None:
            return False
        now = self._now()
        today = pacific_date(self._now_utc())
        with self._locked():
            if self._state_path.exists() or not records:
                return False
            self._reset_states()
            for epoch, key_index, prompt_tokens in sorted(records, key=lambda r: r[0]):
                if not 0 <= key_index < len(self._states):
                    key_index = 0
                if pacific_date(datetime.fromtimestamp(epoch, tz=UTC)) != today:
                    continue
                state = self._states[key_index]
                self._roll_day(state, today)
                state.day_requests += 1
                state.last_used = max(state.last_used or epoch, epoch)
                if 0.0 <= now - epoch < WINDOW_SECONDS:
                    state.requests.append(epoch)
                    if self.tpm_limit and prompt_tokens > 0:
                        state.tokens.append((epoch, int(prompt_tokens)))
            used = [s for s in self._states if s.last_used is not None]
            if used:
                self._active_index = max(used, key=lambda s: s.last_used or 0.0).index
            self._save_persisted()
            return True

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def acquire(self, estimated_tokens: int = 0) -> int:
        """Reserve a request slot on the best key and return its index.

        Sleeps (at most ``max_wait_seconds``) when the next slot is a short
        RPM/TPM/cooldown wait. Raises :class:`KeyPoolError` when all keys are
        out of daily quota or the wait would exceed ``max_wait_seconds``.
        """
        estimated_tokens = max(0, int(estimated_tokens))
        started = self._now()
        while True:
            now = self._now()
            today = pacific_date(self._now_utc())
            with self._locked():
                ready: list[_KeyState] = []
                waits: list[float] = []
                for state in self._states:
                    self._roll_day(state, today)
                    self._prune(state, now)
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
                    chosen = self._choose_ready(ready)
                    chosen.requests.append(now)
                    if self.tpm_limit:
                        chosen.tokens.append((now, estimated_tokens))
                    chosen.day_requests += 1
                    chosen.last_used = now
                    self._active_index = chosen.index
                    self._save_persisted()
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

    def reconcile(self, key_index: int, estimated_tokens: int, actual_tokens: int | None) -> None:
        """Replace the token estimate recorded at acquire time with actual usage."""
        if actual_tokens is None or not self.tpm_limit:
            return
        delta = int(actual_tokens) - int(estimated_tokens)
        if delta == 0:
            return
        now = self._now()
        today = pacific_date(self._now_utc())
        with self._locked():
            state = self._states[key_index]
            self._roll_day(state, today)
            self._prune(state, now)
            state.tokens.append((now, delta))
            self._save_persisted()

    def mark_cooldown(self, key_index: int, seconds: float) -> None:
        """Take a key out of rotation for ``seconds`` (e.g. after a 429 with Retry-After)."""
        seconds = max(0.0, float(seconds))
        if seconds <= 0.0:
            return
        now = self._now()
        today = pacific_date(self._now_utc())
        with self._locked():
            state = self._states[key_index]
            self._roll_day(state, today)
            state.cooldown_until = max(state.cooldown_until, now + seconds)
            self._save_persisted()

    def mark_daily_exhausted(self, key_index: int) -> None:
        """Exclude a key until the next Pacific day (provider reported a daily quota)."""
        today = pacific_date(self._now_utc())
        with self._locked():
            self._states[key_index].exhausted_day = today
            self._save_persisted()

    def snapshot(self) -> list[dict[str, Any]]:
        """Per-key counters for diagnostics/tests (never includes key material)."""
        now = self._now()
        today = pacific_date(self._now_utc())
        with self._locked():
            out: list[dict[str, Any]] = []
            for state in self._states:
                self._roll_day(state, today)
                self._prune(state, now)
                out.append(
                    {
                        "index": state.index,
                        "mask": state.mask,
                        "day_requests": state.day_requests,
                        "rpm_used": len(state.requests),
                        "tpm_used": sum(tok for _, tok in state.tokens),
                        "cooldown_remaining": round(max(0.0, state.cooldown_until - now), 3),
                        "exhausted_today": state.exhausted_day == today,
                        "last_used": _iso_or_none(state.last_used),
                    }
                )
            return out

    def budget_status(self, estimated_tokens: int = 1) -> dict[str, Any]:
        """JSON-ready pool/key budget state for the HUD and Streamlit indicators."""
        now = self._now()
        today = pacific_date(self._now_utc())
        with self._locked():
            next_index = self._select_next_index(now, today, max(1, int(estimated_tokens)))
            active_index = self._active_index
            if active_index is None or not 0 <= active_index < len(self._states):
                active_index = next_index if next_index is not None else 0

            per_key: list[dict[str, Any]] = []
            rpm_used_total = 0
            tpm_used_total = 0
            rpd_used_total = 0
            for state in self._states:
                self._roll_day(state, today)
                self._prune(state, now)
                rpm_used = len(state.requests)
                tpm_used = sum(tok for _, tok in state.tokens)
                rpd_used = state.day_requests
                rpm_used_total += rpm_used
                tpm_used_total += tpm_used
                rpd_used_total += rpd_used
                rpm_remaining = max(0, self.rpm_limit - rpm_used) if self.rpm_limit else None
                tpm_remaining = max(0, self.tpm_limit - tpm_used) if self.tpm_limit else None
                rpd_remaining = max(0, self.rpd_limit - rpd_used) if self.rpd_limit else None
                cooldown_remaining = max(0.0, state.cooldown_until - now)
                exhausted_today = state.exhausted_day == today or (
                    self.rpd_limit > 0 and rpd_used >= self.rpd_limit
                )
                if exhausted_today:
                    status = "exhausted"
                elif cooldown_remaining > 0.0:
                    status = "cooling"
                elif (rpm_remaining is not None and rpm_remaining <= 0) or (
                    tpm_remaining is not None and tpm_remaining <= 0
                ):
                    status = "capped"
                else:
                    status = "ready"
                per_key.append(
                    {
                        "index": state.index,
                        "number": state.index + 1,
                        "mask": state.mask,
                        "fingerprint": state.fingerprint,
                        "active": state.index == active_index,
                        "status": status,
                        "ready": status == "ready",
                        "rpm_used": rpm_used,
                        "rpm_limit": self.rpm_limit or None,
                        "rpm_remaining": rpm_remaining,
                        "tpm_used": tpm_used,
                        "tpm_limit": self.tpm_limit or None,
                        "tpm_remaining": tpm_remaining,
                        "rpd_used": rpd_used,
                        "rpd_limit": self.rpd_limit or None,
                        "rpd_remaining": rpd_remaining,
                        "cooldown_remaining": round(cooldown_remaining, 1),
                        "exhausted_today": exhausted_today,
                        "last_used": _iso_or_none(state.last_used),
                    }
                )

            n = len(self._states)

            def _dim(used: int, limit: int) -> dict[str, int | None]:
                total = limit * n if limit else None
                return {
                    "used": used,
                    "limit": total,
                    "remaining": max(0, total - used) if total is not None else None,
                }

            def _key_ref(idx: int | None) -> dict[str, Any] | None:
                if idx is None or not 0 <= idx < len(per_key):
                    return None
                item = per_key[idx]
                return {
                    "index": item["index"],
                    "number": item["number"],
                    "mask": item["mask"],
                    "label": f"KEY {item['number']}/{n} · {item['mask']}",
                    "status": item["status"],
                }

            return {
                "provider": self.provider,
                "pool_size": n,
                "active_key": _key_ref(active_index),
                "next_key": _key_ref(next_index),
                "keys": per_key,
                "totals": {
                    "rpm": _dim(rpm_used_total, self.rpm_limit),
                    "tpm": _dim(tpm_used_total, self.tpm_limit),
                    "rpd": _dim(rpd_used_total, self.rpd_limit),
                },
                "shared_state": self._state_path is not None,
            }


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
    "STATE_VERSION",
    "KeyPool",
    "KeyPoolError",
    "WINDOW_SECONDS",
    "is_rate_limit_error",
    "key_fingerprint",
    "mask_key",
    "pacific_date",
    "rate_limit_details",
]
