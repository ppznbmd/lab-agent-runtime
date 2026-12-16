"""Phase 5 resilience primitives: retry policies (backoff, jitter, Retry-After) and loop/cycle detection."""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from .tool_layer import ToolErrorCode
from .types import ToolCall


def parse_retry_after(exc: Exception | None) -> float | None:
    """Extract a Retry-After delay in seconds from an HTTPStatusError, if present."""
    if not isinstance(exc, httpx.HTTPStatusError):
        return None
    raw = exc.response.headers.get("retry-after")
    if not raw:
        return None
    raw = raw.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff retry policy with optional jitter and HTTP Retry-After support."""

    max_attempts: int = 3
    initial_delay: float = 0.25
    backoff_factor: float = 2.0
    max_delay: float = 5.0
    jitter_ratio: float = 0.2
    max_retry_after: float = 60.0
    retryable_error_codes: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {ToolErrorCode.TIMEOUT, ToolErrorCode.EXECUTION_ERROR}
        )
    )

    def delay_for(self, attempt: int, *, exc: Exception | None = None) -> float:
        """Return backoff delay in seconds after `attempt` (1-indexed) failed."""
        retry_after = parse_retry_after(exc)
        if retry_after is not None:
            return min(retry_after, self.max_retry_after)

        base = min(
            self.initial_delay * (self.backoff_factor ** max(0, attempt - 1)),
            self.max_delay,
        )
        if base <= 0.0 or self.jitter_ratio <= 0.0:
            return max(0.0, base)
        factor = 1.0 + random.uniform(-self.jitter_ratio, self.jitter_ratio)
        return max(0.0, base * factor)


def is_transient_llm_error(exc: Exception) -> bool:
    """Return True if an LLM call failure is likely transient and safe to retry."""
    if isinstance(exc, (ConnectionError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or 500 <= status < 600
    return False


class LoopDetector:
    """Detects identical tool-call loops and periodic A->B->A->B / A->B->C oscillations.

    Supports optional `warn_at` (nudge the model to change strategy) before
    hard-stopping at `max_identical_calls` or `max_cycle_repeats`.
    """

    def __init__(
        self,
        *,
        max_identical_calls: int = 3,
        warn_at: int | None = None,
        window_size: int = 10,
        max_cycle_repeats: int = 3,
        cycle_warn_at: int | None = 2,
    ):
        if max_identical_calls < 2:
            raise ValueError("max_identical_calls must be at least 2.")
        if warn_at is not None and not (2 <= warn_at < max_identical_calls):
            raise ValueError("warn_at must satisfy 2 <= warn_at < max_identical_calls.")
        if max_cycle_repeats < 2:
            raise ValueError("max_cycle_repeats must be at least 2.")
        self.max_identical_calls = max_identical_calls
        self.warn_at = warn_at
        self.window_size = window_size
        self.max_cycle_repeats = max_cycle_repeats
        self.cycle_warn_at = (
            cycle_warn_at
            if (warn_at is not None and cycle_warn_at is not None and 2 <= cycle_warn_at < max_cycle_repeats)
            else None
        )
        self._recent: deque[str] = deque(maxlen=window_size)
        self._cycle_history: deque[str] = deque(maxlen=max(18, window_size * 2))

    def reset(self) -> None:
        self._recent.clear()
        self._cycle_history.clear()

    def reset_identical(self) -> None:
        """Reset only the identical-call window (e.g. after a WRITE), preserving cycle history."""
        self._recent.clear()

    @staticmethod
    def signature(call: ToolCall) -> str:
        canonical_args = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
        return f"{call.name}:{canonical_args}"

    def _detect_cycle(self) -> tuple[int, int] | None:
        """Return `(period, repeats)` if the tail of `_cycle_history` is a repeating period 2..3 cycle."""
        hist = list(self._cycle_history)
        n = len(hist)
        for period in (2, 3):
            if n < period * 2:
                continue
            pattern = hist[-period:]
            if len(set(pattern)) < 2:
                continue
            repeats = 1
            pos = n - period * 2
            while pos >= 0 and hist[pos : pos + period] == pattern:
                repeats += 1
                pos -= period
            if repeats >= 2:
                return period, repeats
        return None

    def record_and_check(self, call: ToolCall) -> str | None:
        """Record a tool call and return a hard-stop reason if limit is reached."""
        action, msg = self.inspect(call)
        return msg if action == "stop" else None

    def inspect(self, call: ToolCall) -> tuple[str | None, str | None]:
        """Record a tool call and return ('warn' | 'stop' | None, message)."""
        sig = self.signature(call)
        self._recent.append(sig)
        self._cycle_history.append(sig)

        count = sum(1 for item in self._recent if item == sig)
        if count >= self.max_identical_calls:
            return (
                "stop",
                f"Detected repetitive loop: '{call.name}' called {count} times "
                f"with identical arguments within the last {len(self._recent)} tool calls.",
            )

        cycle = self._detect_cycle()
        if cycle is not None:
            period, repeats = cycle
            if repeats >= self.max_cycle_repeats:
                return (
                    "stop",
                    f"Detected oscillating tool loop: a {period}-call cycle repeated "
                    f"{repeats} consecutive times ending with '{call.name}'.",
                )

        if self.warn_at is not None and count == self.warn_at:
            return (
                "warn",
                f"You already called '{call.name}' {count} times with identical arguments. "
                "Do not repeat the same command; change strategy, apply edits, or run a targeted test.",
            )

        if cycle is not None and self.cycle_warn_at is not None:
            period, repeats = cycle
            if repeats == self.cycle_warn_at:
                return (
                    "warn",
                    f"Detected a repeating {period}-call oscillation ({repeats} times) ending with '{call.name}'. "
                    "Break the cycle with a different diagnostic or edit strategy.",
                )

        return None, None
