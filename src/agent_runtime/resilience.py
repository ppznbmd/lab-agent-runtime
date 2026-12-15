"""Phase 5 resilience primitives: retry policies and repetitive loop detection."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field

import httpx

from .tool_layer import ToolErrorCode
from .types import ToolCall


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff retry policy for transient LLM or idempotent tool failures."""

    max_attempts: int = 3
    initial_delay: float = 0.25
    backoff_factor: float = 2.0
    max_delay: float = 5.0
    retryable_error_codes: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {ToolErrorCode.TIMEOUT, ToolErrorCode.EXECUTION_ERROR}
        )
    )

    def delay_for(self, attempt: int) -> float:
        """Return backoff delay in seconds after `attempt` (1-indexed) failed."""
        delay = self.initial_delay * (self.backoff_factor ** max(0, attempt - 1))
        return min(delay, self.max_delay)


def is_transient_llm_error(exc: Exception) -> bool:
    """Return True if an LLM call failure is likely transient and safe to retry."""
    if isinstance(exc, (ConnectionError, TimeoutError, httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or 500 <= status < 600
    return False


class LoopDetector:
    """Detects when the model gets stuck repeating identical tool calls."""

    def __init__(self, *, max_identical_calls: int = 3, window_size: int = 10):
        if max_identical_calls < 2:
            raise ValueError("max_identical_calls must be at least 2.")
        self.max_identical_calls = max_identical_calls
        self.window_size = window_size
        self._recent: deque[str] = deque(maxlen=window_size)

    def reset(self) -> None:
        self._recent.clear()

    @staticmethod
    def signature(call: ToolCall) -> str:
        canonical_args = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)
        return f"{call.name}:{canonical_args}"

    def record_and_check(self, call: ToolCall) -> str | None:
        """Record a tool call and return a reason string if a loop is detected."""
        sig = self.signature(call)
        self._recent.append(sig)
        count = sum(1 for item in self._recent if item == sig)
        if count >= self.max_identical_calls:
            return (
                f"Detected repetitive loop: '{call.name}' called {count} times "
                f"with identical arguments within the last {len(self._recent)} tool calls."
            )
        return None
