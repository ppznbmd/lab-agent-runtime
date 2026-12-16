"""Lifecycle hooks and tool-approval middleware for AgentRuntime."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .context import ContextCompactionStats
from .types import Message, ModelResponse, ToolCall, ToolResult

BeforeLLMHook = Callable[[int, list[Message]], Awaitable[list[Message] | None] | list[Message] | None]
AfterLLMHook = Callable[[int, ModelResponse], Awaitable[None] | None]
BeforeToolHook = Callable[[int, ToolCall], Awaitable[ToolCall | str | None] | ToolCall | str | None]
AfterToolHook = Callable[[int, ToolCall, ToolResult], Awaitable[ToolResult | None] | ToolResult | None]
OnCompactionHook = Callable[[int, ContextCompactionStats], Awaitable[None] | None]


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


@dataclass
class RuntimeHooks:
    """Optional lifecycle callbacks for intercepting LLM calls, tool approvals, and compaction.

    All hooks may be either synchronous or asynchronous callables:
    - `before_llm(step, messages)`: return a replacement message list or `None` to keep as-is.
    - `after_llm(step, response)`: observe the model response after each step.
    - `before_tool(step, call)`: return `None` to allow, a `ToolCall` to rewrite arguments,
      or a non-empty `str` reason to deny execution (enabling interactive `confirm`/`ask` flows).
    - `after_tool(step, call, result)`: return a replacement `ToolResult` (e.g. redaction) or `None`.
    - `on_compaction(step, stats)`: observe context compaction events.
    """

    before_llm: BeforeLLMHook | None = None
    after_llm: AfterLLMHook | None = None
    before_tool: BeforeToolHook | None = None
    after_tool: AfterToolHook | None = None
    on_compaction: OnCompactionHook | None = None

    async def run_before_llm(self, step: int, messages: list[Message]) -> list[Message]:
        if self.before_llm is None:
            return messages
        updated = await _maybe_await(self.before_llm(step, messages))
        return updated if updated is not None else messages

    async def run_after_llm(self, step: int, response: ModelResponse) -> None:
        if self.after_llm is not None:
            await _maybe_await(self.after_llm(step, response))

    async def run_before_tool(self, step: int, call: ToolCall) -> tuple[ToolCall, str | None]:
        """Return `(effective_call, denial_reason)`."""
        if self.before_tool is None:
            return call, None
        decision = await _maybe_await(self.before_tool(step, call))
        if decision is None:
            return call, None
        if isinstance(decision, ToolCall):
            return decision, None
        if isinstance(decision, str):
            return call, decision
        raise TypeError(
            f"before_tool hook must return None, ToolCall, or str denial reason; got {type(decision).__name__}"
        )

    async def run_after_tool(
        self, step: int, call: ToolCall, result: ToolResult
    ) -> ToolResult:
        if self.after_tool is None:
            return result
        updated = await _maybe_await(self.after_tool(step, call, result))
        return updated if updated is not None else result

    async def run_on_compaction(self, step: int, stats: ContextCompactionStats) -> None:
        if self.on_compaction is not None:
            await _maybe_await(self.on_compaction(step, stats))
