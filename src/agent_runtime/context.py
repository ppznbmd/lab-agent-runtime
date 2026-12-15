"""Phase 6 context management: token budgets, tool-output pruning, summarization, and selective retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .state import StateStore
from .tool_layer import ToolDefinition, ToolPermission, ToolRegistry
from .types import Message, ToolResult

SummarizerFn = Callable[[Sequence[Message]], Awaitable[str]]


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimate (~4 chars/token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_message_tokens(msg: Message) -> int:
    tokens = 4 + estimate_tokens(msg.content)
    for tc in msg.tool_calls:
        tokens += 8 + estimate_tokens(tc.name) + estimate_tokens(
            tc.raw_arguments or json.dumps(tc.arguments, ensure_ascii=False)
        )
    for tr in msg.tool_results:
        tokens += 6 + estimate_tokens(tr.name) + estimate_tokens(tr.output)
    return tokens


def estimate_messages_tokens(messages: Sequence[Message]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


@dataclass(frozen=True)
class ContextBudget:
    max_tokens: int = 16_000
    keep_recent_messages: int = 6
    prune_tool_output_chars: int = 300
    pin_initial_user: bool = True
    summarize_dropped: bool = True


@dataclass(frozen=True)
class ContextCompactionStats:
    original_messages: int
    resulting_messages: int
    original_tokens: int
    resulting_tokens: int
    pruned_tool_outputs: int
    summarized_messages: int
    used_llm_summary: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_messages": self.original_messages,
            "resulting_messages": self.resulting_messages,
            "original_tokens": self.original_tokens,
            "resulting_tokens": self.resulting_tokens,
            "pruned_tool_outputs": self.pruned_tool_outputs,
            "summarized_messages": self.summarized_messages,
            "used_llm_summary": self.used_llm_summary,
        }


def _extractive_summary(dropped: Sequence[Message]) -> str:
    """Deterministic fallback summary preserving tool actions, errors, and assistant notes."""
    lines = [
        f"[Compacted execution history: {len(dropped)} earlier messages summarized]",
        "Use `history_search` or `history_get_tool_result` if you need exact earlier tool output.",
    ]
    for msg in dropped:
        if msg.role == "assistant":
            if msg.tool_calls:
                calls = ", ".join(f"{tc.name}(id={tc.id})" for tc in msg.tool_calls)
                lines.append(f"- Assistant called: {calls}")
            if msg.content:
                snippet = msg.content.strip().replace("\n", " ")[:180]
                lines.append(f"- Assistant note: {snippet}")
        elif msg.role == "tool":
            for tr in msg.tool_results:
                status = f"ERR:{tr.error_code}" if tr.is_error else "ok"
                preview = tr.output.strip().replace("\n", " ")[:120]
                lines.append(f"- Tool {tr.name} [{tr.call_id}] -> {status}: {preview}")
        elif msg.role == "user" and msg.content:
            snippet = msg.content.strip().replace("\n", " ")[:180]
            lines.append(f"- User: {snippet}")
    return "\n".join(lines)


class ContextManager:
    """Keeps prompt messages within a token budget while preserving invariants and pinned context."""

    def __init__(
        self,
        budget: ContextBudget | None = None,
        *,
        summarizer: SummarizerFn | None = None,
    ):
        self.budget = budget or ContextBudget()
        self.summarizer = summarizer

    def _pinned_prefix_len(self, messages: Sequence[Message]) -> int:
        idx = 0
        if idx < len(messages) and messages[idx].role == "system":
            idx += 1
        if self.budget.pin_initial_user and idx < len(messages) and messages[idx].role == "user":
            idx += 1
        return idx

    def _safe_tail_start(self, messages: Sequence[Message], prefix_len: int) -> int:
        raw_start = max(prefix_len, len(messages) - self.budget.keep_recent_messages)
        # Never start the kept tail on a `tool` message whose preceding `assistant(tool_calls)`
        # would be dropped — that violates OpenAI/DeepSeek message ordering.
        while raw_start > prefix_len and messages[raw_start].role == "tool":
            raw_start -= 1
        return raw_start

    def _prune_old_tool_outputs(
        self,
        messages: list[Message],
        prefix_len: int,
        tail_start: int,
    ) -> tuple[list[Message], int]:
        pruned_count = 0
        limit = self.budget.prune_tool_output_chars
        updated: list[Message] = []

        for idx, msg in enumerate(messages):
            if prefix_len <= idx < tail_start and msg.role == "tool":
                new_results: list[ToolResult] = []
                changed = False
                for tr in msg.tool_results:
                    if len(tr.output) > limit:
                        changed = True
                        pruned_count += 1
                        preview = tr.output[:limit]
                        compact = (
                            f"{preview}\n"
                            f"[pruned: call_id={tr.call_id}, original_chars={len(tr.output)}; "
                            "use history_get_tool_result to inspect full output]"
                        )
                        new_results.append(
                            ToolResult(
                                call_id=tr.call_id,
                                name=tr.name,
                                output=compact,
                                is_error=tr.is_error,
                                error_code=tr.error_code,
                            )
                        )
                    else:
                        new_results.append(tr)
                updated.append(
                    Message(role="tool", tool_results=tuple(new_results)) if changed else msg
                )
            else:
                updated.append(msg)

        return updated, pruned_count

    async def prepare(
        self,
        messages: Sequence[Message],
    ) -> tuple[list[Message], ContextCompactionStats | None]:
        original_list = list(messages)
        original_tokens = estimate_messages_tokens(original_list)
        if original_tokens <= self.budget.max_tokens:
            return original_list, None

        prefix_len = self._pinned_prefix_len(original_list)
        tail_start = self._safe_tail_start(original_list, prefix_len)

        # Stage 1: prune bulky tool outputs in the middle segment.
        working, pruned_count = self._prune_old_tool_outputs(
            original_list, prefix_len, tail_start
        )
        after_prune_tokens = estimate_messages_tokens(working)
        if after_prune_tokens <= self.budget.max_tokens or tail_start <= prefix_len:
            return working, ContextCompactionStats(
                original_messages=len(original_list),
                resulting_messages=len(working),
                original_tokens=original_tokens,
                resulting_tokens=after_prune_tokens,
                pruned_tool_outputs=pruned_count,
                summarized_messages=0,
                used_llm_summary=False,
            )

        # Stage 2: compact/summarize the middle segment while keeping prefix + safe tail intact.
        middle = working[prefix_len:tail_start]
        used_llm = False
        if self.budget.summarize_dropped:
            if self.summarizer is not None:
                summary_text = await self.summarizer(middle)
                used_llm = True
            else:
                summary_text = _extractive_summary(middle)
            compacted = (
                working[:prefix_len]
                + [Message(role="user", content=summary_text)]
                + working[tail_start:]
            )
        else:
            compacted = working[:prefix_len] + working[tail_start:]

        resulting_tokens = estimate_messages_tokens(compacted)
        return compacted, ContextCompactionStats(
            original_messages=len(original_list),
            resulting_messages=len(compacted),
            original_tokens=original_tokens,
            resulting_tokens=resulting_tokens,
            pruned_tool_outputs=pruned_count,
            summarized_messages=len(middle),
            used_llm_summary=used_llm,
        )


# --- Selective history retrieval tools (recover full details pruned from context) ---


class HistoryGetToolResultArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    call_id: str = Field(..., min_length=1, description="Tool call_id referenced in a pruned output.")


class HistorySearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, description="Substring to search in earlier tool outputs.")
    limit: int = Field(default=5, ge=1, le=20, description="Max number of matching tool results.")


def register_history_tools(
    registry: ToolRegistry,
    store: StateStore,
    run_id_getter: Callable[[], str | None],
) -> None:
    """Register `history_get_tool_result` and `history_search` for selective retrieval."""

    def _get_result(args: HistoryGetToolResultArgs) -> str:
        run_id = run_id_getter()
        if not run_id:
            return "No active run_id available for history lookup."
        cp = store.load_checkpoint(run_id)
        for rec in cp.tool_records:
            if rec.call_id == args.call_id:
                return json.dumps(
                    {
                        "step": rec.step,
                        "call_id": rec.call_id,
                        "tool_name": rec.tool_name,
                        "is_error": rec.is_error,
                        "output": rec.output,
                    },
                    ensure_ascii=False,
                )
        return f"No tool result found for call_id '{args.call_id}'."

    def _search(args: HistorySearchArgs) -> str:
        run_id = run_id_getter()
        if not run_id:
            return "No active run_id available for history search."
        cp = store.load_checkpoint(run_id)
        needle = args.query.lower()
        matches = []
        for rec in cp.tool_records:
            if needle in rec.output.lower() or needle in rec.tool_name.lower():
                idx = rec.output.lower().find(needle)
                start = max(0, idx - 80) if idx >= 0 else 0
                snippet = rec.output[start : start + 240]
                matches.append(
                    {
                        "step": rec.step,
                        "call_id": rec.call_id,
                        "tool_name": rec.tool_name,
                        "snippet": snippet,
                    }
                )
                if len(matches) >= args.limit:
                    break
        if not matches:
            return f"No earlier tool results matched '{args.query}'."
        return json.dumps(matches, ensure_ascii=False)

    for td in (
        ToolDefinition(
            name="history_get_tool_result",
            description="Retrieve the full stored output of an earlier tool call by call_id.",
            args_schema=HistoryGetToolResultArgs,
            handler=_get_result,
            permission=ToolPermission.READ,
            timeout=5.0,
        ),
        ToolDefinition(
            name="history_search",
            description="Search earlier tool outputs from this run for a keyword or phrase.",
            args_schema=HistorySearchArgs,
            handler=_search,
            permission=ToolPermission.READ,
            timeout=5.0,
        ),
    ):
        if registry.get(td.name) is None:
            registry.register(td)
