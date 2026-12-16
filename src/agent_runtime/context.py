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


COMPACTION_SUMMARY_HEADER = "[Compacted execution history:"


def _parse_summary_sections(text: str) -> dict[str, list[str]]:
    """Parse a previous extractive summary back into its list sections."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        if line.startswith("  - ") and current is not None:
            sections.setdefault(current, []).append(line[4:])
            continue
        current = None
        for header in ("Files modified:", "Files/paths inspected:"):
            if line.startswith(header):
                sections[header] = [p.strip() for p in line[len(header):].split(",") if p.strip()]
        if line.endswith(":") and not line.startswith(" "):
            current = line
    return sections


def _extractive_summary(dropped: Sequence[Message]) -> str:
    """Deterministic structured fallback summary preserving workspace state, commands, errors, and notes."""
    files_read: list[str] = []
    files_modified: list[str] = []
    commands_run: list[str] = []
    errors: list[str] = []
    assistant_notes: list[str] = []
    user_requests: list[str] = []

    call_meta: dict[str, tuple[str, dict[str, Any]]] = {}

    def _add_unique(bucket: list[str], item: str) -> None:
        if item and item not in bucket:
            bucket.append(item)

    for msg in dropped:
        if msg.role == "user":
            text = msg.content.strip()
            if text.startswith(COMPACTION_SUMMARY_HEADER):
                # Re-compaction: carry forward what the earlier summary already kept,
                # so user requests and touched files survive repeated compactions.
                carried = _parse_summary_sections(text)
                for req in carried.get("Earlier user requests:", []):
                    _add_unique(user_requests, req)
                for path in carried.get("Files modified:", []):
                    _add_unique(files_modified, path)
                for path in carried.get("Files/paths inspected:", []):
                    _add_unique(files_read, path)
            elif text:
                _add_unique(user_requests, text.replace("\n", " ")[:300])
        elif msg.role == "assistant":
            for tc in msg.tool_calls:
                call_meta[tc.id] = (tc.name, tc.arguments)
                path = tc.arguments.get("path")
                if tc.name in ("read_file", "grep", "find_files", "list_dir") and isinstance(path, str):
                    _add_unique(files_read, path)
                elif tc.name in ("edit_file", "write_file") and isinstance(path, str):
                    _add_unique(files_modified, path)
            if msg.content:
                snippet = msg.content.strip().replace("\n", " ")[:180]
                if snippet:
                    assistant_notes.append(snippet)
        elif msg.role == "tool":
            for tr in msg.tool_results:
                tool_name, args = call_meta.get(tr.call_id, (tr.name, {}))
                preview = tr.output.strip().replace("\n", " ")[:140]
                if tr.is_error:
                    errors.append(
                        f"{tool_name} [{tr.call_id}] ({tr.error_code or 'error'}): {preview}"
                    )
                elif tool_name == "run_command":
                    cmd = str(args.get("command", "")).strip().replace("\n", " ")[:80]
                    first_line = tr.output.splitlines()[0].strip() if tr.output else "ok"
                    commands_run.append(f"`{cmd}` -> {first_line} [{tr.call_id}]")

    lines = [
        f"{COMPACTION_SUMMARY_HEADER} {len(dropped)} earlier messages summarized]",
        "Use `history_search` or `history_get_tool_result` if you need exact earlier tool output.",
    ]
    if user_requests:
        lines.append("Earlier user requests:")
        for req in user_requests[-10:]:
            lines.append(f"  - {req}")
    if files_modified:
        lines.append("Files modified: " + ", ".join(files_modified[:15]))
    if files_read:
        lines.append("Files/paths inspected: " + ", ".join(files_read[:15]))
    if commands_run:
        lines.append("Commands run:")
        for item in commands_run[-8:]:
            lines.append(f"  - {item}")
    if errors:
        lines.append("Errors encountered:")
        for err in errors[-6:]:
            lines.append(f"  - {err}")
    if assistant_notes:
        lines.append("Earlier assistant notes:")
        for note in assistant_notes[-5:]:
            lines.append(f"  - {note}")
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
        self._last_prompt_tokens: int | None = None
        self._last_msg_count: int = 0
        self._prompt_overhead: int = 0

    def reset_calibration(self) -> None:
        self._last_prompt_tokens = None
        self._last_msg_count = 0
        self._prompt_overhead = 0

    def observe_prompt_usage(
        self,
        messages: Sequence[Message],
        actual_prompt_tokens: int,
    ) -> None:
        """Calibrate future token estimates using provider-reported prompt_tokens."""
        if actual_prompt_tokens <= 0 or not messages:
            return
        local_est = estimate_messages_tokens(messages)
        self._prompt_overhead = max(0, actual_prompt_tokens - local_est)
        self._last_prompt_tokens = actual_prompt_tokens
        self._last_msg_count = len(messages)

    def estimate_prompt_tokens(self, messages: Sequence[Message]) -> int:
        """Estimate prompt tokens, anchored to the last real provider usage when available."""
        if (
            self._last_prompt_tokens is not None
            and 0 < self._last_msg_count <= len(messages)
        ):
            delta = estimate_messages_tokens(messages[self._last_msg_count :])
            return self._last_prompt_tokens + delta
        return estimate_messages_tokens(messages) + self._prompt_overhead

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
        *,
        force: bool = False,
    ) -> tuple[list[Message], ContextCompactionStats | None]:
        """Compact `messages` when over budget; `force=True` compacts regardless of budget."""
        original_list = list(messages)
        original_tokens = self.estimate_prompt_tokens(original_list)
        if not force and original_tokens <= self.budget.max_tokens:
            return original_list, None

        prefix_len = self._pinned_prefix_len(original_list)
        tail_start = self._safe_tail_start(original_list, prefix_len)

        # Stage 1: prune bulky tool outputs in the middle segment.
        working, pruned_count = self._prune_old_tool_outputs(
            original_list, prefix_len, tail_start
        )
        if pruned_count > 0:
            saved = max(
                0,
                estimate_messages_tokens(original_list) - estimate_messages_tokens(working),
            )
            after_prune_tokens = max(0, original_tokens - saved)
        else:
            after_prune_tokens = original_tokens
        if (
            not force and after_prune_tokens <= self.budget.max_tokens
        ) or tail_start <= prefix_len:
            if force and pruned_count == 0:
                return original_list, None
            self._last_prompt_tokens = None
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

        self._last_prompt_tokens = None
        resulting_tokens = estimate_messages_tokens(compacted) + self._prompt_overhead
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
