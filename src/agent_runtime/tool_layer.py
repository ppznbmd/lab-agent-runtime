"""Phase 2 generic tool execution layer: schemas, validation, timeouts, permissions, and errors."""

from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Awaitable, Callable, Protocol

from pydantic import BaseModel, ValidationError
import httpx

from .types import ToolCall, ToolResult, ToolSpec


class ToolErrorCode(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_JSON = "invalid_json"
    VALIDATION_ERROR = "validation_error"
    PERMISSION_DENIED = "permission_denied"
    TIMEOUT = "timeout"
    EXECUTION_ERROR = "execution_error"


class ToolPermission(StrEnum):
    READ = "read"
    WRITE = "write"
    EXEC = "exec"
    NETWORK = "network"


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[Any], Awaitable[str] | str]
    permission: ToolPermission = ToolPermission.READ
    timeout: float = 30.0
    max_output_chars: int = 20_000
    idempotent: bool = True

    def to_spec(self) -> ToolSpec:
        schema = self.args_schema.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=schema,
        )


@dataclass(frozen=True)
class ToolPolicy:
    """Permission policy enforced by ToolRegistry before any tool runs."""

    allowed_permissions: frozenset[ToolPermission] = field(
        default_factory=lambda: frozenset(
            {ToolPermission.READ, ToolPermission.WRITE, ToolPermission.EXEC}
        )
    )
    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = field(default_factory=frozenset)
    custom_check: Callable[[ToolDefinition, BaseModel], str | None] | None = None

    @classmethod
    def read_only(cls) -> ToolPolicy:
        return cls(allowed_permissions=frozenset({ToolPermission.READ}))

    def check(self, tool: ToolDefinition, args: BaseModel) -> str | None:
        if tool.name in self.denied_tools:
            return f"Tool '{tool.name}' is explicitly denied by policy."
        if self.allowed_tools is not None and tool.name not in self.allowed_tools:
            return f"Tool '{tool.name}' is not in the allowed tools list."
        if tool.permission not in self.allowed_permissions:
            return (
                f"Tool '{tool.name}' requires permission '{tool.permission.value}', "
                f"which is not granted by the active policy."
            )
        if self.custom_check is not None:
            return self.custom_check(tool, args)
        return None


class ToolExecutor(Protocol):
    def specs(self) -> list[ToolSpec]: ...

    async def execute(self, call: ToolCall) -> ToolResult: ...


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    lines = [f"Invalid arguments for tool '{tool_name}':"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "invalid value")
        lines.append(f"- {loc}: {msg}")
    return "\n".join(lines)


def _truncate_output(output: str, max_chars: int) -> str:
    if len(output) <= max_chars:
        return output
    omitted = len(output) - max_chars
    if max_chars < 40:
        return (
            f"{output[:max_chars]}\n"
            f"[output truncated: omitted {omitted} of {len(output)} chars]"
        )
    # Keep 40% head and 60% tail so stack traces, pytest summaries, and final errors survive.
    head_chars = max(1, int(max_chars * 0.4))
    tail_chars = max(1, max_chars - head_chars)
    return (
        f"{output[:head_chars]}\n"
        f"... [output truncated: omitted {omitted} of {len(output)} chars] ...\n"
        f"{output[-tail_chars:]}"
    )


class ToolRegistry:
    """Environment-agnostic tool registry with strict validation, policy checks, and timeouts."""

    def __init__(self, policy: ToolPolicy | None = None):
        self.policy = policy or ToolPolicy()
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def is_idempotent(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool.idempotent) if tool is not None else False

    def specs(self) -> list[ToolSpec]:
        return [tool.to_spec() for tool in self._tools.values()]

    async def execute(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(sorted(self._tools)) or "(none)"
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"Unknown tool '{call.name}'. Available tools: {available}.",
                is_error=True,
                error_code=ToolErrorCode.UNKNOWN_TOOL,
            )

        if call.parse_error:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=(
                    f"Could not parse arguments for '{call.name}': {call.parse_error}. "
                    "Please retry with a valid JSON object matching the tool schema."
                ),
                is_error=True,
                error_code=ToolErrorCode.INVALID_JSON,
            )

        try:
            validated_args = tool.args_schema.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=_format_validation_error(call.name, exc),
                is_error=True,
                error_code=ToolErrorCode.VALIDATION_ERROR,
            )

        denial = self.policy.check(tool, validated_args)
        if denial is not None:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"Permission denied: {denial}",
                is_error=True,
                error_code=ToolErrorCode.PERMISSION_DENIED,
            )

        try:
            raw_result = tool.handler(validated_args)
            if inspect.isawaitable(raw_result):
                output = await asyncio.wait_for(raw_result, timeout=tool.timeout)
            else:
                output = raw_result
        except (TimeoutError, httpx.TimeoutException):
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"Tool '{call.name}' timed out after {tool.timeout:.1f}s.",
                is_error=True,
                error_code=ToolErrorCode.TIMEOUT,
            )
        except PermissionError as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"Permission denied: {exc}",
                is_error=True,
                error_code=ToolErrorCode.PERMISSION_DENIED,
            )
        except Exception as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                output=f"Error executing '{call.name}': {type(exc).__name__}: {exc}",
                is_error=True,
                error_code=ToolErrorCode.EXECUTION_ERROR,
            )

        return ToolResult(
            call_id=call.id,
            name=call.name,
            output=_truncate_output(str(output), tool.max_output_chars),
            is_error=False,
            error_code=None,
        )
