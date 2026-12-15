"""Tools exposing persistent cross-run memory on demand (outside the default context window)."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from .state import StateStore
from .tool_layer import ToolDefinition, ToolPermission, ToolRegistry


class MemoryWriteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(..., min_length=1, description="Unique memory key within the namespace.")
    value: str = Field(..., description="Fact or note to persist across runs.")
    tags: list[str] = Field(default_factory=list, description="Optional search tags.")


class MemoryReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(..., min_length=1, description="Exact memory key to retrieve.")


class MemorySearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=1, description="Substring to search across keys, values, and tags.")
    limit: int = Field(default=5, ge=1, le=20, description="Maximum number of items to return.")


def register_memory_tools(
    registry: ToolRegistry,
    store: StateStore,
    *,
    namespace: str = "default",
) -> None:
    """Register `memory_write`, `memory_read`, and `memory_search` onto a ToolRegistry."""

    def _write(args: MemoryWriteArgs) -> str:
        item = store.memory_set(args.key, args.value, namespace=namespace, tags=args.tags)
        return f"Stored memory '{item.key}' in namespace '{item.namespace}'."

    def _read(args: MemoryReadArgs) -> str:
        item = store.memory_get(args.key, namespace=namespace)
        if item is None:
            return f"No memory entry found for key '{args.key}'."
        return json.dumps(
            {"key": item.key, "value": item.value, "tags": list(item.tags), "updated_at": item.updated_at},
            ensure_ascii=False,
        )

    def _search(args: MemorySearchArgs) -> str:
        items = store.memory_search(args.query, namespace=namespace, limit=args.limit)
        if not items:
            return f"No memory entries matched '{args.query}'."
        return json.dumps(
            [
                {"key": it.key, "value": it.value, "tags": list(it.tags), "updated_at": it.updated_at}
                for it in items
            ],
            ensure_ascii=False,
        )

    registry.register(
        ToolDefinition(
            name="memory_write",
            description="Store a persistent note or fact that survives across separate runs.",
            args_schema=MemoryWriteArgs,
            handler=_write,
            permission=ToolPermission.WRITE,
            timeout=5.0,
        )
    )
    registry.register(
        ToolDefinition(
            name="memory_read",
            description="Read a specific persistent memory entry by exact key.",
            args_schema=MemoryReadArgs,
            handler=_read,
            permission=ToolPermission.READ,
            timeout=5.0,
        )
    )
    registry.register(
        ToolDefinition(
            name="memory_search",
            description="Search persistent memory entries by keyword across keys, values, and tags.",
            args_schema=MemorySearchArgs,
            handler=_search,
            permission=ToolPermission.READ,
            timeout=5.0,
        )
    )
