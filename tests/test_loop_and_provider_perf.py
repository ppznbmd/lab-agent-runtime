"""Tests for parallel READ tool execution, HTTP connection pooling, and SSE streaming."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
from pydantic import BaseModel

from agent_runtime import (
    AgentRuntime,
    FakeProvider,
    Message,
    ModelResponse,
    OpenAICompatibleProvider,
    ToolCall,
    ToolDefinition,
    ToolPermission,
    ToolRegistry,
)


class _KeyArgs(BaseModel):
    key: str


async def test_parallel_read_tools_with_write_barrier(tmp_path: Path) -> None:
    events_log: list[str] = []

    async def slow_read(args: _KeyArgs) -> str:
        events_log.append(f"start:{args.key}")
        await asyncio.sleep(0.12)
        events_log.append(f"end:{args.key}")
        return f"read:{args.key}"

    async def write_barrier(args: _KeyArgs) -> str:
        events_log.append(f"write:{args.key}")
        return f"wrote:{args.key}"

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="slow_read",
            description="Async read tool.",
            args_schema=_KeyArgs,
            handler=slow_read,
            permission=ToolPermission.READ,
            idempotent=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="write_op",
            description="Write barrier tool.",
            args_schema=_KeyArgs,
            handler=write_barrier,
            permission=ToolPermission.WRITE,
            idempotent=False,
        )
    )

    provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="r1", name="slow_read", arguments={"key": "a"}),
                    ToolCall(id="r2", name="slow_read", arguments={"key": "b"}),
                    ToolCall(id="r3", name="slow_read", arguments={"key": "c"}),
                    ToolCall(id="w1", name="write_op", arguments={"key": "mid"}),
                    ToolCall(id="r4", name="slow_read", arguments={"key": "d"}),
                    ToolCall(id="r5", name="slow_read", arguments={"key": "e"}),
                ),
                finish_reason="tool_calls",
            ),
            ModelResponse(content="all done", finish_reason="stop"),
        ]
    )

    trace_dir = tmp_path / "traces"
    runtime = AgentRuntime(provider, registry, trace_dir=trace_dir)

    started = time.perf_counter()
    result = await runtime.run("Run mixed batch", run_id="parallel-batch")
    elapsed = time.perf_counter() - started

    assert result.status == "completed"
    # 5 reads sequentially would take >= 0.60s; two parallel batches take ~0.24s.
    assert elapsed < 0.48, f"Expected parallel speedup, got {elapsed:.3f}s"

    # Ordering barrier: write:mid must happen after a/b/c finish and before d/e start.
    write_idx = events_log.index("write:mid")
    for k in ("a", "b", "c"):
        assert events_log.index(f"end:{k}") < write_idx
    for k in ("d", "e"):
        assert events_log.index(f"start:{k}") > write_idx

    # Exact result order preserved in tool message sent back to the model.
    tool_msg = provider.recorded_calls[1][-1]
    assert [tr.call_id for tr in tool_msg.tool_results] == ["r1", "r2", "r3", "w1", "r4", "r5"]
    assert [tr.output for tr in tool_msg.tool_results] == [
        "read:a",
        "read:b",
        "read:c",
        "wrote:mid",
        "read:d",
        "read:e",
    ]

    # Trace marks parallel batches vs sequential barrier.
    trace_events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    tool_events = [e for e in trace_events if e["event"] == "tool_call"]
    assert [e["parallel"] for e in tool_events] == [True, True, True, False, True, True]


async def test_provider_reuses_http_client_pool() -> None:
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": f"reply-{request_count}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    provider = OpenAICompatibleProvider(
        name="mock",
        base_url="https://api.example.test/v1",
        model="test-model",
        transport=httpx.MockTransport(handler),
    )

    try:
        r1 = await provider.complete([Message(role="user", content="hi")], ())
        first_client = provider._client
        assert first_client is not None
        assert not first_client.is_closed

        r2 = await provider.complete([Message(role="user", content="again")], ())
        assert provider._client is first_client
        assert r1.content == "reply-1"
        assert r2.content == "reply-2"
    finally:
        await provider.aclose()

    assert provider._client is None
    assert first_client.is_closed


async def test_provider_sse_streaming_assembles_reasoning_content_and_tool_calls() -> None:
    sse_chunks = [
        {
            "model": "deepseek-flash",
            "choices": [{"delta": {"reasoning_content": "Let me "}, "finish_reason": None}],
        },
        {
            "model": "deepseek-flash",
            "choices": [{"delta": {"reasoning_content": "check."}, "finish_reason": None}],
        },
        {
            "model": "deepseek-flash",
            "choices": [{"delta": {"content": "Checking "}, "finish_reason": None}],
        },
        {
            "model": "deepseek-flash",
            "choices": [{"delta": {"content": "files."}, "finish_reason": None}],
        },
        {
            "model": "deepseek-flash",
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": '},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "model": "deepseek-flash",
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": '"a.py"}'},
                            },
                            {
                                "index": 1,
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "grep", "arguments": '{"pattern": "foo"}'},
                            },
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        {
            "model": "deepseek-flash",
            "choices": [],
            "usage": {
                "prompt_tokens": 120,
                "completion_tokens": 30,
                "total_tokens": 150,
                "prompt_cache_hit_tokens": 64,
            },
        },
    ]
    sse_body = "".join(f"data: {json.dumps(c)}\n\n" for c in sse_chunks) + "data: [DONE]\n\n"

    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body.encode("utf-8"),
        )

    deltas: list[tuple[str, str]] = []
    async with OpenAICompatibleProvider(
        name="deepseek",
        base_url="https://api.example.test",
        model="deepseek-flash",
        stream=True,
        on_delta=lambda kind, text: deltas.append((kind, text)),
        transport=httpx.MockTransport(handler),
    ) as provider:
        resp = await provider.complete([Message(role="user", content="inspect")], ())

    assert seen_payloads[0]["stream"] is True
    assert seen_payloads[0]["stream_options"] == {"include_usage": True}
    assert resp.reasoning_content == "Let me check."
    assert resp.content == "Checking files."
    assert resp.finish_reason == "tool_calls"
    assert resp.model == "deepseek-flash"
    assert resp.usage.prompt_tokens == 120
    assert resp.usage.completion_tokens == 30
    assert resp.usage.total_tokens == 150
    assert resp.usage.cached_tokens == 64
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "a.py"}
    assert resp.tool_calls[1].id == "call_2"
    assert resp.tool_calls[1].name == "grep"
    assert resp.tool_calls[1].arguments == {"pattern": "foo"}
    assert deltas == [
        ("reasoning", "Let me "),
        ("reasoning", "check."),
        ("content", "Checking "),
        ("content", "files."),
    ]
