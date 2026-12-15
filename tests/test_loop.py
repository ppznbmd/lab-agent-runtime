"""Unit tests for the Phase 1 basic agent loop and JSONL tracing."""

from __future__ import annotations

import json
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    FakeProvider,
    ModelResponse,
    SandboxTools,
    ToolCall,
    Usage,
)


async def test_multi_step_loop_and_trace(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("hello world", encoding="utf-8")
    trace_dir = tmp_path / "traces"

    provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="read_file", arguments={"path": "notes.txt"}),),
                usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c2",
                        name="write_file",
                        arguments={"path": "out.txt", "content": "HELLO WORLD"},
                    ),
                ),
                usage=Usage(prompt_tokens=140, completion_tokens=25, total_tokens=165, cached_tokens=80),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                content="Done: uppercased notes.txt into out.txt.",
                usage=Usage(prompt_tokens=180, completion_tokens=15, total_tokens=195, cached_tokens=120),
                finish_reason="stop",
            ),
        ]
    )

    runtime = AgentRuntime(provider, SandboxTools(workspace), trace_dir=trace_dir)
    result = await runtime.run("Uppercase notes.txt into out.txt", run_id="test-run-1")

    assert result.status == "completed"
    assert result.steps == 3
    assert result.usage.total_tokens == 480
    assert result.usage.cached_tokens == 200
    assert (workspace / "out.txt").read_text(encoding="utf-8") == "HELLO WORLD"

    assert result.trace_path is not None
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds == [
        "run_start",
        "llm_call",
        "tool_call",
        "llm_call",
        "tool_call",
        "llm_call",
        "run_end",
    ]
    assert events[-1]["status"] == "completed"


async def test_unknown_tool_returns_error_observation(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="nonexistent_tool", arguments={}),),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                content="Recovered after unknown tool.",
                finish_reason="stop",
            ),
        ]
    )

    runtime = AgentRuntime(provider, SandboxTools(tmp_path), trace_dir=None)
    result = await runtime.run("Test unknown tool")

    assert result.status == "completed"
    assert result.steps == 2
    second_call_messages = provider.recorded_calls[1]
    tool_msg = second_call_messages[-1]
    assert tool_msg.role == "tool"
    assert tool_msg.tool_results[0].is_error is True
    assert tool_msg.tool_results[0].error_code == "unknown_tool"
    assert "unknown tool" in tool_msg.tool_results[0].output.lower()


async def test_max_steps_exceeded(tmp_path: Path) -> None:
    provider = FakeProvider(
        lambda _msgs, _tools: ModelResponse(
            tool_calls=(ToolCall(id="loop", name="list_dir", arguments={}),),
            finish_reason="tool_calls",
        )
    )

    runtime = AgentRuntime(provider, SandboxTools(tmp_path), max_steps=3, trace_dir=None)
    result = await runtime.run("Loop forever")

    assert result.status == "max_steps_exceeded"
    assert result.steps == 3
    assert result.error is not None


async def test_provider_error_is_recorded(tmp_path: Path) -> None:
    def boom(_msgs, _tools):
        raise ConnectionError("upstream 503")

    trace_dir = tmp_path / "traces"
    runtime = AgentRuntime(FakeProvider(boom), SandboxTools(tmp_path), trace_dir=trace_dir)
    result = await runtime.run("Trigger error", run_id="err-run")

    assert result.status == "error"
    assert "ConnectionError" in (result.error or "")
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert [e["event"] for e in events] == ["run_start", "llm_error", "run_end"]
