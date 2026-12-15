"""Phase 3 tests: SQLite state separation, mid-step crash recovery, resume, and cross-run memory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from agent_runtime import (
    AgentRuntime,
    FakeProvider,
    ModelResponse,
    SandboxTools,
    StateStore,
    ToolCall,
    ToolDefinition,
    ToolPermission,
    ToolRegistry,
    Usage,
    register_memory_tools,
)


async def test_checkpoint_persists_separated_state_layers(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    ws = tmp_path / "ws"
    ws.mkdir()

    store = StateStore(db_path)
    try:
        provider = FakeProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "a.txt", "content": "hello"},
                        ),
                    ),
                    usage=Usage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="Wrote a.txt.",
                    usage=Usage(prompt_tokens=80, completion_tokens=10, total_tokens=90),
                    finish_reason="stop",
                ),
            ]
        )

        runtime = AgentRuntime(
            provider,
            SandboxTools(ws),
            trace_dir=tmp_path / "traces",
            state_store=store,
        )
        result = await runtime.run("Create a.txt", run_id="run-sep", workspace=str(ws))
        assert result.status == "completed"

        cp = store.load_checkpoint("run-sep")
        assert cp.state.status == "completed"
        assert cp.state.step == 2
        assert cp.state.usage.total_tokens == 150
        assert cp.state.workspace == str(ws)
        # system + user + assistant(tool_calls) + tool + assistant(final)
        assert [m.role for m in cp.messages] == ["system", "user", "assistant", "tool", "assistant"]
        assert len(cp.tool_records) == 1
        assert cp.tool_records[0].tool_name == "write_file"
        assert cp.tool_records[0].is_error is False
    finally:
        store.close()


async def test_resume_after_llm_error_between_steps(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    ws = tmp_path / "ws"
    ws.mkdir()
    trace_dir = tmp_path / "traces"

    store = StateStore(db_path)
    try:
        calls = 0

        def flaky_provider(_msgs, _tools):
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="write_file",
                            arguments={"path": "step1.txt", "content": "done"},
                        ),
                    ),
                    usage=Usage(prompt_tokens=40, completion_tokens=10, total_tokens=50),
                    finish_reason="tool_calls",
                )
            raise ConnectionError("API connection dropped on step 2")

        runtime1 = AgentRuntime(
            FakeProvider(flaky_provider),
            SandboxTools(ws),
            trace_dir=trace_dir,
            state_store=store,
        )
        failed = await runtime1.run("Two-step task", run_id="run-crash-step2", workspace=str(ws))
        assert failed.status == "error"
        assert (ws / "step1.txt").read_text() == "done"

        # New runtime process resumes from checkpoint without re-running step 1.
        recovery_provider = FakeProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(id="c2", name="read_file", arguments={"path": "step1.txt"}),
                    ),
                    usage=Usage(prompt_tokens=70, completion_tokens=10, total_tokens=80),
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="Verified step1.txt contains 'done'.",
                    usage=Usage(prompt_tokens=90, completion_tokens=10, total_tokens=100),
                    finish_reason="stop",
                ),
            ]
        )
        runtime2 = AgentRuntime(
            recovery_provider,
            SandboxTools(ws),
            trace_dir=trace_dir,
            state_store=store,
        )
        resumed = await runtime2.resume("run-crash-step2")
        assert resumed.status == "completed"
        assert resumed.steps == 3
        assert resumed.usage.total_tokens == 230
        assert "done" in resumed.final_output

        events = [json.loads(line) for line in Path(resumed.trace_path).read_text().splitlines()]
        assert "run_resume" in [e["event"] for e in events]
    finally:
        store.close()


async def test_mid_step_crash_reuses_completed_tool_without_reexecuting(tmp_path: Path) -> None:
    db_path = tmp_path / "state.db"
    trace_dir = tmp_path / "traces"
    store = StateStore(db_path)

    class EmptyArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

    call_counts = {"tool_a": 0, "tool_b": 0}
    crash_on_b = True

    def run_a(_args: EmptyArgs) -> str:
        call_counts["tool_a"] += 1
        return "result-from-a"

    def run_b(_args: EmptyArgs) -> str:
        if crash_on_b:
            raise KeyboardInterrupt("Simulated hard process kill mid-step")
        call_counts["tool_b"] += 1
        return "result-from-b"

    def make_registry() -> ToolRegistry:
        reg = ToolRegistry()
        reg.register(
            ToolDefinition(
                name="tool_a",
                description="Side-effecting tool A",
                args_schema=EmptyArgs,
                handler=run_a,
                permission=ToolPermission.WRITE,
            )
        )
        reg.register(
            ToolDefinition(
                name="tool_b",
                description="Tool B",
                args_schema=EmptyArgs,
                handler=run_b,
                permission=ToolPermission.WRITE,
            )
        )
        return reg

    try:
        provider1 = FakeProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(id="call-a", name="tool_a", arguments={}),
                        ToolCall(id="call-b", name="tool_b", arguments={}),
                    ),
                    finish_reason="tool_calls",
                ),
            ]
        )
        runtime1 = AgentRuntime(
            provider1,
            make_registry(),
            trace_dir=trace_dir,
            state_store=store,
        )
        with pytest.raises(KeyboardInterrupt):
            await runtime1.run("Run both A and B", run_id="run-mid-crash")

        assert call_counts == {"tool_a": 1, "tool_b": 0}

        # Process restarts: tool_b now succeeds; tool_a must NOT be called a second time.
        crash_on_b = False
        provider2 = FakeProvider(
            [
                ModelResponse(
                    content="Both A and B finished cleanly.",
                    finish_reason="stop",
                ),
            ]
        )
        runtime2 = AgentRuntime(
            provider2,
            make_registry(),
            trace_dir=trace_dir,
            state_store=store,
        )
        resumed = await runtime2.resume("run-mid-crash")

        assert resumed.status == "completed"
        assert call_counts == {"tool_a": 1, "tool_b": 1}

        # Confirm the LLM received both tool results in order.
        tool_msg = provider2.recorded_calls[0][-1]
        assert tool_msg.role == "tool"
        assert [(tr.call_id, tr.output) for tr in tool_msg.tool_results] == [
            ("call-a", "result-from-a"),
            ("call-b", "result-from-b"),
        ]

        events = [json.loads(line) for line in Path(resumed.trace_path).read_text().splitlines()]
        reused = [e for e in events if e["event"] == "tool_reused"]
        assert len(reused) == 1
        assert reused[0]["call_id"] == "call-a"
    finally:
        store.close()


async def test_resume_completed_run_does_not_call_provider(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.db")
    try:
        provider1 = FakeProvider([ModelResponse(content="All done.", finish_reason="stop")])
        runtime1 = AgentRuntime(provider1, SandboxTools(tmp_path), trace_dir=None, state_store=store)
        res1 = await runtime1.run("Simple task", run_id="run-done")
        assert res1.status == "completed"

        def should_not_be_called(_msgs, _tools):
            raise AssertionError("Provider should not be called for completed run")

        runtime2 = AgentRuntime(
            FakeProvider(should_not_be_called),
            SandboxTools(tmp_path),
            trace_dir=None,
            state_store=store,
        )
        res2 = await runtime2.resume("run-done")
        assert res2.status == "completed"
        assert res2.final_output == "All done."
    finally:
        store.close()


async def test_persistent_memory_survives_across_separate_runs(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.db")
    try:
        tools1 = SandboxTools(tmp_path)
        register_memory_tools(tools1, store, namespace="project-x")

        provider1 = FakeProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="m1",
                            name="memory_write",
                            arguments={
                                "key": "deploy_region",
                                "value": "sa-east-1",
                                "tags": ["infra", "aws"],
                            },
                        ),
                    ),
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="Saved deploy_region.", finish_reason="stop"),
            ]
        )
        rt1 = AgentRuntime(provider1, tools1, trace_dir=None, state_store=store)
        res1 = await rt1.run("Remember that deploy_region is sa-east-1", run_id="mem-run-1")
        assert res1.status == "completed"

        # Run 2 starts with a clean context window (no messages from Run 1) and queries memory.
        tools2 = SandboxTools(tmp_path)
        register_memory_tools(tools2, store, namespace="project-x")

        provider2 = FakeProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(id="m2", name="memory_search", arguments={"query": "aws"}),
                    ),
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="Region is sa-east-1.", finish_reason="stop"),
            ]
        )
        rt2 = AgentRuntime(provider2, tools2, trace_dir=None, state_store=store)
        res2 = await rt2.run("What AWS region do we deploy to?", run_id="mem-run-2")
        assert res2.status == "completed"

        # Verify initial prompt of Run 2 did NOT automatically dump persistent memory.
        assert len(provider2.recorded_calls[0]) == 2
        assert "sa-east-1" not in provider2.recorded_calls[0][0].content
        assert "sa-east-1" not in provider2.recorded_calls[0][1].content
        # Verify memory_search returned the persisted item.
        tool_msg = provider2.recorded_calls[1][-1]
        assert "sa-east-1" in tool_msg.tool_results[0].output
    finally:
        store.close()
