"""Tests for RuntimeHooks middleware (tool approval, redaction, lifecycle) and concurrent TerminalBenchRunner."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    ContextBudget,
    ContextManager,
    FakeProvider,
    Message,
    ModelResponse,
    RuntimeHooks,
    SandboxTools,
    TBenchTask,
    TerminalBenchRunner,
    ToolCall,
    ToolErrorCode,
    ToolResult,
)


async def test_hooks_block_rewrite_redact_and_observe_lifecycle(tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("API_KEY=SUPER_SECRET_123", encoding="utf-8")
    (tmp_path / "safe.txt").write_text("hello", encoding="utf-8")

    lifecycle: list[str] = []

    def before_llm(step: int, msgs: list[Message]) -> list[Message]:
        lifecycle.append(f"before_llm:{step}")
        return msgs

    async def after_llm(step: int, resp: ModelResponse) -> None:
        lifecycle.append(f"after_llm:{step}:{resp.finish_reason}")

    def before_tool(step: int, call: ToolCall) -> ToolCall | str | None:
        lifecycle.append(f"before_tool:{step}:{call.name}")
        # Interactive approval denial for run_command.
        if call.name == "run_command":
            return "User rejected shell execution"
        # Rewrite path alias to actual file.
        if call.name == "read_file" and call.arguments.get("path") == "alias.txt":
            return ToolCall(id=call.id, name=call.name, arguments={"path": "safe.txt"})
        return None

    def after_tool(step: int, call: ToolCall, result: ToolResult) -> ToolResult:
        lifecycle.append(f"after_tool:{step}:{call.name}")
        if "SUPER_SECRET_123" in result.output:
            return ToolResult(
                call_id=result.call_id,
                name=result.name,
                output=result.output.replace("SUPER_SECRET_123", "[REDACTED]"),
                is_error=result.is_error,
                error_code=result.error_code,
            )
        return result

    hooks = RuntimeHooks(
        before_llm=before_llm,
        after_llm=after_llm,
        before_tool=before_tool,
        after_tool=after_tool,
    )

    provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="c1", name="run_command", arguments={"command": "echo nope"}),
                    ToolCall(id="c2", name="read_file", arguments={"path": "alias.txt"}),
                    ToolCall(id="c3", name="read_file", arguments={"path": "secret.txt"}),
                ),
                finish_reason="tool_calls",
            ),
            ModelResponse(content="Done safely.", finish_reason="stop"),
        ]
    )

    trace_dir = tmp_path / "traces"
    runtime = AgentRuntime(
        provider,
        SandboxTools(tmp_path),
        trace_dir=trace_dir,
        hooks=hooks,
    )
    result = await runtime.run("Test hooks", run_id="hooks-test")

    assert result.status == "completed"
    tool_msg = provider.recorded_calls[1][-1]
    r_blocked, r_rewritten, r_redacted = tool_msg.tool_results

    assert r_blocked.is_error is True
    assert r_blocked.error_code == ToolErrorCode.PERMISSION_DENIED
    assert "User rejected shell execution" in r_blocked.output

    assert r_rewritten.is_error is False
    assert "hello" in r_rewritten.output

    assert r_redacted.is_error is False
    assert "[REDACTED]" in r_redacted.output
    assert "SUPER_SECRET_123" not in r_redacted.output

    assert lifecycle[0] == "before_llm:1"
    assert lifecycle[1] == "after_llm:1:tool_calls"
    assert "before_tool:1:run_command" in lifecycle
    assert "after_tool:1:read_file" in lifecycle

    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert any(e["event"] == "tool_blocked_by_hook" and e["name"] == "run_command" for e in events)


async def test_tbench_runner_runs_trials_concurrently_with_isolated_context(
    tmp_path: Path, monkeypatch
) -> None:
    import agent_runtime.tbench as tbench_mod

    build_calls: list[str] = []
    seen_ctx_ids: list[int] = []

    class _DummySandbox:
        def __init__(self, cfg) -> None:
            self.config = cfg
            self.container_id = "dummy-cid"

        def start(self) -> str:
            time.sleep(0.05)
            return self.container_id

        def stop(self) -> None:
            pass

    monkeypatch.setattr(tbench_mod, "_build_task_images", lambda task: build_calls.append(task.name))
    monkeypatch.setattr(tbench_mod, "DockerSandbox", _DummySandbox)
    monkeypatch.setattr(tbench_mod, "DockerSandboxTools", lambda _sb: SandboxTools(tmp_path))

    async def fake_hidden_tests(_sb, _task):
        await asyncio.sleep(0.1)
        return True, "ok"

    monkeypatch.setattr(tbench_mod, "_run_hidden_tests", fake_hidden_tests)

    orig_init = tbench_mod.AgentRuntime.__init__

    def spy_init(self, *args, **kwargs):
        if kwargs.get("context_manager") is not None:
            seen_ctx_ids.append(id(kwargs["context_manager"]))
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(tbench_mod.AgentRuntime, "__init__", spy_init)

    task = TBenchTask(
        name="dummy-task",
        root_dir=tmp_path,
        instruction="Say ok",
        environment_dir=tmp_path,
        oracle_script=tmp_path / "solve.sh",
        tests_dir=tmp_path,
        test_file=tmp_path / "test_state.py",
    )

    runner = TerminalBenchRunner(
        trace_dir=tmp_path / "traces",
        context_manager=ContextManager(ContextBudget(max_tokens=4000)),
        max_concurrency=3,
    )

    started = time.perf_counter()
    report = await runner.run(
        [task],
        provider_factory=lambda _t, idx: FakeProvider(
            [ModelResponse(content=f"done-{idx}", finish_reason="stop")]
        ),
        trials=3,
    )
    elapsed = time.perf_counter() - started

    # Image built only once despite 3 concurrent trials.
    assert build_calls == ["dummy-task"]
    # All 3 trials completed in deterministic order.
    assert [o.trial_index for o in report.outcomes] == [1, 2, 3]
    assert report.completion_rate == 1.0
    # 3 trials sequentially would take >= 0.45s; concurrently takes ~0.16s.
    assert elapsed < 0.35, f"Expected concurrent speedup, got {elapsed:.3f}s"
    # Each trial got its own cloned ContextManager instance.
    assert len(set(seen_ctx_ids)) == 3
