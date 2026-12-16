"""Phase 10 slice A: multi-turn sessions, turn cancellation with transcript repair, and the chat REPL."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    ContextBudget,
    ContextManager,
    FakeProvider,
    Message,
    ModelResponse,
    SandboxTools,
    StateStore,
    ToolCall,
)
from agent_runtime.chat import ChatSession, TerminalRenderer, summarize_tool_call
from agent_runtime.context import _extractive_summary


def _runtime(tmp_path: Path, responses, **kwargs) -> tuple[AgentRuntime, FakeProvider, StateStore]:
    provider = FakeProvider(responses)
    store = kwargs.pop("store", None) or StateStore()
    kwargs.setdefault("trace_dir", None)
    rt = AgentRuntime(provider, SandboxTools(tmp_path), state_store=store, **kwargs)
    return rt, provider, store


def _assert_tool_calls_answered(messages: list[Message]) -> None:
    for idx, msg in enumerate(messages):
        if msg.role == "assistant" and msg.tool_calls:
            assert idx + 1 < len(messages) and messages[idx + 1].role == "tool"
            answered = {r.call_id for r in messages[idx + 1].tool_results}
            assert answered == {tc.id for tc in msg.tool_calls}


async def test_run_turn_keeps_history_across_turns(tmp_path: Path) -> None:
    rt, provider, _ = _runtime(
        tmp_path, [ModelResponse(content="first"), ModelResponse(content="second")]
    )
    r1 = await rt.run_turn("hello")
    r2 = await rt.run_turn("again")

    assert r1.run_id == r2.run_id
    assert (r1.final_output, r2.final_output) == ("first", "second")
    roles = [m.role for m in provider.recorded_calls[-1]]
    assert roles == ["system", "user", "assistant", "user"]


async def test_each_turn_gets_fresh_step_budget(tmp_path: Path) -> None:
    call = lambda i: ModelResponse(  # noqa: E731
        tool_calls=(ToolCall(id=f"c{i}", name="list_dir", arguments={"path": "."}),)
    )
    rt, _, _ = _runtime(
        tmp_path,
        [call(1), call(2), ModelResponse(content="done 1"), call(3), call(4), ModelResponse(content="done 2")],
        max_steps=3,
    )
    assert (await rt.run_turn("t1")).status == "completed"
    r2 = await rt.run_turn("t2")
    assert r2.status == "completed" and r2.final_output == "done 2"
    assert rt.session_state.step == 6


async def test_cancel_mid_tool_repairs_transcript(tmp_path: Path) -> None:
    slow = ToolCall(id="slow", name="run_command", arguments={"command": "sleep 5"})
    rt, provider, store = _runtime(
        tmp_path,
        [ModelResponse(tool_calls=(slow,)), ModelResponse(content="recovered")],
    )
    task = asyncio.create_task(rt.run_turn("do something slow"))
    await asyncio.sleep(0.3)
    task.cancel()
    result = await task

    assert result.status == "interrupted"
    _assert_tool_calls_answered(rt.session_messages)
    tool_msg = rt.session_messages[-1]
    assert tool_msg.role == "tool"
    assert tool_msg.tool_results[0].error_code == "interrupted"
    assert store.load_checkpoint(result.run_id).state.status == "interrupted"

    r2 = await rt.run_turn("try again")
    assert r2.status == "completed" and r2.final_output == "recovered"
    _assert_tool_calls_answered(provider.recorded_calls[-1])


async def test_cancel_keeps_results_of_finished_calls(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("A", encoding="utf-8")
    fast = ToolCall(id="fast", name="read_file", arguments={"path": "a.txt"})
    slow = ToolCall(id="slow", name="run_command", arguments={"command": "sleep 5"})
    rt, _, _ = _runtime(tmp_path, [ModelResponse(tool_calls=(fast, slow))])
    task = asyncio.create_task(rt.run_turn("go"))
    await asyncio.sleep(0.3)
    task.cancel()
    await task

    results = {r.call_id: r for r in rt.session_messages[-1].tool_results}
    assert not results["fast"].is_error and "A" in results["fast"].output
    assert results["slow"].error_code == "interrupted"


async def test_reattach_after_crash_mid_batch(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.db")
    rt, _, _ = _runtime(tmp_path, [ModelResponse(content="hi")], store=store)
    run_id = (await rt.run_turn("start")).run_id
    # Simulate a process killed right after the model asked for a tool.
    state = store.load_checkpoint(run_id).state
    state.step += 1
    store.save_run_state(state)
    dangling = Message(
        role="assistant",
        tool_calls=(ToolCall(id="lost", name="list_dir", arguments={"path": "."}),),
        reasoning_content="kept reasoning",
    )
    store.append_message(run_id, 3, dangling)

    rt2, provider2, _ = _runtime(tmp_path, [ModelResponse(content="back")], store=store)
    r = await rt2.run_turn("continue", run_id=run_id)
    assert r.status == "completed" and r.final_output == "back"
    sent = provider2.recorded_calls[-1]
    _assert_tool_calls_answered(sent)
    assert any(m.reasoning_content == "kept reasoning" for m in sent)


async def test_compact_now_and_window_persists_between_turns(tmp_path: Path) -> None:
    filler = "x" * 2000
    responses = [ModelResponse(content=f"reply {i} {filler}") for i in range(6)]
    cm = ContextManager(ContextBudget(max_tokens=100_000, keep_recent_messages=2))
    rt, provider, _ = _runtime(tmp_path, responses, context_manager=cm)
    for i in range(4):
        await rt.run_turn(f"request number {i}")

    stats = await rt.compact_now()
    assert stats is not None and stats.resulting_messages < stats.original_messages
    summary = next(m for m in rt.session_messages if "Compacted" in m.content)
    assert "request number 1" in summary.content

    await rt.run_turn("after compaction")
    sent = provider.recorded_calls[-1]
    assert any("Compacted" in m.content for m in sent)
    assert sent[-1].content == "after compaction"


def test_recompaction_carries_user_requests_forward() -> None:
    first = _extractive_summary([Message(role="user", content="fix the parser")])
    second = _extractive_summary(
        [Message(role="user", content=first), Message(role="user", content="now add tests")]
    )
    assert "fix the parser" in second and "now add tests" in second
    assert second.count("Compacted execution history") == 1


async def test_chat_session_commands_and_resume(tmp_path: Path) -> None:
    out = io.StringIO()
    renderer = TerminalRenderer(out, color=False)
    store = StateStore()
    rt, _, _ = _runtime(
        tmp_path,
        [ModelResponse(content="one"), ModelResponse(content="two")],
        store=store,
        on_trace_event=renderer.on_trace_event,
        trace_dir=tmp_path / "traces",
    )
    session = ChatSession(rt, store, renderer, tmp_path)
    inputs = iter(["hello", "/status", "/new", "second session", "/resume", "/exit"])

    async def read_input() -> str:
        return next(inputs)

    assert await session.repl(read_input) == 0
    text = out.getvalue()
    assert "one" in text and "two" in text
    assert "session    run-" in text
    assert text.count("run-") >= 3  # status line + two listed sessions

    first_id = store.list_runs(workspace=str(tmp_path))[-1].run_id
    assert session._attach(first_id)
    assert rt.session_state.run_id == first_id


def test_summarize_tool_call_labels() -> None:
    assert summarize_tool_call("read_file", {"path": "a.py", "offset": 10, "limit": 5}) == "read_file a.py:10-14"
    assert summarize_tool_call("run_command", {"command": "pytest -q"}) == "$ pytest -q"
    assert summarize_tool_call("edit_file", {"path": "b.py", "target": "x"}) == "edit_file b.py"
