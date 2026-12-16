"""Phase 6 tests: context pruning, safe summarization, pinned goals, and selective history retrieval."""

from __future__ import annotations

import json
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
    ToolResult,
)


def _assert_no_orphan_tool_messages(messages: list[Message]) -> None:
    for idx, msg in enumerate(messages):
        if msg.role == "tool":
            assert idx > 0, "Tool message cannot be the first message"
            prev = messages[idx - 1]
            assert prev.role == "assistant" and prev.tool_calls, (
                f"Orphan tool message at index {idx} preceded by {prev.role}"
            )


async def test_no_compaction_when_within_budget() -> None:
    msgs = [
        Message(role="system", content="You are helpful."),
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello!"),
    ]
    mgr = ContextManager(ContextBudget(max_tokens=500))
    prepared, stats = await mgr.prepare(msgs)
    assert stats is None
    assert prepared == msgs


async def test_prunes_old_tool_outputs_before_summarizing() -> None:
    big = "A" * 2000
    msgs = [
        Message(role="system", content="System prompt"),
        Message(role="user", content="Initial goal"),
        Message(role="assistant", tool_calls=(ToolCall(id="old-1", name="read_file", arguments={"path": "a.log"}),)),
        Message(role="tool", tool_results=(ToolResult(call_id="old-1", name="read_file", output=big),)),
        Message(role="assistant", tool_calls=(ToolCall(id="new-1", name="read_file", arguments={"path": "b.log"}),)),
        Message(role="tool", tool_results=(ToolResult(call_id="new-1", name="read_file", output="recent-ok"),)),
    ]
    mgr = ContextManager(
        ContextBudget(
            max_tokens=300,
            keep_recent_messages=2,
            prune_tool_output_chars=80,
        )
    )
    prepared, stats = await mgr.prepare(msgs)

    assert stats is not None
    assert stats.pruned_tool_outputs == 1
    assert stats.summarized_messages == 0
    assert stats.resulting_tokens < stats.original_tokens
    assert "call_id=old-1" in prepared[3].tool_results[0].output
    assert prepared[-1].tool_results[0].output == "recent-ok"
    _assert_no_orphan_tool_messages(prepared)


async def test_summarization_preserves_pinned_goal_and_tool_pairs() -> None:
    msgs: list[Message] = [
        Message(role="system", content="System instructions."),
        Message(role="user", content="PINNED GOAL: never forget this."),
    ]
    for i in range(6):
        cid = f"c{i}"
        msgs.append(
            Message(
                role="assistant",
                content=f"Step {i} note " + ("x" * 120),
                tool_calls=(ToolCall(id=cid, name="read_file", arguments={"path": f"f{i}.txt"}),),
            )
        )
        msgs.append(
            Message(
                role="tool",
                tool_results=(ToolResult(call_id=cid, name="read_file", output=f"payload-{i} " + ("y" * 300)),),
            )
        )

    async def custom_summarizer(dropped):
        return f"LLM summary of {len(dropped)} messages."

    # keep_recent_messages=3 intentionally lands on a `tool` message to verify safe boundary adjustment.
    mgr = ContextManager(
        ContextBudget(max_tokens=400, keep_recent_messages=3, prune_tool_output_chars=60),
        summarizer=custom_summarizer,
    )
    prepared, stats = await mgr.prepare(msgs)

    assert stats is not None
    assert stats.summarized_messages > 0
    assert stats.used_llm_summary is True
    assert prepared[0].role == "system"
    assert prepared[1].content == "PINNED GOAL: never forget this."
    assert any("LLM summary of" in m.content for m in prepared)
    _assert_no_orphan_tool_messages(prepared)


async def test_selective_history_retrieval_recovers_pruned_detail(tmp_path: Path) -> None:
    # Put a unique token deep inside log1.txt so pruning cuts it from the active window.
    (tmp_path / "log1.txt").write_text(("noise " * 120) + "SECRET_TOKEN=ALPHA-9942" + (" noise" * 120), encoding="utf-8")
    (tmp_path / "log2.txt").write_text("other log " * 200, encoding="utf-8")
    (tmp_path / "log3.txt").write_text("more log " * 200, encoding="utf-8")

    store = StateStore(tmp_path / "state.db")
    trace_dir = tmp_path / "traces"

    try:
        provider = FakeProvider(
            [
                # Step 1: read log1.txt (contains SECRET_TOKEN in the middle)
                ModelResponse(
                    tool_calls=(ToolCall(id="call-log1", name="read_file", arguments={"path": "log1.txt"}),),
                    finish_reason="tool_calls",
                ),
                # Step 2: read log2.txt
                ModelResponse(
                    tool_calls=(ToolCall(id="call-log2", name="read_file", arguments={"path": "log2.txt"}),),
                    finish_reason="tool_calls",
                ),
                # Step 3: read log3.txt -> context exceeds budget and gets compacted!
                ModelResponse(
                    tool_calls=(ToolCall(id="call-log3", name="read_file", arguments={"path": "log3.txt"}),),
                    finish_reason="tool_calls",
                ),
                # Step 4: model realizes log1 was compacted and uses history_search to recover SECRET_TOKEN
                ModelResponse(
                    tool_calls=(ToolCall(id="call-hist", name="history_search", arguments={"query": "ALPHA-9942"}),),
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="Recovered SECRET_TOKEN=ALPHA-9942 via history_search.",
                    finish_reason="stop",
                ),
            ]
        )

        ctx_mgr = ContextManager(
            ContextBudget(
                max_tokens=450,
                keep_recent_messages=2,
                prune_tool_output_chars=80,
            )
        )
        runtime = AgentRuntime(
            provider,
            SandboxTools(tmp_path),
            trace_dir=trace_dir,
            state_store=store,
            context_manager=ctx_mgr,
        )
        result = await runtime.run("Inspect logs and recover SECRET_TOKEN", run_id="ctx-recover")

        assert result.status == "completed"

        # Step 4's prompt was compacted and no longer contained the raw ALPHA-9942 from log1.
        step4_prompt_text = "\n".join(
            m.content + "".join(tr.output for tr in m.tool_results)
            for m in provider.recorded_calls[3]
        )
        assert "ALPHA-9942" not in step4_prompt_text

        # Step 5 received the recovered snippet from history_search!
        step5_tool_msg = provider.recorded_calls[4][-1]
        assert "ALPHA-9942" in step5_tool_msg.tool_results[0].output

        # Trace recorded at least one context_compacted event.
        events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
        assert any(e["event"] == "context_compacted" for e in events)
    finally:
        store.close()


async def test_context_manager_calibrates_from_real_provider_prompt_tokens() -> None:
    mgr = ContextManager(ContextBudget(max_tokens=500, keep_recent_messages=2))
    msgs = [
        Message(role="system", content="System."),
        Message(role="user", content="Goal."),
        Message(role="assistant", tool_calls=(ToolCall(id="c1", name="read_file", arguments={"path": "a.py"}),)),
        Message(role="tool", tool_results=(ToolResult(call_id="c1", name="read_file", output="short"),)),
    ]
    # Uncalibrated local estimate is tiny (< 50 tokens), so no compaction.
    _, stats_before = await mgr.prepare(msgs)
    assert stats_before is None

    # Provider reports actual prompt_tokens=600 (e.g. heavy tool schemas or dense tokens).
    mgr.observe_prompt_usage(msgs, actual_prompt_tokens=600)
    msgs_next = msgs + [
        Message(role="assistant", tool_calls=(ToolCall(id="c2", name="read_file", arguments={"path": "b.py"}),)),
        Message(role="tool", tool_results=(ToolResult(call_id="c2", name="read_file", output="next"),)),
    ]
    assert mgr.estimate_prompt_tokens(msgs_next) > 600
    compacted, stats_after = await mgr.prepare(msgs_next)
    assert stats_after is not None
    assert stats_after.original_tokens > 600
    assert stats_after.summarized_messages > 0
    _assert_no_orphan_tool_messages(compacted)


async def test_structured_extractive_summary_preserves_files_commands_and_errors() -> None:
    msgs = [
        Message(role="system", content="System."),
        Message(role="user", content="Fix the bug."),
        Message(
            role="assistant",
            content="Inspecting app.py and running tests.",
            tool_calls=(
                ToolCall(id="c1", name="read_file", arguments={"path": "app.py"}),
                ToolCall(id="c2", name="edit_file", arguments={"path": "app.py", "target": "a", "replacement": "b"}),
                ToolCall(id="c3", name="run_command", arguments={"command": "pytest -q"}),
            ),
        ),
        Message(
            role="tool",
            tool_results=(
                ToolResult(call_id="c1", name="read_file", output="x" * 600),
                ToolResult(call_id="c2", name="edit_file", output="Edited app.py"),
                ToolResult(
                    call_id="c3",
                    name="run_command",
                    output="exit_code: 1\nFAILED test_app.py",
                    is_error=True,
                    error_code="execution_error",
                ),
            ),
        ),
        Message(role="assistant", tool_calls=(ToolCall(id="c4", name="read_file", arguments={"path": "recent.py"}),)),
        Message(role="tool", tool_results=(ToolResult(call_id="c4", name="read_file", output="recent"),)),
    ]
    mgr = ContextManager(ContextBudget(max_tokens=120, keep_recent_messages=2, prune_tool_output_chars=40))
    compacted, stats = await mgr.prepare(msgs)
    assert stats is not None
    assert stats.summarized_messages > 0
    summary_msg = compacted[2].content
    assert "Files modified: app.py" in summary_msg
    assert "Files/paths inspected: app.py" in summary_msg
    assert "Errors encountered:" in summary_msg
    assert "FAILED test_app.py" in summary_msg
    assert "Inspecting app.py and running tests." in summary_msg
    _assert_no_orphan_tool_messages(compacted)
