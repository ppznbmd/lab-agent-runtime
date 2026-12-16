"""Phase 2 tests: validation, structured error codes, permissions, sandbox escape, and timeout cleanup."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    CommandPolicy,
    FakeProvider,
    ModelResponse,
    SandboxTools,
    ToolCall,
    ToolErrorCode,
    ToolPolicy,
)


async def test_unknown_tool_has_structured_error_code(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)
    res = await tools.execute(ToolCall(id="1", name="delete_universe", arguments={}))
    assert res.is_error is True
    assert res.error_code == ToolErrorCode.UNKNOWN_TOOL
    assert "Available tools:" in res.output


async def test_malformed_json_arguments_returns_invalid_json(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)
    res = await tools.execute(
        ToolCall(
            id="1",
            name="read_file",
            arguments={},
            raw_arguments="{not valid json",
            parse_error="Malformed JSON arguments: Expecting property name",
        )
    )
    assert res.is_error is True
    assert res.error_code == ToolErrorCode.INVALID_JSON
    assert "valid JSON object" in res.output


async def test_validation_errors_missing_wrong_type_and_extra_field(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)

    missing = await tools.execute(ToolCall(id="1", name="read_file", arguments={}))
    assert missing.is_error is True
    assert missing.error_code == ToolErrorCode.VALIDATION_ERROR
    assert "path" in missing.output

    wrong_type = await tools.execute(ToolCall(id="2", name="read_file", arguments={"path": 12345}))
    assert wrong_type.is_error is True
    assert wrong_type.error_code == ToolErrorCode.VALIDATION_ERROR

    extra_field = await tools.execute(
        ToolCall(id="3", name="list_dir", arguments={"path": ".", "recursive": True})
    )
    assert extra_field.is_error is True
    assert extra_field.error_code == ToolErrorCode.VALIDATION_ERROR
    assert "recursive" in extra_field.output


async def test_read_only_policy_blocks_write_and_exec(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("ok", encoding="utf-8")
    tools = SandboxTools(tmp_path, policy=ToolPolicy.read_only())

    read_res = await tools.execute(ToolCall(id="1", name="read_file", arguments={"path": "a.txt"}))
    assert read_res.is_error is False

    write_res = await tools.execute(
        ToolCall(id="2", name="write_file", arguments={"path": "b.txt", "content": "nope"})
    )
    assert write_res.is_error is True
    assert write_res.error_code == ToolErrorCode.PERMISSION_DENIED

    exec_res = await tools.execute(
        ToolCall(id="3", name="run_command", arguments={"command": "echo hi"})
    )
    assert exec_res.is_error is True
    assert exec_res.error_code == ToolErrorCode.PERMISSION_DENIED


async def test_sandbox_blocks_path_traversal_absolute_and_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("top-secret", encoding="utf-8")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    escape_link = workspace / "link.txt"
    escape_link.symlink_to(outside)

    tools = SandboxTools(workspace)

    rel_escape = await tools.execute(
        ToolCall(id="1", name="read_file", arguments={"path": "../outside.txt"})
    )
    assert rel_escape.is_error is True
    assert rel_escape.error_code == ToolErrorCode.PERMISSION_DENIED

    abs_escape = await tools.execute(
        ToolCall(id="2", name="read_file", arguments={"path": str(outside)})
    )
    assert abs_escape.is_error is True
    assert abs_escape.error_code == ToolErrorCode.PERMISSION_DENIED

    symlink_escape = await tools.execute(
        ToolCall(id="3", name="read_file", arguments={"path": "link.txt"})
    )
    assert symlink_escape.is_error is True
    assert symlink_escape.error_code == ToolErrorCode.PERMISSION_DENIED


async def test_command_policy_blocks_dangerous_and_disallowed_commands(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)

    sudo_res = await tools.execute(
        ToolCall(id="1", name="run_command", arguments={"command": "sudo ls"})
    )
    assert sudo_res.is_error is True
    assert sudo_res.error_code == ToolErrorCode.PERMISSION_DENIED

    rm_res = await tools.execute(
        ToolCall(id="2", name="run_command", arguments={"command": "rm -rf /"})
    )
    assert rm_res.is_error is True
    assert rm_res.error_code == ToolErrorCode.PERMISSION_DENIED

    strict_tools = SandboxTools(
        tmp_path,
        command_policy=CommandPolicy(allowed_prefixes=("python", "pytest")),
    )
    blocked = await strict_tools.execute(
        ToolCall(id="3", name="run_command", arguments={"command": "echo not-allowed"})
    )
    assert blocked.is_error is True
    assert blocked.error_code == ToolErrorCode.PERMISSION_DENIED


async def test_command_timeout_kills_process_group(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    tools = SandboxTools(tmp_path, command_timeout=0.25)

    cmd = (
        f'{sys.executable} -c "'
        f"import os, pathlib, time; "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        f'time.sleep(30)"'
    )
    res = await tools.execute(ToolCall(id="1", name="run_command", arguments={"command": cmd}))
    assert res.is_error is True
    assert res.error_code == ToolErrorCode.TIMEOUT

    # Give the OS a brief moment to reap the killed child process.
    await asyncio.sleep(0.05)
    if pid_file.exists():
        pid = int(pid_file.read_text().strip())
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        assert alive is False, f"Timed-out child process {pid} is still alive!"


async def test_output_truncation(tmp_path: Path) -> None:
    payload = "START_MARKER\n" + ("x" * 500) + "\nEND_TRACEBACK_MARKER"
    (tmp_path / "big.txt").write_text(payload, encoding="utf-8")
    tools = SandboxTools(tmp_path, max_output_chars=120)

    res = await tools.execute(
        ToolCall(id="1", name="read_file", arguments={"path": "big.txt", "line_numbers": False})
    )
    assert res.is_error is False
    assert "START_MARKER" in res.output
    assert "END_TRACEBACK_MARKER" in res.output
    assert f"[output truncated: omitted {len(payload) - 120} of {len(payload)} chars]" in res.output


async def test_agent_recovers_from_validation_error_and_records_error_code(tmp_path: Path) -> None:
    (tmp_path / "data.txt").write_text("secret=42", encoding="utf-8")
    trace_dir = tmp_path / "traces"

    provider = FakeProvider(
        [
            # Step 1: model passes wrong argument name ("file" instead of "path")
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="read_file", arguments={"file": "data.txt"}),),
                finish_reason="tool_calls",
            ),
            # Step 2: model reads validation error and retries with correct schema
            ModelResponse(
                tool_calls=(ToolCall(id="c2", name="read_file", arguments={"path": "data.txt"}),),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                content="The value is 42.",
                finish_reason="stop",
            ),
        ]
    )

    runtime = AgentRuntime(provider, SandboxTools(tmp_path), trace_dir=trace_dir)
    result = await runtime.run("Read data.txt", run_id="recover-val")

    assert result.status == "completed"
    assert result.steps == 3
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert tool_events[0]["is_error"] is True
    assert tool_events[0]["error_code"] == ToolErrorCode.VALIDATION_ERROR
    assert tool_events[1]["is_error"] is False
    assert tool_events[1]["error_code"] is None
