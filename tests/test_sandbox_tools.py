"""Unit tests for Phase 2 SandboxTools (filesystem + shell inside workspace)."""

from __future__ import annotations

from pathlib import Path

from agent_runtime import SandboxTools, ToolCall


async def test_filesystem_tools_roundtrip(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)

    write_res = await tools.execute(
        ToolCall(id="1", name="write_file", arguments={"path": "sub/hello.txt", "content": "abc"})
    )
    assert not write_res.is_error
    assert write_res.error_code is None

    list_res = await tools.execute(
        ToolCall(id="2", name="list_dir", arguments={"path": "."})
    )
    assert not list_res.is_error
    assert "sub/" in list_res.output

    read_res = await tools.execute(
        ToolCall(id="3", name="read_file", arguments={"path": "sub/hello.txt"})
    )
    assert not read_res.is_error
    assert read_res.output == "abc"


async def test_run_command_returns_stdout_and_exit_code(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)
    res = await tools.execute(
        ToolCall(id="1", name="run_command", arguments={"command": "echo hi-from-sandbox"})
    )
    assert not res.is_error
    assert "exit_code: 0" in res.output
    assert "hi-from-sandbox" in res.output


async def test_edit_file_replaces_exact_block_and_guards_ambiguity(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)
    (tmp_path / "code.py").write_text("x = 1\ny = 1\n", encoding="utf-8")

    # Ambiguous target without replace_all fails cleanly.
    amb = await tools.execute(
        ToolCall(id="1", name="edit_file", arguments={"path": "code.py", "target": "1", "replacement": "2"})
    )
    assert amb.is_error is True

    # Exact unique target succeeds.
    ok = await tools.execute(
        ToolCall(
            id="2",
            name="edit_file",
            arguments={"path": "code.py", "target": "y = 1", "replacement": "y = 42"},
        )
    )
    assert not ok.is_error
    assert (tmp_path / "code.py").read_text(encoding="utf-8") == "x = 1\ny = 42\n"
