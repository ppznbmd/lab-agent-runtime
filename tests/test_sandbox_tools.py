"""Unit tests for Phase 1 SandboxTools."""

from __future__ import annotations

from pathlib import Path

from agent_runtime.tools import SandboxTools


async def test_filesystem_tools_roundtrip(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)

    write_res = await tools.execute("1", "write_file", {"path": "sub/hello.txt", "content": "abc"})
    assert not write_res.is_error

    list_res = await tools.execute("2", "list_dir", {"path": "."})
    assert not list_res.is_error
    assert "sub/" in list_res.output

    read_res = await tools.execute("3", "read_file", {"path": "sub/hello.txt"})
    assert not read_res.is_error
    assert read_res.output == "abc"


async def test_run_command_returns_stdout_and_exit_code(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)
    res = await tools.execute("1", "run_command", {"command": "echo hi-from-sandbox"})
    assert not res.is_error
    assert "exit_code: 0" in res.output
    assert "hi-from-sandbox" in res.output
