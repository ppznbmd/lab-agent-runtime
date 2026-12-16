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
    assert read_res.output == "1 | abc"

    raw_res = await tools.execute(
        ToolCall(id="4", name="read_file", arguments={"path": "sub/hello.txt", "line_numbers": False})
    )
    assert not raw_res.is_error
    assert raw_res.output == "abc"


async def test_read_file_pagination_and_bounds(tmp_path: Path) -> None:
    tools = SandboxTools(tmp_path)
    (tmp_path / "lines.txt").write_text(
        "\n".join(f"line-{i}" for i in range(1, 11)) + "\n", encoding="utf-8"
    )

    page = await tools.execute(
        ToolCall(id="1", name="read_file", arguments={"path": "lines.txt", "offset": 3, "limit": 3})
    )
    assert not page.is_error
    assert "3 | line-3" in page.output
    assert "5 | line-5" in page.output
    assert "6 | line-6" not in page.output
    assert "[lines 3-5 of 10; pass offset=6 to read more]" in page.output

    past = await tools.execute(
        ToolCall(id="2", name="read_file", arguments={"path": "lines.txt", "offset": 50})
    )
    assert not past.is_error
    assert "past end of file (10 lines total)" in past.output


async def test_grep_and_find_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text(
        "def compute_total(x):\n    return x + 1\n", encoding="utf-8"
    )
    (tmp_path / "src" / "notes.md").write_text("Compute_Total docs\n", encoding="utf-8")
    (tmp_path / "src" / "bin.dat").write_bytes(b"\x00\x01compute_total\x02")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("compute_total\n", encoding="utf-8")

    tools = SandboxTools(tmp_path)

    # Regex grep with glob filter ignores .git and binary files.
    g1 = await tools.execute(
        ToolCall(
            id="1",
            name="grep",
            arguments={"pattern": r"def\s+compute_\w+", "glob": "*.py"},
        )
    )
    assert not g1.is_error
    assert "src/app.py:1: def compute_total(x):" in g1.output
    assert ".git" not in g1.output
    assert "bin.dat" not in g1.output

    # Case-insensitive grep hits both .py and .md.
    g2 = await tools.execute(
        ToolCall(
            id="2",
            name="grep",
            arguments={"pattern": "compute_total", "ignore_case": True},
        )
    )
    assert not g2.is_error
    assert "src/app.py:1:" in g2.output
    assert "src/notes.md:1:" in g2.output
    assert "bin.dat" not in g2.output

    # find_files matches pattern and ignores .git.
    ff = await tools.execute(
        ToolCall(id="3", name="find_files", arguments={"pattern": "*.py"})
    )
    assert not ff.is_error
    assert ff.output == "src/app.py"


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

    # Ambiguous target without replace_all fails cleanly with matching line numbers.
    amb = await tools.execute(
        ToolCall(id="1", name="edit_file", arguments={"path": "code.py", "target": "1", "replacement": "2"})
    )
    assert amb.is_error is True
    assert "lines 1, 2" in amb.output

    # Mismatched target returns closest-match hint with line number.
    miss = await tools.execute(
        ToolCall(id="2", name="edit_file", arguments={"path": "code.py", "target": "y = 100", "replacement": "y = 42"})
    )
    assert miss.is_error is True
    assert "Closest matches" in miss.output
    assert "Near line 2" in miss.output

    # Exact unique target succeeds and includes a compact unified diff.
    ok = await tools.execute(
        ToolCall(
            id="3",
            name="edit_file",
            arguments={"path": "code.py", "target": "y = 1", "replacement": "y = 42"},
        )
    )
    assert not ok.is_error
    assert "-y = 1" in ok.output
    assert "+y = 42" in ok.output
    assert (tmp_path / "code.py").read_text(encoding="utf-8") == "x = 1\ny = 42\n"
