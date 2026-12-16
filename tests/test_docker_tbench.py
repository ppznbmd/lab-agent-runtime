"""Phase 9 tests: DockerSandboxTools, container cleanup, pass^k metric, and Terminal-Bench oracle verification."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agent_runtime import (
    DockerSandbox,
    DockerSandboxConfig,
    DockerSandboxTools,
    ToolCall,
    ToolErrorCode,
    discover_tbench_tasks,
    pass_pow_k,
    verify_oracle,
)

DOCKER_AVAILABLE = shutil.which("docker") is not None
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_pass_pow_k_math() -> None:
    assert pass_pow_k(3, 3, 3) == 1.0
    assert pass_pow_k(2, 3, 3) == 0.0
    assert pass_pow_k(2, 3, 2) == pytest.approx(1 / 3)
    assert pass_pow_k(2, 4, 2) == pytest.approx(1 / 6)


@pytest.mark.skipif(not DOCKER_AVAILABLE, reason="Docker not installed")
async def test_docker_sandbox_tools_roundtrip_timeout_and_cleanup() -> None:
    cfg = DockerSandboxConfig(image="python:3.12-slim", command_timeout=0.5)
    container_id: str | None = None

    with DockerSandbox(cfg) as sandbox:
        container_id = sandbox.container_id
        assert container_id is not None
        tools = DockerSandboxTools(sandbox)

        w = await tools.execute(
            ToolCall(
                id="1",
                name="write_file",
                arguments={"path": "sub/hello.txt", "content": "hello from container\n"},
            )
        )
        assert not w.is_error

        r = await tools.execute(ToolCall(id="2", name="read_file", arguments={"path": "sub/hello.txt"}))
        assert not r.is_error
        assert r.output == "1 | hello from container"

        r_raw = await tools.execute(
            ToolCall(id="2b", name="read_file", arguments={"path": "sub/hello.txt", "line_numbers": False})
        )
        assert not r_raw.is_error
        assert r_raw.output == "hello from container\n"

        g = await tools.execute(ToolCall(id="2c", name="grep", arguments={"pattern": "container"}))
        assert not g.is_error
        assert "sub/hello.txt:1: hello from container" in g.output

        ff = await tools.execute(ToolCall(id="2d", name="find_files", arguments={"pattern": "*.txt"}))
        assert not ff.is_error
        assert "sub/hello.txt" in ff.output

        ed = await tools.execute(
            ToolCall(
                id="2e",
                name="edit_file",
                arguments={"path": "sub/hello.txt", "target": "container", "replacement": "docker"},
            )
        )
        assert not ed.is_error
        assert "-hello from container" in ed.output
        assert "+hello from docker" in ed.output

        ls = await tools.execute(ToolCall(id="3", name="list_dir", arguments={"path": "sub"}))
        assert not ls.is_error
        assert "hello.txt" in ls.output

        cmd = await tools.execute(
            ToolCall(id="4", name="run_command", arguments={"command": "python3 -c 'print(6 * 7)'"})
        )
        assert not cmd.is_error
        assert "42" in cmd.output

        # Timeout test inside container.
        slow = await tools.execute(
            ToolCall(id="5", name="run_command", arguments={"command": "sleep 30"})
        )
        assert slow.is_error is True
        assert slow.error_code == ToolErrorCode.TIMEOUT

    # Confirm the ephemeral container was cleaned up on exit.
    inspect = subprocess.run(
        ["docker", "inspect", container_id],
        capture_output=True,
        text=True,
    )
    assert inspect.returncode != 0, f"Container {container_id} leaked after context exit!"


@pytest.mark.skipif(not DOCKER_AVAILABLE, reason="Docker not installed")
async def test_all_tbench_tasks_pass_oracle_verification() -> None:
    tasks = discover_tbench_tasks(REPO_ROOT / "tasks")
    assert len(tasks) == 3

    for task in tasks:
        check = await verify_oracle(task)
        assert check.initial_failed_as_expected, (
            f"Task {task.name} unexpectedly passed BEFORE solve.sh:\n{check.initial_output}"
        )
        assert check.oracle_passed, (
            f"Task {task.name} oracle solve.sh FAILED:\n{check.oracle_output}"
        )
