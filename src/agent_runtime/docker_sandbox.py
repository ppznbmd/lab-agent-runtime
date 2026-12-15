"""Phase 9 Docker sandbox: isolated ephemeral container execution backend for agents."""

from __future__ import annotations

import asyncio
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tool_layer import ToolDefinition, ToolPermission, ToolPolicy, ToolRegistry
from .tools import EditFileArgs, ListDirArgs, ReadFileArgs, RunCommandArgs, WriteFileArgs


@dataclass(frozen=True)
class DockerSandboxConfig:
    image: str = "python:3.12-slim"
    workdir: str = "/workspace"
    memory_limit: str = "512m"
    cpus: str = "1.0"
    pids_limit: int = 128
    network_mode: str = "none"
    command_timeout: float = 30.0
    io_timeout: float = 10.0
    max_output_chars: int = 20_000


def build_docker_image(dockerfile_dir: Path | str, tag: str) -> None:
    """Build a Docker image from `dockerfile_dir` with the given tag."""
    proc = subprocess.run(
        ["docker", "build", "-q", "-t", tag, str(Path(dockerfile_dir).resolve())],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"docker build failed for {dockerfile_dir} (tag={tag}):\n{proc.stderr or proc.stdout}"
        )


class DockerSandbox:
    """Manages an isolated ephemeral Docker container with guaranteed cleanup."""

    def __init__(self, config: DockerSandboxConfig | None = None):
        self.config = config or DockerSandboxConfig()
        self.container_id: str | None = None

    def start(self) -> str:
        if self.container_id is not None:
            return self.container_id
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--init",
            "--memory",
            self.config.memory_limit,
            "--cpus",
            self.config.cpus,
            "--pids-limit",
            str(self.config.pids_limit),
            "--network",
            self.config.network_mode,
            "-w",
            self.config.workdir,
            self.config.image,
            "sleep",
            "infinity",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start Docker sandbox: {proc.stderr or proc.stdout}")
        self.container_id = proc.stdout.strip()
        return self.container_id

    def stop(self) -> None:
        if self.container_id is None:
            return
        cid = self.container_id
        self.container_id = None
        subprocess.run(
            ["docker", "rm", "-f", cid],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def copy_to(self, local_path: Path | str, container_path: str) -> None:
        if self.container_id is None:
            raise RuntimeError("DockerSandbox is not started.")
        parent = str(Path(container_path).parent)
        subprocess.run(
            ["docker", "exec", self.container_id, "mkdir", "-p", parent],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        proc = subprocess.run(
            ["docker", "cp", str(Path(local_path).resolve()), f"{self.container_id}:{container_path}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"docker cp failed: {proc.stderr or proc.stdout}")

    def copy_from(self, container_path: str, local_path: Path | str) -> None:
        if self.container_id is None:
            raise RuntimeError("DockerSandbox is not started.")
        dest = Path(local_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["docker", "cp", f"{self.container_id}:{container_path}", str(dest)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"docker cp (from) failed: {proc.stderr or proc.stdout}")

    async def exec_shell(
        self,
        command: str,
        *,
        stdin_bytes: bytes | None = None,
        timeout: float | None = None,
    ) -> tuple[int, str, str]:
        if self.container_id is None:
            raise RuntimeError("DockerSandbox is not started.")

        args = ["docker", "exec"]
        if stdin_bytes is not None:
            args.append("-i")
        args.extend([self.container_id, "/bin/sh", "-c", command])

        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        effective_timeout = timeout if timeout is not None else self.config.command_timeout
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=stdin_bytes),
                timeout=effective_timeout,
            )
        except BaseException:
            if proc.returncode is None:
                proc.kill()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    pass
            raise

        return (
            int(proc.returncode or 0),
            stdout.decode("utf-8", errors="replace"),
            stderr.decode("utf-8", errors="replace"),
        )

    def __enter__(self) -> DockerSandbox:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


class DockerSandboxTools(ToolRegistry):
    """Same tool interface as SandboxTools, but executing inside an isolated Docker container."""

    def __init__(
        self,
        sandbox: DockerSandbox,
        *,
        policy: ToolPolicy | None = None,
    ):
        super().__init__(policy=policy)
        self.sandbox = sandbox
        cfg = sandbox.config

        self.register(
            ToolDefinition(
                name="list_dir",
                description="List files and directories inside a path relative to the container workspace.",
                args_schema=ListDirArgs,
                handler=self._list_dir,
                permission=ToolPermission.READ,
                timeout=cfg.io_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="read_file",
                description="Read the UTF-8 contents of a file inside the container workspace.",
                args_schema=ReadFileArgs,
                handler=self._read_file,
                permission=ToolPermission.READ,
                timeout=cfg.io_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="write_file",
                description="Write UTF-8 text to a file inside the container workspace (overwrites if it exists).",
                args_schema=WriteFileArgs,
                handler=self._write_file,
                permission=ToolPermission.WRITE,
                timeout=cfg.io_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="edit_file",
                description="Replace an exact text block inside an existing file without rewriting the whole file.",
                args_schema=EditFileArgs,
                handler=self._edit_file,
                permission=ToolPermission.WRITE,
                timeout=cfg.io_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="run_command",
                description="Execute a shell command inside the isolated container workspace.",
                args_schema=RunCommandArgs,
                handler=self._run_command,
                permission=ToolPermission.EXEC,
                timeout=cfg.command_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )

    async def _list_dir(self, args: ListDirArgs) -> str:
        quoted = shlex.quote(args.path)
        rc, out, err = await self.sandbox.exec_shell(
            f"ls -1Ap {quoted}", timeout=self.sandbox.config.io_timeout
        )
        if rc != 0:
            raise FileNotFoundError(err.strip() or f"Cannot list '{args.path}'")
        return out.strip() or "(empty directory)"

    async def _read_file(self, args: ReadFileArgs) -> str:
        quoted = shlex.quote(args.path)
        rc, out, err = await self.sandbox.exec_shell(
            f"cat -- {quoted}", timeout=self.sandbox.config.io_timeout
        )
        if rc != 0:
            raise FileNotFoundError(err.strip() or f"Cannot read '{args.path}'")
        return out

    async def _write_file(self, args: WriteFileArgs) -> str:
        quoted = shlex.quote(args.path)
        rc, _out, err = await self.sandbox.exec_shell(
            f'mkdir -p "$(dirname {quoted})" && cat > {quoted}',
            stdin_bytes=args.content.encode("utf-8"),
            timeout=self.sandbox.config.io_timeout,
        )
        if rc != 0:
            raise OSError(err.strip() or f"Failed to write '{args.path}'")
        return f"Wrote {len(args.content)} characters to {args.path}"

    async def _edit_file(self, args: EditFileArgs) -> str:
        original = await self._read_file(ReadFileArgs(path=args.path))
        count = original.count(args.target)
        if count == 0:
            raise ValueError(f"Target block not found in {args.path}.")
        if count > 1 and not args.replace_all:
            raise ValueError(
                f"Target block matched {count} times in {args.path}. "
                "Provide more surrounding context or set replace_all=true."
            )
        updated = (
            original.replace(args.target, args.replacement)
            if args.replace_all
            else original.replace(args.target, args.replacement, 1)
        )
        await self._write_file(WriteFileArgs(path=args.path, content=updated))
        replaced = count if args.replace_all else 1
        return f"Edited {args.path} ({replaced} replacement(s), {len(updated)} chars total)."

    async def _run_command(self, args: RunCommandArgs) -> str:
        rc, out, err = await self.sandbox.exec_shell(
            args.command, timeout=self.sandbox.config.command_timeout
        )
        parts = [f"exit_code: {rc}"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return "\n".join(parts)
