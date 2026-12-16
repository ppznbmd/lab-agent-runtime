"""Phase 9 Docker sandbox: isolated ephemeral container execution backend for agents."""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .tool_layer import ToolDefinition, ToolPermission, ToolPolicy, ToolRegistry
from .tools import (
    DEFAULT_IGNORED_DIRS,
    EditFileArgs,
    FindFilesArgs,
    GrepArgs,
    ListDirArgs,
    ReadFileArgs,
    RunCommandArgs,
    WriteFileArgs,
    apply_edit,
    format_file_slice,
)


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
                description=(
                    "Read a UTF-8 file inside the container workspace with optional line "
                    "pagination (offset/limit) and line numbers."
                ),
                args_schema=ReadFileArgs,
                handler=self._read_file,
                permission=ToolPermission.READ,
                timeout=cfg.io_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="grep",
                description=(
                    "Search files in the container workspace for a regex or literal pattern "
                    "and return `path:line: content` matches."
                ),
                args_schema=GrepArgs,
                handler=self._grep,
                permission=ToolPermission.READ,
                timeout=cfg.io_timeout,
                max_output_chars=cfg.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="find_files",
                description="Find files in the container workspace matching a filename glob pattern.",
                args_schema=FindFilesArgs,
                handler=self._find_files,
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
                description=(
                    "Replace an exact text block inside an existing file without rewriting "
                    "the whole file. Returns a compact diff on success."
                ),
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

    async def _read_raw_file(self, path: str) -> str:
        quoted = shlex.quote(path)
        rc, out, err = await self.sandbox.exec_shell(
            f"cat -- {quoted}", timeout=self.sandbox.config.io_timeout
        )
        if rc != 0:
            raise FileNotFoundError(err.strip() or f"Cannot read '{path}'")
        return out

    async def _read_file(self, args: ReadFileArgs) -> str:
        raw = await self._read_raw_file(args.path)
        return format_file_slice(
            raw,
            offset=args.offset,
            limit=args.limit,
            line_numbers=args.line_numbers,
        )

    async def _grep(self, args: GrepArgs) -> str:
        script = (
            "import fnmatch, json, os, re, sys\n"
            "from pathlib import Path\n"
            "cfg = json.loads(sys.stdin.read())\n"
            "root = Path(cfg['path'])\n"
            "if not root.exists():\n"
            "    sys.stderr.write(f\"Path does not exist: {cfg['path']}\\n\")\n"
            "    sys.exit(2)\n"
            "flags = re.IGNORECASE if cfg['ignore_case'] else 0\n"
            "pat = re.escape(cfg['pattern']) if cfg['literal'] else cfg['pattern']\n"
            "try:\n"
            "    rx = re.compile(pat, flags)\n"
            "except re.error as exc:\n"
            "    sys.stderr.write(f\"Invalid regex pattern: {exc}\\n\")\n"
            "    sys.exit(3)\n"
            "ignored = set(cfg['ignored'])\n"
            "files = [root] if root.is_file() else []\n"
            "if root.is_dir():\n"
            "    for dp, dns, fns in os.walk(root):\n"
            "        dns[:] = sorted(d for d in dns if d not in ignored)\n"
            "        for fn in sorted(fns):\n"
            "            files.append(Path(dp) / fn)\n"
            "matches = []\n"
            "truncated = False\n"
            "for fp in files:\n"
            "    if cfg['glob'] and not fnmatch.fnmatch(fp.name, cfg['glob']):\n"
            "        continue\n"
            "    try:\n"
            "        raw = fp.read_bytes()\n"
            "    except OSError:\n"
            "        continue\n"
            "    if b'\\x00' in raw[:8192]:\n"
            "        continue\n"
            "    text = raw.decode('utf-8', errors='replace')\n"
            "    rel = fp.as_posix().lstrip('./') if fp.as_posix().startswith('./') else fp.as_posix()\n"
            "    for ln_no, line in enumerate(text.splitlines(), 1):\n"
            "        if rx.search(line):\n"
            "            matches.append(f'{rel}:{ln_no}: {line}')\n"
            "            if len(matches) >= cfg['max_matches']:\n"
            "                truncated = True\n"
            "                break\n"
            "    if truncated:\n"
            "        break\n"
            "if not matches:\n"
            "    print(f\"No matches found for '{cfg['pattern']}'.\")\n"
            "else:\n"
            "    if truncated:\n"
            "        matches.append(f\"[truncated at {cfg['max_matches']} matches; narrow path, glob, or pattern]\")\n"
            "    print('\\n'.join(matches))\n"
        )
        payload = json.dumps(
            {
                "pattern": args.pattern,
                "path": args.path,
                "glob": args.glob,
                "ignore_case": args.ignore_case,
                "literal": args.literal,
                "max_matches": args.max_matches,
                "ignored": sorted(DEFAULT_IGNORED_DIRS),
            }
        ).encode("utf-8")
        rc, out, err = await self.sandbox.exec_shell(
            f"python3 -c {shlex.quote(script)}",
            stdin_bytes=payload,
            timeout=self.sandbox.config.io_timeout,
        )
        if rc == 2:
            raise FileNotFoundError(err.strip() or f"Path does not exist: {args.path}")
        if rc == 3:
            raise ValueError(err.strip() or f"Invalid regex pattern: {args.pattern}")
        if rc != 0:
            raise RuntimeError(err.strip() or f"grep failed with exit code {rc}")
        return out.rstrip("\n")

    async def _find_files(self, args: FindFilesArgs) -> str:
        script = (
            "import fnmatch, json, os, sys\n"
            "from pathlib import Path\n"
            "cfg = json.loads(sys.stdin.read())\n"
            "root = Path(cfg['path'])\n"
            "if not root.exists():\n"
            "    sys.stderr.write(f\"Directory does not exist: {cfg['path']}\\n\")\n"
            "    sys.exit(2)\n"
            "if not root.is_dir():\n"
            "    sys.stderr.write(f\"Path is not a directory: {cfg['path']}\\n\")\n"
            "    sys.exit(3)\n"
            "ignored = set(cfg['ignored'])\n"
            "found = []\n"
            "truncated = False\n"
            "for dp, dns, fns in os.walk(root):\n"
            "    dns[:] = sorted(d for d in dns if d not in ignored)\n"
            "    for fn in sorted(fns):\n"
            "        fp = Path(dp) / fn\n"
            "        rel = fp.as_posix().lstrip('./') if fp.as_posix().startswith('./') else fp.as_posix()\n"
            "        if fnmatch.fnmatch(fn, cfg['pattern']) or fnmatch.fnmatch(rel, cfg['pattern']):\n"
            "            found.append(rel)\n"
            "            if len(found) >= cfg['max_results']:\n"
            "                truncated = True\n"
            "                break\n"
            "    if truncated:\n"
            "        break\n"
            "if not found:\n"
            "    print(f\"No files matched pattern '{cfg['pattern']}'.\")\n"
            "else:\n"
            "    if truncated:\n"
            "        found.append(f\"[truncated at {cfg['max_results']} files; narrow path or pattern]\")\n"
            "    print('\\n'.join(found))\n"
        )
        payload = json.dumps(
            {
                "path": args.path,
                "pattern": args.pattern,
                "max_results": args.max_results,
                "ignored": sorted(DEFAULT_IGNORED_DIRS),
            }
        ).encode("utf-8")
        rc, out, err = await self.sandbox.exec_shell(
            f"python3 -c {shlex.quote(script)}",
            stdin_bytes=payload,
            timeout=self.sandbox.config.io_timeout,
        )
        if rc == 2:
            raise FileNotFoundError(err.strip() or f"Directory does not exist: {args.path}")
        if rc == 3:
            raise NotADirectoryError(err.strip() or f"Path is not a directory: {args.path}")
        if rc != 0:
            raise RuntimeError(err.strip() or f"find_files failed with exit code {rc}")
        return out.rstrip("\n")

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
        original = await self._read_raw_file(args.path)
        updated, summary = apply_edit(
            args.path,
            original,
            args.target,
            args.replacement,
            replace_all=args.replace_all,
        )
        await self._write_file(WriteFileArgs(path=args.path, content=updated))
        return summary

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
