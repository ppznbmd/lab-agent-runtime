"""Phase 2 sandbox tools built on top of the generic ToolRegistry."""

from __future__ import annotations

import asyncio
import os
import re
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from .tool_layer import ToolDefinition, ToolPermission, ToolPolicy, ToolRegistry


class SandboxPathError(PermissionError):
    """Raised when a path escapes the configured workspace sandbox."""


class ListDirArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(
        default=".",
        description="Relative directory path inside the workspace (default: '.').",
    )


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(
        ...,
        min_length=1,
        description="Relative path to the UTF-8 file to read inside the workspace.",
    )


class WriteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(
        ...,
        min_length=1,
        description="Relative path to the UTF-8 file to write inside the workspace.",
    )
    content: str = Field(..., description="Full UTF-8 text content to write.")


class EditFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(
        ...,
        min_length=1,
        description="Path to the UTF-8 file to edit inside the workspace.",
    )
    target: str = Field(
        ...,
        min_length=1,
        description="Exact substring to replace (must match existing file contents).",
    )
    replacement: str = Field(..., description="Replacement text for the matched target.")
    replace_all: bool = Field(
        default=False,
        description="If false (default), fails when target appears more than once to prevent accidental edits.",
    )


class RunCommandArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str = Field(
        ...,
        min_length=1,
        description="Shell command to execute inside the workspace directory.",
    )


DEFAULT_BLOCKED_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sudo usage", re.compile(r"(^|[;&|\s])sudo(\s|$)")),
    ("destructive root rm", re.compile(r"\brm\s+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r)\s+(/(\s|$)|/\*)")),
    ("filesystem format", re.compile(r"\bmkfs(\.\w+)?\b")),
    ("system shutdown/reboot", re.compile(r"\b(shutdown|reboot|poweroff|halt)\b")),
    ("fork bomb", re.compile(r":\(\)\s*\{.*:\|:&.*\};:")),
)


@dataclass(frozen=True)
class CommandPolicy:
    """Host-safety guardrails for shell commands when running outside a container."""

    blocked_patterns: tuple[tuple[str, re.Pattern[str]], ...] = DEFAULT_BLOCKED_COMMAND_PATTERNS
    allowed_prefixes: tuple[str, ...] | None = None

    def check(self, command: str) -> str | None:
        stripped = command.strip()
        if not stripped:
            return "Command cannot be empty."
        for label, pattern in self.blocked_patterns:
            if pattern.search(stripped):
                return f"Command blocked by host safety policy ({label})."
        if self.allowed_prefixes is not None:
            if not any(
                stripped == prefix or stripped.startswith(f"{prefix} ")
                for prefix in self.allowed_prefixes
            ):
                allowed = ", ".join(self.allowed_prefixes)
                return f"Command is not in allowed prefixes ({allowed})."
        return None


def resolve_sandbox_path(workspace: Path, raw_path: str) -> Path:
    """Resolve a path and guarantee it remains inside `workspace` (including symlinks)."""
    workspace_root = workspace.resolve()
    candidate = Path(raw_path)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (workspace_root / candidate).resolve()

    if not resolved.is_relative_to(workspace_root):
        raise SandboxPathError(
            f"Path '{raw_path}' escapes workspace '{workspace_root}'."
        )
    return resolved


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


class SandboxTools(ToolRegistry):
    """Filesystem and shell toolset operating strictly inside a workspace directory."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        policy: ToolPolicy | None = None,
        command_policy: CommandPolicy | None = None,
        command_timeout: float = 30.0,
        io_timeout: float = 10.0,
        max_output_chars: int = 20_000,
    ):
        super().__init__(policy=policy)
        self.workspace = Path(workspace).resolve()
        self.command_policy = command_policy or CommandPolicy()
        self.command_timeout = command_timeout
        self.io_timeout = io_timeout
        self.max_output_chars = max_output_chars

        self.register(
            ToolDefinition(
                name="list_dir",
                description="List files and directories inside a path relative to the workspace.",
                args_schema=ListDirArgs,
                handler=self._list_dir,
                permission=ToolPermission.READ,
                timeout=self.io_timeout,
                max_output_chars=self.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="read_file",
                description="Read the UTF-8 contents of a file inside the workspace.",
                args_schema=ReadFileArgs,
                handler=self._read_file,
                permission=ToolPermission.READ,
                timeout=self.io_timeout,
                max_output_chars=self.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="write_file",
                description="Write UTF-8 text to a file inside the workspace (overwrites if it exists).",
                args_schema=WriteFileArgs,
                handler=self._write_file,
                permission=ToolPermission.WRITE,
                timeout=self.io_timeout,
                max_output_chars=self.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="edit_file",
                description="Replace an exact text block inside an existing file without rewriting the whole file.",
                args_schema=EditFileArgs,
                handler=self._edit_file,
                permission=ToolPermission.WRITE,
                timeout=self.io_timeout,
                max_output_chars=self.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="run_command",
                description="Execute a shell command inside the workspace directory and return stdout, stderr, and exit code.",
                args_schema=RunCommandArgs,
                handler=self._run_command,
                permission=ToolPermission.EXEC,
                timeout=self.command_timeout,
                max_output_chars=self.max_output_chars,
            )
        )

    def _list_dir(self, args: ListDirArgs) -> str:
        target = resolve_sandbox_path(self.workspace, args.path)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {args.path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {args.path}")
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries]
        return "\n".join(lines) if lines else "(empty directory)"

    def _read_file(self, args: ReadFileArgs) -> str:
        target = resolve_sandbox_path(self.workspace, args.path)
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {args.path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: {args.path}")
        return target.read_text(encoding="utf-8")

    def _write_file(self, args: WriteFileArgs) -> str:
        target = resolve_sandbox_path(self.workspace, args.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-verify after parent creation in case an intermediate symlink was traversed.
        target = resolve_sandbox_path(self.workspace, args.path)
        target.write_text(args.content, encoding="utf-8")
        return f"Wrote {len(args.content)} characters to {args.path}"

    def _edit_file(self, args: EditFileArgs) -> str:
        target = resolve_sandbox_path(self.workspace, args.path)
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {args.path}")
        original = target.read_text(encoding="utf-8")
        count = original.count(args.target)
        if count == 0:
            raise ValueError(f"Target block not found in {args.path}.")
        if count > 1 and not args.replace_all:
            raise ValueError(
                f"Target block matched {count} times in {args.path}. "
                "Provide more surrounding context or set replace_all=true."
            )
        updated = original.replace(args.target, args.replacement) if args.replace_all else original.replace(args.target, args.replacement, 1)
        target.write_text(updated, encoding="utf-8")
        replaced = count if args.replace_all else 1
        return f"Edited {args.path} ({replaced} replacement(s), {len(updated)} chars total)."

    async def _run_command(self, args: RunCommandArgs) -> str:
        denial = self.command_policy.check(args.command)
        if denial is not None:
            raise PermissionError(denial)

        proc = await asyncio.create_subprocess_shell(
            args.command,
            cwd=str(self.workspace),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await proc.communicate()
        except BaseException:
            _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                pass
            raise

        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        parts = [f"exit_code: {proc.returncode}"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return "\n".join(parts)
