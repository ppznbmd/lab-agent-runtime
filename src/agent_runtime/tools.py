"""Phase 2 sandbox tools built on top of the generic ToolRegistry."""

from __future__ import annotations

import asyncio
import difflib
import fnmatch
import os
import re
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from .tool_layer import ToolDefinition, ToolPermission, ToolPolicy, ToolRegistry

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".venv", "venv", "node_modules", ".pytest_cache", ".mypy_cache"}
)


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
    offset: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based starting line number.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        le=2000,
        description="Optional maximum number of lines to return.",
    )
    line_numbers: bool = Field(
        default=True,
        description="Prefix each line with its 1-based line number (default: true).",
    )


class GrepArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern: str = Field(
        ...,
        min_length=1,
        description="Regular expression (or literal string if literal=true) to search for.",
    )
    path: str = Field(
        default=".",
        description="Relative file or directory inside the workspace to search (default: '.').",
    )
    glob: str | None = Field(
        default=None,
        description="Optional filename glob filter, e.g. '*.py'.",
    )
    ignore_case: bool = Field(default=False, description="Perform case-insensitive matching.")
    literal: bool = Field(default=False, description="Treat pattern as a literal substring instead of regex.")
    max_matches: int = Field(
        default=50,
        ge=1,
        le=200,
        description="Maximum number of matching lines to return.",
    )


class FindFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(
        default=".",
        description="Relative directory inside the workspace to search from (default: '.').",
    )
    pattern: str = Field(
        default="*",
        min_length=1,
        description="Filename glob pattern to match, e.g. '*.py' or '*test*'.",
    )
    max_results: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Maximum number of file paths to return.",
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


def format_file_slice(
    content: str,
    *,
    offset: int | None = None,
    limit: int | None = None,
    line_numbers: bool = True,
) -> str:
    """Format file contents with optional 1-based line slicing and line-number prefixes."""
    if not content:
        return "(empty file)" if line_numbers else ""

    lines = content.splitlines()
    total_lines = len(lines)
    start_idx = (offset - 1) if offset is not None else 0
    if start_idx >= total_lines:
        return f"[offset {offset} is past end of file ({total_lines} lines total)]"

    end_idx = min(total_lines, start_idx + limit) if limit is not None else total_lines
    sliced = lines[start_idx:end_idx]

    if not line_numbers:
        if start_idx == 0 and end_idx == total_lines:
            return content
        body = "\n".join(sliced)
    else:
        width = len(str(end_idx))
        body = "\n".join(
            f"{lineno:>{width}} | {line}"
            for lineno, line in enumerate(sliced, start=start_idx + 1)
        )

    if start_idx > 0 or end_idx < total_lines:
        more = f"; pass offset={end_idx + 1} to read more" if end_idx < total_lines else ""
        return f"{body}\n[lines {start_idx + 1}-{end_idx} of {total_lines}{more}]"
    return body


def _find_close_blocks(original: str, target: str, max_hints: int = 2) -> list[tuple[int, float, str]]:
    """Return up to `max_hints` closest candidate line ranges (1-based start, ratio, preview)."""
    orig_lines = original.splitlines()
    target_lines = target.splitlines()
    if not orig_lines or not target_lines:
        return []

    window = len(target_lines)
    norm_target = "\n".join(ln.strip() for ln in target_lines)
    scored: list[tuple[float, int, str]] = []

    if window <= len(orig_lines):
        for i in range(0, len(orig_lines) - window + 1):
            chunk = orig_lines[i : i + window]
            norm_chunk = "\n".join(ln.strip() for ln in chunk)
            ratio = difflib.SequenceMatcher(None, norm_target, norm_chunk).ratio()
            if ratio >= 0.45:
                preview = "\n".join(
                    f"  {i + 1 + off}: {ln}" for off, ln in enumerate(chunk[:5])
                )
                scored.append((ratio, i + 1, preview))

    if not scored:
        # Fallback: match against the first non-empty line of target.
        anchor = next((ln.strip() for ln in target_lines if ln.strip()), "")
        if anchor:
            for i, ln in enumerate(orig_lines):
                ratio = difflib.SequenceMatcher(None, anchor, ln.strip()).ratio()
                if ratio >= 0.5:
                    scored.append((ratio, i + 1, f"  {i + 1}: {ln}"))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen: list[tuple[int, float, str]] = []
    for ratio, start_line, preview in scored:
        if any(abs(start_line - prev_line) < max(2, window) for prev_line, _, _ in chosen):
            continue
        chosen.append((start_line, ratio, preview))
        if len(chosen) >= max_hints:
            break
    return chosen


def apply_edit(
    path: str,
    original: str,
    target: str,
    replacement: str,
    *,
    replace_all: bool = False,
    max_diff_lines: int = 40,
) -> tuple[str, str]:
    """Apply an exact text replacement and return `(updated_text, summary_with_diff)`."""
    count = original.count(target)
    if count == 0:
        hints = _find_close_blocks(original, target)
        msg = f"Target block not found in {path}."
        if hints:
            hint_blocks = "\n".join(
                f"Near line {line} (similarity {ratio:.0%}):\n{preview}"
                for line, ratio, preview in hints
            )
            msg = (
                f"{msg}\nClosest matches in {path} (check indentation/whitespace or call read_file with offset):\n"
                f"{hint_blocks}"
            )
        raise ValueError(msg)

    if count > 1 and not replace_all:
        match_lines: list[int] = []
        pos = 0
        while True:
            idx = original.find(target, pos)
            if idx == -1:
                break
            match_lines.append(original.count("\n", 0, idx) + 1)
            pos = idx + max(1, len(target))
        lines_str = ", ".join(str(ln) for ln in match_lines[:10])
        raise ValueError(
            f"Target block matched {count} times in {path} (lines {lines_str}). "
            "Provide more surrounding context or set replace_all=true."
        )

    updated = (
        original.replace(target, replacement)
        if replace_all
        else original.replace(target, replacement, 1)
    )
    replaced = count if replace_all else 1
    header = f"Edited {path} ({replaced} replacement(s), {len(updated)} chars total)."

    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(),
            updated.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=2,
            lineterm="",
        )
    )
    if not diff_lines:
        return updated, header
    if len(diff_lines) > max_diff_lines:
        omitted = len(diff_lines) - max_diff_lines
        diff_lines = diff_lines[:max_diff_lines] + [f"... ({omitted} more diff lines omitted)"]
    return updated, f"{header}\n```diff\n" + "\n".join(diff_lines) + "\n```"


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
                description=(
                    "Read a UTF-8 file inside the workspace with optional line pagination "
                    "(offset/limit) and line numbers."
                ),
                args_schema=ReadFileArgs,
                handler=self._read_file,
                permission=ToolPermission.READ,
                timeout=self.io_timeout,
                max_output_chars=self.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="grep",
                description=(
                    "Search files in the workspace for a regex or literal pattern and return "
                    "`path:line: content` matches."
                ),
                args_schema=GrepArgs,
                handler=self._grep,
                permission=ToolPermission.READ,
                timeout=self.io_timeout,
                max_output_chars=self.max_output_chars,
            )
        )
        self.register(
            ToolDefinition(
                name="find_files",
                description="Find files in the workspace matching a filename glob pattern.",
                args_schema=FindFilesArgs,
                handler=self._find_files,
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
                description=(
                    "Replace an exact text block inside an existing file without rewriting "
                    "the whole file. Returns a compact diff on success."
                ),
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
        content = target.read_text(encoding="utf-8")
        return format_file_slice(
            content,
            offset=args.offset,
            limit=args.limit,
            line_numbers=args.line_numbers,
        )

    def _iter_workspace_files(self, root: Path) -> list[Path]:
        if root.is_file():
            return [root]
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if d not in DEFAULT_IGNORED_DIRS
            )
            base = Path(dirpath)
            for fname in sorted(filenames):
                candidate = base / fname
                try:
                    resolved = candidate.resolve()
                except OSError:
                    continue
                if resolved.is_relative_to(self.workspace) and resolved.is_file():
                    files.append(candidate)
        return files

    def _grep(self, args: GrepArgs) -> str:
        target = resolve_sandbox_path(self.workspace, args.path)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {args.path}")

        flags = re.IGNORECASE if args.ignore_case else 0
        raw_pattern = re.escape(args.pattern) if args.literal else args.pattern
        try:
            regex = re.compile(raw_pattern, flags)
        except re.error as exc:
            raise ValueError(f"Invalid regex pattern '{args.pattern}': {exc}") from exc

        matches: list[str] = []
        truncated = False
        for file_path in self._iter_workspace_files(target):
            if args.glob and not fnmatch.fnmatch(file_path.name, args.glob):
                continue
            try:
                raw_bytes = file_path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_bytes[:8192]:
                continue
            text = raw_bytes.decode("utf-8", errors="replace")
            rel = file_path.resolve().relative_to(self.workspace).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(f"{rel}:{lineno}: {line}")
                    if len(matches) >= args.max_matches:
                        truncated = True
                        break
            if truncated:
                break

        if not matches:
            return f"No matches found for '{args.pattern}'."
        if truncated:
            matches.append(f"[truncated at {args.max_matches} matches; narrow path, glob, or pattern]")
        return "\n".join(matches)

    def _find_files(self, args: FindFilesArgs) -> str:
        target = resolve_sandbox_path(self.workspace, args.path)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {args.path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {args.path}")

        found: list[str] = []
        truncated = False
        for file_path in self._iter_workspace_files(target):
            rel = file_path.resolve().relative_to(self.workspace).as_posix()
            if fnmatch.fnmatch(file_path.name, args.pattern) or fnmatch.fnmatch(rel, args.pattern):
                found.append(rel)
                if len(found) >= args.max_results:
                    truncated = True
                    break

        if not found:
            return f"No files matched pattern '{args.pattern}'."
        if truncated:
            found.append(f"[truncated at {args.max_results} files; narrow path or pattern]")
        return "\n".join(found)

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
        updated, summary = apply_edit(
            args.path,
            original,
            args.target,
            args.replacement,
            replace_all=args.replace_all,
        )
        target.write_text(updated, encoding="utf-8")
        return summary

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
