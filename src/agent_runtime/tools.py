"""Phase 1 sandbox tools: minimal filesystem + shell tools over a workspace directory."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Protocol

from .types import ToolResult, ToolSpec


class ToolExecutor(Protocol):
    def specs(self) -> list[ToolSpec]: ...

    async def execute(self, call_id: str, name: str, arguments: dict[str, Any]) -> ToolResult: ...


class SandboxTools:
    """Simple Phase 1 toolset operating on a local workspace directory.

    Intentionally minimal: strict validation, path-escape guards, per-tool
    timeouts, and permission checks arrive in Phase 2.
    """

    def __init__(self, workspace: Path | str, command_timeout: float = 30.0):
        self.workspace = Path(workspace).resolve()
        self.command_timeout = command_timeout

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="list_dir",
                description="List files and directories inside a path relative to the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative directory path (default: '.').",
                        }
                    },
                },
            ),
            ToolSpec(
                name="read_file",
                description="Read the UTF-8 contents of a file relative to the workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative path to the file to read.",
                        }
                    },
                    "required": ["path"],
                },
            ),
            ToolSpec(
                name="write_file",
                description="Write UTF-8 text to a file relative to the workspace (overwrites if it exists).",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative path to the file to write.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Full text content to write.",
                        },
                    },
                    "required": ["path", "content"],
                },
            ),
            ToolSpec(
                name="run_command",
                description="Execute a shell command inside the workspace directory and return stdout, stderr, and exit code.",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute.",
                        }
                    },
                    "required": ["command"],
                },
            ),
        ]

    async def execute(
        self,
        call_id: str,
        name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        try:
            if name == "list_dir":
                output = self._list_dir(arguments.get("path", "."))
            elif name == "read_file":
                output = self._read_file(arguments["path"])
            elif name == "write_file":
                output = self._write_file(arguments["path"], arguments["content"])
            elif name == "run_command":
                output = await self._run_command(arguments["command"])
            else:
                return ToolResult(
                    call_id=call_id,
                    name=name,
                    output=f"Error: unknown tool '{name}'",
                    is_error=True,
                )
            return ToolResult(call_id=call_id, name=name, output=output, is_error=False)
        except Exception as exc:
            return ToolResult(
                call_id=call_id,
                name=name,
                output=f"Error executing {name}: {type(exc).__name__}: {exc}",
                is_error=True,
            )

    def _list_dir(self, rel_path: str) -> str:
        target = self.workspace / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {rel_path}")
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name))
        lines = [f"{p.name}/" if p.is_dir() else p.name for p in entries]
        return "\n".join(lines) if lines else "(empty directory)"

    def _read_file(self, rel_path: str) -> str:
        target = self.workspace / rel_path
        return target.read_text(encoding="utf-8")

    def _write_file(self, rel_path: str, content: str) -> str:
        target = self.workspace / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {rel_path}"

    async def _run_command(self, command: str) -> str:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.workspace),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(), timeout=self.command_timeout
        )
        out = stdout.decode("utf-8", errors="replace")
        err = stderr.decode("utf-8", errors="replace")
        parts = [f"exit_code: {proc.returncode}"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return "\n".join(parts)
