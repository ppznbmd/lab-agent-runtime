"""Interactive multi-turn terminal chat (`agent-runtime chat` / `lar`)."""

from __future__ import annotations

import asyncio
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, TextIO

from .config import default_state_db, default_trace_dir, history_file
from .context import ContextBudget, ContextManager
from .hooks import RuntimeHooks
from .loop import AgentRuntime
from .provider import create_provider
from .resilience import LoopDetector, RetryPolicy
from .state import StateStore
from .tools import SandboxTools
from .types import RunResult, ToolCall, ToolResult, Usage

INTERACTIVE_SYSTEM_PROMPT = """You are a software engineering agent working in the user's real repository, in an interactive terminal session.
Guidelines:
- Understand the relevant code before changing it; prefer `find_files`, `grep`, and paginated `read_file`.
- Make surgical edits with `edit_file` (or `write_file` for new files) and follow the project's existing conventions.
- The git tree may contain the user's own uncommitted work: never discard, reset, or overwrite changes you did not make.
- Run the relevant tests or checks after changing code, and report honestly what passed, failed, or could not be run.
- Never commit, push, or rewrite git history unless the user explicitly asks.
- Answer questions directly without editing files when no change was requested.
- Keep the final reply concise: what you changed, how you verified it, and anything left open."""

SLASH_COMMANDS: dict[str, str] = {
    "/help": "show commands and keys",
    "/status": "session, model, tokens and context usage",
    "/compact": "compact the context window now",
    "/new": "start a fresh session (alias /clear)",
    "/clear": "start a fresh session",
    "/resume": "list recent sessions here, or `/resume <run_id>` to switch",
    "/model": "`/model <id>` switch model for the next turns",
    "/thinking": "`/thinking on|off [low|high|max]`",
    "/diff": "git status and diff --stat of the workspace",
    "/exit": "leave (also /quit, Ctrl+D)",
    "/quit": "leave",
}


def _fmt_tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _one_line(text: str, limit: int = 100) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


class _Style:
    def __init__(self, enabled: bool):
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def bold(self, text: str) -> str:
        return self._wrap("1", text)


def summarize_tool_call(name: str, args: dict[str, Any]) -> str:
    """Short human label for a tool call, e.g. `read_file src/x.py:1-120`."""
    path = args.get("path")
    if name == "read_file" and path:
        offset = args.get("offset")
        limit = args.get("limit")
        if offset or limit:
            start = int(offset or 1)
            end = f"{start + int(limit) - 1}" if limit else ""
            return f"read_file {path}:{start}-{end}"
        return f"read_file {path}"
    if name == "run_command":
        return f"$ {_one_line(args.get('command', ''), 90)}"
    if name == "grep":
        where = f" in {path}" if path else ""
        return f"grep {_one_line(repr(args.get('pattern', '')), 60)}{where}"
    if name == "find_files":
        return f"find_files {args.get('pattern', '')}" + (f" in {path}" if path else "")
    if path:
        return f"{name} {path}"
    if not args:
        return name
    return f"{name} {_one_line(', '.join(f'{k}={v!r}' for k, v in args.items()), 80)}"


class TerminalRenderer:
    """Renders streamed model output and compact tool progress lines to a terminal."""

    def __init__(
        self,
        out: TextIO | None = None,
        *,
        show_thinking: bool = False,
        color: bool | None = None,
        max_diff_lines: int = 40,
    ):
        self.out = out or sys.stdout
        self.show_thinking = show_thinking
        is_tty = hasattr(self.out, "isatty") and self.out.isatty()
        self.style = _Style(is_tty if color is None else color)
        self.max_diff_lines = max_diff_lines
        self._status_visible = False
        self._at_line_start = True
        self._in_reasoning = False
        self._streamed_content = False
        self._full_outputs: dict[str, str] = {}
        self.last_prompt_tokens = 0

    # -- low level ---------------------------------------------------------

    def _write(self, text: str) -> None:
        if not text:
            return
        self.out.write(text)
        self.out.flush()
        self._at_line_start = text.endswith("\n")

    def _clear_status(self) -> None:
        if self._status_visible:
            self.out.write("\r\033[K" if self.style.enabled else "\n")
            self.out.flush()
            self._status_visible = False
            self._at_line_start = True

    def _ensure_line_start(self) -> None:
        self._clear_status()
        if self._in_reasoning:
            self._in_reasoning = False
        if not self._at_line_start:
            self._write("\n")

    def line(self, text: str = "") -> None:
        self._ensure_line_start()
        self._write(text + "\n")

    # -- provider streaming ------------------------------------------------

    def on_delta(self, kind: str, chunk: str) -> None:
        if kind == "reasoning":
            if self.show_thinking:
                self._clear_status()
                if not self._in_reasoning:
                    if not self._at_line_start:
                        self._write("\n")
                    self._in_reasoning = True
                self._write(self.style.dim(chunk))
            elif not self._status_visible and self.style.enabled:
                if not self._at_line_start:
                    self._write("\n")
                self.out.write(self.style.dim("· thinking…"))
                self.out.flush()
                self._status_visible = True
            return
        if kind == "content":
            if self._in_reasoning:
                self._in_reasoning = False
                self._write("\n\n")
            self._clear_status()
            self._streamed_content = True
            self._write(chunk)

    # -- runtime events ----------------------------------------------------

    def after_tool(self, step: int, call: ToolCall, result: ToolResult) -> None:
        self._full_outputs[call.id] = result.output

    def on_trace_event(self, ev: dict[str, Any]) -> None:
        kind = ev.get("event")
        if kind == "llm_call":
            usage = ev.get("usage") or {}
            self.last_prompt_tokens = int(usage.get("prompt_tokens") or 0)
            content = ev.get("content") or ""
            if content and not self._streamed_content:
                self._ensure_line_start()
                self._write(content)
            self._streamed_content = False
            self._clear_status()
            return
        if kind == "tool_call":
            self._render_tool(ev)
            return
        if kind == "loop_warning":
            self.line(self.style.dim(f"  ! loop warning: {_one_line(ev.get('reason', ''))}"))
        elif kind == "loop_detected":
            self.line(self.style.red(f"  ! stopped: {_one_line(ev.get('reason', ''))}"))
        elif kind == "context_compacted":
            self.line(
                self.style.dim(
                    f"  · context compacted {_fmt_tokens(ev.get('original_tokens', 0))}"
                    f" → {_fmt_tokens(ev.get('resulting_tokens', 0))} tokens"
                )
            )
        elif kind == "llm_retry":
            self.line(
                self.style.dim(
                    f"  · retrying model call ({ev.get('attempt')}/{ev.get('max_attempts')}):"
                    f" {_one_line(ev.get('error', ''), 80)}"
                )
            )
        elif kind == "tool_blocked_by_hook":
            self.line(self.style.red(f"  ✗ {ev.get('name')} blocked: {_one_line(ev.get('reason', ''))}"))

    def _render_tool(self, ev: dict[str, Any]) -> None:
        name = ev.get("name", "?")
        args = ev.get("arguments") or {}
        label = summarize_tool_call(name, args)
        ms = ev.get("duration_ms", 0)
        full = self._full_outputs.pop(ev.get("call_id", ""), None)
        output = full if full is not None else ev.get("output_preview", "")

        if ev.get("is_error"):
            first = _one_line(output.splitlines()[0] if output else "", 100)
            self.line(f"  {self.style.red('✗')} {label} {self.style.red(first)} {self.style.dim(f'{ms:.0f}ms')}")
            return

        detail = ""
        if name == "run_command" and output.startswith("exit_code:"):
            code = output.splitlines()[0].split(":", 1)[1].strip()
            detail = f"→ exit {code}" if code == "0" else self.style.red(f"→ exit {code}")
        detail = f" {detail}" if detail else ""
        self.line(f"  {self.style.cyan('▸')} {label}{detail} {self.style.dim(f'{ms:.0f}ms')}")

        if name == "edit_file" and "```diff" in output:
            self._render_diff(output)

    def _render_diff(self, output: str) -> None:
        body = output.split("```diff", 1)[1].split("```", 1)[0].strip("\n")
        lines = [ln for ln in body.splitlines() if not ln.startswith(("--- ", "+++ "))]
        shown = lines[: self.max_diff_lines]
        for ln in shown:
            if ln.startswith("+"):
                self.line("    " + self.style.green(ln))
            elif ln.startswith("-"):
                self.line("    " + self.style.red(ln))
            else:
                self.line("    " + self.style.dim(ln))
        if len(lines) > len(shown):
            self.line(self.style.dim(f"    … {len(lines) - len(shown)} more diff lines"))

    def turn_footer(self, result: RunResult, before: Usage, started: float) -> None:
        self._ensure_line_start()
        total = result.usage.total_tokens - before.total_tokens
        cached = result.usage.cached_tokens - before.cached_tokens
        secs = time.perf_counter() - started
        parts = [f"{_fmt_tokens(total)} tok ({_fmt_tokens(cached)} cached)", f"{secs:.1f}s"]
        if result.status != "completed":
            parts.insert(0, result.status.replace("_", " "))
        footer = self.style.dim("· " + " · ".join(parts))
        if result.status in ("error", "loop_detected", "max_steps_exceeded"):
            footer = self.style.red("· " + " · ".join(parts))
            if result.error:
                self._write(footer + "\n")
                self._write(self.style.red(f"  {_one_line(result.error, 200)}") + "\n")
                if result.status == "max_steps_exceeded":
                    self._write(self.style.dim("  send `continue` to give it another turn budget") + "\n")
                return
        self._write("\n" + footer + "\n")


@dataclass
class ChatOptions:
    workspace: Path
    provider: str = "deepseek"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    thinking: bool | None = None
    reasoning_effort: str | None = None
    stream: bool = True
    show_thinking: bool = False
    max_turn_steps: int = 50
    context_budget: int = 80_000
    command_timeout: float = 120.0
    state_db: Path | None = None
    trace_dir: Path | None = None
    continue_last: bool = False
    resume_id: str | None = None


InputFn = Callable[[], Awaitable[str]]


class ChatSession:
    """REPL controller: owns the runtime, dispatches slash commands, runs turns."""

    def __init__(
        self,
        runtime: AgentRuntime,
        store: StateStore,
        renderer: TerminalRenderer,
        workspace: Path,
        *,
        max_turn_steps: int = 50,
    ):
        self.runtime = runtime
        self.store = store
        self.renderer = renderer
        self.workspace = workspace
        self.max_turn_steps = max_turn_steps

    @property
    def provider(self) -> Any:
        return self.runtime.provider

    # -- turns -------------------------------------------------------------

    async def run_turn(self, text: str) -> RunResult | None:
        """Run one turn; a SIGINT (Ctrl+C) cancels only this turn."""
        state = self.runtime.session_state
        before = Usage(**state.usage.to_dict()) if state is not None else Usage()
        started = time.perf_counter()
        task = asyncio.create_task(
            self.runtime.run_turn(
                text,
                workspace=str(self.workspace),
                max_turn_steps=self.max_turn_steps,
            )
        )
        loop = asyncio.get_running_loop()
        handler_installed = False
        try:
            loop.add_signal_handler(signal.SIGINT, task.cancel)
            handler_installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        try:
            result = await task
        except asyncio.CancelledError:
            self.renderer.line(self.renderer.style.dim("· interrupted"))
            return None
        finally:
            if handler_installed:
                loop.remove_signal_handler(signal.SIGINT)
        if result.status == "interrupted":
            self.renderer.line(self.renderer.style.dim("· interrupted"))
        else:
            self.renderer.turn_footer(result, before, started)
        return result

    # -- slash commands ----------------------------------------------------

    async def handle_command(self, line: str) -> bool:
        """Run a slash command. Returns False when the REPL should exit."""
        parts = line.strip().split()
        cmd, rest = parts[0].lower(), parts[1:]
        r = self.renderer
        st = r.style

        if cmd in ("/exit", "/quit"):
            return False
        if cmd == "/help":
            for name, desc in SLASH_COMMANDS.items():
                if name in ("/clear", "/quit"):
                    continue
                r.line(f"  {st.bold(name):<22} {desc}")
            r.line(st.dim("  Enter sends · Alt+Enter newline · Ctrl+C cancels the running turn · Ctrl+D exits"))
            return True
        if cmd == "/status":
            self._print_status()
            return True
        if cmd == "/compact":
            stats = await self.runtime.compact_now()
            if stats is None:
                r.line(st.dim("· nothing to compact"))
            else:
                r.line(
                    st.dim(
                        f"· compacted {stats.original_messages} → {stats.resulting_messages} messages, "
                        f"~{_fmt_tokens(stats.original_tokens)} → ~{_fmt_tokens(stats.resulting_tokens)} tokens"
                    )
                )
            return True
        if cmd in ("/new", "/clear"):
            self.runtime.end_session()
            r.line(st.dim("· new session"))
            return True
        if cmd == "/resume":
            if not rest:
                self._print_recent_sessions()
            else:
                self._attach(rest[0])
            return True
        if cmd == "/model":
            if not rest:
                r.line(f"  model: {self.provider.model}")
            else:
                self.provider.model = rest[0]
                r.line(st.dim(f"· model → {rest[0]}"))
            return True
        if cmd == "/thinking":
            if not rest or rest[0] not in ("on", "off"):
                r.line(f"  thinking: {self._thinking_label()}  (usage: /thinking on|off [low|high|max])")
                return True
            self.provider.thinking = rest[0] == "on"
            if len(rest) > 1:
                if rest[1] not in ("low", "high", "max"):
                    r.line(st.red("  effort must be low, high or max"))
                    return True
                self.provider.reasoning_effort = rest[1]
            elif rest[0] == "off":
                self.provider.reasoning_effort = None
            r.line(st.dim(f"· thinking → {self._thinking_label()}"))
            return True
        if cmd == "/diff":
            self._print_git_diff()
            return True
        r.line(st.red(f"  unknown command {cmd}; /help lists them"))
        return True

    def _thinking_label(self) -> str:
        thinking = getattr(self.provider, "thinking", None)
        effort = getattr(self.provider, "reasoning_effort", None)
        if thinking is None:
            return "provider default"
        if not thinking:
            return "off"
        return f"on ({effort})" if effort else "on"

    def _print_status(self) -> None:
        r = self.renderer
        state = self.runtime.session_state
        r.line(f"  workspace  {self.workspace}")
        r.line(f"  model      {self.provider.name}/{self.provider.model} · thinking {self._thinking_label()}")
        if state is None:
            r.line("  session    (none yet; starts with your next message)")
            return
        u = state.usage
        hit = (u.cached_tokens / u.prompt_tokens * 100) if u.prompt_tokens else 0.0
        r.line(f"  session    {state.run_id} · {state.status} · step {state.step}")
        r.line(
            f"  tokens     {_fmt_tokens(u.total_tokens)} total · {_fmt_tokens(u.prompt_tokens)} prompt"
            f" · cache hit {hit:.0f}%"
        )
        cm = self.runtime.context_manager
        if cm is not None:
            est = cm.estimate_prompt_tokens(self.runtime.session_messages)
            pct = est / cm.budget.max_tokens * 100 if cm.budget.max_tokens else 0
            r.line(
                f"  context    ~{_fmt_tokens(est)} / {_fmt_tokens(cm.budget.max_tokens)} ({pct:.0f}%)"
                f" · {len(self.runtime.session_messages)} messages in window"
            )
        if state.trace_path:
            r.line(f"  trace      {state.trace_path}")

    def _print_recent_sessions(self) -> None:
        r = self.renderer
        runs = self.store.list_runs(limit=10, workspace=str(self.workspace))
        if not runs:
            r.line(r.style.dim("· no sessions in this workspace"))
            return
        for run in runs:
            when = run.updated_at[:16].replace("T", " ")
            r.line(f"  {run.run_id}  {r.style.dim(when)}  {run.status:<12} {_one_line(run.task, 60)}")
        r.line(r.style.dim("  /resume <run_id> to switch"))

    def _attach(self, run_id: str) -> bool:
        r = self.renderer
        try:
            state = self.runtime.attach_session(run_id)
        except KeyError:
            r.line(r.style.red(f"  session {run_id} not found"))
            return False
        msgs = self.runtime.session_messages
        turns = sum(1 for m in msgs if m.role == "user")
        r.line(r.style.dim(f"· resumed {state.run_id} · {turns} user turns · {state.status}"))
        last = next((m.content for m in reversed(msgs) if m.role == "assistant" and m.content), "")
        if last:
            r.line(r.style.dim(f"  last reply: {_one_line(last, 160)}"))
        return True

    def attach_latest(self) -> bool:
        runs = self.store.list_runs(limit=1, workspace=str(self.workspace))
        if not runs:
            self.renderer.line(self.renderer.style.dim("· no previous session here; starting a new one"))
            return False
        return self._attach(runs[0].run_id)

    def _print_git_diff(self) -> None:
        r = self.renderer
        for cmd in (["git", "status", "-sb"], ["git", "diff", "--stat"]):
            try:
                proc = subprocess.run(
                    cmd, cwd=self.workspace, capture_output=True, text=True, timeout=15
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                r.line(r.style.red(f"  {' '.join(cmd)} failed: {exc}"))
                return
            text = (proc.stdout or proc.stderr).rstrip()
            if text:
                r.line(text)

    # -- REPL --------------------------------------------------------------

    async def repl(self, read_input: InputFn) -> int:
        while True:
            try:
                text = await read_input()
            except EOFError:
                self.renderer.line()
                return 0
            except KeyboardInterrupt:
                continue
            text = text.strip()
            if not text:
                continue
            if text.startswith("/") and text.split()[0].lower() in SLASH_COMMANDS:
                if not await self.handle_command(text):
                    return 0
                continue
            if text.startswith("/") and " " not in text:
                self.renderer.line(self.renderer.style.red(f"  unknown command {text}; /help lists them"))
                continue
            await self.run_turn(text)


def _make_input_fn(workspace: Path) -> InputFn:
    """prompt-toolkit input on a TTY; plain line reads otherwise."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.completion import WordCompleter
            from prompt_toolkit.history import FileHistory
            from prompt_toolkit.key_binding import KeyBindings
        except ImportError:  # pragma: no cover - dependency is declared
            pass
        else:
            hist = history_file()
            hist.parent.mkdir(parents=True, exist_ok=True)
            bindings = KeyBindings()

            @bindings.add("escape", "enter")
            def _newline(event: Any) -> None:
                event.current_buffer.insert_text("\n")

            session: Any = PromptSession(
                history=FileHistory(str(hist)),
                completer=WordCompleter(list(SLASH_COMMANDS), sentence=True, match_middle=False),
                complete_while_typing=True,
                key_bindings=bindings,
                multiline=False,
            )
            label = workspace.name or str(workspace)

            async def _prompt() -> str:
                return await session.prompt_async(f"\n{label} › ")

            return _prompt

    async def _plain() -> str:
        line = await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)
        if not line:
            raise EOFError
        return line

    return _plain


async def run_chat(options: ChatOptions, *, read_input: InputFn | None = None) -> int:
    workspace = options.workspace.resolve()
    if not workspace.is_dir():
        print(f"workspace is not a directory: {workspace}", file=sys.stderr)
        return 2

    renderer = TerminalRenderer(show_thinking=options.show_thinking)
    provider = create_provider(
        options.provider,
        model=options.model,
        base_url=options.base_url,
        api_key_env=options.api_key_env,
        thinking=options.thinking,
        reasoning_effort=options.reasoning_effort,
        stream=options.stream,
        on_delta=renderer.on_delta,
    )
    store = StateStore(options.state_db or default_state_db())
    trace_dir = options.trace_dir or default_trace_dir()
    tools = SandboxTools(workspace, command_timeout=options.command_timeout)
    context_manager = (
        ContextManager(ContextBudget(max_tokens=options.context_budget, keep_recent_messages=12))
        if options.context_budget > 0
        else None
    )
    runtime = AgentRuntime(
        provider,
        tools,
        system_prompt=f"{INTERACTIVE_SYSTEM_PROMPT}\n\nWorkspace (your working directory): {workspace}",
        max_steps=options.max_turn_steps,
        trace_dir=trace_dir,
        state_store=store,
        llm_retry=RetryPolicy(max_attempts=3),
        tool_retry=RetryPolicy(max_attempts=2),
        loop_detector=LoopDetector(max_identical_calls=4, warn_at=2),
        context_manager=context_manager,
        on_trace_event=renderer.on_trace_event,
        hooks=RuntimeHooks(after_tool=renderer.after_tool),
    )
    session = ChatSession(
        runtime, store, renderer, workspace, max_turn_steps=options.max_turn_steps
    )

    st = renderer.style
    renderer.line(
        st.dim(f"{provider.name}/{provider.model} · {workspace} · /help for commands")
    )
    if options.resume_id:
        if not session._attach(options.resume_id):
            store.close()
            return 2
    elif options.continue_last:
        session.attach_latest()

    try:
        return await session.repl(read_input or _make_input_fn(workspace))
    finally:
        await provider.aclose()
        store.close()
