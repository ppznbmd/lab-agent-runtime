# Phase 10 Plan: Daily-Driver Interactive CLI (`agent-runtime` & `lar`)

## Goal

Upgrade `lab-agent-runtime` from a single-shot benchmark runner into a daily interactive terminal coding agent (`agent-runtime` / `lar`) comparable to `claude` and `pi`, while preserving 100% backward compatibility with the existing evaluation (`eval`), Terminal-Bench (`tbench`), and unit test suites.

## Locked Design Decisions

1. **Confirmation Policy (`--approval`)**: Default to `dangerous` in interactive sessions — edits inside the workspace and normal development commands run without interruption; interactive `[y]es / [n]o / [a]lways for session` confirmation triggers only for writes outside the workspace or high-impact shell commands (`git commit`, `git push`, `git reset`, `git checkout --`, `rm -rf`, `kill`, etc.). Also support `ask` (prompt on every `WRITE` and `EXEC`) and `auto` (`--yolo`, no prompts).
2. **Instruction Discovery (`CLAUDE.md` / `AGENTS.md`)**: Perform full hierarchical loading by default: global rules (`~/.config/agent-runtime/AGENTS.md`, `~/.agents/AGENTS.md`, `~/.claude/CLAUDE.md`) plus directory ancestry traversal from `$HOME` down to `$PWD` (`AGENTS.md`, `CLAUDE.md`, `.claude/CLAUDE.md`), deduplicated via `Path.resolve()`. Built once at session start so the entire instruction prefix stays in the provider's prompt cache on subsequent steps and turns.
3. **Terminal Input & Short Executable**: Add `prompt-toolkit` to `pyproject.toml` for native bracketed paste, multi-line input (`Alt+Enter`), persistent history, and slash-command completion; expose `lar` alongside `agent-runtime` under `[project.scripts]` and install globally via `uv tool install -e .`.

---

## Architecture Overview

```mermaid
flowchart LR
    CLI["CLI & REPL (cli.py, chat.py)"] --> CtxLoader["Context Loader (project_context.py)"]
    CLI --> Config["TOML Config (config.py)"]
    CLI --> Hooks["Approval & Render Hooks (hooks.py)"]
    CtxLoader --> Loop["Multi-Turn Loop (loop.py)"]
    Hooks --> Loop
    Loop --> CtxMgr["Calibrated Compaction (context.py)"]
    Loop --> Tools["Tiered SandboxTools (tools.py)"]
    Loop --> Store["XDG StateStore (state.py)"]
```

---

## 1. Interactive Multi-Turn Session & Streaming REPL

### 1.1 Multi-Turn Engine Primitives (`src/agent_runtime/loop.py`)
Currently `AgentRuntime.run()` executes a single task and `AgentRuntime.resume()` returns immediately when `state.status == "completed"`.

- **Add `AgentRuntime.run_turn(user_message, *, run_id=None, workspace=None, max_turn_steps=None)`**:
  - When `run_id` is new, creates `[system, user]` and persists initial `ExecutionState` in `StateStore`.
  - On subsequent turns in the same session, retains the active in-memory `messages` window (preserving compacted history so prompt cache hits remain valid across turns), appends `Message(role="user", content=user_message)` to both memory and `StateStore`, resets `LoopDetector`, and sets `state.max_steps = state.step + turn_budget` so every user turn receives a fresh step budget (default `50` steps/turn).
  - Supports re-attaching to any saved session in `StateStore` (`--continue` / `-c` for most recent session in `$PWD`, or `--resume <run_id>` / `-r <run_id>`), regardless of whether its prior status was `completed`, `interrupted`, `max_steps_exceeded`, or `error`.
- **Safe `Ctrl+C` Turn Cancellation (Transcript Repair)**:
  - In `_execute_loop()`, `Message(role="assistant", tool_calls=...)` is persisted *before* `_execute_tool_calls()` runs.
  - `SandboxTools._run_command()` already kills the subprocess group on `BaseException`.
  - Catch `asyncio.CancelledError` inside `_execute_loop()`: if the last persisted message is an `assistant` message with `tool_calls` that lacks a matching `tool` result message (or only completed part of a batch), synthesize and persist `ToolResult(..., output="[interrupted by user]", is_error=True)` for all unfinished `call_id`s, update `state.status = "interrupted"` in SQLite and JSONL trace, and return control cleanly to the REPL prompt.
  - This guarantees OpenAI/DeepSeek tool-call ordering invariants so the next user turn never fails with HTTP 400.
- **Retain Intermediate User Turns During Compaction (`src/agent_runtime/context.py`)**:
  - Update `_extractive_summary()` (which currently inspects only `assistant` and `tool` messages) to preserve chronological `Earlier user requests:` summaries whenever middle messages are compacted in multi-turn chats.
  - Expose `AgentRuntime.compact_now()` so `/compact` can trigger immediate compaction on demand.

### 1.2 Interactive Terminal UI (`src/agent_runtime/chat.py`)
- **Live SSE Streaming**:
  - Enable `stream=True` by default in `chat` (and TTY `run`) and connect `OpenAICompatibleProvider.on_delta`:
    - `reasoning` deltas: streamed in dim ANSI styling when `show_thinking` is on, or collapsed into a single transient status line when off.
    - `content` deltas: flushed immediately to `stdout`.
    - Tool execution progress: compact one-line summaries (`▸ read_file src/agent_runtime/loop.py (1-120)`, `▸ edit_file ...` printing the compact unified diff from `apply_edit()`, `▸ run_command pytest -q -> exit 0 (410ms)`).
- **`prompt-toolkit` Input Session**:
  - `PromptSession` with `FileHistory` at `~/.local/share/agent-runtime/history`, bracketed paste enabled so pasting multi-line tracebacks or code snippets stays in a single prompt buffer, `Alt+Enter` (or `Esc` + `Enter`) for manual newlines, and `WordCompleter` for `/` commands.
  - Graceful fallback to `sys.stdin` / `readline` when stdin is not a TTY.
  - Single `Ctrl+C` while a turn is running cancels only the active turn; `Ctrl+D` or `/exit` at an idle prompt exits the REPL.
- **Slash Commands**:
  - `/help` — list commands and keybindings.
  - `/status` — show `run_id`, workspace, provider/model, thinking mode, steps, cumulative & last-step prompt tokens, cache hit ratio, and context budget utilization.
  - `/compact` — compact context window immediately and display token savings.
  - `/new` (alias `/clear`) — start a fresh session in the current workspace.
  - `/resume [run_id]` — list recent workspace sessions or switch to `run_id`.
  - `/model <model_id>` — switch model mid-session.
  - `/thinking <on|off> [low|high|max]` — toggle thinking mode and reasoning effort mid-session.
  - `/approval <dangerous|ask|auto>` — change tool confirmation mode mid-session.
  - `/diff` — run `git status -sb` and `git diff --stat` in the workspace.
  - `/exit` / `/quit` — exit session.

---

## 2. Automatic `CLAUDE.md` / `AGENTS.md`, Skills, & Git Context

### 2.1 Separate Interactive vs. Benchmark System Prompts
- Preserve the existing benchmark-tuned `DEFAULT_SYSTEM_PROMPT` (`BENCHMARK_SYSTEM_PROMPT`) for `eval`, `tbench`, and existing `AgentRuntime` default constructor calls so benchmark results and unit tests remain unchanged.
- Introduce `INTERACTIVE_SYSTEM_PROMPT` for `chat` and CLI `run` (unless `--no-project-context` is passed), tailored for real repository engineering: respect existing dirty git trees, follow loaded project instructions, run relevant tests, and never commit or push unless explicitly asked.

### 2.2 Hierarchical Context Builder (`src/agent_runtime/project_context.py`)
Assembles the full system prompt **once per session** (persisted in `ExecutionState.system_prompt` for deterministic prompt caching):

1. **Global Instructions**:
   - Check `~/.config/agent-runtime/AGENTS.md`, `~/.agents/AGENTS.md`, and `~/.claude/CLAUDE.md`.
   - Deduplicate every candidate via `Path.resolve()` so symlinks (e.g. `~/.pi/agent/AGENTS.md` $\rightarrow$ `~/.claude/CLAUDE.md`) are never injected twice.
2. **Ancestry Instructions (`$HOME` $\rightarrow$ `workspace`)**:
   - Walk directory ancestors from `$HOME` down to `workspace.resolve()` (or from filesystem root if outside `$HOME`), checking `AGENTS.md`, `CLAUDE.md`, and `.claude/CLAUDE.md` at each level in outer-to-inner order (`~/projects/AGENTS.md` before `<repo>/AGENTS.md`).
   - Deduplicate all resolved paths against already-loaded files.
   - Support `--no-project-context` (skip all context files) and `--repo-context-only` (stop upward search at the Git root).
3. **Lazy Skills Directory (`SKILL.md` Frontmatter Only)**:
   - Scan `~/.agents/skills/*/SKILL.md` and `<workspace>/.agents/skills/*/SKILL.md` (workspace skills override global skills of the same name).
   - Parse `name` and `description` from YAML frontmatter without adding a YAML dependency, emitting a compact `<available_skills>` index with absolute paths and instructing the model to `read_file` a skill's `SKILL.md` only when relevant.
4. **Workspace & Git Snapshot**:
   - Emit `<environment>` metadata: resolved workspace path, OS/platform, local date, and (if inside a Git repository) current branch, `git status --short` (capped at 40 lines), and `git log --oneline -5`.

---

## 3. Practical Defaults, Tiered Sandbox, Config, & Global Install

### 3.1 XDG State & Trace Storage (No Repo Pollution)
- Move CLI defaults for `--state-db` and `--trace-dir` (on `chat`, `run`, `resume`, and `runs`) out of `./runs` and into `~/.local/share/agent-runtime/state.db` and `~/.local/share/agent-runtime/traces` (honoring `$XDG_DATA_HOME`).
- Keep `./runs/evals` and `./runs/tbench` for explicit benchmark commands (`eval` and `tbench`).
- Extend `StateStore.list_runs(limit=20, workspace=None)` so `lar runs` filters to `$PWD` by default (with `--all` to inspect runs across all repositories) and `lar -c` / `lar chat --continue` resumes the latest session for `$PWD`.

### 3.2 Tiered Filesystem Sandbox & Interactive Approvals (`src/agent_runtime/tools.py`)
- Add `SandboxScope` (`strict`, `workspace-write`, `full`) to `SandboxTools`:
  - `strict` *(default on `SandboxTools` class API for backward compatibility with tests and `eval`)*: both `READ` and `WRITE` confined to `workspace`.
  - `workspace-write` *(default for CLI `chat` and `run`)*:
    - **`READ` tools** (`read_file`, `list_dir`, `grep`, `find_files`): permitted outside `workspace` (allowing inspection of `~/.agents/skills/...`, `~/projects/...`, `/tmp`, etc.), subject to a credential denylist (`~/.ssh/id_*`, `~/.aws/credentials`, `~/.gnupg/*`).
    - **`WRITE` tools** (`write_file`, `edit_file`): automatically permitted inside `workspace`, `/tmp`, and any `--allow-dir <path>`. Writes outside allowed roots carry a structured flag/check so `RuntimeHooks.before_tool` prompts the user in interactive mode (or denies in non-interactive `run` unless `--approval auto` / `--yolo` is passed).
  - `full` (`--yolo`): unrestricted user-level `READ` and `WRITE`, while preserving hard host-safety blocks (`mkfs`, `rm -rf /`, fork bomb, `shutdown`/`reboot`).
- Implement `InteractiveApprovalHook` in `src/agent_runtime/chat.py` hooked into `RuntimeHooks.before_tool`:
  - `dangerous` (default): auto-allows in-workspace `WRITE` and normal dev commands; prompts `[y/n/a]` on out-of-workspace `WRITE` and sensitive `run_command` patterns (`git commit`, `git push`, `git reset`, `git checkout --`, `git clean`, `rm -rf`, `sudo`, `kill`, `pkill`, `dd`, `chmod -R`, `chown`).
  - `ask`: prompts `[y/n/a]` on every `WRITE` and `EXEC` call.
  - `auto`: no prompts.
  - Note: because parallel batching in `loop.py` applies exclusively to idempotent `READ` tools, interactive approval prompts on `WRITE`/`EXEC` always run sequentially without racing terminal stdin.
- Add optional per-call `timeout: float | None` to `RunCommandArgs` (clamped to `max_command_timeout=600.0` seconds) so the model can request longer timeouts for full test builds when needed.

### 3.3 CLI Ergonomics, User Config, & Entrypoints
- **CLI Entrypoints (`pyproject.toml` & `src/agent_runtime/cli.py`)**:
  - Register both `agent-runtime = "agent_runtime.cli:main"` and `lar = "agent_runtime.cli:main"`.
  - Default invocation with no subcommand (`lar` or `agent-runtime`) launches `chat` in `$PWD`.
  - Support top-level one-shot shorthand `lar -p "task"` / `lar --prompt "task"` alongside `lar run --task "task"`, with `--workspace` defaulting to `.`.
  - Updated daily defaults for `chat` / `run`:
    - `--workspace`: `.`
    - `--max-steps`: `50` per turn (`chat`), `40` (`run`)
    - `--command-timeout`: `120.0` seconds
    - `--context-budget`: `80000` tokens (`0` to disable)
    - `--stream`: enabled by default in `chat` and TTY `run`
    - `--approval`: `dangerous` (`--yolo` alias for `--approval auto --sandbox full`)
- **Optional User Config (`src/agent_runtime/config.py`)**:
  - Load `~/.config/agent-runtime/config.toml` (honoring `$XDG_CONFIG_HOME`) via stdlib `tomllib` for persistent user preferences (`provider`, `model`, `thinking`, `reasoning_effort`, `context_budget`, `command_timeout`, `max_steps`, `approval`, `show_thinking`). CLI flags always override config values.

---

## 4. Execution Order & Verification Checklist

1. **`src/agent_runtime/config.py` & `src/agent_runtime/project_context.py`**
   - Implement XDG path helpers, TOML config loader, deduplicated `CLAUDE.md`/`AGENTS.md` discovery (`$HOME` $\rightarrow$ `$PWD`), `SKILL.md` frontmatter index, Git snapshot, and `INTERACTIVE_SYSTEM_PROMPT`.
2. **`src/agent_runtime/tools.py` & `src/agent_runtime/tool_layer.py`**
   - Implement `SandboxScope` (`strict`, `workspace-write`, `full`), credential denylist, out-of-workspace write guard, and per-call `RunCommandArgs.timeout` override (requiring `ToolExecutor` to honor per-call timeout override or `SandboxTools._run_command` timeout enforcement).
3. **`src/agent_runtime/state.py`, `src/agent_runtime/context.py`, & `src/agent_runtime/loop.py`**
   - Add `workspace` filter to `StateStore.list_runs()`.
   - Preserve intermediate `user` messages in `_extractive_summary()` and add `AgentRuntime.compact_now()`.
   - Implement `AgentRuntime.run_turn()` and `asyncio.CancelledError` transcript repair for interrupted `tool_calls`.
4. **`src/agent_runtime/chat.py`, `src/agent_runtime/cli.py`, & `pyproject.toml`**
   - Add `prompt-toolkit>=3.0.48` and `lar` script entrypoint.
   - Build streaming terminal renderer, `InteractiveApprovalHook`, `PromptSession` REPL, slash commands, and default `lar` / `lar -p` CLI routing.
5. **Tests & Global Install**
   - Run full existing suite (`uv run pytest`) to verify zero regressions across Phases 1–9.
   - Add unit & integration tests:
     - `tests/test_project_context.py`: symlink deduplication, `$HOME` $\rightarrow$ `$PWD` ordering, `SKILL.md` frontmatter parsing, Git snapshot formatting, and TOML config precedence.
     - `tests/test_tiered_sandbox.py`: `strict` vs `workspace-write` read/write rules, credential denylist, `--allow-dir`, approval hook allow/deny/always flows, and per-call command timeout.
     - `tests/test_multiturn_and_cancel.py`: multi-turn `run_turn()` state & compacted window continuity, per-turn step budgets, user-request retention in compaction summaries, and mid-tool `CancelledError` transcript repair.
   - Install editable CLI globally (`uv tool install -e /home/pedro/projects/lab-agent-runtime`) and smoke-test `lar --help` and `lar -p` from outside the repository.
