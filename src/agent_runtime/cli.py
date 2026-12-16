"""CLI entrypoint for running tasks, resuming checkpoints, and inspecting traces."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .context import ContextBudget, ContextManager
from .evals import EvalRunner, builtin_eval_tasks
from .loop import AgentRuntime
from .memory_tools import register_memory_tools
from .observability import analyze_trace, format_trace_report
from .planner import PlanningMode
from .provider import PROVIDER_PRESETS, create_provider
from .resilience import LoopDetector, RetryPolicy
from .state import StateStore
from .tbench import TerminalBenchRunner, discover_tbench_tasks, verify_oracle
from .tool_layer import ToolPolicy
from .tools import SandboxTools


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--provider",
        default="deepseek",
        help=f"Provider preset ({', '.join(PROVIDER_PRESETS)}) or custom name.",
    )
    parser.add_argument("--model", default=None, help="Override model ID.")
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL.")
    parser.add_argument("--api-key-env", default=None, help="Environment variable holding the API key.")
    parser.add_argument(
        "--thinking",
        choices=("on", "off"),
        default=None,
        help="Explicitly enable or disable thinking mode (e.g. for deepseek-flash).",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "high", "max"),
        default=None,
        help="Optional reasoning effort level when thinking is enabled.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use SSE streaming for LLM responses (reduces idle read timeouts with thinking models).",
    )


def _provider_from_args(args: argparse.Namespace):
    thinking = None if args.thinking is None else (args.thinking == "on")
    return create_provider(
        args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        thinking=thinking,
        reasoning_effort=args.reasoning_effort,
        stream=bool(getattr(args, "stream", False)),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-runtime")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a task inside a workspace sandbox.")
    run_p.add_argument("--workspace", required=True, help="Path to sandbox workspace directory.")
    run_p.add_argument("--task", required=True, help="Task prompt for the agent.")
    _add_provider_args(run_p)
    run_p.add_argument("--max-steps", type=int, default=15, help="Maximum LLM loop steps.")
    run_p.add_argument(
        "--context-budget",
        type=int,
        default=None,
        help="Optional token budget for automatic context pruning and compaction.",
    )
    run_p.add_argument(
        "--planning",
        choices=[m.value for m in PlanningMode],
        default=PlanningMode.NONE.value,
        help="Planning strategy: none, upfront, or incremental.",
    )
    run_p.add_argument("--command-timeout", type=float, default=30.0, help="Timeout in seconds for shell commands.")
    run_p.add_argument("--read-only", action="store_true", help="Restrict tools to read-only permissions.")
    run_p.add_argument("--live", action="store_true", help="Stream step-by-step progress to stdout while running.")
    run_p.add_argument("--trace-dir", default="runs", help="Directory to store JSONL traces.")
    run_p.add_argument("--state-db", default="runs/state.db", help="SQLite database for checkpoints and memory.")
    run_p.add_argument("--memory-namespace", default="default", help="Namespace for persistent memory tools.")

    resume_p = sub.add_parser("resume", help="Resume a saved run from its last SQLite checkpoint.")
    resume_p.add_argument("run_id", help="Run ID to resume.")
    resume_p.add_argument("--workspace", default=None, help="Override workspace path (defaults to saved workspace).")
    _add_provider_args(resume_p)
    resume_p.add_argument("--max-steps", type=int, default=None, help="Override maximum loop steps.")
    resume_p.add_argument("--command-timeout", type=float, default=30.0, help="Timeout in seconds for shell commands.")
    resume_p.add_argument("--read-only", action="store_true", help="Restrict tools to read-only permissions.")
    resume_p.add_argument("--state-db", default="runs/state.db", help="SQLite database for checkpoints and memory.")
    resume_p.add_argument("--memory-namespace", default="default", help="Namespace for persistent memory tools.")

    chat_p = sub.add_parser("chat", help="Interactive multi-turn session in a workspace (default command).")
    chat_p.add_argument("--workspace", default=".", help="Workspace directory (default: current directory).")
    _add_provider_args(chat_p)
    chat_p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming.")
    chat_p.add_argument("--show-thinking", action="store_true", help="Stream reasoning text in dim style.")
    chat_p.add_argument("--max-steps", type=int, default=50, help="Step budget per user turn.")
    chat_p.add_argument("--context-budget", type=int, default=80_000, help="Context token budget (0 disables compaction).")
    chat_p.add_argument("--command-timeout", type=float, default=120.0, help="Timeout in seconds for shell commands.")
    chat_p.add_argument("--state-db", default=None, help="SQLite state DB (default: ~/.local/share/agent-runtime/state.db).")
    chat_p.add_argument("--trace-dir", default=None, help="Trace directory (default: ~/.local/share/agent-runtime/traces).")
    chat_p.add_argument("-c", "--continue", dest="continue_last", action="store_true", help="Resume the latest session in this workspace.")
    chat_p.add_argument("-r", "--resume", dest="resume_id", default=None, help="Resume a session by run_id.")

    runs_p = sub.add_parser("runs", help="List saved runs in the SQLite state store.")
    runs_p.add_argument("--state-db", default="runs/state.db", help="SQLite database path.")
    runs_p.add_argument("--limit", type=int, default=20, help="Maximum number of runs to display.")

    trace_p = sub.add_parser("trace", help="Print a compact summary of a JSONL trace file.")
    trace_p.add_argument("path", help="Path to the .jsonl trace file.")
    trace_p.add_argument("--metrics", action="store_true", help="Print aggregated latency, accuracy, and cost metrics.")

    eval_p = sub.add_parser("eval", help="Run the built-in verifiable evaluation suite.")
    _add_provider_args(eval_p)
    eval_p.add_argument("--trials", type=int, default=1, help="Number of trials per task.")
    eval_p.add_argument("--max-steps", type=int, default=12, help="Maximum steps per task.")
    eval_p.add_argument(
        "--planning",
        choices=[m.value for m in PlanningMode],
        default=PlanningMode.NONE.value,
        help="Planning mode for eval runs.",
    )
    eval_p.add_argument("--tasks", nargs="*", default=None, help="Subset of task names to run.")
    eval_p.add_argument("--trace-dir", default="runs/evals", help="Directory for eval traces.")
    eval_p.add_argument("--json-out", default=None, help="Optional path to save eval report JSON.")

    tb_p = sub.add_parser("tbench", help="Run Terminal-Bench style tasks inside isolated Docker containers.")
    _add_provider_args(tb_p)
    tb_p.add_argument("--tasks-dir", default="tasks", help="Directory containing Terminal-Bench tasks.")
    tb_p.add_argument("--tasks", nargs="*", default=None, help="Subset of task names to run.")
    tb_p.add_argument("--trials", type=int, default=1, help="Number of trials per task.")
    tb_p.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Maximum number of task/trial containers to run concurrently.",
    )
    tb_p.add_argument("--max-steps", type=int, default=None, help="Override max_steps for all tasks.")
    tb_p.add_argument("--context-budget", type=int, default=None, help="Optional token budget for context compaction.")
    tb_p.add_argument(
        "--planning",
        choices=[m.value for m in PlanningMode],
        default=PlanningMode.NONE.value,
        help="Planning mode for tbench runs.",
    )
    tb_p.add_argument(
        "--verify-oracles",
        action="store_true",
        help="Validate tasks by checking initial failure and running solution/solve.sh (no LLM calls).",
    )
    tb_p.add_argument("--trace-dir", default="runs/tbench", help="Directory for tbench traces.")
    tb_p.add_argument("--live", action="store_true", help="Stream step-by-step progress to stdout while running.")
    tb_p.add_argument("--json-out", default=None, help="Optional path to save tbench report JSON.")

    return parser


def _print_trace_event(ev: dict, *, compact_args: bool = False) -> None:
    kind = ev["event"]
    step = ev.get("step", "-")
    if kind == "run_start":
        print(f"[start]  run={ev['run_id']} provider={ev['provider']} model={ev['model']}", flush=True)
        task_preview = ev["task"].splitlines()[0][:100] if compact_args else ev["task"]
        print(f"         task={task_preview}", flush=True)
    elif kind == "run_resume":
        print(
            f"[resume] from_step={ev['from_step']} max_steps={ev['max_steps']} "
            f"provider={ev['provider']} model={ev['model']}",
            flush=True,
        )
    elif kind == "llm_call":
        u = ev["usage"]
        calls = ", ".join(tc["name"] for tc in ev["tool_calls"]) or "(final reply)"
        print(
            f"[step {step}] llm {ev['duration_ms']}ms | "
            f"tokens={u['total_tokens']} (cached={u['cached_tokens']}) | {calls}",
            flush=True,
        )
    elif kind == "tool_call":
        err_code = ev.get("error_code")
        status = f"ERR:{err_code}" if ev["is_error"] else "ok"
        args_str = str(ev["arguments"])
        if compact_args and len(args_str) > 120:
            args_str = args_str[:117] + "..."
        par_tag = " [parallel]" if ev.get("parallel") else ""
        print(
            f"         tool {ev['name']}({args_str}) -> {status} "
            f"({ev['duration_ms']}ms, {ev['output_chars']} chars){par_tag}",
            flush=True,
        )
    elif kind == "tool_reused":
        print(f"         tool {ev['name']} (call_id={ev['call_id']}) -> REUSED from checkpoint", flush=True)
    elif kind in ("plan_created", "plan_updated", "plan_revised"):
        extra = f" reason={ev['reason']!r}" if "reason" in ev else ""
        print(f"         [{kind}] rev={ev.get('revision', 1)}{extra}", flush=True)
    elif kind in ("llm_retry", "tool_retry"):
        print(
            f"         [{kind}] attempt={ev['attempt']}/{ev['max_attempts']} "
            f"delay={ev['delay_s']}s",
            flush=True,
        )
    elif kind == "tool_retry_skipped":
        print(f"         [tool_retry_skipped] {ev['name']}: {ev['reason']}", flush=True)
    elif kind == "loop_warning":
        print(f"[step {step}] loop_warning: {ev['reason']}", flush=True)
    elif kind == "loop_detected":
        print(f"[step {step}] loop_detected: {ev['reason']}", flush=True)
    elif kind == "context_compacted":
        print(
            f"[step {step}] context_compacted: {ev['original_tokens']} -> {ev['resulting_tokens']} tok "
            f"(pruned={ev['pruned_tool_outputs']}, summarized={ev['summarized_messages']})",
            flush=True,
        )
    elif kind == "llm_error":
        print(f"[step {step}] llm_error: {ev['error']}", flush=True)
    elif kind == "run_end":
        u = ev["usage"]
        print(
            f"[end]    status={ev['status']} steps={ev['steps']} "
            f"duration={ev['duration_ms']}ms total_tokens={u['total_tokens']} "
            f"(cached={u['cached_tokens']})",
            flush=True,
        )


def _print_trace(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        _print_trace_event(json.loads(line))


def _print_result(result) -> None:
    print(f"Run ID: {result.run_id}")
    print(
        f"Status: {result.status} ({result.steps} steps, "
        f"{result.usage.total_tokens} tokens, {result.usage.cached_tokens} cached)"
    )
    if result.trace_path:
        print(f"Trace:  {result.trace_path}")
    if result.plan is not None:
        print("\n--- Plan ---")
        print(result.plan.render())
    if result.error:
        print(f"Error:  {result.error}", file=sys.stderr)
    if result.final_output:
        print("\n--- Final Output ---")
        print(result.final_output)


_SUBCOMMANDS = ("run", "chat", "resume", "runs", "trace", "eval", "tbench")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # No subcommand (`lar`, `lar -c`, `lar --model x`) means an interactive chat.
    if not argv or (argv[0] not in _SUBCOMMANDS and argv[0] not in ("-h", "--help")):
        argv.insert(0, "chat")
    args = _build_parser().parse_args(argv)

    if args.command == "chat":
        from .chat import ChatOptions, run_chat

        options = ChatOptions(
            workspace=Path(args.workspace),
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            thinking=None if args.thinking is None else args.thinking == "on",
            reasoning_effort=args.reasoning_effort,
            stream=not args.no_stream,
            show_thinking=args.show_thinking,
            max_turn_steps=args.max_steps,
            context_budget=args.context_budget,
            command_timeout=args.command_timeout,
            state_db=Path(args.state_db) if args.state_db else None,
            trace_dir=Path(args.trace_dir) if args.trace_dir else None,
            continue_last=args.continue_last,
            resume_id=args.resume_id,
        )
        return asyncio.run(run_chat(options))

    if args.command == "trace":
        trace_path = Path(args.path)
        _print_trace(trace_path)
        if args.metrics:
            print("\n--- Metrics ---")
            print(format_trace_report(analyze_trace(trace_path)))
        return 0

    if args.command == "eval":
        all_tasks = builtin_eval_tasks()
        if args.tasks:
            wanted = set(args.tasks)
            tasks = [t for t in all_tasks if t.name in wanted]
            if not tasks:
                available = ", ".join(t.name for t in all_tasks)
                print(f"No matching tasks. Available: {available}", file=sys.stderr)
                return 2
        else:
            tasks = all_tasks

        runner = EvalRunner(
            trace_dir=args.trace_dir,
            max_steps=args.max_steps,
            planning_mode=PlanningMode(args.planning),
        )
        report = asyncio.run(
            runner.run(
                tasks,
                provider_factory=lambda _t, _i: _provider_from_args(args),
                trials=args.trials,
            )
        )
        print(report.format_table())
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return 0 if report.completion_rate == 1.0 else 1

    if args.command == "tbench":
        all_tasks = discover_tbench_tasks(args.tasks_dir)
        if not all_tasks:
            print(f"No Terminal-Bench tasks found in {args.tasks_dir}", file=sys.stderr)
            return 2
        if args.tasks:
            wanted = set(args.tasks)
            tasks = [t for t in all_tasks if t.name in wanted]
            if not tasks:
                available = ", ".join(t.name for t in all_tasks)
                print(f"No matching tasks. Available: {available}", file=sys.stderr)
                return 2
        else:
            tasks = all_tasks

        if args.verify_oracles:
            all_ok = True
            for task in tasks:
                check = asyncio.run(verify_oracle(task))
                status = "OK" if check.ok else "FAIL"
                print(
                    f"[{status}] {check.task_name} | "
                    f"initial_failed={check.initial_failed_as_expected} | "
                    f"oracle_passed={check.oracle_passed}"
                )
                if not check.ok:
                    all_ok = False
                    print(f"  initial: {check.initial_output[:200]}")
                    print(f"  oracle:  {check.oracle_output[:200]}")
            return 0 if all_ok else 1

        ctx_mgr = (
            ContextManager(ContextBudget(max_tokens=args.context_budget))
            if args.context_budget
            else None
        )
        live_cb = (lambda ev: _print_trace_event(ev, compact_args=True)) if args.live else None
        runner = TerminalBenchRunner(
            trace_dir=args.trace_dir,
            planning_mode=PlanningMode(args.planning),
            max_steps_override=args.max_steps,
            context_manager=ctx_mgr,
            on_trace_event=live_cb,
            max_concurrency=args.concurrency,
        )
        report = asyncio.run(
            runner.run(
                tasks,
                provider_factory=lambda _t, _i: _provider_from_args(args),
                trials=args.trials,
            )
        )
        print(report.format_table())
        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        return 0 if report.completion_rate == 1.0 else 1

    if args.command == "runs":
        store = StateStore(args.state_db)
        try:
            runs = store.list_runs(limit=args.limit)
            if not runs:
                print("No runs recorded.")
                return 0
            for r in runs:
                print(
                    f"{r.run_id} | {r.status:<18} | step {r.step}/{r.max_steps} | "
                    f"{r.usage.total_tokens} tok | {r.task[:60]}"
                )
            return 0
        finally:
            store.close()

    store = StateStore(args.state_db)
    try:
        provider = _provider_from_args(args)
        policy = ToolPolicy.read_only() if args.read_only else ToolPolicy()

        if args.command == "run":
            tools = SandboxTools(
                args.workspace,
                policy=policy,
                command_timeout=args.command_timeout,
            )
            register_memory_tools(tools, store, namespace=args.memory_namespace)
            ctx_mgr = (
                ContextManager(ContextBudget(max_tokens=args.context_budget))
                if args.context_budget
                else None
            )
            live_cb = (lambda ev: _print_trace_event(ev, compact_args=True)) if args.live else None
            runtime = AgentRuntime(
                provider,
                tools,
                max_steps=args.max_steps,
                trace_dir=args.trace_dir,
                state_store=store,
                planning_mode=PlanningMode(args.planning),
                llm_retry=RetryPolicy(max_attempts=3),
                tool_retry=RetryPolicy(max_attempts=2),
                loop_detector=LoopDetector(max_identical_calls=4, warn_at=2),
                context_manager=ctx_mgr,
                on_trace_event=live_cb,
            )
            result = asyncio.run(
                runtime.run(args.task, workspace=str(Path(args.workspace).resolve()))
            )
            _print_result(result)
            return 0 if result.status == "completed" else 1

        if args.command == "resume":
            checkpoint = store.load_checkpoint(args.run_id)
            workspace = args.workspace or checkpoint.state.workspace
            if not workspace:
                raise ValueError("Workspace path is required (none saved in checkpoint).")
            tools = SandboxTools(
                workspace,
                policy=policy,
                command_timeout=args.command_timeout,
            )
            register_memory_tools(tools, store, namespace=args.memory_namespace)
            runtime = AgentRuntime(
                provider,
                tools,
                max_steps=args.max_steps or checkpoint.state.max_steps,
                state_store=store,
            )
            result = asyncio.run(runtime.resume(args.run_id, max_steps=args.max_steps))
            _print_result(result)
            return 0 if result.status == "completed" else 1
    finally:
        store.close()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
