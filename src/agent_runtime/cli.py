"""CLI entrypoint for running tasks and inspecting traces."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .loop import AgentRuntime
from .provider import PROVIDER_PRESETS, create_provider
from .tool_layer import ToolPolicy
from .tools import SandboxTools


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-runtime")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a task inside a workspace sandbox.")
    run_p.add_argument("--workspace", required=True, help="Path to sandbox workspace directory.")
    run_p.add_argument("--task", required=True, help="Task prompt for the agent.")
    run_p.add_argument(
        "--provider",
        default="deepseek",
        help=f"Provider preset ({', '.join(PROVIDER_PRESETS)}) or custom name.",
    )
    run_p.add_argument("--model", default=None, help="Override model ID.")
    run_p.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL.")
    run_p.add_argument("--api-key-env", default=None, help="Environment variable holding the API key.")
    run_p.add_argument("--max-steps", type=int, default=15, help="Maximum LLM loop steps.")
    run_p.add_argument("--command-timeout", type=float, default=30.0, help="Timeout in seconds for shell commands.")
    run_p.add_argument("--read-only", action="store_true", help="Restrict tools to read-only permissions.")
    run_p.add_argument("--trace-dir", default="runs", help="Directory to store JSONL traces.")

    trace_p = sub.add_parser("trace", help="Print a compact summary of a JSONL trace file.")
    trace_p.add_argument("path", help="Path to the .jsonl trace file.")

    return parser


def _print_trace(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        kind = ev["event"]
        step = ev.get("step", "-")
        if kind == "run_start":
            print(f"[start] run={ev['run_id']} provider={ev['provider']} model={ev['model']}")
            print(f"        task={ev['task']}")
        elif kind == "llm_call":
            u = ev["usage"]
            calls = ", ".join(tc["name"] for tc in ev["tool_calls"]) or "(final reply)"
            print(
                f"[step {step}] llm {ev['duration_ms']}ms | "
                f"tokens={u['total_tokens']} (cached={u['cached_tokens']}) | {calls}"
            )
        elif kind == "tool_call":
            err_code = ev.get("error_code")
            status = f"ERR:{err_code}" if ev["is_error"] else "ok"
            print(
                f"         tool {ev['name']}({ev['arguments']}) -> {status} "
                f"({ev['duration_ms']}ms, {ev['output_chars']} chars)"
            )
        elif kind == "llm_error":
            print(f"[step {step}] llm_error: {ev['error']}")
        elif kind == "run_end":
            u = ev["usage"]
            print(
                f"[end]   status={ev['status']} steps={ev['steps']} "
                f"duration={ev['duration_ms']}ms total_tokens={u['total_tokens']} "
                f"(cached={u['cached_tokens']})"
            )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "trace":
        _print_trace(Path(args.path))
        return 0

    provider = create_provider(
        args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    policy = ToolPolicy.read_only() if args.read_only else ToolPolicy()
    tools = SandboxTools(
        args.workspace,
        policy=policy,
        command_timeout=args.command_timeout,
    )
    runtime = AgentRuntime(provider, tools, max_steps=args.max_steps, trace_dir=args.trace_dir)
    result = asyncio.run(runtime.run(args.task))

    print(f"Run ID: {result.run_id}")
    print(f"Status: {result.status} ({result.steps} steps, {result.usage.total_tokens} tokens, {result.usage.cached_tokens} cached)")
    if result.trace_path:
        print(f"Trace:  {result.trace_path}")
    if result.error:
        print(f"Error:  {result.error}", file=sys.stderr)
    if result.final_output:
        print("\n--- Final Output ---")
        print(result.final_output)

    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
