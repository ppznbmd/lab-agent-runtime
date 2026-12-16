"""Paired Terminal-Bench evaluator for `pi` (and optional side-by-side comparison with `lab-agent-runtime`).

Works with any single-container (`tasks/*`) or official Harbor separate-verifier
(`tasks_official/*`) Terminal-Bench task by extracting `task.workdir` from the
task's Docker image and grading both agents with the exact same verifier.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from agent_runtime.docker_sandbox import DockerSandbox, DockerSandboxConfig
from agent_runtime.observability import estimate_cost_usd
from agent_runtime.provider import PROVIDER_PRESETS, create_provider, resolve_api_key
from agent_runtime.tbench import (
    TBenchTask,
    TerminalBenchRunner,
    _build_task_images,
    _run_hidden_tests,
    load_tbench_task,
    pass_pow_k,
)
from agent_runtime.types import Usage


@dataclass
class PiTrialOutcome:
    trial_index: int
    passed: bool
    verify_reason: str
    turns: int
    tool_calls: int
    duration_ms: float
    usage: Usage
    estimated_cost_usd: float


def _extract_workdir_from_image(task: TBenchTask, dest_dir: Path) -> None:
    """Copy `task.workdir` out of a fresh container built from `task.image_tag`."""
    cfg = DockerSandboxConfig(
        image=task.image_tag,
        workdir=task.workdir,
        network_mode="none",
    )
    with DockerSandbox(cfg) as sb:
        sb.copy_from(f"{task.workdir}/.", dest_dir)


async def _grade_local_workspace(task: TBenchTask, local_workspace: Path) -> tuple[bool, str]:
    """Copy `local_workspace` into a fresh task container and run the official hidden tests."""
    cfg = DockerSandboxConfig(
        image=task.image_tag,
        workdir=task.workdir,
        memory_limit=task.memory_limit,
        cpus=task.cpus,
        network_mode="none",
        command_timeout=task.command_timeout,
    )
    with DockerSandbox(cfg) as sb:
        await sb.exec_shell(f"rm -rf {task.workdir} && mkdir -p {task.workdir}")
        sb.copy_to(local_workspace, task.workdir)
        # Flatten if `docker cp` nested `<local_workspace.name>/` inside `task.workdir`.
        nested = local_workspace.name
        await sb.exec_shell(
            f"if [ -d {task.workdir}/{nested} ]; then "
            f"cp -a {task.workdir}/{nested}/. {task.workdir}/ && rm -rf {task.workdir}/{nested}; "
            f"fi"
        )
        return await _run_hidden_tests(sb, task)


def _rewrite_instruction_paths(instruction: str, container_workdir: str, local_dir: Path) -> str:
    clean_workdir = container_workdir.rstrip("/")
    local_str = str(local_dir)
    return instruction.replace(f"{clean_workdir}/", f"{local_str}/").replace(
        clean_workdir, local_str
    )


async def _run_pi_trial(
    task: TBenchTask,
    trial_idx: int,
    *,
    provider: str,
    model: str,
    thinking: str,
    live: bool,
    env: dict[str, str],
) -> PiTrialOutcome:
    with tempfile.TemporaryDirectory(prefix=f"pi-{task.name}-t{trial_idx}-") as tmp:
        work_root = Path(tmp) / "workspace"
        work_root.mkdir(parents=True, exist_ok=True)
        _extract_workdir_from_image(task, work_root)

        prompt = _rewrite_instruction_paths(task.instruction, task.workdir, work_root)
        cmd = [
            "pi",
            "--provider",
            provider,
            "--model",
            model,
            "--thinking",
            thinking,
            "--no-session",
            "--no-mcp",
            "--no-extensions",
            "--mode",
            "json",
            "-p",
            prompt,
        ]

        if live:
            print(
                f"[pi t{trial_idx}] task={task.name} provider={provider} model={model} thinking={thinking}",
                flush=True,
            )

        started = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        turns = 0
        tool_calls = 0
        usage = Usage()
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev_type = ev.get("type", "")
            if ev_type == "turn_end":
                turns += 1
                msg = ev.get("message") or {}
                u = msg.get("usage") or {}
                inp = int(u.get("input") or 0)
                cache_read = int(u.get("cacheRead") or 0)
                out = int(u.get("output") or 0)
                tot = int(u.get("totalTokens") or (inp + cache_read + out))
                usage.add(
                    Usage(
                        prompt_tokens=inp + cache_read,
                        completion_tokens=out,
                        total_tokens=tot,
                        cached_tokens=cache_read,
                    )
                )
                if live:
                    print(f"[pi t{trial_idx} turn {turns}] tokens={tot} (cached={cache_read})", flush=True)
            elif ev_type == "tool_execution_start":
                tool_calls += 1
                if live:
                    tname = ev.get("toolName") or ev.get("tool") or "?"
                    targs = str(ev.get("args") or {})
                    if len(targs) > 100:
                        targs = targs[:97] + "..."
                    print(f"         tool {tname}({targs})", flush=True)

        stderr_text = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        if rc != 0:
            print(f"[pi t{trial_idx}] exited with code {rc}\n{stderr_text[-800:]}", file=sys.stderr)

        passed, reason = await _grade_local_workspace(task, work_root)
        cost = estimate_cost_usd(model, usage)
        return PiTrialOutcome(
            trial_index=trial_idx,
            passed=passed,
            verify_reason=reason,
            turns=turns,
            tool_calls=tool_calls,
            duration_ms=duration_ms,
            usage=usage,
            estimated_cost_usd=cost,
        )


def _format_summary_row(
    label: str,
    *,
    passed: int,
    trials: int,
    avg_steps: float,
    avg_tools: float,
    total_tokens: int,
    cached_tokens: int,
    cost_usd: float,
    avg_ms: float,
) -> str:
    rate = f"{passed}/{trials} ({passed / trials:.0%})"
    pk = f"{pass_pow_k(passed, trials, trials):.2f}" if trials > 1 else "-"
    cache_pct = f"{(cached_tokens / total_tokens):.0%}" if total_tokens > 0 else "0%"
    return (
        f"{label:<20} | {rate:<12} | pass^{trials}={pk:<4} | "
        f"steps={avg_steps:4.1f} | tools={avg_tools:4.1f} | "
        f"tok={total_tokens:>7} (cache {cache_pct:>3}) | "
        f"${cost_usd:.5f} | {avg_ms / 1000:5.1f}s"
    )


async def _async_main(args: argparse.Namespace) -> int:
    task = load_tbench_task(args.task_dir)
    _build_task_images(task)

    env = dict(os.environ)
    preset = PROVIDER_PRESETS.get(args.provider)
    if preset and preset.api_key_env:
        env[preset.api_key_env] = resolve_api_key(preset.api_key_env)

    pi_outcomes: list[PiTrialOutcome] = []
    for trial_idx in range(1, args.trials + 1):
        outcome = await _run_pi_trial(
            task,
            trial_idx,
            provider=args.provider,
            model=args.model,
            thinking=args.thinking,
            live=args.live,
            env=env,
        )
        pi_outcomes.append(outcome)

    pi_passed = sum(1 for o in pi_outcomes if o.passed)
    pi_row = _format_summary_row(
        "pi",
        passed=pi_passed,
        trials=args.trials,
        avg_steps=sum(o.turns for o in pi_outcomes) / args.trials,
        avg_tools=sum(o.tool_calls for o in pi_outcomes) / args.trials,
        total_tokens=sum(o.usage.total_tokens for o in pi_outcomes),
        cached_tokens=sum(o.usage.cached_tokens for o in pi_outcomes),
        cost_usd=sum(o.estimated_cost_usd for o in pi_outcomes),
        avg_ms=sum(o.duration_ms for o in pi_outcomes) / args.trials,
    )

    print(f"\n=== Paired Evaluation: {task.name} ({args.provider}/{args.model}, thinking={args.thinking}) ===")
    print(pi_row)

    rt_passed = 0
    if args.compare:
        thinking_enabled = args.thinking != "off"
        reasoning_effort = args.thinking if args.thinking in ("low", "high", "max") else None
        runner = TerminalBenchRunner(
            trace_dir=args.trace_dir,
            max_steps_override=args.max_steps,
            max_concurrency=args.concurrency,
        )
        report = await runner.run(
            [task],
            provider_factory=lambda _t, _i: create_provider(
                args.provider,
                model=args.model,
                thinking=thinking_enabled,
                reasoning_effort=reasoning_effort,
                stream=args.stream,
            ),
            trials=args.trials,
        )
        rt_outcomes = report.outcomes
        rt_passed = sum(1 for o in rt_outcomes if o.passed)
        rt_row = _format_summary_row(
            "lab-agent-runtime",
            passed=rt_passed,
            trials=args.trials,
            avg_steps=sum(o.steps for o in rt_outcomes) / args.trials,
            avg_tools=sum(o.tool_calls for o in rt_outcomes) / args.trials,
            total_tokens=sum(o.total_tokens for o in rt_outcomes),
            cached_tokens=sum(o.cached_tokens for o in rt_outcomes),
            cost_usd=sum(o.estimated_cost_usd for o in rt_outcomes),
            avg_ms=sum(o.duration_ms for o in rt_outcomes) / args.trials,
        )
        print(rt_row)

    if args.trials == 1:
        print("\n--- pi Verifier Summary ---")
        for ln in pi_outcomes[0].verify_reason.splitlines()[-15:]:
            print(ln)

    return 0 if pi_passed == args.trials and (not args.compare or rt_passed == args.trials) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired Terminal-Bench evaluator for pi vs lab-agent-runtime.")
    parser.add_argument(
        "--task-dir",
        default="tasks_official/session-window-debug",
        help="Path to any Terminal-Bench task directory (tasks/* or tasks_official/*).",
    )
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--thinking", default="high", help="Thinking level (off, low, medium, high, max).")
    parser.add_argument("--trials", type=int, default=1, help="Number of trials per agent.")
    parser.add_argument("--compare", action="store_true", help="Also run lab-agent-runtime and print a paired table.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps for lab-agent-runtime.")
    parser.add_argument("--concurrency", type=int, default=1, help="Concurrency for lab-agent-runtime trials.")
    parser.add_argument("--stream", action="store_true", help="Enable SSE streaming for lab-agent-runtime.")
    parser.add_argument("--trace-dir", default="runs/tbench", help="Trace directory for lab-agent-runtime.")
    parser.add_argument("--live", action="store_true", help="Stream pi events while running.")
    args = parser.parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
