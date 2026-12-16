"""Run an official Terminal-Bench task using `pi` under paired conditions and grade it in the official Docker verifier."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agent_runtime.observability import estimate_cost_usd
from agent_runtime.provider import resolve_api_key
from agent_runtime.tbench import _build_task_images, load_tbench_task
from agent_runtime.types import Usage


def _grade_in_verifier(verifier_image: str, app_dir: Path) -> tuple[bool, str, str]:
    cid = subprocess.check_output(
        [
            "docker",
            "run",
            "-d",
            "--rm",
            "--network",
            "none",
            verifier_image,
            "sleep",
            "infinity",
        ],
        text=True,
    ).strip()
    try:
        subprocess.run(
            ["docker", "exec", cid, "sh", "-c", "rm -rf /app/app && mkdir -p /app"],
            check=True,
        )
        subprocess.run(["docker", "cp", str(app_dir), f"{cid}:/app/app"], check=True)
        proc = subprocess.run(
            ["docker", "exec", cid, "bash", "/tests/test.sh"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        rew = subprocess.run(
            ["docker", "exec", cid, "cat", "/logs/verifier/reward.txt"],
            capture_output=True,
            text=True,
        )
        reward_str = rew.stdout.strip()
        passed = False
        try:
            passed = float(reward_str) >= 1.0
        except ValueError:
            passed = proc.returncode == 0
        output = (proc.stdout + "\n" + proc.stderr).strip()
        return passed, reward_str or f"rc={proc.returncode}", output
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired Terminal-Bench run using pi.")
    parser.add_argument(
        "--task-dir",
        default="tasks_official/session-window-debug",
        help="Path to the official Terminal-Bench task directory.",
    )
    parser.add_argument("--provider", default="deepseek")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--thinking", default="high", help="pi --thinking level (off, low, medium, high, max).")
    parser.add_argument("--live", action="store_true", help="Stream pi events while running.")
    args = parser.parse_args()

    task = load_tbench_task(args.task_dir)
    _build_task_images(task)

    api_key = resolve_api_key("DEEPSEEK_API_KEY") if args.provider == "deepseek" else None
    env = dict(os.environ)
    if api_key:
        env["DEEPSEEK_API_KEY"] = api_key

    with tempfile.TemporaryDirectory(prefix=f"pi-{task.name}-") as tmp:
        work_root = Path(tmp)
        app_dir = work_root / "app"
        shutil.copytree(task.environment_dir / "app", app_dir)

        # Rewrite `/app/app/` references to the local temp workspace while keeping instructions identical.
        prompt = task.instruction.replace("/app/app/", f"{app_dir}/").replace("/app/app", str(app_dir))

        cmd = [
            "pi",
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--thinking",
            args.thinking,
            "--no-session",
            "--no-mcp",
            "--no-extensions",
            "--mode",
            "json",
            "-p",
            prompt,
        ]

        print(f"[pi] task={task.name} provider={args.provider} model={args.model} thinking={args.thinking}", flush=True)
        print(f"[pi] workspace={work_root}", flush=True)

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
                if args.live:
                    print(
                        f"[turn {turns}] tokens={tot} (cached={cache_read})",
                        flush=True,
                    )
            elif ev_type == "tool_execution_start":
                tool_calls += 1
                if args.live:
                    tname = ev.get("toolName") or ev.get("tool") or "?"
                    targs = str(ev.get("args") or {})
                    if len(targs) > 100:
                        targs = targs[:97] + "..."
                    print(f"         tool {tname}({targs})", flush=True)

        stderr_text = proc.stderr.read() if proc.stderr else ""
        rc = proc.wait()
        duration_ms = round((time.perf_counter() - started) * 1000, 1)

        if rc != 0:
            print(f"[pi] exited with code {rc}\n{stderr_text[-800:]}", file=sys.stderr)

        passed, reward_str, verifier_out = _grade_in_verifier(task.verifier_image_tag, app_dir)
        cost = estimate_cost_usd(args.model, usage)

        print("\n=== Paired Evaluation Result (pi) ===")
        print(f"Task:         {task.name}")
        print(f"Model:        {args.provider}/{args.model} (thinking={args.thinking})")
        print(f"Verifier:     {'PASSED' if passed else 'FAILED'} (reward={reward_str})")
        print(f"Turns/Tools:  {turns} turns | {tool_calls} tool calls | {duration_ms}ms")
        print(
            f"Tokens:       total={usage.total_tokens} (prompt={usage.prompt_tokens}, "
            f"cached={usage.cached_tokens}, completion={usage.completion_tokens}) | est_cost=${cost:.6f}"
        )
        print("\n--- Verifier Summary ---")
        for ln in verifier_out.splitlines()[-20:]:
            print(ln)

        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
