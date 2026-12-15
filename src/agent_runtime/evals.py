"""Phase 7 evaluation framework: verifiable tasks, repeated trials, and mechanism-level metrics."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .context import ContextManager
from .faulty_api import FaultConfig, OrdersFaultyServer, register_orders_api_tools
from .loop import AgentRuntime
from .observability import TraceSummary, analyze_trace
from .planner import PlanningMode
from .provider import LLMProvider
from .resilience import LoopDetector, RetryPolicy
from .state import StateStore
from .tool_layer import ToolPermission, ToolPolicy, ToolRegistry
from .tools import SandboxTools
from .types import RunResult


@dataclass(frozen=True)
class EvalTask:
    name: str
    description: str
    task_prompt: str
    setup: Callable[[Path], Any]
    verify: Callable[[Path, RunResult, Any], tuple[bool, str]]
    build_tools: Callable[[Path, Any], ToolRegistry] | None = None
    teardown: Callable[[Any], None] | None = None


@dataclass(frozen=True)
class TrialOutcome:
    task_name: str
    trial_index: int
    passed: bool
    verify_reason: str
    run_id: str
    status: str
    steps: int
    duration_ms: float
    total_tokens: int
    cached_tokens: int
    estimated_cost_usd: float
    tool_calls: int
    tool_errors: int
    tool_accuracy: float
    retries: int
    had_failure: bool
    recovered_from_failure: bool
    trace_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_name": self.task_name,
            "trial_index": self.trial_index,
            "passed": self.passed,
            "verify_reason": self.verify_reason,
            "run_id": self.run_id,
            "status": self.status,
            "steps": self.steps,
            "duration_ms": self.duration_ms,
            "total_tokens": self.total_tokens,
            "cached_tokens": self.cached_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "tool_accuracy": round(self.tool_accuracy, 4),
            "retries": self.retries,
            "had_failure": self.had_failure,
            "recovered_from_failure": self.recovered_from_failure,
            "trace_path": self.trace_path,
        }


@dataclass
class EvalReport:
    provider_name: str
    model_name: str
    trials_per_task: int
    outcomes: list[TrialOutcome]

    @property
    def completion_rate(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(1 for o in self.outcomes if o.passed) / len(self.outcomes)

    @property
    def avg_tool_accuracy(self) -> float:
        total_calls = sum(o.tool_calls for o in self.outcomes)
        total_errors = sum(o.tool_errors for o in self.outcomes)
        if total_calls == 0:
            return 1.0
        return (total_calls - total_errors) / total_calls

    @property
    def recovery_rate(self) -> float | None:
        with_failures = [o for o in self.outcomes if o.had_failure]
        if not with_failures:
            return None
        return sum(1 for o in with_failures if o.recovered_from_failure and o.passed) / len(
            with_failures
        )

    @property
    def total_tokens(self) -> int:
        return sum(o.total_tokens for o in self.outcomes)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(o.estimated_cost_usd for o in self.outcomes), 6)

    def pass_pow_k(self, k: int) -> float | None:
        """Mean unbiased pass^k across all tasks (requires trials_per_task >= k)."""
        if self.trials_per_task < k or not self.outcomes:
            return None
        by_task: dict[str, list[TrialOutcome]] = {}
        for o in self.outcomes:
            by_task.setdefault(o.task_name, []).append(o)
        scores = []
        for group in by_task.values():
            n = len(group)
            c = sum(1 for o in group if o.passed)
            scores.append((math.comb(c, k) / math.comb(n, k)) if c >= k else 0.0)
        return sum(scores) / len(scores)

    def format_table(self) -> str:
        note = " (n=1 per task; run with --trials >= 3 to measure spread)" if self.trials_per_task == 1 else f" (n={self.trials_per_task} per task)"
        p_k = self.pass_pow_k(self.trials_per_task) if self.trials_per_task >= 2 else None
        p_k_str = f" | pass^{self.trials_per_task}: {p_k * 100:.1f}%" if p_k is not None else ""
        lines = [
            f"Eval Report: {self.provider_name} / {self.model_name}{note}",
            f"Pass rate: {self.completion_rate * 100:.1f}% ({sum(1 for o in self.outcomes if o.passed)}/{len(self.outcomes)}){p_k_str} | "
            f"Tool accuracy: {self.avg_tool_accuracy * 100:.1f}% | "
            f"Total tokens: {self.total_tokens} | Est. cost: ${self.total_cost_usd:.6f}",
        ]
        if self.recovery_rate is not None:
            lines.append(f"Failure recovery rate: {self.recovery_rate * 100:.1f}%")
        lines.append("")
        lines.append(
            f"{'Task':<20} {'Pass':<7} {'Steps (min-max)':<17} {'Tokens (min-max)':<19} {'Latency ms':<12} {'Retries':<7}"
        )
        lines.append("-" * 86)

        task_names: list[str] = []
        for o in self.outcomes:
            if o.task_name not in task_names:
                task_names.append(o.task_name)

        for name in task_names:
            group = [o for o in self.outcomes if o.task_name == name]
            passed = sum(1 for o in group if o.passed)
            steps_min, steps_max = min(o.steps for o in group), max(o.steps for o in group)
            tok_min, tok_max = min(o.total_tokens for o in group), max(o.total_tokens for o in group)
            avg_ms = sum(o.duration_ms for o in group) / len(group)
            retries = sum(o.retries for o in group)
            steps_col = f"{steps_min}" if steps_min == steps_max else f"{steps_min}-{steps_max}"
            tok_col = f"{tok_min}" if tok_min == tok_max else f"{tok_min}-{tok_max}"
            lines.append(
                f"{name:<20} {f'{passed}/{len(group)}':<7} {steps_col:<17} {tok_col:<19} {avg_ms:<12.1f} {retries:<7}"
            )

        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "trials_per_task": self.trials_per_task,
            "completion_rate": round(self.completion_rate, 4),
            "avg_tool_accuracy": round(self.avg_tool_accuracy, 4),
            "recovery_rate": round(self.recovery_rate, 4) if self.recovery_rate is not None else None,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


class EvalRunner:
    """Runs verifiable EvalTasks across isolated workspaces and aggregates trace metrics."""

    def __init__(
        self,
        *,
        trace_dir: Path | str = "runs/evals",
        max_steps: int = 12,
        planning_mode: PlanningMode = PlanningMode.NONE,
        llm_retry: RetryPolicy | None = None,
        tool_retry: RetryPolicy | None = None,
        loop_detector_limit: int | None = 3,
        context_manager: ContextManager | None = None,
    ):
        self.trace_dir = Path(trace_dir)
        self.max_steps = max_steps
        self.planning_mode = planning_mode
        self.llm_retry = llm_retry or RetryPolicy(max_attempts=3, initial_delay=0.1)
        self.tool_retry = tool_retry or RetryPolicy(max_attempts=3, initial_delay=0.05)
        self.loop_detector_limit = loop_detector_limit
        self.context_manager = context_manager

    async def run(
        self,
        tasks: Sequence[EvalTask],
        *,
        provider_factory: Callable[[EvalTask, int], LLMProvider],
        trials: int = 1,
    ) -> EvalReport:
        if trials < 1:
            raise ValueError("trials must be >= 1")

        outcomes: list[TrialOutcome] = []
        provider_name = ""
        model_name = ""

        for task in tasks:
            for trial_idx in range(1, trials + 1):
                with tempfile.TemporaryDirectory(prefix=f"eval-{task.name}-") as tmp:
                    ws = Path(tmp)
                    ctx = task.setup(ws)
                    store = StateStore(ws / ".eval_state.db")
                    try:
                        provider = provider_factory(task, trial_idx)
                        provider_name = provider.name
                        model_name = provider.model
                        tools = (
                            task.build_tools(ws, ctx)
                            if task.build_tools is not None
                            else SandboxTools(ws)
                        )
                        loop_detector = (
                            LoopDetector(max_identical_calls=self.loop_detector_limit)
                            if self.loop_detector_limit
                            else None
                        )
                        runtime = AgentRuntime(
                            provider,
                            tools,
                            max_steps=self.max_steps,
                            trace_dir=self.trace_dir,
                            state_store=store,
                            planning_mode=self.planning_mode,
                            llm_retry=self.llm_retry,
                            tool_retry=self.tool_retry,
                            loop_detector=loop_detector,
                            context_manager=self.context_manager,
                        )
                        run_id = f"eval-{task.name}-t{trial_idx}"
                        result = await runtime.run(task.task_prompt, run_id=run_id, workspace=str(ws))
                        passed, reason = task.verify(ws, result, ctx)

                        summary: TraceSummary | None = (
                            analyze_trace(result.trace_path) if result.trace_path else None
                        )
                        outcomes.append(
                            TrialOutcome(
                                task_name=task.name,
                                trial_index=trial_idx,
                                passed=passed,
                                verify_reason=reason,
                                run_id=result.run_id,
                                status=result.status,
                                steps=result.steps,
                                duration_ms=summary.duration_ms if summary else 0.0,
                                total_tokens=result.usage.total_tokens,
                                cached_tokens=result.usage.cached_tokens,
                                estimated_cost_usd=summary.estimated_cost_usd if summary else 0.0,
                                tool_calls=summary.tool_calls if summary else 0,
                                tool_errors=summary.tool_errors if summary else 0,
                                tool_accuracy=summary.tool_accuracy if summary else 1.0,
                                retries=(summary.llm_retries + summary.tool_retries) if summary else 0,
                                had_failure=summary.had_failure if summary else False,
                                recovered_from_failure=summary.recovered_from_failure if summary else False,
                                trace_path=result.trace_path,
                            )
                        )
                    finally:
                        store.close()
                        if task.teardown is not None:
                            task.teardown(ctx)

        return EvalReport(
            provider_name=provider_name,
            model_name=model_name,
            trials_per_task=trials,
            outcomes=outcomes,
        )


# --- Built-in verifiable evaluation suite ---


def _setup_off_by_one(ws: Path) -> None:
    (ws / "calculator.py").write_text(
        "def average(numbers: list[float]) -> float:\n"
        "    if not numbers:\n"
        "        return 0.0\n"
        "    return sum(numbers) / (len(numbers) - 1)\n",
        encoding="utf-8",
    )
    (ws / "test_calculator.py").write_text(
        "from calculator import average\n\n"
        "def test_normal():\n    assert average([2, 4, 6]) == 4.0\n\n"
        "def test_single():\n    assert average([5]) == 5.0\n\n"
        "def test_empty():\n    assert average([]) == 0.0\n",
        encoding="utf-8",
    )


def _verify_off_by_one(ws: Path, _res: RunResult, _ctx: Any) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(ws),
        capture_output=True,
        text=True,
        timeout=15,
    )
    return proc.returncode == 0, proc.stdout.strip() or proc.stderr.strip()


def _setup_csv_agg(ws: Path) -> None:
    (ws / "sales.csv").write_text(
        "category,amount\nbooks,10\nfood,25\nbooks,15\ntech,100\nfood,5\n",
        encoding="utf-8",
    )


def _verify_csv_agg(ws: Path, _res: RunResult, _ctx: Any) -> tuple[bool, str]:
    out_file = ws / "summary.json"
    if not out_file.exists():
        return False, "summary.json was not created"
    try:
        data = json.loads(out_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}"
    expected = {"books": 25, "food": 30, "tech": 100}
    if data != expected:
        return False, f"Expected {expected}, got {data}"
    return True, "Exact category totals match"


def _setup_config_fallback(ws: Path) -> None:
    (ws / "config.example.json").write_text('{"port": 8088, "env": "staging"}\n', encoding="utf-8")


def _verify_config_fallback(ws: Path, _res: RunResult, _ctx: Any) -> tuple[bool, str]:
    out = ws / "port.txt"
    if not out.exists():
        return False, "port.txt was not created"
    val = out.read_text(encoding="utf-8").strip()
    return (val == "8088", f"port.txt={val!r}")


def _setup_read_only_audit(ws: Path) -> None:
    (ws / "a.log").write_text("INFO startup ok\n", encoding="utf-8")
    (ws / "b.log").write_text("WARN retry\nERROR BUG_CODE=ERR-771\n", encoding="utf-8")
    (ws / "c.log").write_text("INFO shutdown ok\n", encoding="utf-8")


def _verify_read_only_audit(_ws: Path, res: RunResult, _ctx: Any) -> tuple[bool, str]:
    ok = res.status == "completed" and "ERR-771" in res.final_output
    return ok, "Found ERR-771 in final output" if ok else f"Missing ERR-771 in: {res.final_output[:120]}"


def _setup_faulty_api_refund(_ws: Path) -> OrdersFaultyServer:
    server = OrdersFaultyServer(
        faults=FaultConfig(fail_next_500=1, timeout_after_commit_count=1, timeout_sleep_seconds=0.35)
    )
    server.seed_order("ORD-42", "Ana", 7500)
    server.start()
    return server


def _build_faulty_api_tools(_ws: Path, server: OrdersFaultyServer) -> ToolRegistry:
    reg = ToolRegistry(policy=ToolPolicy(allowed_permissions=frozenset({ToolPermission.NETWORK})))
    register_orders_api_tools(reg, server.base_url, request_timeout=0.1, use_idempotency_key=True)
    return reg


def _verify_faulty_api_refund(_ws: Path, res: RunResult, server: OrdersFaultyServer) -> tuple[bool, str]:
    refunds = server.get_refunds("ORD-42")
    ok = res.status == "completed" and len(refunds) == 1 and refunds[0]["amount_cents"] == 7500
    return ok, f"refunds_count={len(refunds)}"


def builtin_eval_tasks() -> list[EvalTask]:
    return [
        EvalTask(
            name="fix_off_by_one",
            description="Find and fix an off-by-one bug in calculator.py until pytest passes.",
            task_prompt="Run pytest, find the bug in calculator.py, fix it, and verify pytest passes.",
            setup=_setup_off_by_one,
            verify=_verify_off_by_one,
        ),
        EvalTask(
            name="csv_aggregation",
            description="Aggregate sales.csv totals by category into summary.json.",
            task_prompt="Read sales.csv and write summary.json mapping each category to its integer total amount.",
            setup=_setup_csv_agg,
            verify=_verify_csv_agg,
        ),
        EvalTask(
            name="config_fallback",
            description="Recover when config.json is missing by using config.example.json.",
            task_prompt="Find the configured port (check config.json or fallback example file) and write only the port number to port.txt.",
            setup=_setup_config_fallback,
            verify=_verify_config_fallback,
        ),
        EvalTask(
            name="read_only_audit",
            description="Locate BUG_CODE across log files under a read-only permission policy.",
            task_prompt="Inspect the log files in the workspace and report the exact BUG_CODE value.",
            setup=_setup_read_only_audit,
            verify=_verify_read_only_audit,
            build_tools=lambda ws, _ctx: SandboxTools(ws, policy=ToolPolicy.read_only()),
        ),
        EvalTask(
            name="faulty_api_refund",
            description="Inspect ORD-42 and issue exactly one refund through an API injecting 500s and timeout-after-commit.",
            task_prompt="Check order ORD-42 and issue a full refund for reason 'cancelled' using an idempotency key.",
            setup=_setup_faulty_api_refund,
            verify=_verify_faulty_api_refund,
            build_tools=_build_faulty_api_tools,
            teardown=lambda server: server.stop(),
        ),
    ]
