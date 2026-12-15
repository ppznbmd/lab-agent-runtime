"""Phase 9 Terminal-Bench style task loader, oracle verifier, Docker runner, and pass^k metric."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .context import ContextManager
from .docker_sandbox import DockerSandbox, DockerSandboxConfig, DockerSandboxTools, build_docker_image
from .evals import EvalReport, TrialOutcome
from .loop import AgentRuntime
from .observability import TraceSummary, analyze_trace
from .planner import PlanningMode
from .provider import LLMProvider
from .resilience import LoopDetector, RetryPolicy
from .state import StateStore


def pass_pow_k(successes: int, trials: int, k: int) -> float:
    """Unbiased estimator of pass^k (tau-bench): probability of k consecutive successes.

    Computed as C(c, k) / C(n, k) where c = successes and n = trials.
    """
    if k < 1 or trials < k:
        raise ValueError(f"Invalid pass^k parameters: successes={successes}, trials={trials}, k={k}")
    if successes < k:
        return 0.0
    return math.comb(successes, k) / math.comb(trials, k)


@dataclass(frozen=True)
class TBenchTask:
    name: str
    root_dir: Path
    instruction: str
    environment_dir: Path
    oracle_script: Path
    test_file: Path
    difficulty: str = "medium"
    max_steps: int = 15
    command_timeout: float = 30.0
    network_mode: str = "none"
    workdir: str = "/workspace"

    @property
    def image_tag(self) -> str:
        return f"lab-agent-tbench-{self.name}:latest"


def load_tbench_task(task_dir: Path | str) -> TBenchTask:
    root = Path(task_dir).resolve()
    instruction_path = root / "instruction.md"
    env_dir = root / "environment"
    oracle_path = root / "solution" / "solve.sh"
    test_path = root / "tests" / "test_state.py"
    toml_path = root / "task.toml"

    for required in (instruction_path, env_dir / "Dockerfile", oracle_path, test_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing required Terminal-Bench file: {required}")

    meta = tomllib.loads(toml_path.read_text(encoding="utf-8")) if toml_path.exists() else {}
    return TBenchTask(
        name=meta.get("name") or root.name,
        root_dir=root,
        instruction=instruction_path.read_text(encoding="utf-8").strip(),
        environment_dir=env_dir,
        oracle_script=oracle_path,
        test_file=test_path,
        difficulty=str(meta.get("difficulty", "medium")),
        max_steps=int(meta.get("max_steps", 15)),
        command_timeout=float(meta.get("command_timeout", 30.0)),
        network_mode=str(meta.get("network_mode", "none")),
        workdir=str(meta.get("workdir", "/workspace")),
    )


def discover_tbench_tasks(tasks_dir: Path | str) -> list[TBenchTask]:
    base = Path(tasks_dir)
    if not base.is_dir():
        return []
    tasks: list[TBenchTask] = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / "instruction.md").is_file():
            tasks.append(load_tbench_task(child))
    return tasks


async def _run_hidden_tests(sandbox: DockerSandbox, test_file: Path) -> tuple[bool, str]:
    """Copy hidden test_state.py into /tests ONLY after execution finishes (anti-reward-hacking)."""
    sandbox.copy_to(test_file, "/tests/test_state.py")
    rc, out, err = await sandbox.exec_shell("pytest -q /tests/test_state.py", timeout=60.0)
    combined = (out + "\n" + err).strip()
    return rc == 0, combined


@dataclass(frozen=True)
class OracleCheckResult:
    task_name: str
    initial_failed_as_expected: bool
    oracle_passed: bool
    initial_output: str
    oracle_output: str

    @property
    def ok(self) -> bool:
        return self.initial_failed_as_expected and self.oracle_passed


async def verify_oracle(task: TBenchTask) -> OracleCheckResult:
    """Validate a Terminal-Bench task: initial state MUST fail tests, oracle solve.sh MUST pass."""
    build_docker_image(task.environment_dir, task.image_tag)
    cfg = DockerSandboxConfig(
        image=task.image_tag,
        workdir=task.workdir,
        network_mode=task.network_mode,
        command_timeout=task.command_timeout,
    )

    # 1. Confirm initial broken state fails hidden tests.
    with DockerSandbox(cfg) as sb_init:
        init_passed, init_out = await _run_hidden_tests(sb_init, task.test_file)

    # 2. Confirm oracle solve.sh solves the task cleanly in a fresh container.
    with DockerSandbox(cfg) as sb_oracle:
        sb_oracle.copy_to(task.oracle_script, "/tmp/solve.sh")
        rc, out, err = await sb_oracle.exec_shell("sh /tmp/solve.sh", timeout=60.0)
        if rc != 0:
            return OracleCheckResult(
                task_name=task.name,
                initial_failed_as_expected=not init_passed,
                oracle_passed=False,
                initial_output=init_out,
                oracle_output=f"solve.sh exited {rc}: {out}\n{err}",
            )
        oracle_passed, oracle_out = await _run_hidden_tests(sb_oracle, task.test_file)

    return OracleCheckResult(
        task_name=task.name,
        initial_failed_as_expected=not init_passed,
        oracle_passed=oracle_passed,
        initial_output=init_out,
        oracle_output=oracle_out,
    )


class TerminalBenchRunner:
    """Runs Terminal-Bench tasks inside ephemeral Docker sandboxes with hidden post-run grading."""

    def __init__(
        self,
        *,
        trace_dir: Path | str = "runs/tbench",
        planning_mode: PlanningMode = PlanningMode.NONE,
        llm_retry: RetryPolicy | None = None,
        tool_retry: RetryPolicy | None = None,
        loop_detector_limit: int | None = 3,
        context_manager: ContextManager | None = None,
    ):
        self.trace_dir = Path(trace_dir)
        self.planning_mode = planning_mode
        self.llm_retry = llm_retry or RetryPolicy(max_attempts=3, initial_delay=0.2)
        self.tool_retry = tool_retry or RetryPolicy(max_attempts=2, initial_delay=0.1)
        self.loop_detector_limit = loop_detector_limit
        self.context_manager = context_manager

    async def run(
        self,
        tasks: Sequence[TBenchTask],
        *,
        provider_factory: Callable[[TBenchTask, int], LLMProvider],
        trials: int = 1,
    ) -> EvalReport:
        if trials < 1:
            raise ValueError("trials must be >= 1")

        outcomes: list[TrialOutcome] = []
        provider_name = ""
        model_name = ""

        for task in tasks:
            build_docker_image(task.environment_dir, task.image_tag)
            cfg = DockerSandboxConfig(
                image=task.image_tag,
                workdir=task.workdir,
                network_mode=task.network_mode,
                command_timeout=task.command_timeout,
            )

            for trial_idx in range(1, trials + 1):
                store = StateStore(":memory:")
                try:
                    with DockerSandbox(cfg) as sandbox:
                        provider = provider_factory(task, trial_idx)
                        provider_name = provider.name
                        model_name = provider.model
                        tools = DockerSandboxTools(sandbox)
                        loop_detector = (
                            LoopDetector(max_identical_calls=self.loop_detector_limit)
                            if self.loop_detector_limit
                            else None
                        )
                        runtime = AgentRuntime(
                            provider,
                            tools,
                            max_steps=task.max_steps,
                            trace_dir=self.trace_dir,
                            state_store=store,
                            planning_mode=self.planning_mode,
                            llm_retry=self.llm_retry,
                            tool_retry=self.tool_retry,
                            loop_detector=loop_detector,
                            context_manager=self.context_manager,
                        )
                        run_id = f"tbench-{task.name}-t{trial_idx}"
                        result = await runtime.run(
                            task.instruction, run_id=run_id, workspace=task.workdir
                        )
                        passed, reason = await _run_hidden_tests(sandbox, task.test_file)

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

        return EvalReport(
            provider_name=provider_name,
            model_name=model_name,
            trials_per_task=trials,
            outcomes=outcomes,
        )
