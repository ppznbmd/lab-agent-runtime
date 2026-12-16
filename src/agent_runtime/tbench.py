"""Phase 9+ Terminal-Bench task loader, oracle verifier, Docker runner, and pass^k metric.

Supports both:
1. Simple single-container tasks (`tests/test_state.py` injected post-run).
2. Official Harbor / `harbor-framework/terminal-bench` separate-verifier tasks
   (`tests/Dockerfile` + `tests/test.sh` + `/logs/verifier/reward.txt`).
"""

from __future__ import annotations

import asyncio
import math
import tempfile
import tomllib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .context import ContextManager
from .docker_sandbox import DockerSandbox, DockerSandboxConfig, DockerSandboxTools, build_docker_image
from .evals import EvalReport, TrialOutcome
from .hooks import RuntimeHooks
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


def _detect_dockerfile_workdir(dockerfile_path: Path, default: str = "/workspace") -> str:
    workdir = default
    for raw in dockerfile_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line.upper().startswith("WORKDIR "):
            candidate = line.split(None, 1)[1].strip()
            if candidate:
                workdir = candidate
    return workdir


@dataclass(frozen=True)
class TBenchTask:
    name: str
    root_dir: Path
    instruction: str
    environment_dir: Path
    oracle_script: Path
    tests_dir: Path
    test_file: Path | None = None
    test_script: Path | None = None
    verifier_dockerfile: Path | None = None
    difficulty: str = "medium"
    max_steps: int = 15
    command_timeout: float = 30.0
    network_mode: str = "none"
    workdir: str = "/workspace"
    memory_limit: str = "512m"
    cpus: str = "1.0"

    @property
    def image_tag(self) -> str:
        return f"lab-agent-tbench-{self.name}:latest"

    @property
    def verifier_image_tag(self) -> str:
        return f"lab-agent-tbench-{self.name}-verifier:latest"

    @property
    def uses_separate_verifier(self) -> bool:
        return self.verifier_dockerfile is not None and self.test_script is not None


def load_tbench_task(task_dir: Path | str) -> TBenchTask:
    root = Path(task_dir).resolve()
    instruction_path = root / "instruction.md"
    env_dir = root / "environment"
    env_dockerfile = env_dir / "Dockerfile"
    oracle_path = root / "solution" / "solve.sh"
    tests_dir = root / "tests"
    test_state_path = tests_dir / "test_state.py"
    test_sh_path = tests_dir / "test.sh"
    verifier_dockerfile = tests_dir / "Dockerfile"
    toml_path = root / "task.toml"

    for required in (instruction_path, env_dockerfile, oracle_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing required Terminal-Bench file: {required}")
    if not test_state_path.exists() and not test_sh_path.exists():
        raise FileNotFoundError(
            f"Task {root.name} must contain either tests/test_state.py or tests/test.sh"
        )

    meta = tomllib.loads(toml_path.read_text(encoding="utf-8")) if toml_path.exists() else {}
    env_meta = meta.get("environment") if isinstance(meta.get("environment"), dict) else {}
    meta_section = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}

    detected_workdir = _detect_dockerfile_workdir(env_dockerfile, default="/workspace")
    workdir = str(meta.get("workdir") or env_meta.get("workdir") or detected_workdir)

    memory_mb = env_meta.get("memory_mb")
    memory_limit = f"{int(memory_mb)}m" if memory_mb else str(meta.get("memory_limit", "512m"))
    cpus = str(env_meta.get("cpus") or meta.get("cpus") or "1.0")
    difficulty = str(meta.get("difficulty") or meta_section.get("difficulty") or "medium")

    return TBenchTask(
        name=str(meta.get("name") or root.name),
        root_dir=root,
        instruction=instruction_path.read_text(encoding="utf-8").strip(),
        environment_dir=env_dir,
        oracle_script=oracle_path,
        tests_dir=tests_dir,
        test_file=test_state_path if test_state_path.exists() else None,
        test_script=test_sh_path if test_sh_path.exists() else None,
        verifier_dockerfile=verifier_dockerfile if verifier_dockerfile.exists() else None,
        difficulty=difficulty,
        max_steps=int(meta.get("max_steps", 25 if verifier_dockerfile.exists() else 15)),
        command_timeout=float(meta.get("command_timeout", 60.0 if verifier_dockerfile.exists() else 30.0)),
        network_mode=str(meta.get("network_mode", "none")),
        workdir=workdir,
        memory_limit=memory_limit,
        cpus=cpus,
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


async def _run_hidden_tests(sandbox: DockerSandbox, task: TBenchTask) -> tuple[bool, str]:
    """Run hidden verification tests after agent execution finishes (anti-reward-hacking)."""
    if task.uses_separate_verifier:
        with tempfile.TemporaryDirectory(prefix=f"tbench-artifacts-{task.name}-") as tmp:
            extracted = Path(tmp) / "workdir_copy"
            sandbox.copy_from(task.workdir, extracted)

            verifier_cfg = DockerSandboxConfig(
                image=task.verifier_image_tag,
                workdir="/",
                memory_limit=task.memory_limit,
                cpus=task.cpus,
                pids_limit=256,
                network_mode="none",
                command_timeout=300.0,
            )
            with DockerSandbox(verifier_cfg) as verifier_sb:
                # Replace target workdir inside verifier container with agent's workdir.
                await verifier_sb.exec_shell(f"rm -rf {task.workdir} && mkdir -p {task.workdir}")
                verifier_sb.copy_to(extracted, task.workdir)
                # Copy contents out if docker cp nested `workdir_copy/` inside `task.workdir`.
                await verifier_sb.exec_shell(
                    f"if [ -d {task.workdir}/workdir_copy ]; then "
                    f"cp -a {task.workdir}/workdir_copy/. {task.workdir}/ && rm -rf {task.workdir}/workdir_copy; "
                    f"fi"
                )
                rc, out, err = await verifier_sb.exec_shell("bash /tests/test.sh", timeout=300.0)
                reward_rc, reward_out, _ = await verifier_sb.exec_shell(
                    "cat /logs/verifier/reward.txt 2>/dev/null || true", timeout=10.0
                )
                combined = (out + "\n" + err).strip()
                reward_str = reward_out.strip()
                if reward_rc == 0 and reward_str:
                    try:
                        passed = float(reward_str) >= 1.0
                        return passed, f"reward={reward_str}\n{combined[-1000:]}"
                    except ValueError:
                        pass
                return rc == 0, combined[-1000:]

    assert task.test_file is not None
    sandbox.copy_to(task.test_file, "/tests/test_state.py")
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


def _build_task_images(task: TBenchTask) -> None:
    build_docker_image(task.environment_dir, task.image_tag)
    if task.uses_separate_verifier:
        build_docker_image(task.tests_dir, task.verifier_image_tag)


async def verify_oracle(task: TBenchTask) -> OracleCheckResult:
    """Validate a Terminal-Bench task: initial state MUST fail tests, oracle solve.sh MUST pass."""
    _build_task_images(task)
    cfg = DockerSandboxConfig(
        image=task.image_tag,
        workdir=task.workdir,
        memory_limit=task.memory_limit,
        cpus=task.cpus,
        network_mode=task.network_mode,
        command_timeout=task.command_timeout,
    )

    # 1. Confirm initial broken state fails hidden tests.
    with DockerSandbox(cfg) as sb_init:
        init_passed, init_out = await _run_hidden_tests(sb_init, task)

    # 2. Confirm oracle solve.sh solves the task cleanly in a fresh container.
    with DockerSandbox(cfg) as sb_oracle:
        sb_oracle.copy_to(task.oracle_script.parent, "/solution")
        rc, out, err = await sb_oracle.exec_shell(
            "if [ -d /solution/solution ]; then cp -a /solution/solution/. /solution/ && rm -rf /solution/solution; fi && bash /solution/solve.sh",
            timeout=180.0,
        )
        if rc != 0:
            return OracleCheckResult(
                task_name=task.name,
                initial_failed_as_expected=not init_passed,
                oracle_passed=False,
                initial_output=init_out,
                oracle_output=f"solve.sh exited {rc}: {out}\n{err}",
            )
        oracle_passed, oracle_out = await _run_hidden_tests(sb_oracle, task)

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
        max_steps_override: int | None = None,
        llm_retry: RetryPolicy | None = None,
        tool_retry: RetryPolicy | None = None,
        loop_detector_limit: int | None = 4,
        loop_warn_at: int | None = 2,
        context_manager: ContextManager | None = None,
        on_trace_event: Callable[[dict[str, Any]], None] | None = None,
        max_concurrency: int = 1,
        hooks: RuntimeHooks | None = None,
    ):
        self.trace_dir = Path(trace_dir)
        self.planning_mode = planning_mode
        self.max_steps_override = max_steps_override
        self.llm_retry = llm_retry or RetryPolicy(max_attempts=3, initial_delay=0.2)
        self.tool_retry = tool_retry or RetryPolicy(max_attempts=2, initial_delay=0.1)
        self.loop_detector_limit = loop_detector_limit
        self.loop_warn_at = loop_warn_at
        self.context_manager = context_manager
        self.on_trace_event = on_trace_event
        self.max_concurrency = max(1, max_concurrency)
        self.hooks = hooks

    async def _run_single_trial(
        self,
        task: TBenchTask,
        trial_idx: int,
        provider_factory: Callable[[TBenchTask, int], LLMProvider],
    ) -> tuple[TrialOutcome, str, str]:
        cfg = DockerSandboxConfig(
            image=task.image_tag,
            workdir=task.workdir,
            memory_limit=task.memory_limit,
            cpus=task.cpus,
            network_mode=task.network_mode,
            command_timeout=task.command_timeout,
        )
        store = StateStore(":memory:")
        provider: LLMProvider | None = None
        sandbox = DockerSandbox(cfg)
        try:
            await asyncio.to_thread(sandbox.start)
            provider = provider_factory(task, trial_idx)
            provider_name = provider.name
            model_name = provider.model
            tools = DockerSandboxTools(sandbox)
            loop_detector = (
                LoopDetector(
                    max_identical_calls=self.loop_detector_limit,
                    warn_at=self.loop_warn_at
                    if self.loop_warn_at and self.loop_warn_at < self.loop_detector_limit
                    else None,
                )
                if self.loop_detector_limit
                else None
            )
            # Clone ContextManager per trial so concurrent trials have isolated token calibration.
            trial_ctx = (
                ContextManager(
                    self.context_manager.budget,
                    summarizer=self.context_manager.summarizer,
                )
                if self.context_manager is not None
                else None
            )
            max_steps = self.max_steps_override or task.max_steps
            runtime = AgentRuntime(
                provider,
                tools,
                max_steps=max_steps,
                trace_dir=self.trace_dir,
                state_store=store,
                planning_mode=self.planning_mode,
                llm_retry=self.llm_retry,
                tool_retry=self.tool_retry,
                loop_detector=loop_detector,
                context_manager=trial_ctx,
                on_trace_event=self.on_trace_event,
                hooks=self.hooks,
            )
            run_id = f"tbench-{task.name}-t{trial_idx}-{uuid.uuid4().hex[:6]}"
            result = await runtime.run(
                task.instruction, run_id=run_id, workspace=task.workdir
            )
            passed, reason = await _run_hidden_tests(sandbox, task)

            summary: TraceSummary | None = (
                analyze_trace(result.trace_path) if result.trace_path else None
            )
            outcome = TrialOutcome(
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
            return outcome, provider_name, model_name
        finally:
            await asyncio.to_thread(sandbox.stop)
            if provider is not None and hasattr(provider, "aclose"):
                await provider.aclose()
            store.close()

    async def run(
        self,
        tasks: Sequence[TBenchTask],
        *,
        provider_factory: Callable[[TBenchTask, int], LLMProvider],
        trials: int = 1,
    ) -> EvalReport:
        if trials < 1:
            raise ValueError("trials must be >= 1")

        # Build Docker images once per task before launching concurrent trials.
        built: set[str] = set()
        for task in tasks:
            if task.image_tag not in built:
                _build_task_images(task)
                built.add(task.image_tag)

        jobs = [(task, trial_idx) for task in tasks for trial_idx in range(1, trials + 1)]
        if self.max_concurrency <= 1 or len(jobs) <= 1:
            results = [
                await self._run_single_trial(task, trial_idx, provider_factory)
                for task, trial_idx in jobs
            ]
        else:
            sem = asyncio.Semaphore(self.max_concurrency)

            async def _bounded(task: TBenchTask, trial_idx: int) -> tuple[TrialOutcome, str, str]:
                async with sem:
                    return await self._run_single_trial(task, trial_idx, provider_factory)

            results = list(
                await asyncio.gather(*(_bounded(task, trial_idx) for task, trial_idx in jobs))
            )

        outcomes = [item[0] for item in results]
        provider_name = results[-1][1] if results else ""
        model_name = results[-1][2] if results else ""

        return EvalReport(
            provider_name=provider_name,
            model_name=model_name,
            trials_per_task=trials,
            outcomes=outcomes,
        )
