"""Phase 8 multi-agent coordination: roles, message passing, shared vs. isolated memory, parallel delegation, and failure propagation."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .context import ContextManager
from .loop import AgentRuntime
from .memory_tools import register_memory_tools
from .planner import PlanningMode
from .provider import LLMProvider
from .resilience import LoopDetector, RetryPolicy
from .state import StateStore
from .tool_layer import ToolDefinition, ToolPermission, ToolPolicy, ToolRegistry
from .tools import SandboxTools
from .types import Usage


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryScope(StrEnum):
    ISOLATED = "isolated"
    SHARED = "shared"


@dataclass(frozen=True)
class AgentMessage:
    sender: str
    recipient: str
    kind: str  # "delegation" | "result" | "failure" | "note"
    content: str
    run_id: str = ""
    ts: str = field(default_factory=_utcnow)


class MessageBus:
    """In-memory auditable message bus connecting collaborating agents."""

    def __init__(self) -> None:
        self._messages: list[AgentMessage] = []

    def send(
        self,
        *,
        sender: str,
        recipient: str,
        kind: str,
        content: str,
        run_id: str = "",
    ) -> AgentMessage:
        msg = AgentMessage(
            sender=sender,
            recipient=recipient,
            kind=kind,
            content=content,
            run_id=run_id,
        )
        self._messages.append(msg)
        return msg

    def inbox(self, recipient: str) -> list[AgentMessage]:
        return [m for m in self._messages if m.recipient == recipient]

    def history(self) -> list[AgentMessage]:
        return list(self._messages)


@dataclass(frozen=True)
class AgentRoleSpec:
    name: str
    system_prompt: str
    policy: ToolPolicy = field(default_factory=ToolPolicy)
    max_steps: int = 10
    memory_scope: MemoryScope = MemoryScope.ISOLATED
    planning_mode: PlanningMode = PlanningMode.NONE
    provider_factory: Callable[[], LLMProvider] | None = None


@dataclass(frozen=True)
class DelegationResult:
    agent_name: str
    run_id: str
    status: str
    output: str
    steps: int
    usage: Usage
    error: str | None = None
    trace_path: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "completed"


@dataclass
class PipelineResult:
    workflow_id: str
    status: str  # "completed" | "failed"
    stages: list[DelegationResult]
    total_usage: Usage
    failed_stage: str | None = None
    error: str | None = None


class MultiAgentCoordinator:
    """Coordinates specialized agents over a shared workspace, StateStore, and MessageBus."""

    def __init__(
        self,
        *,
        workspace: Path | str,
        default_provider_factory: Callable[[], LLMProvider],
        roles: Sequence[AgentRoleSpec],
        state_store: StateStore | None = None,
        trace_dir: Path | str | None = "runs/multi_agent",
        workflow_id: str | None = None,
        llm_retry: RetryPolicy | None = None,
        tool_retry: RetryPolicy | None = None,
        context_manager: ContextManager | None = None,
    ):
        self.workspace = Path(workspace).resolve()
        self.default_provider_factory = default_provider_factory
        self.roles: dict[str, AgentRoleSpec] = {r.name: r for r in roles}
        self.state_store = state_store
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.workflow_id = workflow_id or f"wf-{uuid.uuid4().hex[:8]}"
        self.bus = MessageBus()
        self.llm_retry = llm_retry
        self.tool_retry = tool_retry
        self.context_manager = context_manager

    def _memory_namespace(self, role: AgentRoleSpec, run_id: str) -> str:
        if role.memory_scope == MemoryScope.SHARED:
            return f"shared:{self.workflow_id}"
        return f"isolated:{role.name}:{run_id}"

    async def delegate(
        self,
        role_name: str,
        task: str,
        *,
        sender: str = "coordinator",
        run_id: str | None = None,
    ) -> DelegationResult:
        role = self.roles.get(role_name)
        if role is None:
            available = ", ".join(sorted(self.roles))
            raise ValueError(f"Unknown agent role '{role_name}'. Available: {available}.")

        sub_run_id = run_id or f"{self.workflow_id}-{role.name}-{uuid.uuid4().hex[:6]}"
        self.bus.send(
            sender=sender,
            recipient=role.name,
            kind="delegation",
            content=task,
            run_id=sub_run_id,
        )

        provider = (
            role.provider_factory()
            if role.provider_factory is not None
            else self.default_provider_factory()
        )
        tools = SandboxTools(self.workspace, policy=role.policy)
        if self.state_store is not None:
            register_memory_tools(
                tools,
                self.state_store,
                namespace=self._memory_namespace(role, sub_run_id),
            )

        runtime = AgentRuntime(
            provider,
            tools,
            system_prompt=role.system_prompt,
            max_steps=role.max_steps,
            trace_dir=self.trace_dir,
            state_store=self.state_store,
            planning_mode=role.planning_mode,
            llm_retry=self.llm_retry,
            tool_retry=self.tool_retry,
            loop_detector=LoopDetector(max_identical_calls=3),
            context_manager=self.context_manager,
        )

        result = await runtime.run(task, run_id=sub_run_id, workspace=str(self.workspace))
        delegation = DelegationResult(
            agent_name=role.name,
            run_id=result.run_id,
            status=result.status,
            output=result.final_output,
            steps=result.steps,
            usage=result.usage,
            error=result.error,
            trace_path=result.trace_path,
        )
        self.bus.send(
            sender=role.name,
            recipient=sender,
            kind="result" if delegation.succeeded else "failure",
            content=delegation.output if delegation.succeeded else (delegation.error or delegation.status),
            run_id=sub_run_id,
        )
        return delegation

    async def delegate_parallel(
        self,
        assignments: Sequence[tuple[str, str]],
        *,
        sender: str = "coordinator",
        max_concurrency: int = 4,
        fail_fast: bool = False,
    ) -> list[DelegationResult]:
        """Run multiple delegations concurrently with bounded concurrency and optional fail-fast."""
        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _bounded(role_name: str, task: str) -> DelegationResult:
            async with semaphore:
                res = await self.delegate(role_name, task, sender=sender)
                if fail_fast and not res.succeeded:
                    raise _SubagentFailure(res)
                return res

        if not fail_fast:
            return list(
                await asyncio.gather(*[_bounded(role, task) for role, task in assignments])
            )

        tasks = [asyncio.create_task(_bounded(role, task)) for role, task in assignments]
        try:
            return list(await asyncio.gather(*tasks))
        except _SubagentFailure as exc:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise RuntimeError(
                f"Parallel delegation aborted (fail_fast): agent '{exc.result.agent_name}' "
                f"failed with status={exc.result.status}: {exc.result.error}"
            ) from exc

    async def run_pipeline(
        self,
        stages: Sequence[tuple[str, Callable[[list[DelegationResult]], str]]],
    ) -> PipelineResult:
        """Execute a sequential multi-agent pipeline (e.g. researcher -> executor -> verifier).

        Stops immediately and propagates failure if any stage does not complete.
        """
        completed_stages: list[DelegationResult] = []
        total_usage = Usage()

        for role_name, prompt_builder in stages:
            prompt = prompt_builder(completed_stages)
            sender = completed_stages[-1].agent_name if completed_stages else "coordinator"
            res = await self.delegate(role_name, prompt, sender=sender)
            completed_stages.append(res)
            total_usage.add(res.usage)

            if not res.succeeded:
                return PipelineResult(
                    workflow_id=self.workflow_id,
                    status="failed",
                    stages=completed_stages,
                    total_usage=total_usage,
                    failed_stage=role_name,
                    error=res.error or f"Stage '{role_name}' ended with status={res.status}",
                )

        return PipelineResult(
            workflow_id=self.workflow_id,
            status="completed",
            stages=completed_stages,
            total_usage=total_usage,
        )


class _SubagentFailure(Exception):
    def __init__(self, result: DelegationResult):
        super().__init__(result.error or result.status)
        self.result = result


# --- Dynamic delegation tool for an LLM-driven coordinator agent ---


class DelegateTaskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str = Field(..., min_length=1, description="Name of the specialist agent role.")
    task: str = Field(..., min_length=1, description="Clear, self-contained task for the subagent.")


def register_delegation_tool(
    registry: ToolRegistry,
    coordinator: MultiAgentCoordinator,
    *,
    sender: str = "coordinator",
) -> None:
    """Allow an LLM coordinator agent to delegate sub-tasks dynamically via `delegate_task`."""

    async def _delegate(args: DelegateTaskArgs) -> str:
        res = await coordinator.delegate(args.role, args.task, sender=sender)
        return json.dumps(
            {
                "agent": res.agent_name,
                "run_id": res.run_id,
                "status": res.status,
                "steps": res.steps,
                "output": res.output,
                "error": res.error,
            },
            ensure_ascii=False,
        )

    available = ", ".join(sorted(coordinator.roles))
    registry.register(
        ToolDefinition(
            name="delegate_task",
            description=f"Delegate a sub-task to a specialist agent ({available}).",
            args_schema=DelegateTaskArgs,
            handler=_delegate,
            permission=ToolPermission.EXEC,
            timeout=120.0,
            idempotent=False,
        )
    )
