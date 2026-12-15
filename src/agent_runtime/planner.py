"""Phase 4 planning and task decomposition: explicit plan state, upfront vs. incremental modes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from .tool_layer import ToolDefinition, ToolPermission, ToolRegistry


class PlanningMode(StrEnum):
    NONE = "none"
    UPFRONT = "upfront"
    INCREMENTAL = "incremental"


class PlanStepStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    id: str
    title: str
    status: PlanStepStatus = PlanStepStatus.PENDING
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status.value,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PlanStep:
        return cls(
            id=str(raw["id"]),
            title=str(raw["title"]),
            status=PlanStepStatus(raw.get("status", "pending")),
            note=str(raw.get("note", "")),
        )


@dataclass
class TaskPlan:
    goal: str
    steps: list[PlanStep] = field(default_factory=list)
    revision: int = 1
    history: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"Plan (rev {self.revision}) — Goal: {self.goal}"]
        for s in self.steps:
            suffix = f" ({s.note})" if s.note else ""
            lines.append(f"  [{s.status.value}] {s.id}. {s.title}{suffix}")
        return "\n".join(lines)

    def is_complete(self) -> bool:
        return bool(self.steps) and all(
            s.status in (PlanStepStatus.COMPLETED, PlanStepStatus.SKIPPED)
            for s in self.steps
        )

    def get_step(self, step_id: str) -> PlanStep | None:
        for s in self.steps:
            if s.id == step_id:
                return s
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "revision": self.revision,
            "steps": [s.to_dict() for s in self.steps],
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TaskPlan:
        return cls(
            goal=str(raw["goal"]),
            revision=int(raw.get("revision", 1)),
            steps=[PlanStep.from_dict(s) for s in raw.get("steps", [])],
            history=list(raw.get("history", [])),
        )


class PlanHolder:
    """Mutable container holding the active run's TaskPlan and optional change callback."""

    def __init__(
        self,
        plan: TaskPlan | None = None,
        on_change: Callable[[str, TaskPlan, dict[str, Any]], None] | None = None,
    ):
        self.plan = plan
        self._on_change = on_change

    def notify(self, event_name: str, **meta: Any) -> None:
        if self.plan is not None and self._on_change is not None:
            self._on_change(event_name, self.plan, meta)


# --- Pydantic schemas for incremental planning tools ---


class PlanCreateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal: str = Field(..., min_length=1, description="Concise statement of the overall goal.")
    steps: list[str] = Field(
        ...,
        min_length=1,
        description="Ordered list of concrete steps to accomplish the goal.",
    )


class PlanUpdateStepArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: str = Field(..., min_length=1, description="Step ID (e.g. '1', '2').")
    status: PlanStepStatus = Field(..., description="New status for the step.")
    note: str = Field(default="", description="Short note about progress or failure reason.")


class PlanReviseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(..., min_length=1, description="Why the previous plan needed revision.")
    remaining_steps: list[str] = Field(
        ...,
        min_length=1,
        description="New ordered list of remaining steps to replace unfinished steps.",
    )


class PlanViewArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def register_plan_tools(registry: ToolRegistry, holder: PlanHolder) -> None:
    """Register `plan_create`, `plan_update_step`, `plan_revise`, and `plan_view`."""

    def _create(args: PlanCreateArgs) -> str:
        steps = [PlanStep(id=str(i), title=title) for i, title in enumerate(args.steps, start=1)]
        holder.plan = TaskPlan(
            goal=args.goal,
            steps=steps,
            revision=1,
            history=["rev 1: initial plan created"],
        )
        holder.notify("plan_created", steps_count=len(steps))
        return holder.plan.render()

    def _update(args: PlanUpdateStepArgs) -> str:
        if holder.plan is None:
            raise ValueError("No active plan exists yet. Call plan_create first.")
        step = holder.plan.get_step(args.step_id)
        if step is None:
            valid = ", ".join(s.id for s in holder.plan.steps)
            raise ValueError(f"Unknown step_id '{args.step_id}'. Valid IDs: {valid}.")
        step.status = args.status
        if args.note:
            step.note = args.note
        holder.notify(
            "plan_updated",
            step_id=step.id,
            status=step.status.value,
            note=step.note,
        )
        return holder.plan.render()

    def _revise(args: PlanReviseArgs) -> str:
        if holder.plan is None:
            raise ValueError("No active plan exists yet. Call plan_create first.")
        # Preserve already-finished or failed steps as audit history; replace pending/in_progress.
        kept = [
            s
            for s in holder.plan.steps
            if s.status in (PlanStepStatus.COMPLETED, PlanStepStatus.FAILED, PlanStepStatus.SKIPPED)
        ]
        next_id = len(kept) + 1
        new_steps = [
            PlanStep(id=str(next_id + idx), title=title)
            for idx, title in enumerate(args.remaining_steps)
        ]
        holder.plan.steps = kept + new_steps
        holder.plan.revision += 1
        holder.plan.history.append(f"rev {holder.plan.revision}: {args.reason}")
        holder.notify(
            "plan_revised",
            reason=args.reason,
            new_steps_count=len(new_steps),
        )
        return holder.plan.render()

    def _view(_args: PlanViewArgs) -> str:
        if holder.plan is None:
            return "No active plan."
        return holder.plan.render()

    defs = [
        ToolDefinition(
            name="plan_create",
            description="Create an explicit step-by-step plan for the task.",
            args_schema=PlanCreateArgs,
            handler=_create,
            permission=ToolPermission.READ,
            timeout=5.0,
        ),
        ToolDefinition(
            name="plan_update_step",
            description="Update the status of a step in the current plan.",
            args_schema=PlanUpdateStepArgs,
            handler=_update,
            permission=ToolPermission.READ,
            timeout=5.0,
        ),
        ToolDefinition(
            name="plan_revise",
            description="Revise the remaining steps of the plan when something fails or new facts emerge.",
            args_schema=PlanReviseArgs,
            handler=_revise,
            permission=ToolPermission.READ,
            timeout=5.0,
        ),
        ToolDefinition(
            name="plan_view",
            description="View the current task plan and step statuses.",
            args_schema=PlanViewArgs,
            handler=_view,
            permission=ToolPermission.READ,
            timeout=5.0,
        ),
    ]
    for td in defs:
        if registry.get(td.name) is None:
            registry.register(td)


UPFRONT_PLANNER_PROMPT = """You are a task planner. Break the user's task into a concise, ordered list of concrete steps.
Reply ONLY with a JSON object of the form:
{"goal": "<short goal>", "steps": ["step 1", "step 2", ...]}
Do not include markdown fences or extra commentary."""

INCREMENTAL_PLANNING_INSTRUCTIONS = """
Planning protocol:
- For multi-step tasks, start by calling `plan_create` to outline your steps.
- Update step progress with `plan_update_step` (`in_progress`, `completed`, `failed`, `skipped`).
- If a step fails or new information invalidates the rest of the plan, mark it `failed` and call `plan_revise` with the reason and updated remaining steps before continuing."""


def parse_upfront_plan(task: str, raw_text: str) -> TaskPlan:
    """Parse an upfront planner response (JSON preferred, line-list fallback)."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("steps"), list) and data["steps"]:
            goal = str(data.get("goal") or task)
            steps = [
                PlanStep(id=str(i), title=str(s).strip())
                for i, s in enumerate(data["steps"], start=1)
                if str(s).strip()
            ]
            if steps:
                return TaskPlan(
                    goal=goal,
                    steps=steps,
                    revision=1,
                    history=["rev 1: upfront plan generated before execution"],
                )
    except json.JSONDecodeError:
        pass

    # Fallback: parse bulleted/numbered lines if model did not strictly emit JSON.
    fallback_steps: list[PlanStep] = []
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-*•0123456789.) ").strip()
        if cleaned:
            fallback_steps.append(PlanStep(id=str(len(fallback_steps) + 1), title=cleaned))
    if not fallback_steps:
        fallback_steps = [PlanStep(id="1", title=task)]
    return TaskPlan(
        goal=task,
        steps=fallback_steps,
        revision=1,
        history=["rev 1: upfront plan generated (line fallback)"],
    )
