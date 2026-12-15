"""Agent execution loop with JSONL tracing, SQLite checkpoints/resume, and planning modes."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from .planner import (
    INCREMENTAL_PLANNING_INSTRUCTIONS,
    UPFRONT_PLANNER_PROMPT,
    PlanHolder,
    PlanningMode,
    TaskPlan,
    parse_upfront_plan,
    register_plan_tools,
)
from .provider import LLMProvider
from .state import ExecutionState, StateStore, ToolExecutionRecord
from .tool_layer import ToolExecutor, ToolRegistry
from .trace import TraceWriter
from .types import Message, RunResult, ToolCall, ToolResult, Usage

DEFAULT_SYSTEM_PROMPT = """You are an autonomous task execution agent operating inside a workspace.
Use the available tools to inspect the workspace, perform the requested changes, and verify the outcome.
When the task is complete and verified, reply with a concise summary of what you did."""


class AgentRuntime:
    """Execution loop with tracing, SQLite state persistence, mid-step recovery, and planning."""

    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolExecutor,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 15,
        trace_dir: Path | str | None = "runs",
        state_store: StateStore | None = None,
        planning_mode: PlanningMode = PlanningMode.NONE,
    ):
        self.provider = provider
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.state_store = state_store
        self.planning_mode = planning_mode

        self._active_state: ExecutionState | None = None
        self._active_tracer: TraceWriter | None = None
        self._plan_holder = PlanHolder(on_change=self._on_plan_change)

        if self.planning_mode == PlanningMode.INCREMENTAL and isinstance(self.tools, ToolRegistry):
            register_plan_tools(self.tools, self._plan_holder)

    def _on_plan_change(self, event_name: str, plan: TaskPlan, meta: dict[str, Any]) -> None:
        if self._active_state is not None:
            self._active_state.plan = plan
            if self.state_store is not None:
                self.state_store.save_run_state(self._active_state)
        if self._active_tracer is not None:
            step = self._active_state.step if self._active_state is not None else 0
            self._active_tracer.record(
                event_name,
                step=step,
                revision=plan.revision,
                plan=plan.to_dict(),
                **meta,
            )

    def _effective_system_prompt(self) -> str:
        if self.planning_mode == PlanningMode.INCREMENTAL:
            return f"{self.system_prompt}\n{INCREMENTAL_PLANNING_INSTRUCTIONS}"
        return self.system_prompt

    async def _generate_upfront_plan(
        self,
        task: str,
        state: ExecutionState,
        tracer: TraceWriter | None,
    ) -> TaskPlan:
        started = time.perf_counter()
        response = await self.provider.complete(
            [
                Message(role="system", content=UPFRONT_PLANNER_PROMPT),
                Message(role="user", content=task),
            ],
            tools=(),
        )
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        state.usage.add(response.usage)
        plan = parse_upfront_plan(task, response.content)
        state.plan = plan
        self._plan_holder.plan = plan
        if tracer:
            tracer.record(
                "plan_created",
                step=0,
                mode="upfront",
                duration_ms=duration_ms,
                usage=response.usage.to_dict(),
                revision=plan.revision,
                plan=plan.to_dict(),
            )
        return plan

    async def run(
        self,
        task: str,
        *,
        run_id: str | None = None,
        workspace: str | None = None,
    ) -> RunResult:
        run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        trace_path = (self.trace_dir / f"{run_id}.jsonl") if self.trace_dir else None
        tracer = TraceWriter(trace_path, run_id) if trace_path else None
        system_prompt = self._effective_system_prompt()

        state = ExecutionState(
            run_id=run_id,
            task=task,
            status="running",
            step=0,
            max_steps=self.max_steps,
            provider_name=self.provider.name,
            model_name=self.provider.model,
            system_prompt=system_prompt,
            usage=Usage(),
            trace_path=str(trace_path) if trace_path else None,
            workspace=workspace,
        )
        self._active_state = state
        self._active_tracer = tracer
        self._plan_holder.plan = None

        tool_specs = self.tools.specs()
        if tracer:
            tracer.record(
                "run_start",
                provider=self.provider.name,
                model=self.provider.model,
                max_steps=self.max_steps,
                planning_mode=self.planning_mode.value,
                task=task,
                tools=[t.name for t in tool_specs],
            )

        user_content = task
        if self.planning_mode == PlanningMode.UPFRONT:
            plan = await self._generate_upfront_plan(task, state, tracer)
            user_content = f"{task}\n\nFollow this upfront plan:\n{plan.render()}"

        messages: list[Message] = [
            Message(role="system", content=system_prompt),
            Message(role="user", content=user_content),
        ]

        if self.state_store is not None:
            self.state_store.save_run_state(state)
            for idx, msg in enumerate(messages):
                self.state_store.append_message(run_id, idx, msg)

        return await self._execute_loop(
            state=state,
            messages=messages,
            tracer=tracer,
            start_step=1,
        )

    async def resume(
        self,
        run_id: str,
        *,
        max_steps: int | None = None,
    ) -> RunResult:
        if self.state_store is None:
            raise RuntimeError("Cannot resume a run without a configured StateStore.")

        checkpoint = self.state_store.load_checkpoint(run_id)
        state = checkpoint.state
        messages = checkpoint.messages

        if state.status == "completed":
            return RunResult(
                run_id=state.run_id,
                status=state.status,
                final_output=state.final_output,
                steps=state.step,
                usage=state.usage,
                trace_path=state.trace_path,
                error=state.error,
                plan=state.plan,
            )

        if max_steps is not None:
            state.max_steps = max_steps
        state.status = "running"
        state.error = None
        state.provider_name = self.provider.name
        state.model_name = self.provider.model
        self.state_store.save_run_state(state)

        tracer = TraceWriter(state.trace_path, run_id) if state.trace_path else None
        self._active_state = state
        self._active_tracer = tracer
        self._plan_holder.plan = state.plan

        if tracer:
            tracer.record(
                "run_resume",
                from_step=state.step,
                max_steps=state.max_steps,
                provider=self.provider.name,
                model=self.provider.model,
            )

        if messages and messages[-1].role == "assistant" and messages[-1].tool_calls:
            pending_calls = messages[-1].tool_calls
            completed = self.state_store.get_step_tool_results(run_id, state.step)
            results = await self._execute_tool_calls(
                run_id=run_id,
                step=state.step,
                tool_calls=pending_calls,
                tracer=tracer,
                reusable=completed,
            )
            self._append_message(run_id, messages, Message(role="tool", tool_results=tuple(results)))

        return await self._execute_loop(
            state=state,
            messages=messages,
            tracer=tracer,
            start_step=state.step + 1,
        )

    def _append_message(self, run_id: str, messages: list[Message], msg: Message) -> None:
        seq = len(messages)
        messages.append(msg)
        if self.state_store is not None:
            self.state_store.append_message(run_id, seq, msg)

    async def _execute_tool_calls(
        self,
        *,
        run_id: str,
        step: int,
        tool_calls: tuple[ToolCall, ...],
        tracer: TraceWriter | None,
        reusable: dict[str, ToolExecutionRecord] | None = None,
    ) -> list[ToolResult]:
        results: list[ToolResult] = []
        reusable = reusable or {}

        for tc in tool_calls:
            if tc.id in reusable:
                prev = reusable[tc.id]
                results.append(prev.to_tool_result())
                if tracer:
                    tracer.record(
                        "tool_reused",
                        step=step,
                        call_id=tc.id,
                        name=tc.name,
                        is_error=prev.is_error,
                        error_code=prev.error_code,
                    )
                continue

            tool_started = time.perf_counter()
            result = await self.tools.execute(tc)
            tool_ms = round((time.perf_counter() - tool_started) * 1000, 1)
            results.append(result)

            if self.state_store is not None:
                self.state_store.record_tool_result(
                    run_id,
                    ToolExecutionRecord(
                        step=step,
                        call_id=tc.id,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        output=result.output,
                        is_error=result.is_error,
                        error_code=result.error_code,
                        duration_ms=tool_ms,
                    ),
                )

            if tracer:
                tracer.record(
                    "tool_call",
                    step=step,
                    call_id=tc.id,
                    name=tc.name,
                    arguments=tc.arguments,
                    duration_ms=tool_ms,
                    is_error=result.is_error,
                    error_code=result.error_code,
                    output_preview=result.output[:500],
                    output_chars=len(result.output),
                )

        return results

    async def _execute_loop(
        self,
        *,
        state: ExecutionState,
        messages: list[Message],
        tracer: TraceWriter | None,
        start_step: int,
    ) -> RunResult:
        tool_specs = self.tools.specs()
        run_started = time.perf_counter()

        for step in range(start_step, state.max_steps + 1):
            llm_started = time.perf_counter()
            try:
                response = await self.provider.complete(messages, tool_specs)
            except Exception as exc:
                duration_ms = round((time.perf_counter() - llm_started) * 1000, 1)
                err_text = f"{type(exc).__name__}: {exc}"
                state.status = "error"
                state.error = err_text
                if self.state_store is not None:
                    self.state_store.save_run_state(state)
                if tracer:
                    tracer.record(
                        "llm_error",
                        step=step,
                        duration_ms=duration_ms,
                        error=err_text,
                    )
                    tracer.record(
                        "run_end",
                        status="error",
                        steps=state.step,
                        duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                        usage=state.usage.to_dict(),
                    )
                return RunResult(
                    run_id=state.run_id,
                    status="error",
                    final_output="",
                    steps=step,
                    usage=state.usage,
                    trace_path=state.trace_path,
                    error=err_text,
                    plan=state.plan,
                )

            llm_ms = round((time.perf_counter() - llm_started) * 1000, 1)
            state.step = step
            state.usage.add(response.usage)

            if tracer:
                tracer.record(
                    "llm_call",
                    step=step,
                    model=response.model or self.provider.model,
                    finish_reason=response.finish_reason,
                    duration_ms=llm_ms,
                    usage=response.usage.to_dict(),
                    content=response.content,
                    tool_calls=[
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in response.tool_calls
                    ],
                )

            if not response.tool_calls:
                self._append_message(
                    state.run_id,
                    messages,
                    Message(role="assistant", content=response.content),
                )
                state.status = "completed"
                state.final_output = response.content
                state.error = None
                if self.state_store is not None:
                    self.state_store.save_run_state(state)
                if tracer:
                    tracer.record(
                        "run_end",
                        status="completed",
                        steps=state.step,
                        duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                        usage=state.usage.to_dict(),
                    )
                return RunResult(
                    run_id=state.run_id,
                    status="completed",
                    final_output=response.content,
                    steps=state.step,
                    usage=state.usage,
                    trace_path=state.trace_path,
                    plan=state.plan,
                )

            self._append_message(
                state.run_id,
                messages,
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                ),
            )
            if self.state_store is not None:
                self.state_store.save_run_state(state)

            results = await self._execute_tool_calls(
                run_id=state.run_id,
                step=step,
                tool_calls=response.tool_calls,
                tracer=tracer,
            )
            self._append_message(
                state.run_id,
                messages,
                Message(role="tool", tool_results=tuple(results)),
            )

        state.status = "max_steps_exceeded"
        state.error = f"Exceeded max_steps ({state.max_steps}) without completing."
        if self.state_store is not None:
            self.state_store.save_run_state(state)
        if tracer:
            tracer.record(
                "run_end",
                status="max_steps_exceeded",
                steps=state.step,
                duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                usage=state.usage.to_dict(),
            )
        return RunResult(
            run_id=state.run_id,
            status="max_steps_exceeded",
            final_output="",
            steps=state.step,
            usage=state.usage,
            trace_path=state.trace_path,
            error=state.error,
            plan=state.plan,
        )
