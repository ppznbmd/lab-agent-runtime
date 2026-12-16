"""Agent execution loop with JSONL tracing, SQLite checkpoints/resume, and planning modes."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .context import ContextCompactionStats, ContextManager, register_history_tools
from .hooks import RuntimeHooks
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
from .resilience import LoopDetector, RetryPolicy, is_transient_llm_error
from .state import ExecutionState, StateStore, ToolExecutionRecord
from .tool_layer import ToolErrorCode, ToolExecutor, ToolPermission, ToolRegistry
from .trace import TraceWriter
from .types import Message, ModelResponse, RunResult, ToolCall, ToolResult, ToolSpec, Usage

DEFAULT_SYSTEM_PROMPT = """You are an autonomous software engineering agent operating inside an isolated workspace.
Guidelines:
- Focus strictly on the workspace files and the specification; do not waste steps searching unrelated system directories for hidden grading tests.
- Prefer `find_files`, `grep`, and paginated `read_file` (`offset`/`limit`) to locate code quickly instead of verbose shell exploration.
- Reproduce bugs early with small scripts or tests in `/tmp`, then apply surgical edits with `edit_file` (or `write_file` for new files).
- Verify all edge cases before finishing, then reply with a concise summary of what you changed and verified."""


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
        llm_retry: RetryPolicy | None = None,
        tool_retry: RetryPolicy | None = None,
        loop_detector: LoopDetector | None = None,
        context_manager: ContextManager | None = None,
        on_trace_event: Callable[[dict[str, Any]], None] | None = None,
        max_parallel_tools: int = 8,
        hooks: RuntimeHooks | None = None,
    ):
        self.provider = provider
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.state_store = state_store
        self.planning_mode = planning_mode
        self.llm_retry = llm_retry
        self.tool_retry = tool_retry
        self.loop_detector = loop_detector
        self.context_manager = context_manager
        self.on_trace_event = on_trace_event
        self.max_parallel_tools = max(1, max_parallel_tools)
        self.hooks = hooks

        self._active_state: ExecutionState | None = None
        self._active_tracer: TraceWriter | None = None
        self._next_msg_seq: int = 0
        self._session_state: ExecutionState | None = None
        self._session_messages: list[Message] = []
        self._plan_holder = PlanHolder(on_change=self._on_plan_change)

        if self.planning_mode == PlanningMode.INCREMENTAL and isinstance(self.tools, ToolRegistry):
            register_plan_tools(self.tools, self._plan_holder)
        if (
            self.context_manager is not None
            and self.state_store is not None
            and isinstance(self.tools, ToolRegistry)
        ):
            register_history_tools(
                self.tools,
                self.state_store,
                lambda: self._active_state.run_id if self._active_state else None,
            )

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
        tracer = (
            TraceWriter(trace_path, run_id, on_event=self.on_trace_event)
            if trace_path
            else None
        )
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
        if self.loop_detector is not None:
            self.loop_detector.reset()
        if self.context_manager is not None:
            self.context_manager.reset_calibration()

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
        self._next_msg_seq = len(messages)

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

        tracer = (
            TraceWriter(state.trace_path, run_id, on_event=self.on_trace_event)
            if state.trace_path
            else None
        )
        self._active_state = state
        self._active_tracer = tracer
        self._next_msg_seq = len(messages)
        self._plan_holder.plan = state.plan
        if self.loop_detector is not None:
            self.loop_detector.reset()
        if self.context_manager is not None:
            self.context_manager.reset_calibration()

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

    # ------------------------------------------------------------------
    # Multi-turn sessions (interactive chat)
    # ------------------------------------------------------------------

    @property
    def session_state(self) -> ExecutionState | None:
        """Execution state of the active multi-turn session, if any."""
        return self._session_state

    @property
    def session_messages(self) -> list[Message]:
        """Current in-memory (possibly compacted) message window of the session."""
        return self._session_messages

    def _start_session(self, user_message: str, run_id: str, workspace: str | None) -> None:
        trace_path = (self.trace_dir / f"{run_id}.jsonl") if self.trace_dir else None
        system_prompt = self._effective_system_prompt()
        state = ExecutionState(
            run_id=run_id,
            task=user_message,
            status="running",
            step=0,
            max_steps=0,
            provider_name=self.provider.name,
            model_name=self.provider.model,
            system_prompt=system_prompt,
            usage=Usage(),
            trace_path=str(trace_path) if trace_path else None,
            workspace=workspace,
        )
        messages = [Message(role="system", content=system_prompt)]
        if self.state_store is not None:
            self.state_store.save_run_state(state)
            self.state_store.append_message(run_id, 0, messages[0])
        self._next_msg_seq = 1
        self._session_state = state
        self._session_messages = messages
        if self.context_manager is not None:
            self.context_manager.reset_calibration()
        tracer = self._session_tracer(state)
        if tracer:
            tracer.record(
                "run_start",
                provider=self.provider.name,
                model=self.provider.model,
                max_steps=self.max_steps,
                planning_mode=self.planning_mode.value,
                task=user_message,
                tools=[t.name for t in self.tools.specs()],
                session=True,
            )

    def _load_session(self, run_id: str) -> None:
        if self.state_store is None:
            raise RuntimeError("Cannot reattach to a session without a configured StateStore.")
        checkpoint = self.state_store.load_checkpoint(run_id)
        self._session_state = checkpoint.state
        self._session_messages = checkpoint.messages
        self._next_msg_seq = len(checkpoint.messages)
        self._plan_holder.plan = checkpoint.state.plan
        if self.context_manager is not None:
            self.context_manager.reset_calibration()

    def attach_session(self, run_id: str) -> ExecutionState:
        """Load a stored session as the active one (any previous status)."""
        self._load_session(run_id)
        assert self._session_state is not None
        return self._session_state

    def _session_tracer(self, state: ExecutionState) -> TraceWriter | None:
        if not state.trace_path:
            return None
        return TraceWriter(state.trace_path, state.run_id, on_event=self.on_trace_event)

    def end_session(self) -> None:
        """Forget the in-memory session; the next `run_turn` without run_id starts a new one."""
        self._session_state = None
        self._session_messages = []

    async def run_turn(
        self,
        user_message: str,
        *,
        run_id: str | None = None,
        workspace: str | None = None,
        max_turn_steps: int | None = None,
    ) -> RunResult:
        """Run one user turn of a multi-turn session.

        - No active session and no `run_id`: start a new session.
        - `run_id` of a stored session other than the active one: reattach to it,
          whatever its previous status (completed, interrupted, error, ...).
        - Otherwise continue the active session, keeping its compacted window so the
          prompt prefix (and the provider's prompt cache) stays stable across turns.

        Each turn gets a fresh step budget of `max_turn_steps` (default: `max_steps`).
        """
        active = self._session_state
        if run_id is not None and (active is None or active.run_id != run_id):
            exists = False
            if self.state_store is not None:
                try:
                    self._load_session(run_id)
                    exists = True
                except KeyError:
                    exists = False
            if not exists:
                self._start_session(user_message, run_id, workspace)
        elif active is None:
            self._start_session(user_message, f"run-{uuid.uuid4().hex[:10]}", workspace)

        state = self._session_state
        assert state is not None
        messages = self._session_messages
        tracer = self._session_tracer(state)
        self._active_state = state
        self._active_tracer = tracer

        # A session that crashed or was killed mid-batch may end on unanswered tool calls.
        self._repair_dangling_tool_calls(state, messages)

        budget = max_turn_steps if max_turn_steps is not None else self.max_steps
        state.max_steps = state.step + max(1, budget)
        state.status = "running"
        state.error = None
        state.provider_name = self.provider.name
        state.model_name = self.provider.model
        if self.loop_detector is not None:
            self.loop_detector.reset()

        self._append_message(state.run_id, messages, Message(role="user", content=user_message))
        if self.state_store is not None:
            self.state_store.save_run_state(state)
        if tracer:
            tracer.record(
                "turn_start",
                step=state.step,
                max_steps=state.max_steps,
                user_message=user_message,
            )

        return await self._execute_loop(
            state=state,
            messages=messages,
            tracer=tracer,
            start_step=state.step + 1,
        )

    async def compact_now(self) -> ContextCompactionStats | None:
        """Compact the active session window immediately (e.g. `/compact`)."""
        if self.context_manager is None or not self._session_messages:
            return None
        messages = self._session_messages
        compacted, stats = await self.context_manager.prepare(messages, force=True)
        if stats is None:
            return None
        messages[:] = compacted
        state = self._session_state
        if state is not None:
            tracer = self._session_tracer(state)
            if tracer:
                tracer.record("context_compacted", step=state.step, manual=True, **stats.to_dict())
        return stats

    def _append_message(self, run_id: str, messages: list[Message], msg: Message) -> None:
        seq = self._next_msg_seq
        self._next_msg_seq += 1
        messages.append(msg)
        if self.state_store is not None:
            self.state_store.append_message(run_id, seq, msg)

    def _tool_is_idempotent(self, name: str) -> bool:
        if isinstance(self.tools, ToolRegistry):
            return self.tools.is_idempotent(name)
        return False

    async def _complete_with_retry(
        self,
        messages: list[Message],
        tool_specs: list[ToolSpec],
        *,
        step: int,
        tracer: TraceWriter | None,
    ) -> ModelResponse:
        policy = self.llm_retry or RetryPolicy(max_attempts=1)
        last_exc: Exception | None = None
        for attempt in range(1, policy.max_attempts + 1):
            try:
                return await self.provider.complete(messages, tool_specs)
            except Exception as exc:
                last_exc = exc
                if attempt >= policy.max_attempts or not is_transient_llm_error(exc):
                    raise
                delay = policy.delay_for(attempt, exc=exc)
                if tracer:
                    tracer.record(
                        "llm_retry",
                        step=step,
                        attempt=attempt,
                        max_attempts=policy.max_attempts,
                        delay_s=delay,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                if delay > 0:
                    await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    async def _execute_single_tool_with_retry(
        self,
        tc: ToolCall,
        *,
        step: int,
        tracer: TraceWriter | None,
    ) -> tuple[ToolResult, float]:
        policy = self.tool_retry or RetryPolicy(max_attempts=1)
        started = time.perf_counter()

        effective_tc = tc
        if self.hooks is not None:
            effective_tc, denial = await self.hooks.run_before_tool(step, tc)
            if denial is not None:
                if tracer:
                    tracer.record(
                        "tool_blocked_by_hook",
                        step=step,
                        call_id=tc.id,
                        name=tc.name,
                        reason=denial,
                    )
                blocked = ToolResult(
                    call_id=tc.id,
                    name=tc.name,
                    output=f"Tool '{tc.name}' blocked by runtime hook: {denial}",
                    is_error=True,
                    error_code=ToolErrorCode.PERMISSION_DENIED,
                )
                blocked = await self.hooks.run_after_tool(step, effective_tc, blocked)
                return blocked, round((time.perf_counter() - started) * 1000, 1)

        final_result: ToolResult | None = None
        for attempt in range(1, policy.max_attempts + 1):
            result = await self.tools.execute(effective_tc)
            if not result.is_error:
                final_result = result
                break

            retryable_code = (
                result.error_code is not None
                and result.error_code in policy.retryable_error_codes
            )
            if not retryable_code or attempt >= policy.max_attempts:
                final_result = result
                break

            if not self._tool_is_idempotent(effective_tc.name):
                if tracer:
                    tracer.record(
                        "tool_retry_skipped",
                        step=step,
                        call_id=effective_tc.id,
                        name=effective_tc.name,
                        error_code=result.error_code,
                        reason="tool is not marked idempotent; refusing blind retry",
                    )
                final_result = ToolResult(
                    call_id=result.call_id,
                    name=result.name,
                    output=(
                        f"{result.output}\n"
                        "[runtime notice: automatic retry skipped because this tool is "
                        "not idempotent; verify external state before retrying]"
                    ),
                    is_error=True,
                    error_code=result.error_code,
                )
                break

            delay = policy.delay_for(attempt)
            if tracer:
                tracer.record(
                    "tool_retry",
                    step=step,
                    call_id=effective_tc.id,
                    name=effective_tc.name,
                    attempt=attempt,
                    max_attempts=policy.max_attempts,
                    delay_s=delay,
                    error_code=result.error_code,
                )
            if delay > 0:
                await asyncio.sleep(delay)

        assert final_result is not None
        if self.hooks is not None:
            final_result = await self.hooks.run_after_tool(step, effective_tc, final_result)
        return final_result, round((time.perf_counter() - started) * 1000, 1)

    def _is_parallel_safe_tool(self, name: str) -> bool:
        if self.max_parallel_tools <= 1 or not isinstance(self.tools, ToolRegistry):
            return False
        tdef = self.tools.get(name)
        return (
            tdef is not None
            and tdef.permission == ToolPermission.READ
            and tdef.idempotent
        )

    def _record_tool_outcome(
        self,
        *,
        run_id: str,
        step: int,
        tc: ToolCall,
        result: ToolResult,
        tool_ms: float,
        tracer: TraceWriter | None,
        parallel: bool = False,
    ) -> None:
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
                parallel=parallel,
            )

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
        idx = 0
        total = len(tool_calls)

        while idx < total:
            tc = tool_calls[idx]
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
                idx += 1
                continue

            # Batch contiguous parallel-safe READ tool calls so they execute concurrently
            # while WRITE/EXEC/non-idempotent calls remain strict ordering barriers.
            if self._is_parallel_safe_tool(tc.name):
                batch: list[ToolCall] = [tc]
                j = idx + 1
                while (
                    j < total
                    and tool_calls[j].id not in reusable
                    and self._is_parallel_safe_tool(tool_calls[j].name)
                ):
                    batch.append(tool_calls[j])
                    j += 1

                if len(batch) > 1:
                    sem = asyncio.Semaphore(self.max_parallel_tools)

                    async def _run_bounded(call: ToolCall) -> tuple[ToolResult, float]:
                        async with sem:
                            return await self._execute_single_tool_with_retry(
                                call, step=step, tracer=tracer
                            )

                    batch_outcomes = await asyncio.gather(
                        *(_run_bounded(call) for call in batch)
                    )
                    for call, (result, tool_ms) in zip(batch, batch_outcomes):
                        results.append(result)
                        self._record_tool_outcome(
                            run_id=run_id,
                            step=step,
                            tc=call,
                            result=result,
                            tool_ms=tool_ms,
                            tracer=tracer,
                            parallel=True,
                        )
                    idx = j
                    continue

            result, tool_ms = await self._execute_single_tool_with_retry(
                tc, step=step, tracer=tracer
            )
            results.append(result)
            self._record_tool_outcome(
                run_id=run_id,
                step=step,
                tc=tc,
                result=result,
                tool_ms=tool_ms,
                tracer=tracer,
                parallel=False,
            )
            idx += 1

        return results

    async def _execute_loop(
        self,
        *,
        state: ExecutionState,
        messages: list[Message],
        tracer: TraceWriter | None,
        start_step: int,
    ) -> RunResult:
        run_started = time.perf_counter()
        try:
            return await self._execute_loop_inner(
                state=state,
                messages=messages,
                tracer=tracer,
                start_step=start_step,
                run_started=run_started,
            )
        except asyncio.CancelledError:
            return self._handle_interrupt(state, messages, tracer, run_started)

    def _interrupted_results(
        self,
        run_id: str,
        step: int,
        tool_calls: tuple[ToolCall, ...],
    ) -> list[ToolResult]:
        """Results for a tool batch cut short: keep finished ones, mark the rest interrupted."""
        completed = (
            self.state_store.get_step_tool_results(run_id, step)
            if self.state_store is not None
            else {}
        )
        results: list[ToolResult] = []
        for tc in tool_calls:
            if tc.id in completed:
                results.append(completed[tc.id].to_tool_result())
            else:
                results.append(
                    ToolResult(
                        call_id=tc.id,
                        name=tc.name,
                        output="[interrupted by user before this tool finished]",
                        is_error=True,
                        error_code="interrupted",
                    )
                )
        return results

    def _repair_dangling_tool_calls(self, state: ExecutionState, messages: list[Message]) -> int:
        """Close an assistant tool_calls message that has no tool results after it.

        OpenAI-compatible APIs reject a transcript where an assistant message with
        tool_calls is not followed by a result for every call, so an interrupted batch
        must be closed before the next request. Returns the number of calls marked interrupted.
        """
        if not messages or messages[-1].role != "assistant" or not messages[-1].tool_calls:
            return 0
        results = self._interrupted_results(state.run_id, state.step, messages[-1].tool_calls)
        self._append_message(state.run_id, messages, Message(role="tool", tool_results=tuple(results)))
        return sum(1 for r in results if r.error_code == "interrupted")

    def _handle_interrupt(
        self,
        state: ExecutionState,
        messages: list[Message],
        tracer: TraceWriter | None,
        run_started: float,
    ) -> RunResult:
        interrupted_calls = self._repair_dangling_tool_calls(state, messages)
        state.status = "interrupted"
        state.error = "Interrupted by user."
        if self.state_store is not None:
            self.state_store.save_run_state(state)
        if tracer:
            tracer.record(
                "run_interrupted",
                step=state.step,
                interrupted_tool_calls=interrupted_calls,
            )
            tracer.record(
                "run_end",
                status="interrupted",
                steps=state.step,
                duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                usage=state.usage.to_dict(),
            )
        return RunResult(
            run_id=state.run_id,
            status="interrupted",
            final_output="",
            steps=state.step,
            usage=state.usage,
            trace_path=state.trace_path,
            error=state.error,
            plan=state.plan,
        )

    async def _execute_loop_inner(
        self,
        *,
        state: ExecutionState,
        messages: list[Message],
        tracer: TraceWriter | None,
        start_step: int,
        run_started: float,
    ) -> RunResult:
        tool_specs = self.tools.specs()
        budget_warned = False
        # Budget is relative to this loop's span so multi-turn sessions, where
        # max_steps keeps growing, still warn near the end of each turn.
        span = state.max_steps - start_step + 1
        budget_warn_step = (start_step - 1) + max(2, int(span * 0.75)) if span >= 6 else None

        for step in range(start_step, state.max_steps + 1):
            if self.context_manager is not None:
                compacted_messages, compaction = await self.context_manager.prepare(messages)
                if compaction is not None:
                    # Adopt the compacted view as the active in-memory window (hysteresis)
                    # so subsequent steps keep a stable prompt prefix for prompt caching,
                    # while full raw history remains durable in StateStore.
                    messages[:] = compacted_messages
                    if self.hooks is not None:
                        await self.hooks.run_on_compaction(step, compaction)
                    if tracer:
                        tracer.record(
                            "context_compacted",
                            step=step,
                            **compaction.to_dict(),
                        )

            llm_messages = (
                await self.hooks.run_before_llm(step, list(messages))
                if self.hooks is not None
                else messages
            )
            llm_started = time.perf_counter()
            try:
                response = await self._complete_with_retry(
                    llm_messages, tool_specs, step=step, tracer=tracer
                )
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
            if self.context_manager is not None and response.usage.prompt_tokens > 0:
                self.context_manager.observe_prompt_usage(messages, response.usage.prompt_tokens)
            if self.hooks is not None:
                await self.hooks.run_after_llm(step, response)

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

            loop_warnings: dict[str, str] = {}
            if self.loop_detector is not None:
                for tc in response.tool_calls:
                    action, loop_msg = self.loop_detector.inspect(tc)
                    if action == "stop" and loop_msg is not None:
                        state.status = "loop_detected"
                        state.error = loop_msg
                        if self.state_store is not None:
                            self.state_store.save_run_state(state)
                        if tracer:
                            tracer.record(
                                "loop_detected",
                                step=step,
                                tool=tc.name,
                                arguments=tc.arguments,
                                reason=loop_msg,
                            )
                            tracer.record(
                                "run_end",
                                status="loop_detected",
                                steps=state.step,
                                duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                                usage=state.usage.to_dict(),
                            )
                        return RunResult(
                            run_id=state.run_id,
                            status="loop_detected",
                            final_output="",
                            steps=state.step,
                            usage=state.usage,
                            trace_path=state.trace_path,
                            error=loop_msg,
                            plan=state.plan,
                        )
                    if action == "warn" and loop_msg is not None:
                        loop_warnings[tc.id] = loop_msg
                        if tracer:
                            tracer.record(
                                "loop_warning",
                                step=step,
                                tool=tc.name,
                                arguments=tc.arguments,
                                reason=loop_msg,
                            )

            self._append_message(
                state.run_id,
                messages,
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                    reasoning_content=response.reasoning_content,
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

            # A successful write/edit mutates workspace state, so re-running the
            # same test command afterwards is normal edit->test iteration, not an
            # identical-call loop (while cycle history still catches oscillations).
            if self.loop_detector is not None and isinstance(self.tools, ToolRegistry):
                for r in results:
                    if not r.is_error:
                        tdef = self.tools.get(r.name)
                        if tdef is not None and tdef.permission == ToolPermission.WRITE:
                            self.loop_detector.reset_identical()
                            break

            # Inject non-fatal runtime nudges (loop warnings or step budget notices)
            # into tool observations so the model can self-correct.
            if loop_warnings:
                results = [
                    ToolResult(
                        call_id=r.call_id,
                        name=r.name,
                        output=f"{r.output}\n[runtime warning: {loop_warnings[r.call_id]}]",
                        is_error=r.is_error,
                        error_code=r.error_code,
                    )
                    if r.call_id in loop_warnings
                    else r
                    for r in results
                ]

            if (
                budget_warn_step is not None
                and not budget_warned
                and step >= budget_warn_step
                and results
            ):
                budget_warned = True
                remaining = state.max_steps - step
                last = results[-1]
                results[-1] = ToolResult(
                    call_id=last.call_id,
                    name=last.name,
                    output=(
                        f"{last.output}\n"
                        f"[runtime budget notice: step {step}/{state.max_steps} "
                        f"({remaining} steps remaining) — prioritize applying edits and verifying fixes now]"
                    ),
                    is_error=last.is_error,
                    error_code=last.error_code,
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
