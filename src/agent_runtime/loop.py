"""Phase 1 basic agent loop: LLM -> tool execution -> observation -> LLM."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from .provider import LLMProvider
from .tool_layer import ToolExecutor
from .trace import TraceWriter
from .types import Message, RunResult, ToolResult, Usage

DEFAULT_SYSTEM_PROMPT = """You are an autonomous task execution agent operating inside a workspace.
Use the available tools to inspect the workspace, perform the requested changes, and verify the outcome.
When the task is complete and verified, reply with a concise summary of what you did."""


class AgentRuntime:
    """Minimal Phase 1 execution loop with step-level JSONL tracing."""

    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolExecutor,
        *,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 15,
        trace_dir: Path | str | None = "runs",
    ):
        self.provider = provider
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None

    async def run(self, task: str, *, run_id: str | None = None) -> RunResult:
        run_id = run_id or f"run-{uuid.uuid4().hex[:10]}"
        trace_path = (self.trace_dir / f"{run_id}.jsonl") if self.trace_dir else None
        tracer = TraceWriter(trace_path, run_id) if trace_path else None

        messages: list[Message] = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=task),
        ]
        tool_specs = self.tools.specs()
        total_usage = Usage()
        run_started = time.perf_counter()

        if tracer:
            tracer.record(
                "run_start",
                provider=self.provider.name,
                model=self.provider.model,
                max_steps=self.max_steps,
                task=task,
                tools=[t.name for t in tool_specs],
            )

        for step in range(1, self.max_steps + 1):
            llm_started = time.perf_counter()
            try:
                response = await self.provider.complete(messages, tool_specs)
            except Exception as exc:
                duration_ms = round((time.perf_counter() - llm_started) * 1000, 1)
                if tracer:
                    tracer.record(
                        "llm_error",
                        step=step,
                        duration_ms=duration_ms,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    tracer.record(
                        "run_end",
                        status="error",
                        steps=step,
                        duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                        usage=total_usage.to_dict(),
                    )
                return RunResult(
                    run_id=run_id,
                    status="error",
                    final_output="",
                    steps=step,
                    usage=total_usage,
                    trace_path=str(trace_path) if trace_path else None,
                    error=f"{type(exc).__name__}: {exc}",
                )

            llm_ms = round((time.perf_counter() - llm_started) * 1000, 1)
            total_usage.add(response.usage)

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
                messages.append(Message(role="assistant", content=response.content))
                if tracer:
                    tracer.record(
                        "run_end",
                        status="completed",
                        steps=step,
                        duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                        usage=total_usage.to_dict(),
                    )
                return RunResult(
                    run_id=run_id,
                    status="completed",
                    final_output=response.content,
                    steps=step,
                    usage=total_usage,
                    trace_path=str(trace_path) if trace_path else None,
                )

            messages.append(
                Message(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                )
            )

            results: list[ToolResult] = []
            for tc in response.tool_calls:
                tool_started = time.perf_counter()
                result = await self.tools.execute(tc)
                tool_ms = round((time.perf_counter() - tool_started) * 1000, 1)
                results.append(result)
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

            messages.append(Message(role="tool", tool_results=tuple(results)))

        if tracer:
            tracer.record(
                "run_end",
                status="max_steps_exceeded",
                steps=self.max_steps,
                duration_ms=round((time.perf_counter() - run_started) * 1000, 1),
                usage=total_usage.to_dict(),
            )
        return RunResult(
            run_id=run_id,
            status="max_steps_exceeded",
            final_output="",
            steps=self.max_steps,
            usage=total_usage,
            trace_path=str(trace_path) if trace_path else None,
            error=f"Exceeded max_steps ({self.max_steps}) without completing.",
        )
