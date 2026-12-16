"""Phase 5 tests: retries, loop detection, idempotency guards, and faulty HTTP+SQLite API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from agent_runtime import (
    AgentRuntime,
    FakeProvider,
    FaultConfig,
    LoopDetector,
    ModelResponse,
    OrdersFaultyServer,
    RetryPolicy,
    SandboxTools,
    ToolCall,
    ToolDefinition,
    ToolPermission,
    ToolPolicy,
    ToolRegistry,
    register_orders_api_tools,
)


async def test_llm_retry_recovers_from_transient_errors(tmp_path: Path) -> None:
    attempts = 0

    def flaky_llm(_msgs, _tools):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ConnectionError(f"Transient upstream outage #{attempts}")
        return ModelResponse(content="Recovered on attempt 3.", finish_reason="stop")

    trace_dir = tmp_path / "traces"
    runtime = AgentRuntime(
        FakeProvider(flaky_llm),
        SandboxTools(tmp_path),
        trace_dir=trace_dir,
        llm_retry=RetryPolicy(max_attempts=3, initial_delay=0.01),
    )
    result = await runtime.run("Test LLM retry", run_id="llm-retry-1")

    assert result.status == "completed"
    assert attempts == 3
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    retries = [e for e in events if e["event"] == "llm_retry"]
    assert len(retries) == 2


async def test_loop_detector_stops_identical_tool_calls(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    provider = FakeProvider(
        lambda _msgs, _tools: ModelResponse(
            tool_calls=(ToolCall(id="rep", name="list_dir", arguments={"path": "."}),),
            finish_reason="tool_calls",
        )
    )

    runtime = AgentRuntime(
        provider,
        SandboxTools(tmp_path),
        max_steps=10,
        trace_dir=trace_dir,
        loop_detector=LoopDetector(max_identical_calls=3),
    )
    result = await runtime.run("Stuck agent", run_id="loop-stop")

    assert result.status == "loop_detected"
    assert result.steps == 3
    assert "repetitive loop" in (result.error or "").lower()
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert any(e["event"] == "loop_detected" for e in events)


async def test_loop_detector_warns_before_stopping_and_allows_recovery(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"
    provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="list_dir", arguments={"path": "."}),),
                finish_reason="tool_calls",
            ),
            # 2nd identical call triggers a runtime warning nudge instead of aborting
            ModelResponse(
                tool_calls=(ToolCall(id="c2", name="list_dir", arguments={"path": "."}),),
                finish_reason="tool_calls",
            ),
            # Model sees the warning and changes strategy
            ModelResponse(
                content="Changed strategy after loop warning.",
                finish_reason="stop",
            ),
        ]
    )

    runtime = AgentRuntime(
        provider,
        SandboxTools(tmp_path),
        max_steps=10,
        trace_dir=trace_dir,
        loop_detector=LoopDetector(max_identical_calls=4, warn_at=2),
    )
    result = await runtime.run("Recover from loop warning", run_id="loop-warn-recover")

    assert result.status == "completed"
    step3_tool_msg = provider.recorded_calls[2][-1]
    assert "[runtime warning:" in step3_tool_msg.tool_results[0].output
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert any(e["event"] == "loop_warning" for e in events)


async def test_edit_then_retest_cycle_does_not_trigger_false_loop(tmp_path: Path) -> None:
    (tmp_path / "script.py").write_text("print('v0')\n", encoding="utf-8")

    # Classic legitimate edit -> test -> edit -> test -> edit -> test cycle (4 identical run_command calls)
    responses = []
    for i in range(1, 5):
        responses.append(
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id=f"run-{i}",
                        name="run_command",
                        arguments={"command": "python3 script.py"},
                    ),
                ),
                finish_reason="tool_calls",
            )
        )
        responses.append(
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id=f"edit-{i}",
                        name="edit_file",
                        arguments={
                            "path": "script.py",
                            "target": f"v{i - 1}",
                            "replacement": f"v{i}",
                        },
                    ),
                ),
                finish_reason="tool_calls",
            )
        )
    responses.append(ModelResponse(content="Finished iterating.", finish_reason="stop"))

    runtime = AgentRuntime(
        FakeProvider(responses),
        SandboxTools(tmp_path),
        max_steps=15,
        trace_dir=None,
        loop_detector=LoopDetector(max_identical_calls=3, warn_at=2),
    )
    result = await runtime.run("Iterate on script.py")
    assert result.status == "completed"


async def test_non_idempotent_tool_refuses_blind_retry(tmp_path: Path) -> None:
    trace_dir = tmp_path / "traces"

    class EmptyArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

    calls = 0

    async def slow_charge(_args: EmptyArgs) -> str:
        nonlocal calls
        calls += 1
        await asyncio.sleep(5)
        return "charged"

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="charge_card",
            description="Charge a credit card (NOT idempotent).",
            args_schema=EmptyArgs,
            handler=slow_charge,
            permission=ToolPermission.WRITE,
            timeout=0.05,
            idempotent=False,
        )
    )

    provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="charge_card", arguments={}),),
                finish_reason="tool_calls",
            ),
            ModelResponse(content="Stopped to verify charge state.", finish_reason="stop"),
        ]
    )

    runtime = AgentRuntime(
        provider,
        registry,
        trace_dir=trace_dir,
        tool_retry=RetryPolicy(max_attempts=3, initial_delay=0.01),
    )
    result = await runtime.run("Charge card", run_id="no-blind-retry")

    assert result.status == "completed"
    # Must only have been invoked ONCE despite max_attempts=3.
    assert calls == 1
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert any(e["event"] == "tool_retry_skipped" for e in events)


async def test_faulty_api_transient_500_recovered_by_tool_retry(tmp_path: Path) -> None:
    with OrdersFaultyServer(faults=FaultConfig(fail_next_500=2)) as server:
        server.seed_order("ORD-1", "Alice", 5000)

        registry = ToolRegistry(
            policy=ToolPolicy(allowed_permissions=frozenset({ToolPermission.NETWORK}))
        )
        register_orders_api_tools(registry, server.base_url, request_timeout=1.0)

        provider = FakeProvider(
            [
                ModelResponse(
                    tool_calls=(ToolCall(id="g1", name="get_order", arguments={"order_id": "ORD-1"}),),
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="Order ORD-1 is paid (5000 cents).", finish_reason="stop"),
            ]
        )

        trace_dir = tmp_path / "traces"
        runtime = AgentRuntime(
            provider,
            registry,
            trace_dir=trace_dir,
            tool_retry=RetryPolicy(max_attempts=3, initial_delay=0.01),
        )
        result = await runtime.run("Check ORD-1", run_id="api-500-retry")

        assert result.status == "completed"
        # Tool retry resolved both 500s transparently without an extra LLM step.
        assert result.steps == 2
        assert server.request_count == 3
        events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
        assert len([e for e in events if e["event"] == "tool_retry"]) == 2


async def test_timeout_after_commit_duplicates_without_idempotency_key_and_is_safe_with_it(
    tmp_path: Path,
) -> None:
    # Scenario A: blind retry WITHOUT Idempotency-Key -> causes DUPLICATE refund in SQLite.
    with OrdersFaultyServer(
        faults=FaultConfig(timeout_after_commit_count=1, timeout_sleep_seconds=0.35)
    ) as server_unsafe:
        server_unsafe.seed_order("ORD-UNSAFE", "Bob", 9900)

        unsafe_reg = ToolRegistry(
            policy=ToolPolicy(allowed_permissions=frozenset({ToolPermission.NETWORK}))
        )
        # Deliberately misconfigured: no Idempotency-Key, yet forced idempotent=True so retry fires.
        register_orders_api_tools(
            unsafe_reg,
            server_unsafe.base_url,
            request_timeout=0.1,
            use_idempotency_key=False,
            mark_refund_idempotent=True,
        )

        rt_unsafe = AgentRuntime(
            FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="r1",
                                name="issue_refund",
                                arguments={
                                    "order_id": "ORD-UNSAFE",
                                    "amount_cents": 9900,
                                    "reason": "damaged",
                                },
                            ),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="Refunded.", finish_reason="stop"),
                ]
            ),
            unsafe_reg,
            trace_dir=None,
            tool_retry=RetryPolicy(max_attempts=2, initial_delay=0.01),
        )
        res_unsafe = await rt_unsafe.run("Refund ORD-UNSAFE")
        assert res_unsafe.status == "completed"
        assert len(server_unsafe.get_refunds("ORD-UNSAFE")) == 2

    # Scenario B: retry WITH Idempotency-Key -> server replays cached response, EXACTLY ONE refund.
    with OrdersFaultyServer(
        faults=FaultConfig(timeout_after_commit_count=1, timeout_sleep_seconds=0.35)
    ) as server_safe:
        server_safe.seed_order("ORD-SAFE", "Carol", 9900)

        safe_reg = ToolRegistry(
            policy=ToolPolicy(allowed_permissions=frozenset({ToolPermission.NETWORK}))
        )
        register_orders_api_tools(
            safe_reg,
            server_safe.base_url,
            request_timeout=0.1,
            use_idempotency_key=True,
        )

        trace_dir = tmp_path / "traces"
        rt_safe = AgentRuntime(
            FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="r1",
                                name="issue_refund",
                                arguments={
                                    "order_id": "ORD-SAFE",
                                    "amount_cents": 9900,
                                    "reason": "damaged",
                                    "idempotency_key": "ref-ord-safe-1",
                                },
                            ),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="Refunded safely.", finish_reason="stop"),
                ]
            ),
            safe_reg,
            trace_dir=trace_dir,
            tool_retry=RetryPolicy(max_attempts=2, initial_delay=0.01),
        )
        res_safe = await rt_safe.run("Refund ORD-SAFE", run_id="safe-refund")
        assert res_safe.status == "completed"

        refunds = server_safe.get_refunds("ORD-SAFE")
        assert len(refunds) == 1
        assert refunds[0]["idempotency_key"] == "ref-ord-safe-1"

        events = [json.loads(line) for line in Path(res_safe.trace_path).read_text().splitlines()]
        assert len([e for e in events if e["event"] == "tool_retry"]) == 1


async def test_loop_detector_catches_oscillating_ab_cycle(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    trace_dir = tmp_path / "traces"

    step_calls = [
        ToolCall(id="c1", name="list_dir", arguments={"path": "."}),
        ToolCall(id="c2", name="read_file", arguments={"path": "a.py"}),
        ToolCall(id="c3", name="list_dir", arguments={"path": "."}),
        ToolCall(id="c4", name="read_file", arguments={"path": "a.py"}),
        ToolCall(id="c5", name="list_dir", arguments={"path": "."}),
        ToolCall(id="c6", name="read_file", arguments={"path": "a.py"}),
    ]
    provider = FakeProvider(
        [ModelResponse(tool_calls=(tc,), finish_reason="tool_calls") for tc in step_calls]
    )

    runtime = AgentRuntime(
        provider,
        SandboxTools(tmp_path),
        max_steps=10,
        trace_dir=trace_dir,
        loop_detector=LoopDetector(
            max_identical_calls=5,
            warn_at=4,
            max_cycle_repeats=3,
            cycle_warn_at=2,
        ),
    )
    result = await runtime.run("Oscillating agent", run_id="osc-loop")

    assert result.status == "loop_detected"
    assert "oscillating" in (result.error or "").lower()
    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    assert any(e["event"] == "loop_warning" and "oscillation" in e["reason"].lower() for e in events)
    assert any(e["event"] == "loop_detected" for e in events)


def test_retry_policy_honors_retry_after_and_applies_jitter() -> None:
    import httpx

    policy = RetryPolicy(
        max_attempts=3,
        initial_delay=1.0,
        backoff_factor=2.0,
        max_delay=10.0,
        jitter_ratio=0.25,
        max_retry_after=5.0,
    )

    # Jitter stays within [0.75 * base, 1.25 * base] for attempt 2 (base = 2.0s).
    samples = [policy.delay_for(2) for _ in range(50)]
    assert all(1.5 <= s <= 2.5 for s in samples)
    assert len(set(samples)) > 1

    # Retry-After header overrides exponential backoff and is clamped by max_retry_after.
    req = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    resp_short = httpx.Response(429, headers={"Retry-After": "1.5"}, request=req)
    exc_short = httpx.HTTPStatusError("rate limited", request=req, response=resp_short)
    assert policy.delay_for(1, exc=exc_short) == 1.5

    resp_long = httpx.Response(429, headers={"Retry-After": "120"}, request=req)
    exc_long = httpx.HTTPStatusError("rate limited", request=req, response=resp_long)
    assert policy.delay_for(1, exc=exc_long) == 5.0
