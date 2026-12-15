"""Phase 8 tests: multi-agent coordination (roles, memory scopes, parallel, failure propagation) and chaos stress."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_runtime import (
    AgentRoleSpec,
    AgentRuntime,
    FakeProvider,
    FaultConfig,
    MemoryScope,
    ModelResponse,
    MultiAgentCoordinator,
    OrdersFaultyServer,
    RetryPolicy,
    SandboxTools,
    StateStore,
    ToolCall,
    ToolPermission,
    ToolPolicy,
    ToolRegistry,
    Usage,
    register_delegation_tool,
    register_orders_api_tools,
)


async def test_research_execute_verify_pipeline(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "spec.txt").write_text("target_value=99\n", encoding="utf-8")

    researcher_provider = lambda: FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="r1", name="read_file", arguments={"path": "spec.txt"}),),
                usage=Usage(prompt_tokens=50, completion_tokens=10, total_tokens=60),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                content="Spec requires target_value=99.",
                usage=Usage(prompt_tokens=70, completion_tokens=10, total_tokens=80),
                finish_reason="stop",
            ),
        ]
    )
    executor_provider = lambda: FakeProvider(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="e1",
                        name="write_file",
                        arguments={"path": "result.txt", "content": "99"},
                    ),
                ),
                usage=Usage(prompt_tokens=60, completion_tokens=15, total_tokens=75),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                content="Wrote 99 to result.txt.",
                usage=Usage(prompt_tokens=80, completion_tokens=10, total_tokens=90),
                finish_reason="stop",
            ),
        ]
    )
    verifier_provider = lambda: FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="v1", name="read_file", arguments={"path": "result.txt"}),),
                usage=Usage(prompt_tokens=55, completion_tokens=10, total_tokens=65),
                finish_reason="tool_calls",
            ),
            ModelResponse(
                content="Verified: result.txt contains 99.",
                usage=Usage(prompt_tokens=75, completion_tokens=10, total_tokens=85),
                finish_reason="stop",
            ),
        ]
    )

    roles = [
        AgentRoleSpec(
            name="researcher",
            system_prompt="You inspect specs (read-only).",
            policy=ToolPolicy.read_only(),
            provider_factory=researcher_provider,
        ),
        AgentRoleSpec(
            name="executor",
            system_prompt="You implement the requested change.",
            policy=ToolPolicy(),
            provider_factory=executor_provider,
        ),
        AgentRoleSpec(
            name="verifier",
            system_prompt="You verify outcomes (read-only).",
            policy=ToolPolicy.read_only(),
            provider_factory=verifier_provider,
        ),
    ]

    coord = MultiAgentCoordinator(
        workspace=ws,
        default_provider_factory=researcher_provider,
        roles=roles,
        trace_dir=tmp_path / "traces",
        workflow_id="wf-rev",
    )

    pipeline = await coord.run_pipeline(
        [
            ("researcher", lambda _prev: "Read spec.txt and summarize requirements."),
            ("executor", lambda prev: f"Implement this: {prev[-1].output}"),
            ("verifier", lambda prev: f"Verify this change: {prev[-1].output}"),
        ]
    )

    assert pipeline.status == "completed"
    assert len(pipeline.stages) == 3
    assert pipeline.total_usage.total_tokens == 455
    assert (ws / "result.txt").read_text(encoding="utf-8") == "99"
    # MessageBus recorded 3 delegations + 3 results = 6 messages.
    assert len(coord.bus.history()) == 6


async def test_pipeline_propagates_failure_and_skips_downstream_stages(tmp_path: Path) -> None:
    executor_called = False

    def failing_researcher():
        def boom(_m, _t):
            raise RuntimeError("Researcher upstream failure")

        return FakeProvider(boom)

    def tracking_executor():
        nonlocal executor_called
        executor_called = True
        return FakeProvider([ModelResponse(content="Should not run", finish_reason="stop")])

    coord = MultiAgentCoordinator(
        workspace=tmp_path,
        default_provider_factory=failing_researcher,
        roles=[
            AgentRoleSpec(name="researcher", system_prompt="Research", provider_factory=failing_researcher),
            AgentRoleSpec(name="executor", system_prompt="Execute", provider_factory=tracking_executor),
        ],
        trace_dir=None,
    )

    pipeline = await coord.run_pipeline(
        [
            ("researcher", lambda _prev: "Investigate"),
            ("executor", lambda prev: f"Apply {prev[-1].output}"),
        ]
    )

    assert pipeline.status == "failed"
    assert pipeline.failed_stage == "researcher"
    assert len(pipeline.stages) == 1
    assert executor_called is False
    assert any(m.kind == "failure" and m.sender == "researcher" for m in coord.bus.history())


async def test_shared_vs_isolated_memory_between_agents(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.db")
    try:
        def writer_factory():
            return FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="m1",
                                name="memory_write",
                                arguments={"key": "secret_key", "value": "BLUE-42"},
                            ),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="Stored.", finish_reason="stop"),
                ]
            )

        def reader_factory():
            return FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="m2",
                                name="memory_read",
                                arguments={"key": "secret_key"},
                            ),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="Checked memory.", finish_reason="stop"),
                ]
            )

        # 1. ISOLATED memory: reader cannot see writer's key.
        iso_reader_provider = reader_factory()
        iso_coord = MultiAgentCoordinator(
            workspace=tmp_path,
            default_provider_factory=writer_factory,
            roles=[
                AgentRoleSpec(
                    name="writer",
                    system_prompt="Write memory",
                    memory_scope=MemoryScope.ISOLATED,
                    provider_factory=writer_factory,
                ),
                AgentRoleSpec(
                    name="reader",
                    system_prompt="Read memory",
                    memory_scope=MemoryScope.ISOLATED,
                    provider_factory=lambda: iso_reader_provider,
                ),
            ],
            state_store=store,
            trace_dir=None,
            workflow_id="wf-iso",
        )
        await iso_coord.delegate("writer", "Save secret_key")
        await iso_coord.delegate("reader", "Read secret_key")
        iso_tool_output = iso_reader_provider.recorded_calls[1][-1].tool_results[0].output
        assert "No memory entry found" in iso_tool_output

        # 2. SHARED memory: reader sees writer's key.
        shared_reader_provider = reader_factory()
        shared_coord = MultiAgentCoordinator(
            workspace=tmp_path,
            default_provider_factory=writer_factory,
            roles=[
                AgentRoleSpec(
                    name="writer",
                    system_prompt="Write memory",
                    memory_scope=MemoryScope.SHARED,
                    provider_factory=writer_factory,
                ),
                AgentRoleSpec(
                    name="reader",
                    system_prompt="Read memory",
                    memory_scope=MemoryScope.SHARED,
                    provider_factory=lambda: shared_reader_provider,
                ),
            ],
            state_store=store,
            trace_dir=None,
            workflow_id="wf-shared",
        )
        await shared_coord.delegate("writer", "Save secret_key")
        await shared_coord.delegate("reader", "Read secret_key")
        shared_tool_output = shared_reader_provider.recorded_calls[1][-1].tool_results[0].output
        assert "BLUE-42" in shared_tool_output
    finally:
        store.close()


async def test_parallel_delegation_and_fail_fast(tmp_path: Path) -> None:
    def ok_factory():
        return FakeProvider([ModelResponse(content="ok", finish_reason="stop")])

    def bad_factory():
        def boom(_m, _t):
            raise RuntimeError("boom")

        return FakeProvider(boom)

    coord = MultiAgentCoordinator(
        workspace=tmp_path,
        default_provider_factory=ok_factory,
        roles=[
            AgentRoleSpec(name="worker_ok", system_prompt="OK", provider_factory=ok_factory),
            AgentRoleSpec(name="worker_bad", system_prompt="BAD", provider_factory=bad_factory),
        ],
        trace_dir=None,
    )

    # fail_fast=False collects all results including partial failures.
    results = await coord.delegate_parallel(
        [
            ("worker_ok", "job 1"),
            ("worker_bad", "job 2"),
            ("worker_ok", "job 3"),
        ],
        max_concurrency=2,
        fail_fast=False,
    )
    assert [r.succeeded for r in results] == [True, False, True]

    # fail_fast=True raises immediately when a subagent fails.
    with pytest.raises(RuntimeError, match="fail_fast"):
        await coord.delegate_parallel(
            [
                ("worker_ok", "job 1"),
                ("worker_bad", "job 2"),
            ],
            fail_fast=True,
        )


async def test_llm_coordinator_delegates_via_tool(tmp_path: Path) -> None:
    (tmp_path / "version.txt").write_text("v2.5.0", encoding="utf-8")

    researcher_factory = lambda: FakeProvider(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="r1", name="read_file", arguments={"path": "version.txt"}),),
                finish_reason="tool_calls",
            ),
            ModelResponse(content="Version is v2.5.0.", finish_reason="stop"),
        ]
    )
    coord = MultiAgentCoordinator(
        workspace=tmp_path,
        default_provider_factory=researcher_factory,
        roles=[
            AgentRoleSpec(
                name="researcher",
                system_prompt="Read files",
                policy=ToolPolicy.read_only(),
                provider_factory=researcher_factory,
            )
        ],
        trace_dir=None,
    )

    coord_tools = SandboxTools(tmp_path)
    register_delegation_tool(coord_tools, coord)

    coord_provider = FakeProvider(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="d1",
                        name="delegate_task",
                        arguments={"role": "researcher", "task": "Read version.txt"},
                    ),
                ),
                finish_reason="tool_calls",
            ),
            ModelResponse(content="Reported version v2.5.0.", finish_reason="stop"),
        ]
    )
    runtime = AgentRuntime(coord_provider, coord_tools, trace_dir=None)
    result = await runtime.run("Find the app version using the researcher.")

    assert result.status == "completed"
    tool_obs = coord_provider.recorded_calls[1][-1].tool_results[0].output
    assert "v2.5.0" in tool_obs


async def test_chaos_concurrent_runs_shared_sqlite_and_faulty_api(tmp_path: Path) -> None:
    """Stress test: 8 concurrent agent runs sharing one SQLite StateStore and one faulty API."""
    db_path = tmp_path / "shared_chaos.db"
    store = StateStore(db_path)

    with OrdersFaultyServer(
        faults=FaultConfig(
            fail_next_500=3,
            timeout_after_commit_count=2,
            timeout_sleep_seconds=0.25,
            latency_seconds=0.01,
        )
    ) as server:
        order_ids = [f"ORD-CHAOS-{i}" for i in range(8)]
        for oid in order_ids:
            server.seed_order(oid, f"Customer-{oid}", 1000)

        async def run_one(oid: str):
            reg = ToolRegistry(
                policy=ToolPolicy(allowed_permissions=frozenset({ToolPermission.NETWORK}))
            )
            register_orders_api_tools(
                reg,
                server.base_url,
                request_timeout=0.1,
                use_idempotency_key=True,
            )
            provider = FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(ToolCall(id=f"g-{oid}", name="get_order", arguments={"order_id": oid}),),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id=f"r-{oid}",
                                name="issue_refund",
                                arguments={
                                    "order_id": oid,
                                    "amount_cents": 1000,
                                    "reason": "chaos-test",
                                    "idempotency_key": f"idem-{oid}",
                                },
                            ),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content=f"Refunded {oid}.", finish_reason="stop"),
                ]
            )
            rt = AgentRuntime(
                provider,
                reg,
                trace_dir=tmp_path / "chaos_traces",
                state_store=store,
                tool_retry=RetryPolicy(max_attempts=5, initial_delay=0.02, max_delay=0.1),
            )
            return await rt.run(f"Refund {oid}", run_id=f"chaos-{oid}")

        try:
            results = await asyncio.gather(*[run_one(oid) for oid in order_ids])
            assert all(r.status == "completed" for r in results)

            # Verify zero duplicate refunds across all 8 concurrent orders.
            for oid in order_ids:
                refunds = server.get_refunds(oid)
                assert len(refunds) == 1, f"{oid} had {len(refunds)} refunds!"

            # Verify all 8 runs persisted cleanly without SQLite corruption.
            saved_runs = store.list_runs(limit=20)
            assert len(saved_runs) == 8
            assert all(r.status == "completed" for r in saved_runs)
        finally:
            store.close()


async def test_chaos_interrupt_reopen_db_and_resume_without_duplicating_work(tmp_path: Path) -> None:
    """Simulate a hard process restart: close StateStore mid-run, reopen from disk, and resume."""
    db_path = tmp_path / "restart.db"
    ws = tmp_path / "ws"
    ws.mkdir()

    # Process 1: runs step 1, writes file, then fails on step 2 due to transient API drop.
    store1 = StateStore(db_path)
    step1_writes = 0

    def flaky_proc1(_msgs, _tools):
        nonlocal step1_writes
        if step1_writes == 0:
            step1_writes += 1
            return ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "artifact.txt", "content": "v1"},
                    ),
                ),
                finish_reason="tool_calls",
            )
        raise ConnectionError("Process 1 lost network before step 2")

    rt1 = AgentRuntime(
        FakeProvider(flaky_proc1),
        SandboxTools(ws),
        trace_dir=tmp_path / "traces",
        state_store=store1,
    )
    res1 = await rt1.run("Create and verify artifact.txt", run_id="restart-run", workspace=str(ws))
    assert res1.status == "error"
    store1.close()

    # Process 2: completely fresh StateStore opened from the same SQLite file.
    store2 = StateStore(db_path)
    try:
        rt2 = AgentRuntime(
            FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(id="r1", name="read_file", arguments={"path": "artifact.txt"}),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="Restarted and verified v1.", finish_reason="stop"),
                ]
            ),
            SandboxTools(ws),
            trace_dir=tmp_path / "traces",
            state_store=store2,
        )
        res2 = await rt2.resume("restart-run")
        assert res2.status == "completed"
        cp = store2.load_checkpoint("restart-run")
        assert [rec.tool_name for rec in cp.tool_records] == ["write_file", "read_file"]
    finally:
        store2.close()
