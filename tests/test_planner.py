"""Phase 4 tests: upfront planning, incremental planning with replanning on failure, and plan persistence."""

from __future__ import annotations

import json
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    FakeProvider,
    ModelResponse,
    PlanningMode,
    PlanStepStatus,
    SandboxTools,
    StateStore,
    ToolCall,
    Usage,
)
from agent_runtime.planner import parse_upfront_plan


async def test_upfront_planning_generates_and_injects_plan(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    trace_dir = tmp_path / "traces"

    provider = FakeProvider(
        [
            # Call 0: dedicated upfront planner call (no tools)
            ModelResponse(
                content=json.dumps(
                    {
                        "goal": "Read app.py and report VALUE",
                        "steps": ["Inspect app.py", "Report VALUE"],
                    }
                ),
                usage=Usage(prompt_tokens=30, completion_tokens=20, total_tokens=50),
                finish_reason="stop",
            ),
            # Step 1: execute tool following the injected plan
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="read_file", arguments={"path": "app.py"}),),
                usage=Usage(prompt_tokens=80, completion_tokens=15, total_tokens=95),
                finish_reason="tool_calls",
            ),
            # Step 2: final reply
            ModelResponse(
                content="VALUE is 1.",
                usage=Usage(prompt_tokens=100, completion_tokens=10, total_tokens=110),
                finish_reason="stop",
            ),
        ]
    )

    runtime = AgentRuntime(
        provider,
        SandboxTools(tmp_path),
        trace_dir=trace_dir,
        planning_mode=PlanningMode.UPFRONT,
    )
    result = await runtime.run("Find VALUE in app.py", run_id="upfront-1")

    assert result.status == "completed"
    assert result.plan is not None
    assert result.plan.revision == 1
    assert [s.title for s in result.plan.steps] == ["Inspect app.py", "Report VALUE"]
    # Total tokens include the upfront planner call (50 + 95 + 110)
    assert result.usage.total_tokens == 255

    # The execution loop's user message must include the rendered upfront plan.
    exec_user_msg = provider.recorded_calls[1][1].content
    assert "Follow this upfront plan:" in exec_user_msg
    assert "Inspect app.py" in exec_user_msg

    events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
    plan_events = [e for e in events if e["event"] == "plan_created"]
    assert len(plan_events) == 1
    assert plan_events[0]["mode"] == "upfront"


async def test_incremental_planning_revises_plan_on_failure(tmp_path: Path) -> None:
    (tmp_path / "config.example.json").write_text('{"port": 8080}', encoding="utf-8")
    trace_dir = tmp_path / "traces"
    store = StateStore(tmp_path / "state.db")

    try:
        provider = FakeProvider(
            [
                # Step 1: create initial plan assuming config.json exists
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="plan_create",
                            arguments={
                                "goal": "Load port configuration",
                                "steps": ["Read config.json", "Report port"],
                            },
                        ),
                    ),
                    finish_reason="tool_calls",
                ),
                # Step 2: attempt step 1 -> fails because config.json is missing
                ModelResponse(
                    tool_calls=(
                        ToolCall(id="r1", name="read_file", arguments={"path": "config.json"}),
                    ),
                    finish_reason="tool_calls",
                ),
                # Step 3: mark step 1 failed and revise the plan to use config.example.json
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="p2",
                            name="plan_update_step",
                            arguments={
                                "step_id": "1",
                                "status": "failed",
                                "note": "config.json not found",
                            },
                        ),
                        ToolCall(
                            id="p3",
                            name="plan_revise",
                            arguments={
                                "reason": "config.json missing; falling back to config.example.json",
                                "remaining_steps": ["Read config.example.json", "Report port"],
                            },
                        ),
                    ),
                    finish_reason="tool_calls",
                ),
                # Step 4: execute revised step 2 and mark completed
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="r2",
                            name="read_file",
                            arguments={"path": "config.example.json"},
                        ),
                        ToolCall(
                            id="p4",
                            name="plan_update_step",
                            arguments={"step_id": "2", "status": "completed"},
                        ),
                        ToolCall(
                            id="p5",
                            name="plan_update_step",
                            arguments={"step_id": "3", "status": "completed"},
                        ),
                    ),
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="Port is 8080 (from config.example.json).",
                    finish_reason="stop",
                ),
            ]
        )

        runtime = AgentRuntime(
            provider,
            SandboxTools(tmp_path),
            trace_dir=trace_dir,
            state_store=store,
            planning_mode=PlanningMode.INCREMENTAL,
        )
        result = await runtime.run("Find the configured port", run_id="inc-replan")

        assert result.status == "completed"
        assert result.plan is not None
        assert result.plan.revision == 2
        assert result.plan.steps[0].status == PlanStepStatus.FAILED
        assert result.plan.steps[1].title == "Read config.example.json"
        assert result.plan.steps[1].status == PlanStepStatus.COMPLETED
        assert result.plan.steps[2].status == PlanStepStatus.COMPLETED
        assert any("config.json missing" in h for h in result.plan.history)

        # Persisted in SQLite as well.
        cp = store.load_checkpoint("inc-replan")
        assert cp.state.plan is not None
        assert cp.state.plan.revision == 2

        events = [json.loads(line) for line in Path(result.trace_path).read_text().splitlines()]
        event_names = [e["event"] for e in events]
        assert "plan_created" in event_names
        assert "plan_updated" in event_names
        assert "plan_revised" in event_names
    finally:
        store.close()


async def test_plan_survives_checkpoint_and_resume(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state.db")
    try:
        calls = 0

        def crash_on_step2(_msgs, _tools):
            nonlocal calls
            calls += 1
            if calls == 1:
                return ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="p1",
                            name="plan_create",
                            arguments={"goal": "Two-part job", "steps": ["Part A", "Part B"]},
                        ),
                    ),
                    finish_reason="tool_calls",
                )
            raise RuntimeError("Simulated crash before step 2")

        rt1 = AgentRuntime(
            FakeProvider(crash_on_step2),
            SandboxTools(tmp_path),
            trace_dir=None,
            state_store=store,
            planning_mode=PlanningMode.INCREMENTAL,
        )
        failed = await rt1.run("Do two-part job", run_id="plan-resume")
        assert failed.status == "error"
        assert failed.plan is not None
        assert len(failed.plan.steps) == 2

        # Resume in a brand new AgentRuntime instance and update step 1.
        rt2 = AgentRuntime(
            FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="p2",
                                name="plan_update_step",
                                arguments={"step_id": "1", "status": "completed"},
                            ),
                            ToolCall(
                                id="p3",
                                name="plan_update_step",
                                arguments={"step_id": "2", "status": "completed"},
                            ),
                        ),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(content="Finished both parts.", finish_reason="stop"),
                ]
            ),
            SandboxTools(tmp_path),
            trace_dir=None,
            state_store=store,
            planning_mode=PlanningMode.INCREMENTAL,
        )
        resumed = await rt2.resume("plan-resume")
        assert resumed.status == "completed"
        assert resumed.plan is not None
        assert resumed.plan.is_complete() is True
    finally:
        store.close()


def test_parse_upfront_plan_handles_fenced_json_and_bullets() -> None:
    fenced = '```json\n{"goal": "Ship", "steps": ["Build", "Test"]}\n```'
    p1 = parse_upfront_plan("Ship", fenced)
    assert [s.title for s in p1.steps] == ["Build", "Test"]

    bullets = "1. Inspect files\n2. Fix bug\n3. Run pytest"
    p2 = parse_upfront_plan("Fix", bullets)
    assert [s.title for s in p2.steps] == ["Inspect files", "Fix bug", "Run pytest"]
