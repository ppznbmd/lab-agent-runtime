"""Phase 7 tests: trace observability analyzer, cost estimation, and multi-trial eval harness."""

from __future__ import annotations

import json
from pathlib import Path

from agent_runtime import (
    AgentRuntime,
    EvalRunner,
    EvalTask,
    FakeProvider,
    ModelResponse,
    SandboxTools,
    ToolCall,
    Usage,
    analyze_trace,
    builtin_eval_tasks,
    estimate_cost_usd,
    format_trace_report,
)


async def test_analyze_trace_computes_metrics_recovery_and_cost(tmp_path: Path) -> None:
    (tmp_path / "info.txt").write_text("ok", encoding="utf-8")
    trace_dir = tmp_path / "traces"

    provider = FakeProvider(
        [
            # Step 1: bad argument triggers validation_error
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="read_file", arguments={"wrong": "info.txt"}),),
                usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100, cached_tokens=0),
                finish_reason="tool_calls",
                model="deepseek-chat",
            ),
            # Step 2: corrected call succeeds
            ModelResponse(
                tool_calls=(ToolCall(id="c2", name="read_file", arguments={"path": "info.txt"}),),
                usage=Usage(prompt_tokens=1500, completion_tokens=100, total_tokens=1600, cached_tokens=1000),
                finish_reason="tool_calls",
                model="deepseek-chat",
            ),
            ModelResponse(
                content="Done.",
                usage=Usage(prompt_tokens=2000, completion_tokens=50, total_tokens=2050, cached_tokens=1500),
                finish_reason="stop",
                model="deepseek-chat",
            ),
        ],
        name="deepseek",
        model="deepseek-chat",
    )

    runtime = AgentRuntime(provider, SandboxTools(tmp_path), trace_dir=trace_dir)
    result = await runtime.run("Read info.txt", run_id="obs-1")
    assert result.status == "completed"

    summary = analyze_trace(result.trace_path)
    assert summary.run_id == "obs-1"
    assert summary.status == "completed"
    assert summary.llm_calls == 3
    assert summary.tool_calls == 2
    assert summary.tool_errors == 1
    assert summary.tool_accuracy == 0.5
    assert summary.tool_error_codes == {"validation_error": 1}
    assert summary.had_failure is True
    assert summary.recovered_from_failure is True

    expected_cost = estimate_cost_usd("deepseek-chat", summary.usage)
    assert summary.estimated_cost_usd == expected_cost
    assert summary.estimated_cost_usd > 0

    report_text = format_trace_report(summary)
    assert "accuracy=50.0%" in report_text
    assert "Recovered from failure: True" in report_text


async def test_eval_runner_tracks_repeated_trials_and_variance(tmp_path: Path) -> None:
    task_a = EvalTask(
        name="always_pass",
        description="Write ok.txt",
        task_prompt="Write ok.txt",
        setup=lambda _ws: None,
        verify=lambda ws, _res, _ctx: ((ws / "ok.txt").exists(), "checked ok.txt"),
    )
    task_b = EvalTask(
        name="flaky_task",
        description="Write b.txt",
        task_prompt="Write b.txt",
        setup=lambda _ws: None,
        verify=lambda ws, _res, _ctx: ((ws / "b.txt").exists(), "checked b.txt"),
    )

    def factory(task: EvalTask, trial_idx: int) -> FakeProvider:
        if task.name == "always_pass":
            return FakeProvider(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(
                                id="w1",
                                name="write_file",
                                arguments={"path": "ok.txt", "content": "yes"},
                            ),
                        ),
                        usage=Usage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
                        finish_reason="tool_calls",
                    ),
                    ModelResponse(
                        content="Done.",
                        usage=Usage(prompt_tokens=120, completion_tokens=10, total_tokens=130),
                        finish_reason="stop",
                    ),
                ]
            )
        # flaky_task fails on trial 1 (doesn't write file) and passes on trial 2
        if trial_idx == 1:
            return FakeProvider(
                [
                    ModelResponse(
                        content="I forgot to write the file.",
                        usage=Usage(prompt_tokens=80, completion_tokens=10, total_tokens=90),
                        finish_reason="stop",
                    )
                ]
            )
        return FakeProvider(
            [
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="w2",
                            name="write_file",
                            arguments={"path": "b.txt", "content": "ok"},
                        ),
                    ),
                    usage=Usage(prompt_tokens=150, completion_tokens=20, total_tokens=170),
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    content="Wrote b.txt.",
                    usage=Usage(prompt_tokens=180, completion_tokens=15, total_tokens=195),
                    finish_reason="stop",
                ),
            ]
        )

    runner = EvalRunner(trace_dir=tmp_path / "eval_traces")
    report = await runner.run([task_a, task_b], provider_factory=factory, trials=2)

    assert len(report.outcomes) == 4
    assert report.completion_rate == 0.75
    assert report.trials_per_task == 2
    table = report.format_table()
    assert "(n=2 per task)" in table
    assert "always_pass" in table
    assert "flaky_task" in table
    assert "1-2" in table  # step variance on flaky_task


async def test_builtin_faulty_api_refund_eval_task_end_to_end(tmp_path: Path) -> None:
    tasks = [t for t in builtin_eval_tasks() if t.name == "faulty_api_refund"]
    assert len(tasks) == 1

    def factory(_task: EvalTask, _trial: int) -> FakeProvider:
        return FakeProvider(
            [
                ModelResponse(
                    tool_calls=(ToolCall(id="g1", name="get_order", arguments={"order_id": "ORD-42"}),),
                    finish_reason="tool_calls",
                ),
                ModelResponse(
                    tool_calls=(
                        ToolCall(
                            id="r1",
                            name="issue_refund",
                            arguments={
                                "order_id": "ORD-42",
                                "amount_cents": 7500,
                                "reason": "cancelled",
                                "idempotency_key": "eval-ord-42",
                            },
                        ),
                    ),
                    finish_reason="tool_calls",
                ),
                ModelResponse(content="Refunded ORD-42 once.", finish_reason="stop"),
            ]
        )

    runner = EvalRunner(trace_dir=tmp_path / "eval_traces")
    report = await runner.run(tasks, provider_factory=factory, trials=1)

    assert report.completion_rate == 1.0
    outcome = report.outcomes[0]
    assert outcome.passed is True
    assert outcome.retries >= 2  # 1 retry for 500 on get_order + 1 retry for timeout-after-commit on issue_refund
    assert outcome.recovered_from_failure is True
    assert report.recovery_rate == 1.0
