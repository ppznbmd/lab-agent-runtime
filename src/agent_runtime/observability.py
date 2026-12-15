"""Phase 7 observability: trace analysis, step/tool metrics, recovery tracking, and cost estimation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .types import Usage


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1,000,000 tokens."""

    input_per_1m: float
    cached_input_per_1m: float
    output_per_1m: float


DEFAULT_PRICING: dict[str, ModelPricing] = {
    "deepseek-chat": ModelPricing(input_per_1m=0.27, cached_input_per_1m=0.07, output_per_1m=1.10),
    "deepseek-flash": ModelPricing(input_per_1m=0.27, cached_input_per_1m=0.07, output_per_1m=1.10),
    "deepseek-reasoner": ModelPricing(input_per_1m=0.55, cached_input_per_1m=0.14, output_per_1m=2.19),
    "gpt-4o-mini": ModelPricing(input_per_1m=0.15, cached_input_per_1m=0.075, output_per_1m=0.60),
    "fake-model": ModelPricing(input_per_1m=0.0, cached_input_per_1m=0.0, output_per_1m=0.0),
}


def estimate_cost_usd(
    model: str,
    usage: Usage,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    table = pricing_table or DEFAULT_PRICING
    pricing = table.get(model)
    if pricing is None:
        # Match by prefix if provider returned a dated/aliased model ID.
        for key, candidate in table.items():
            if model.startswith(key):
                pricing = candidate
                break
    if pricing is None:
        return 0.0

    cached = min(usage.cached_tokens, usage.prompt_tokens)
    uncached = max(0, usage.prompt_tokens - cached)
    cost = (
        (uncached * pricing.input_per_1m)
        + (cached * pricing.cached_input_per_1m)
        + (usage.completion_tokens * pricing.output_per_1m)
    ) / 1_000_000.0
    return round(cost, 6)


@dataclass
class TraceSummary:
    run_id: str
    provider: str
    model: str
    status: str
    steps: int
    duration_ms: float
    llm_calls: int
    llm_latency_ms: float
    llm_retries: int
    llm_errors: int
    tool_calls: int
    tool_errors: int
    tool_error_codes: dict[str, int] = field(default_factory=dict)
    tool_latency_ms: float = 0.0
    tool_retries: int = 0
    tool_retries_skipped: int = 0
    tools_reused: int = 0
    context_compactions: int = 0
    plan_revisions: int = 0
    resumed_count: int = 0
    usage: Usage = field(default_factory=Usage)
    estimated_cost_usd: float = 0.0

    @property
    def tool_accuracy(self) -> float:
        if self.tool_calls == 0:
            return 1.0
        return (self.tool_calls - self.tool_errors) / self.tool_calls

    @property
    def avg_llm_latency_ms(self) -> float:
        return round(self.llm_latency_ms / self.llm_calls, 1) if self.llm_calls else 0.0

    @property
    def had_failure(self) -> bool:
        return (self.tool_errors + self.tool_retries + self.llm_retries + self.llm_errors) > 0

    @property
    def recovered_from_failure(self) -> bool:
        return self.had_failure and self.status == "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "provider": self.provider,
            "model": self.model,
            "status": self.status,
            "steps": self.steps,
            "duration_ms": self.duration_ms,
            "llm_calls": self.llm_calls,
            "llm_latency_ms": self.llm_latency_ms,
            "avg_llm_latency_ms": self.avg_llm_latency_ms,
            "llm_retries": self.llm_retries,
            "llm_errors": self.llm_errors,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "tool_accuracy": round(self.tool_accuracy, 4),
            "tool_error_codes": dict(self.tool_error_codes),
            "tool_latency_ms": self.tool_latency_ms,
            "tool_retries": self.tool_retries,
            "tool_retries_skipped": self.tool_retries_skipped,
            "tools_reused": self.tools_reused,
            "context_compactions": self.context_compactions,
            "plan_revisions": self.plan_revisions,
            "resumed_count": self.resumed_count,
            "had_failure": self.had_failure,
            "recovered_from_failure": self.recovered_from_failure,
            "usage": self.usage.to_dict(),
            "estimated_cost_usd": self.estimated_cost_usd,
        }


def analyze_trace(
    path: Path | str,
    *,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> TraceSummary:
    """Reconstruct complete operational metrics from a JSONL trace file."""
    events = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not events:
        raise ValueError(f"Trace file is empty: {path}")

    run_id = events[0].get("run_id", "unknown")
    provider = ""
    model = ""
    status = "unknown"
    steps = 0
    duration_ms = 0.0
    llm_calls = 0
    llm_latency_ms = 0.0
    llm_retries = 0
    llm_errors = 0
    tool_calls = 0
    tool_errors = 0
    tool_error_codes: dict[str, int] = {}
    tool_latency_ms = 0.0
    tool_retries = 0
    tool_retries_skipped = 0
    tools_reused = 0
    context_compactions = 0
    plan_revisions = 0
    resumed_count = 0
    usage = Usage()

    for ev in events:
        kind = ev.get("event")
        if kind == "run_start":
            provider = ev.get("provider", "")
            model = ev.get("model", "")
        elif kind == "run_resume":
            resumed_count += 1
        elif kind == "llm_call":
            llm_calls += 1
            llm_latency_ms += float(ev.get("duration_ms") or 0.0)
            if ev.get("model"):
                model = ev["model"]
        elif kind == "llm_retry":
            llm_retries += 1
        elif kind == "llm_error":
            llm_errors += 1
        elif kind == "tool_call":
            tool_calls += 1
            tool_latency_ms += float(ev.get("duration_ms") or 0.0)
            if ev.get("is_error"):
                tool_errors += 1
                code = str(ev.get("error_code") or "unknown")
                tool_error_codes[code] = tool_error_codes.get(code, 0) + 1
        elif kind == "tool_retry":
            tool_retries += 1
        elif kind == "tool_retry_skipped":
            tool_retries_skipped += 1
        elif kind == "tool_reused":
            tools_reused += 1
        elif kind == "context_compacted":
            context_compactions += 1
        elif kind == "plan_revised":
            plan_revisions += 1
        elif kind == "run_end":
            status = ev.get("status", status)
            steps = int(ev.get("steps") or steps)
            duration_ms += float(ev.get("duration_ms") or 0.0)
            raw_u = ev.get("usage") or {}
            usage = Usage(
                prompt_tokens=int(raw_u.get("prompt_tokens") or 0),
                completion_tokens=int(raw_u.get("completion_tokens") or 0),
                total_tokens=int(raw_u.get("total_tokens") or 0),
                cached_tokens=int(raw_u.get("cached_tokens") or 0),
            )

    cost = estimate_cost_usd(model, usage, pricing_table=pricing_table)
    return TraceSummary(
        run_id=run_id,
        provider=provider,
        model=model,
        status=status,
        steps=steps,
        duration_ms=round(duration_ms, 1),
        llm_calls=llm_calls,
        llm_latency_ms=round(llm_latency_ms, 1),
        llm_retries=llm_retries,
        llm_errors=llm_errors,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        tool_error_codes=tool_error_codes,
        tool_latency_ms=round(tool_latency_ms, 1),
        tool_retries=tool_retries,
        tool_retries_skipped=tool_retries_skipped,
        tools_reused=tools_reused,
        context_compactions=context_compactions,
        plan_revisions=plan_revisions,
        resumed_count=resumed_count,
        usage=usage,
        estimated_cost_usd=cost,
    )


def format_trace_report(summary: TraceSummary) -> str:
    lines = [
        f"Run: {summary.run_id} ({summary.provider} / {summary.model})",
        f"Status: {summary.status} | steps={summary.steps} | duration={summary.duration_ms}ms",
        (
            f"LLM: calls={summary.llm_calls} | avg={summary.avg_llm_latency_ms}ms | "
            f"retries={summary.llm_retries} | errors={summary.llm_errors}"
        ),
        (
            f"Tools: calls={summary.tool_calls} | errors={summary.tool_errors} | "
            f"accuracy={summary.tool_accuracy * 100:.1f}% | retries={summary.tool_retries}"
        ),
        (
            f"Tokens: total={summary.usage.total_tokens} "
            f"(prompt={summary.usage.prompt_tokens}, cached={summary.usage.cached_tokens}, "
            f"completion={summary.usage.completion_tokens}) | est_cost=${summary.estimated_cost_usd:.6f}"
        ),
    ]
    if summary.tool_error_codes:
        lines.append(f"Tool error codes: {summary.tool_error_codes}")
    if summary.had_failure:
        lines.append(f"Recovered from failure: {summary.recovered_from_failure}")
    return "\n".join(lines)
