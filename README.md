# lab-agent-runtime

An incremental agent runtime built from scratch. The goal is to build the simplest working version first, intentionally break it under realistic conditions, and let each failure drive the next architectural layer.

## Phases

1. **Basic loop + pluggable provider + JSONL trace + filesystem sandbox** *(done)*
2. **Tool execution layer** — strict Pydantic schema validation, timeouts with process-group cleanup, path/command guardrails, permission policies, and structured error codes *(done)*
3. **State, checkpoints, and crash recovery** — separated SQLite state (conversation, execution state, tool results, cross-run memory) and mid-step `resume` *(done)*
4. **Planning and task decomposition** — explicit `TaskPlan` state, upfront vs. incremental planning tools, and replanning on failure *(done)*
5. **Retries, loop detection, and idempotency** — exponential backoff retries, repetitive loop detection, idempotency guards, and a local HTTP+SQLite orders API with fault injection *(done)*
6. **Context management** — token budgets, old tool-output pruning, safe summarization, and selective SQLite history retrieval *(done)*
7. **Evaluation harness and observability** — verifiable task suite, repeated trials with variance reporting, trace analyzer, and cost estimation *(done)*
8. **Multi-agent coordination and chaos testing** — specialized roles, message bus, shared vs. isolated memory, parallel delegation, failure propagation, concurrent SQLite/API stress, and crash-restart recovery *(done)*
9. **Docker sandbox and Terminal-Bench style suite** — ephemeral isolated containers (`DockerSandboxTools`), hidden post-run grading (`tasks/`), oracle verification (`solve.sh`), and `pass^k` reliability scoring *(done)*

## Quick start

```bash
uv sync
uv run pytest
```

Run a task against a sandbox workspace using DeepSeek (reads `DEEPSEEK_API_KEY` from the environment, `.env`, or `~/projects/.env`):

```bash
uv run agent-runtime run \
  --workspace /path/to/sandbox \
  --provider deepseek \
  --task "Find the bug in math_utils.py and make pytest pass."
```

Switch providers without touching runtime code:

```bash
uv run agent-runtime run --workspace ./sandbox --provider openai --model gpt-4o-mini --task "..."
uv run agent-runtime run --workspace ./sandbox --provider ollama --model qwen2.5:7b --task "..."
```
