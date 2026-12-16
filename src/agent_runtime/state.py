"""Phase 3 state, checkpoints, and persistent memory backed by SQLite.

Explicitly separates the four state layers:
1. Current conversation context (`messages` table)
2. Execution state (`runs` table)
3. Structured tool execution results (`tool_results` table)
4. Cross-run persistent memory (`memory` table — stays outside the context window until queried)
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .planner import TaskPlan
from .types import Message, ToolCall, ToolResult, Usage


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serialize_message(msg: Message) -> str:
    payload = {
        "role": msg.role,
        "content": msg.content,
        "tool_calls": [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
                "raw_arguments": tc.raw_arguments,
                "parse_error": tc.parse_error,
            }
            for tc in msg.tool_calls
        ],
        "tool_results": [
            {
                "call_id": tr.call_id,
                "name": tr.name,
                "output": tr.output,
                "is_error": tr.is_error,
                "error_code": tr.error_code,
            }
            for tr in msg.tool_results
        ],
    }
    if msg.reasoning_content:
        payload["reasoning_content"] = msg.reasoning_content
    return json.dumps(payload, ensure_ascii=False)


def _deserialize_message(raw_json: str) -> Message:
    raw = json.loads(raw_json)
    return Message(
        role=raw["role"],
        content=raw.get("content", ""),
        tool_calls=tuple(
            ToolCall(
                id=tc["id"],
                name=tc["name"],
                arguments=tc.get("arguments") or {},
                raw_arguments=tc.get("raw_arguments", ""),
                parse_error=tc.get("parse_error"),
            )
            for tc in raw.get("tool_calls", [])
        ),
        tool_results=tuple(
            ToolResult(
                call_id=tr["call_id"],
                name=tr["name"],
                output=tr.get("output", ""),
                is_error=bool(tr.get("is_error", False)),
                error_code=tr.get("error_code"),
            )
            for tr in raw.get("tool_results", [])
        ),
        reasoning_content=raw.get("reasoning_content", ""),
    )


@dataclass
class ExecutionState:
    run_id: str
    task: str
    status: str  # "running" | "completed" | "max_steps_exceeded" | "error"
    step: int
    max_steps: int
    provider_name: str
    model_name: str
    system_prompt: str
    usage: Usage = field(default_factory=Usage)
    final_output: str = ""
    error: str | None = None
    trace_path: str | None = None
    workspace: str | None = None
    plan: TaskPlan | None = None
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)


@dataclass(frozen=True)
class ToolExecutionRecord:
    step: int
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool
    error_code: str | None
    duration_ms: float
    created_at: str = field(default_factory=_utcnow)

    def to_tool_result(self) -> ToolResult:
        return ToolResult(
            call_id=self.call_id,
            name=self.tool_name,
            output=self.output,
            is_error=self.is_error,
            error_code=self.error_code,
        )


@dataclass(frozen=True)
class MemoryItem:
    namespace: str
    key: str
    value: str
    tags: tuple[str, ...]
    updated_at: str


@dataclass
class RunCheckpoint:
    state: ExecutionState
    messages: list[Message]
    tool_records: list[ToolExecutionRecord]


class StateStore:
    """Durable SQLite store for execution state, conversation checkpoints, tool results, and memory."""

    def __init__(self, db_path: Path | str = ":memory:"):
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=10000;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                step INTEGER NOT NULL,
                max_steps INTEGER NOT NULL,
                provider_name TEXT NOT NULL,
                model_name TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                cached_tokens INTEGER NOT NULL DEFAULT 0,
                final_output TEXT NOT NULL DEFAULT '',
                error TEXT,
                trace_path TEXT,
                workspace TEXT,
                plan_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                run_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                message_json TEXT NOT NULL,
                PRIMARY KEY (run_id, seq),
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS tool_results (
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                call_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                output TEXT NOT NULL,
                is_error INTEGER NOT NULL,
                error_code TEXT,
                duration_ms REAL NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (run_id, step, call_id),
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS memory (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, key)
            );
            """
        )
        # Lightweight forward migration for pre-Phase-4 SQLite files.
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(runs)").fetchall()
        }
        if "plan_json" not in cols:
            self._conn.execute("ALTER TABLE runs ADD COLUMN plan_json TEXT")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # --- Execution state & conversation checkpoints ---

    def save_run_state(self, state: ExecutionState) -> None:
        state.updated_at = _utcnow()
        plan_json = json.dumps(state.plan.to_dict(), ensure_ascii=False) if state.plan else None
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, task, status, step, max_steps,
                provider_name, model_name, system_prompt,
                prompt_tokens, completion_tokens, total_tokens, cached_tokens,
                final_output, error, trace_path, workspace, plan_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = excluded.status,
                step = excluded.step,
                max_steps = excluded.max_steps,
                provider_name = excluded.provider_name,
                model_name = excluded.model_name,
                prompt_tokens = excluded.prompt_tokens,
                completion_tokens = excluded.completion_tokens,
                total_tokens = excluded.total_tokens,
                cached_tokens = excluded.cached_tokens,
                final_output = excluded.final_output,
                error = excluded.error,
                trace_path = excluded.trace_path,
                workspace = excluded.workspace,
                plan_json = excluded.plan_json,
                updated_at = excluded.updated_at
            """,
            (
                state.run_id,
                state.task,
                state.status,
                state.step,
                state.max_steps,
                state.provider_name,
                state.model_name,
                state.system_prompt,
                state.usage.prompt_tokens,
                state.usage.completion_tokens,
                state.usage.total_tokens,
                state.usage.cached_tokens,
                state.final_output,
                state.error,
                state.trace_path,
                state.workspace,
                plan_json,
                state.created_at,
                state.updated_at,
            ),
        )
        self._conn.commit()

    def append_message(self, run_id: str, seq: int, message: Message) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO messages (run_id, seq, message_json)
            VALUES (?, ?, ?)
            """,
            (run_id, seq, _serialize_message(message)),
        )
        self._conn.commit()

    def record_tool_result(self, run_id: str, record: ToolExecutionRecord) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO tool_results (
                run_id, step, call_id, tool_name, arguments_json,
                output, is_error, error_code, duration_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                record.step,
                record.call_id,
                record.tool_name,
                json.dumps(record.arguments, ensure_ascii=False),
                record.output,
                1 if record.is_error else 0,
                record.error_code,
                record.duration_ms,
                record.created_at,
            ),
        )
        self._conn.commit()

    def get_step_tool_results(self, run_id: str, step: int) -> dict[str, ToolExecutionRecord]:
        rows = self._conn.execute(
            """
            SELECT step, call_id, tool_name, arguments_json, output,
                   is_error, error_code, duration_ms, created_at
            FROM tool_results
            WHERE run_id = ? AND step = ?
            """,
            (run_id, step),
        ).fetchall()
        return {
            row["call_id"]: ToolExecutionRecord(
                step=row["step"],
                call_id=row["call_id"],
                tool_name=row["tool_name"],
                arguments=json.loads(row["arguments_json"]),
                output=row["output"],
                is_error=bool(row["is_error"]),
                error_code=row["error_code"],
                duration_ms=row["duration_ms"],
                created_at=row["created_at"],
            )
            for row in rows
        }

    def load_checkpoint(self, run_id: str) -> RunCheckpoint:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Run '{run_id}' not found in state store.")

        state = ExecutionState(
            run_id=row["run_id"],
            task=row["task"],
            status=row["status"],
            step=row["step"],
            max_steps=row["max_steps"],
            provider_name=row["provider_name"],
            model_name=row["model_name"],
            system_prompt=row["system_prompt"],
            usage=Usage(
                prompt_tokens=row["prompt_tokens"],
                completion_tokens=row["completion_tokens"],
                total_tokens=row["total_tokens"],
                cached_tokens=row["cached_tokens"],
            ),
            final_output=row["final_output"],
            error=row["error"],
            trace_path=row["trace_path"],
            workspace=row["workspace"],
            plan=TaskPlan.from_dict(json.loads(row["plan_json"])) if row["plan_json"] else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

        msg_rows = self._conn.execute(
            "SELECT message_json FROM messages WHERE run_id = ? ORDER BY seq ASC",
            (run_id,),
        ).fetchall()
        messages = [_deserialize_message(r["message_json"]) for r in msg_rows]

        tool_rows = self._conn.execute(
            """
            SELECT step, call_id, tool_name, arguments_json, output,
                   is_error, error_code, duration_ms, created_at
            FROM tool_results
            WHERE run_id = ?
            ORDER BY step ASC, rowid ASC
            """,
            (run_id,),
        ).fetchall()
        tool_records = [
            ToolExecutionRecord(
                step=r["step"],
                call_id=r["call_id"],
                tool_name=r["tool_name"],
                arguments=json.loads(r["arguments_json"]),
                output=r["output"],
                is_error=bool(r["is_error"]),
                error_code=r["error_code"],
                duration_ms=r["duration_ms"],
                created_at=r["created_at"],
            )
            for r in tool_rows
        ]
        return RunCheckpoint(state=state, messages=messages, tool_records=tool_records)

    def list_runs(
        self, limit: int = 20, *, workspace: str | None = None
    ) -> list[ExecutionState]:
        if workspace is None:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE workspace = ? ORDER BY updated_at DESC LIMIT ?",
                (workspace, limit),
            ).fetchall()
        return [
            ExecutionState(
                run_id=r["run_id"],
                task=r["task"],
                status=r["status"],
                step=r["step"],
                max_steps=r["max_steps"],
                provider_name=r["provider_name"],
                model_name=r["model_name"],
                system_prompt=r["system_prompt"],
                usage=Usage(
                    prompt_tokens=r["prompt_tokens"],
                    completion_tokens=r["completion_tokens"],
                    total_tokens=r["total_tokens"],
                    cached_tokens=r["cached_tokens"],
                ),
                final_output=r["final_output"],
                error=r["error"],
                trace_path=r["trace_path"],
                workspace=r["workspace"],
                plan=TaskPlan.from_dict(json.loads(r["plan_json"])) if r["plan_json"] else None,
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    # --- Persistent cross-run memory ---

    def memory_set(
        self,
        key: str,
        value: str,
        *,
        namespace: str = "default",
        tags: Sequence[str] = (),
    ) -> MemoryItem:
        now = _utcnow()
        clean_tags = tuple(sorted({t.strip() for t in tags if t.strip()}))
        self._conn.execute(
            """
            INSERT INTO memory (namespace, key, value, tags_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value = excluded.value,
                tags_json = excluded.tags_json,
                updated_at = excluded.updated_at
            """,
            (namespace, key, value, json.dumps(list(clean_tags)), now),
        )
        self._conn.commit()
        return MemoryItem(
            namespace=namespace,
            key=key,
            value=value,
            tags=clean_tags,
            updated_at=now,
        )

    def memory_get(self, key: str, *, namespace: str = "default") -> MemoryItem | None:
        row = self._conn.execute(
            "SELECT namespace, key, value, tags_json, updated_at FROM memory WHERE namespace = ? AND key = ?",
            (namespace, key),
        ).fetchone()
        if row is None:
            return None
        return MemoryItem(
            namespace=row["namespace"],
            key=row["key"],
            value=row["value"],
            tags=tuple(json.loads(row["tags_json"])),
            updated_at=row["updated_at"],
        )

    def memory_search(
        self,
        query: str,
        *,
        namespace: str = "default",
        limit: int = 10,
    ) -> list[MemoryItem]:
        pattern = f"%{query}%"
        rows = self._conn.execute(
            """
            SELECT namespace, key, value, tags_json, updated_at
            FROM memory
            WHERE namespace = ?
              AND (key LIKE ? OR value LIKE ? OR tags_json LIKE ?)
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (namespace, pattern, pattern, pattern, limit),
        ).fetchall()
        return [
            MemoryItem(
                namespace=r["namespace"],
                key=r["key"],
                value=r["value"],
                tags=tuple(json.loads(r["tags_json"])),
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def memory_list(self, *, namespace: str = "default", limit: int = 50) -> list[MemoryItem]:
        rows = self._conn.execute(
            """
            SELECT namespace, key, value, tags_json, updated_at
            FROM memory
            WHERE namespace = ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (namespace, limit),
        ).fetchall()
        return [
            MemoryItem(
                namespace=r["namespace"],
                key=r["key"],
                value=r["value"],
                tags=tuple(json.loads(r["tags_json"])),
                updated_at=r["updated_at"],
            )
            for r in rows
        ]
