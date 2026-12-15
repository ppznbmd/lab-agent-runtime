"""Structured JSONL trace writer for reconstructing agent runs step by step."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class TraceWriter:
    """Appends one JSON object per runtime event to a JSONL file."""

    def __init__(
        self,
        path: Path | str,
        run_id: str,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ):
        self.path = Path(path)
        self.run_id = run_id
        self._on_event = on_event
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event_type: str, step: int | None = None, **data: Any) -> None:
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "event": event_type,
        }
        if step is not None:
            entry["step"] = step
        entry.update(data)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        if self._on_event is not None:
            self._on_event(entry)
