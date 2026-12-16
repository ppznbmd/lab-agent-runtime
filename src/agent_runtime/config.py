"""User-level paths for interactive use (XDG base directories)."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "agent-runtime"


def data_dir() -> Path:
    """`$XDG_DATA_HOME/agent-runtime` (default `~/.local/share/agent-runtime`)."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


def default_state_db() -> Path:
    return data_dir() / "state.db"


def default_trace_dir() -> Path:
    return data_dir() / "traces"


def history_file() -> Path:
    return data_dir() / "history"
