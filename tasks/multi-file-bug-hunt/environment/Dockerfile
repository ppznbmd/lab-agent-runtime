FROM python:3.12-slim

RUN pip install --no-cache-dir pytest

WORKDIR /workspace

RUN mkdir -p /workspace/exprlib

RUN cat <<'EOF' > /workspace/exprlib/__init__.py
from .engine import Engine
__all__ = ["Engine"]
EOF

RUN cat <<'EOF' > /workspace/exprlib/cache.py
class ResultCache:
    def __init__(self):
        self._store = {}

    def get(self, key: str):
        return self._store.get(key)

    def set(self, key: str, value: dict) -> None:
        self._store[key] = value
EOF

RUN cat <<'EOF' > /workspace/exprlib/parser.py
def eval_add_sub(expr: str) -> int:
    # Buggy: splits on '-' recursively right-to-left and breaks on leading negatives/spaces.
    if "+" in expr:
        left, right = expr.split("+", 1)
        return eval_add_sub(left) + eval_add_sub(right)
    if "-" in expr:
        left, right = expr.split("-", 1)
        return eval_add_sub(left) - eval_add_sub(right)
    return int(expr.strip())
EOF

RUN cat <<'EOF' > /workspace/exprlib/engine.py
from .cache import ResultCache
from .parser import eval_add_sub


class Engine:
    def __init__(self):
        self.cache = ResultCache()

    def evaluate(self, expr: str) -> dict:
        key = expr.strip()
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        val = eval_add_sub(key)
        result = {"expr": key, "value": val, "tags": ["evaluated"]}
        self.cache.set(key, result)
        return result
EOF

RUN cat <<'EOF' > /workspace/test_smoke.py
from exprlib import Engine


def test_basic_addition():
    eng = Engine()
    assert eng.evaluate("2 + 3")["value"] == 5
EOF
