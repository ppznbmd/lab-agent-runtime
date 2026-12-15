#!/bin/sh
set -e
cat <<'EOF' > /workspace/exprlib/cache.py
import copy


class ResultCache:
    def __init__(self):
        self._store = {}

    def get(self, key: str):
        val = self._store.get(key)
        return copy.deepcopy(val) if val is not None else None

    def set(self, key: str, value: dict) -> None:
        self._store[key] = copy.deepcopy(value)
EOF

cat <<'EOF' > /workspace/exprlib/parser.py
import re


def eval_add_sub(expr: str) -> int:
    s = expr.strip()
    if not s:
        raise ValueError("Empty expression")
    tokens = re.findall(r"[+-]|\d+", s)
    if not tokens:
        raise ValueError(f"Invalid expression: {expr!r}")

    idx = 0
    sign = 1
    if tokens[0] in ("+", "-"):
        sign = -1 if tokens[0] == "-" else 1
        idx = 1

    total = sign * int(tokens[idx])
    idx += 1
    while idx < len(tokens):
        op = tokens[idx]
        if op not in ("+", "-") or idx + 1 >= len(tokens):
            raise ValueError(f"Malformed expression: {expr!r}")
        num = int(tokens[idx + 1])
        total = total + num if op == "+" else total - num
        idx += 2
    return total
EOF
