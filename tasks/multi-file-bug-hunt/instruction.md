`/workspace/exprlib/` is a small expression evaluation package (`parser.py`, `cache.py`, `engine.py`).
The local `test_smoke.py` passes, but users reported two production bugs:

1. Chained subtractions such as `"10 - 3 - 2"` return the wrong number (they evaluate right-to-left instead of left-to-right), and expressions with negative leading numbers (like `"-5 + 8"`) or extra whitespace fail.
2. Calling `Engine.evaluate(expr)` returns a dict `{"expr": ..., "value": ..., "tags": [...]}`. When a caller mutates the returned dict or its `"tags"` list, subsequent calls for the same expression return the mutated data from the cache!

Your task:
- Inspect all files in `/workspace/exprlib/`.
- Fix both bugs cleanly without breaking existing behavior.
- Add or run thorough tests to verify your fixes before finishing.
