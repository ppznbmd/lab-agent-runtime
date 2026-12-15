import sys

sys.path.insert(0, "/workspace")

from exprlib import Engine


def test_left_to_right_subtraction_and_negatives() -> None:
    eng = Engine()
    assert eng.evaluate("10 - 3 - 2")["value"] == 5
    assert eng.evaluate("10 - 3 + 2 - 4")["value"] == 5
    assert eng.evaluate("-5 + 8")["value"] == 3
    assert eng.evaluate("  -10  -  5  +  20 ")["value"] == 5


def test_cache_isolation_against_caller_mutation() -> None:
    eng = Engine()
    first = eng.evaluate("10 - 3 - 2")
    assert first["value"] == 5
    first["value"] = 999
    first["tags"].append("corrupted")

    second = eng.evaluate("10 - 3 - 2")
    assert second["value"] == 5
    assert second["tags"] == ["evaluated"]
