import json
import sqlite3
from pathlib import Path


def test_ledger_balances_and_transactions() -> None:
    conn = sqlite3.connect("/workspace/ledger.db")
    balances = dict(conn.execute("SELECT account_id, balance_cents FROM accounts").fetchall())
    tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    conn.close()

    assert balances == {"acc-1": 1250, "acc-2": 1800, "acc-3": 1500}
    assert tx_count == 7


def test_reconciliation_report() -> None:
    report_path = Path("/workspace/reconciliation.json")
    assert report_path.is_file(), "reconciliation.json is missing"
    data = json.loads(report_path.read_text(encoding="utf-8"))
    assert data == {
        "applied_new_txs": 5,
        "skipped_duplicates": 3,
        "skipped_corrupted": 2,
        "balances": {"acc-1": 1250, "acc-2": 1800, "acc-3": 1500},
    }
