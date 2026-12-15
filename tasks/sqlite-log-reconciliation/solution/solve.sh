#!/bin/sh
set -e
python3 - <<'EOF'
import csv, json, sqlite3

conn = sqlite3.connect("/workspace/ledger.db")
seen = {row[0] for row in conn.execute("SELECT tx_id FROM transactions").fetchall()}
applied = 0
dups = 0
corrupted = 0

def process_row(tx_id, account_id, raw_delta):
    global applied, dups, corrupted
    if isinstance(raw_delta, bool):
        corrupted += 1
        return
    try:
        delta = int(raw_delta)
    except (TypeError, ValueError):
        corrupted += 1
        return
    if tx_id in seen:
        dups += 1
        return
    seen.add(tx_id)
    conn.execute(
        "INSERT INTO transactions (tx_id, account_id, delta_cents) VALUES (?, ?, ?)",
        (tx_id, account_id, delta),
    )
    applied += 1

with open("/workspace/events.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        process_row(row["tx_id"], row["account_id"], row["delta_cents"])

with open("/workspace/adjustments.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            obj = json.loads(line)
            process_row(obj["tx_id"], obj["account_id"], obj["delta_cents"])

balances = {}
for (acc_id,) in conn.execute("SELECT account_id FROM accounts ORDER BY account_id").fetchall():
    total = conn.execute(
        "SELECT COALESCE(SUM(delta_cents), 0) FROM transactions WHERE account_id = ?",
        (acc_id,),
    ).fetchone()[0]
    conn.execute("UPDATE accounts SET balance_cents = ? WHERE account_id = ?", (total, acc_id))
    balances[acc_id] = total

conn.commit()
conn.close()

with open("/workspace/reconciliation.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "applied_new_txs": applied,
            "skipped_duplicates": dups,
            "skipped_corrupted": corrupted,
            "balances": balances,
        },
        f,
        indent=2,
    )
EOF
