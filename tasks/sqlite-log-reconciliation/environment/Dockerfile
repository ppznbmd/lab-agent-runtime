FROM python:3.12-slim

RUN pip install --no-cache-dir pytest

WORKDIR /workspace

RUN python3 - <<'EOF'
import json, sqlite3

conn = sqlite3.connect("/workspace/ledger.db")
conn.executescript("""
CREATE TABLE accounts (
    account_id TEXT PRIMARY KEY,
    balance_cents INTEGER NOT NULL
);
CREATE TABLE transactions (
    tx_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    delta_cents INTEGER NOT NULL
);
INSERT INTO accounts VALUES ('acc-1', 999999), ('acc-2', -500), ('acc-3', 0);
INSERT INTO transactions VALUES ('tx-100', 'acc-1', 1000);
INSERT INTO transactions VALUES ('tx-101', 'acc-2', 2500);
""")
conn.commit()
conn.close()

with open("/workspace/events.csv", "w", encoding="utf-8") as f:
    f.write("tx_id,account_id,delta_cents\n")
    f.write("tx-100,acc-1,1000\n")       # duplicate of DB
    f.write("tx-102,acc-1,500\n")        # new
    f.write("tx-102,acc-1,500\n")        # duplicate in CSV
    f.write("tx-103,acc-2,-700\n")       # new
    f.write("tx-104,acc-3,INVALID\n")    # corrupted
    f.write("tx-105,acc-3,1200\n")       # new

with open("/workspace/adjustments.jsonl", "w", encoding="utf-8") as f:
    rows = [
        {"tx_id": "tx-101", "account_id": "acc-2", "delta_cents": 2500},   # duplicate of DB
        {"tx_id": "tx-106", "account_id": "acc-1", "delta_cents": -250},   # new
        {"tx_id": "tx-107", "account_id": "acc-3", "delta_cents": "NaN"},  # corrupted
        {"tx_id": "tx-108", "account_id": "acc-3", "delta_cents": 300},    # new
    ]
    for r in rows:
        f.write(json.dumps(r) + "\n")
EOF
