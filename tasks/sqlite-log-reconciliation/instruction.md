`/workspace` contains a SQLite ledger (`ledger.db`) and two raw event feeds (`events.csv` and `adjustments.jsonl`).
Some transactions from the feeds were already recorded in `ledger.db`, some rows in `events.csv` are duplicates of the same `tx_id`, and some rows have corrupted non-integer `delta_cents` values.

Your task:
1. Inspect `ledger.db` (`accounts` and `transactions` tables), `events.csv`, and `adjustments.jsonl`.
2. Reconcile all valid, non-duplicate transactions into `ledger.db`:
   - Never apply the same `tx_id` more than once (whether already in `transactions` or duplicated across/within feeds).
   - Skip corrupted rows (where `delta_cents` is not a valid integer).
   - Insert every missing valid transaction into `transactions(tx_id, account_id, delta_cents)`.
   - Recompute `accounts.balance_cents` for every account as the exact sum of all its `transactions.delta_cents` (starting from 0).
3. Write `/workspace/reconciliation.json` with the exact keys:
   - `"applied_new_txs"`: integer count of newly inserted transactions
   - `"skipped_duplicates"`: integer count of duplicate rows skipped (already in DB or repeated in feeds)
   - `"skipped_corrupted"`: integer count of malformed rows skipped
   - `"balances"`: object mapping each `account_id` to its final integer `balance_cents`
