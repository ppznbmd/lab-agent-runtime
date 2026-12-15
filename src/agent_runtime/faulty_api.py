"""Phase 5 local HTTP + SQLite orders API with fault injection for testing retries and idempotency."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from .tool_layer import ToolDefinition, ToolPermission, ToolRegistry


@dataclass
class FaultConfig:
    """Injectable faults to simulate real-world flaky external services."""

    fail_next_500: int = 0
    timeout_after_commit_count: int = 0
    timeout_sleep_seconds: float = 1.5
    latency_seconds: float = 0.0


class OrdersFaultyServer:
    """In-process threaded HTTP + SQLite server modeling orders and refunds."""

    def __init__(self, db_path: Path | str = ":memory:", faults: FaultConfig | None = None):
        self.db_path = str(db_path)
        self.faults = faults or FaultConfig()
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.request_count = 0

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS refunds (
                    refund_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    amount_cents INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    idempotency_key TEXT,
                    FOREIGN KEY (order_id) REFERENCES orders(order_id)
                );

                CREATE TABLE IF NOT EXISTS idempotency_cache (
                    idempotency_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def seed_order(
        self,
        order_id: str,
        customer: str,
        amount_cents: int,
        status: str = "paid",
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO orders (order_id, customer, amount_cents, status) VALUES (?, ?, ?, ?)",
                (order_id, customer, amount_cents, status),
            )
            self._conn.commit()

    def get_refunds(self, order_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT refund_id, order_id, amount_cents, reason, idempotency_key "
                "FROM refunds WHERE order_id = ? ORDER BY refund_id ASC",
                (order_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("Server is not started.")
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self, host: str = "127.0.0.1", port: int = 0) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, body: Any) -> None:
                data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _maybe_inject_pre_fault(self) -> bool:
                with parent._lock:
                    parent.request_count += 1
                    latency = parent.faults.latency_seconds
                    inject_500 = parent.faults.fail_next_500 > 0
                    if inject_500:
                        parent.faults.fail_next_500 -= 1
                if latency > 0:
                    time.sleep(latency)
                if inject_500:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "injected transient 500 error"},
                    )
                    return True
                return False

            def do_GET(self) -> None:
                if self._maybe_inject_pre_fault():
                    return
                parsed = urlparse(self.path)
                parts = [p for p in parsed.path.split("/") if p]
                if parts == ["orders"]:
                    with parent._lock:
                        rows = parent._conn.execute(
                            "SELECT order_id, customer, amount_cents, status FROM orders ORDER BY order_id"
                        ).fetchall()
                    self._send_json(HTTPStatus.OK, {"orders": [dict(r) for r in rows]})
                    return
                if len(parts) == 2 and parts[0] == "orders":
                    order_id = parts[1]
                    with parent._lock:
                        row = parent._conn.execute(
                            "SELECT order_id, customer, amount_cents, status FROM orders WHERE order_id = ?",
                            (order_id,),
                        ).fetchone()
                        if row is None:
                            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Order '{order_id}' not found"})
                            return
                        refunds = parent._conn.execute(
                            "SELECT refund_id, amount_cents, reason, idempotency_key FROM refunds WHERE order_id = ?",
                            (order_id,),
                        ).fetchall()
                    self._send_json(
                        HTTPStatus.OK,
                        {**dict(row), "refunds": [dict(r) for r in refunds]},
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})

            def do_POST(self) -> None:
                if self._maybe_inject_pre_fault():
                    return
                parsed = urlparse(self.path)
                parts = [p for p in parsed.path.split("/") if p]
                if len(parts) != 3 or parts[0] != "orders" or parts[2] != "refund":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
                    return

                order_id = parts[1]
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw_body)
                amount_cents = int(payload["amount_cents"])
                reason = str(payload.get("reason", ""))
                idem_key = self.headers.get("Idempotency-Key")

                sleep_after_commit = 0.0
                with parent._lock:
                    if idem_key:
                        cached = parent._conn.execute(
                            "SELECT response_json FROM idempotency_cache WHERE idempotency_key = ?",
                            (idem_key,),
                        ).fetchone()
                        if cached is not None:
                            resp_obj = json.loads(cached["response_json"])
                            resp_obj["replayed"] = True
                            self._send_json(HTTPStatus.OK, resp_obj)
                            return

                    order = parent._conn.execute(
                        "SELECT order_id, amount_cents, status FROM orders WHERE order_id = ?",
                        (order_id,),
                    ).fetchone()
                    if order is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Order '{order_id}' not found"})
                        return

                    cur = parent._conn.execute(
                        "INSERT INTO refunds (order_id, amount_cents, reason, idempotency_key) VALUES (?, ?, ?, ?)",
                        (order_id, amount_cents, reason, idem_key),
                    )
                    refund_id = cur.lastrowid
                    parent._conn.execute(
                        "UPDATE orders SET status = 'refunded' WHERE order_id = ?",
                        (order_id,),
                    )
                    response_obj = {
                        "refund_id": refund_id,
                        "order_id": order_id,
                        "amount_cents": amount_cents,
                        "reason": reason,
                        "idempotency_key": idem_key,
                        "replayed": False,
                    }
                    if idem_key:
                        parent._conn.execute(
                            "INSERT INTO idempotency_cache (idempotency_key, response_json) VALUES (?, ?)",
                            (idem_key, json.dumps(response_obj, ensure_ascii=False)),
                        )
                    parent._conn.commit()

                    if parent.faults.timeout_after_commit_count > 0:
                        parent.faults.timeout_after_commit_count -= 1
                        sleep_after_commit = parent.faults.timeout_sleep_seconds

                if sleep_after_commit > 0:
                    time.sleep(sleep_after_commit)

                try:
                    self._send_json(HTTPStatus.OK, response_obj)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self._server = ThreadingHTTPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._conn.close()

    def __enter__(self) -> OrdersFaultyServer:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


# --- Pluggable tools for the orders API ---


class ListOrdersArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetOrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., min_length=1, description="Order ID to inspect.")


class IssueRefundArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(..., min_length=1, description="Order ID to refund.")
    amount_cents: int = Field(..., gt=0, description="Refund amount in cents.")
    reason: str = Field(..., min_length=1, description="Reason for issuing the refund.")
    idempotency_key: str | None = Field(
        default=None,
        description="Unique idempotency key to prevent duplicate refunds on retry.",
    )


def register_orders_api_tools(
    registry: ToolRegistry,
    base_url: str,
    *,
    request_timeout: float = 0.4,
    use_idempotency_key: bool = True,
    mark_refund_idempotent: bool | None = None,
) -> None:
    """Register HTTP tools for the local orders API onto a ToolRegistry."""
    base = base_url.rstrip("/")

    async def _list_orders(_args: ListOrdersArgs) -> str:
        async with httpx.AsyncClient(timeout=request_timeout) as client:
            resp = await client.get(f"{base}/orders")
            resp.raise_for_status()
            return resp.text

    async def _get_order(args: GetOrderArgs) -> str:
        async with httpx.AsyncClient(timeout=request_timeout) as client:
            resp = await client.get(f"{base}/orders/{args.order_id}")
            resp.raise_for_status()
            return resp.text

    async def _issue_refund(args: IssueRefundArgs) -> str:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if use_idempotency_key:
            key = args.idempotency_key or f"refund:{args.order_id}:{args.amount_cents}"
            headers["Idempotency-Key"] = key
        async with httpx.AsyncClient(timeout=request_timeout) as client:
            resp = await client.post(
                f"{base}/orders/{args.order_id}/refund",
                headers=headers,
                json={"amount_cents": args.amount_cents, "reason": args.reason},
            )
            resp.raise_for_status()
            return resp.text

    refund_idempotent = (
        use_idempotency_key if mark_refund_idempotent is None else mark_refund_idempotent
    )

    registry.register(
        ToolDefinition(
            name="list_orders",
            description="List all orders from the orders API.",
            args_schema=ListOrdersArgs,
            handler=_list_orders,
            permission=ToolPermission.NETWORK,
            timeout=request_timeout + 1.0,
            idempotent=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="get_order",
            description="Fetch details and existing refunds for a single order.",
            args_schema=GetOrderArgs,
            handler=_get_order,
            permission=ToolPermission.NETWORK,
            timeout=request_timeout + 1.0,
            idempotent=True,
        )
    )
    registry.register(
        ToolDefinition(
            name="issue_refund",
            description="Issue a refund for an order via the orders API.",
            args_schema=IssueRefundArgs,
            handler=_issue_refund,
            permission=ToolPermission.NETWORK,
            timeout=request_timeout + 1.0,
            idempotent=refund_idempotent,
        )
    )
