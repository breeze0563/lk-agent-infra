"""每次上游发送独立计价。请求摘要与尝试明细在同一个事务内写入。"""

import asyncio
import json
from collections import Counter, defaultdict
from decimal import Decimal
from math import ceil
from pathlib import Path

import aiosqlite

from app.config import Price
from app.models import Usage

_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "cache_creation_input_tokens",
    "reasoning_tokens",
)


def price_attempt(usage: Usage | None, price: Price | None) -> dict:
    """按当次调用的价格快照估算。输入已包含缓存命中，输出已包含推理。"""
    if price is None:
        return {"estimated_cost": None, "currency": None, "pricing_version": None}

    cost = None
    if usage is not None:
        cached = usage.cached_input_tokens
        # 未披露缓存用量且存在价格差时，不能直接把全部输入按原价收费。
        if cached is None and (
            not usage.input_tokens or price.input_per_million == price.cached_input_per_million
        ):
            cached = 0
        if cached is not None and cached + (usage.cache_creation_input_tokens or 0) <= usage.input_tokens:
            cost = (
                (usage.input_tokens - cached) * price.input_per_million
                + cached * price.cached_input_per_million
                + usage.output_tokens * price.output_per_million
            ) / 1_000_000
    return {
        "estimated_cost": float(cost) if cost is not None else None,
        "currency": price.currency,
        "pricing_version": price.version,
        "period": price.period,
        "unit_prices": {
            "input_per_million": str(price.input_per_million),
            "cached_input_per_million": str(price.cached_input_per_million),
            "output_per_million": str(price.output_per_million),
        },
    }


def _status(known: int, total: int) -> str:
    if known == total:
        return "complete"
    return "partial" if known else "unknown"


def _sum_usage(rows: list[dict]) -> dict | None:
    if not rows:
        return dict.fromkeys(_TOKEN_FIELDS, 0)
    usages = [r["usage"] for r in rows if r.get("usage") is not None]
    if not usages:
        return None
    result = {}
    for key in _TOKEN_FIELDS:
        values = [u[key] for u in usages if u.get(key) is not None]
        result[key] = sum(values) if values else None
    return result


def summarize(attempts: list[dict]) -> dict:
    """聚合已知消耗。即使失败的尝试也可能产生费用。"""
    costs = [Decimal(str(a["estimated_cost"])) for a in attempts if a.get("estimated_cost") is not None]
    currencies = {a["currency"] for a in attempts if a.get("currency")}
    cost_status = _status(len(costs), len(attempts))
    # 未发送时总额确定为零。首版不做跨币种折算。
    known_cost = float(sum(costs)) if costs or not attempts else None
    if len(currencies) > 1:
        known_cost = None
        cost_status = "unknown"
    return {
        "usage": _sum_usage(attempts),
        "usage_status": _status(sum(a.get("usage") is not None for a in attempts), len(attempts)),
        "final_usage": attempts[-1].get("usage")
        if attempts and attempts[-1]["status"] == "success"
        else None,
        "currency": next(iter(currencies)) if len(currencies) == 1 else None,
        "known_cost": known_cost,
        "estimated_total_cost": known_cost if cost_status == "complete" else None,
        "cost_status": cost_status,
    }


def _distribution(rows: list[dict], field: str) -> dict:
    """最近秩分位数。缺失的 TTFT 不计入样本，零毫秒仍然有效。"""
    values = sorted(r[field] for r in rows if r.get(field) is not None)
    return {
        "samples": len(values),
        "p50": values[ceil(len(values) * 0.50) - 1] if values else None,
        "p95": values[ceil(len(values) * 0.95) - 1] if values else None,
    }


def _metrics(rows: list[dict], *, requests: bool) -> dict:
    statuses = Counter(row["status"] for row in rows)
    errors = Counter(row.get("error_code") for row in rows)
    stats = {
        "count": len(rows),
        "success": statuses["success"],
        "failed": statuses["failed"],
        "cancelled": statuses["cancelled"],
        "error_rate": statuses["failed"] / len(rows) if rows else 0,
        "ttft_ms": _distribution(rows, "ttft_ms" if requests else "provider_ttft_ms"),
        "latency_ms": _distribution(rows, "latency_ms"),
        "usage": _sum_usage(rows),
        "unknown_usage_count": sum(r.get("usage") is None for r in rows),
        "upstream_429": errors["upstream_rate_limited"],
    }
    if requests:
        stats["local_429"] = errors["model_rate_limited"] + errors["caller_rate_limited"]
        stats["partial_usage_count"] = sum(r.get("usage_status") == "partial" for r in rows)
        for key in ("retry_count", "fallback_count", "repair_count"):
            stats[key] = sum(r[key] for r in rows)
    return stats


class Ledger:
    def __init__(self, path: str):
        self.path = path
        self._db: aiosqlite.Connection
        # aiosqlite 串行执行单条语句，跨语句的事务仍需避免多个协程交错。
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self.path)
        try:
            await self._db.executescript("""
                PRAGMA foreign_keys = ON;
                CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY,
                    identity TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    data TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS requests_owner ON requests(identity, timestamp);
                CREATE TABLE IF NOT EXISTS attempts (
                    request_id TEXT NOT NULL REFERENCES requests(request_id) ON DELETE CASCADE,
                    attempt_no INTEGER NOT NULL,
                    data TEXT NOT NULL,
                    PRIMARY KEY (request_id, attempt_no)
                );
            """)
        except BaseException:
            await self._db.close()
            raise

    async def close(self) -> None:
        await self._db.close()

    async def record(self, trace: dict, attempts: list[dict]) -> None:
        summary = dict(trace)
        identity = summary.pop("identity")
        request_id = summary["request_id"]
        if any(a["request_id"] != request_id for a in attempts):
            raise ValueError("尝试明细与请求 ID 不匹配")
        details = [(request_id, a["attempt_no"], json.dumps(a, ensure_ascii=False)) for a in attempts]
        async with self._lock:
            try:
                await self._db.execute(
                    "INSERT INTO requests (request_id, identity, timestamp, data) VALUES (?, ?, ?, ?)",
                    (request_id, identity, summary["timestamp"], json.dumps(summary, ensure_ascii=False)),
                )
                await self._db.executemany(
                    "INSERT INTO attempts (request_id, attempt_no, data) VALUES (?, ?, ?)", details
                )
                await self._db.commit()
            except BaseException:
                await self._db.rollback()
                raise

    async def get(self, request_id: str, identity: str) -> dict | None:
        async with self._lock:
            rows = await self._db.execute_fetchall(
                "SELECT data FROM requests WHERE request_id = ? AND identity = ?", (request_id, identity)
            )
            if not rows:
                return None
            attempts = await self._db.execute_fetchall(
                "SELECT data FROM attempts WHERE request_id = ? ORDER BY attempt_no", (request_id,)
            )
        return {**json.loads(rows[0][0]), "attempt_details": [json.loads(a[0]) for a in attempts]}

    async def metrics(self, identity: str) -> dict:
        """分别按请求模型和实际发送端点统计，避免用尝试次数作为请求成功率的分母。"""
        async with self._lock:
            requests = await self._db.execute_fetchall(
                "SELECT data FROM requests WHERE identity = ?", (identity,)
            )
            attempts = await self._db.execute_fetchall(
                """SELECT a.data FROM attempts a JOIN requests r ON a.request_id = r.request_id
                   WHERE r.identity = ?""",
                (identity,),
            )
        # 聚合和排序在工作线程中完成，避免大批历史记录阻塞实时 SSE。
        return await asyncio.to_thread(self._aggregate, requests, attempts)

    @staticmethod
    def _aggregate(requests, attempts) -> dict:
        request_rows = [json.loads(row[0]) for row in requests]
        attempt_rows = [json.loads(row[0]) for row in attempts]
        by_model = defaultdict(list)
        by_endpoint = defaultdict(list)
        for row in request_rows:
            by_model[row.get("requested_model") or "unknown"].append(row)
        for row in attempt_rows:
            by_endpoint[row["model"], row["protocol"]].append(row)
        return {
            "requests": _metrics(request_rows, requests=True),
            "attempts": _metrics(attempt_rows, requests=False),
            "by_requested_model": {key: _metrics(rows, requests=True) for key, rows in by_model.items()},
            "by_endpoint": [
                {"model": model, "protocol": protocol, **_metrics(rows, requests=False)}
                for (model, protocol), rows in by_endpoint.items()
            ],
        }
