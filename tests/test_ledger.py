import asyncio
import json
import sqlite3

import pytest

from app.config import Price
from app.ledger import Ledger, price_attempt, summarize
from app.models import Usage


def price(model: str) -> Price:
    return Price(
        version="fixture",
        currency="CNY",
        period="peak",
        input_per_million=9 if model == "pro" else 2,
        cached_input_per_million="0.30" if model == "pro" else "0.04",
        output_per_million=27 if model == "pro" else 8,
    )


def attempt(request_id, number, model, usage=None, error=None):
    return {
        "request_id": request_id,
        "attempt_no": number,
        "model": model,
        "protocol": "responses" if model == "pro" else "messages",
        "status": "failed" if error else "success",
        "error_code": error,
        "latency_ms": 10,
        "usage": usage.model_dump() if usage else None,
        **price_attempt(usage, price(model)),
    }


def trace(request_id, identity, attempts, **updates):
    return {
        "request_id": request_id,
        "identity": identity,
        "requested_model": "pro",
        "actual_model": attempts[-1]["model"] if attempts else None,
        "timestamp": "2026-01-01T00:00:00Z",
        "attempts": len(attempts),
        "retry_count": 0,
        "fallback_count": 0,
        "repair_count": 0,
        "status": "success",
        "error_code": None,
        "latency_ms": 50,
        "ttft_ms": None,
        **summarize(attempts),
        **updates,
    }


def test_input_cache_and_reasoning_are_subsets():
    usage = Usage(input_tokens=100, output_tokens=20, cached_input_tokens=30, reasoning_tokens=8)
    row = attempt("r", 1, "pro", usage)
    assert row["estimated_cost"] == pytest.approx((70 * 9 + 30 * 0.30 + 20 * 27) / 1_000_000)
    assert row["pricing_version"] == "fixture"
    assert summarize([row])["usage"]["total_tokens"] == 120
    assert summarize([row])["usage"]["reasoning_tokens"] == 8


def test_price_each_attempt_before_summing():
    primary = Usage(input_tokens=1000, cached_input_tokens=0, output_tokens=100)
    backup = Usage(input_tokens=1000, cached_input_tokens=0, output_tokens=200)
    a = attempt("r", 1, "pro", primary, "upstream_unavailable")
    b = attempt("r", 2, "flash", backup)
    assert a["estimated_cost"] == 0.0117
    assert b["estimated_cost"] == 0.0036
    result = summarize([a, b])
    assert result["usage"]["total_tokens"] == 2300
    assert result["final_usage"]["total_tokens"] == 1200
    assert result["estimated_total_cost"] == result["known_cost"] == 0.0153
    assert result["usage_status"] == result["cost_status"] == "complete"
    assert result["currency"] == "CNY"
    json.dumps(result, allow_nan=False)

    no_usage = attempt("r", 1, "pro", error="stream_interrupted")
    partial = summarize([no_usage, b])
    assert partial["estimated_total_cost"] is None
    assert partial["known_cost"] == 0.0036
    assert partial["usage_status"] == partial["cost_status"] == "partial"
    assert partial["usage"]["total_tokens"] == 1200
    assert summarize([b])["estimated_total_cost"] == 0.0036


def test_unsent_unknown_prices_and_unknown_usage():
    unsent = summarize([])
    assert unsent["estimated_total_cost"] == 0
    assert unsent["usage"]["total_tokens"] == 0
    assert unsent["final_usage"] is None
    mystery = summarize([attempt("r", 1, "pro", error="upstream_timeout")])
    assert mystery["cost_status"] == mystery["usage_status"] == "unknown"
    assert mystery["known_cost"] is mystery["usage"] is None
    usage = Usage(input_tokens=100, output_tokens=2)
    assert price_attempt(usage, price("flash"))["estimated_cost"] is None
    missing_price = {**attempt("r", 1, "pro", usage), **price_attempt(usage, None)}
    result = summarize([missing_price])
    assert result["cost_status"] == "unknown"
    assert result["usage_status"] == "complete"
    assert result["estimated_total_cost"] is None


def test_repairs_are_charged_and_invalid_cache_stats_never_reduce_cost_below_zero():
    usage = Usage(input_tokens=100, cached_input_tokens=30, output_tokens=20)
    failed = attempt("r", 1, "pro", usage, "output_invalid")
    repair = attempt("r", 2, "pro", usage)
    result = summarize([failed, repair])
    assert result["estimated_total_cost"] == 2 * failed["estimated_cost"]
    assert result["usage"]["total_tokens"] == 240
    assert result["final_usage"]["total_tokens"] == 120
    assert summarize([failed])["final_usage"] is None
    inconsistent = Usage(input_tokens=100, cached_input_tokens=1_000, output_tokens=20)
    assert price_attempt(inconsistent, price("pro"))["estimated_cost"] is None


async def test_ledger_reopen_and_metrics_isolated_by_identity(tmp_path):
    path = str(tmp_path / "nested" / "ledger.db")
    ledger = Ledger(path)
    await ledger.initialize()
    usage = Usage(input_tokens=100, output_tokens=20, cached_input_tokens=30)
    attempts = [
        attempt("r", 1, "pro", error="upstream_rate_limited"),
        attempt("r", 2, "pro", error="upstream_rate_limited"),
        attempt("r", 3, "flash", usage),
    ]
    try:
        await asyncio.gather(
            ledger.record(trace("r", "A", attempts, retry_count=1, fallback_count=1, ttft_ms=0), attempts),
            ledger.record(trace("limited", "A", [], status="failed", error_code="model_rate_limited"), []),
            ledger.record(trace("cancel", "A", [], status="cancelled", latency_ms=70), []),
            ledger.record(trace("other", "B", [], latency_ms=900), []),
        )
    finally:
        await ledger.close()

    ledger = Ledger(path)
    await ledger.initialize()
    try:
        assert await ledger.get("r", "B") is None
        data = await ledger.get("r", "A")
        assert "identity" not in data
        assert data["attempt_details"] == attempts
        metrics = await ledger.metrics("A")
        requests = metrics["requests"]
        assert requests["count"] == 3
        assert requests["cancelled"] == requests["success"] == requests["failed"] == 1
        assert requests["retry_count"] == requests["fallback_count"] == 1
        assert requests["latency_ms"] == {"samples": 3, "p50": 50, "p95": 70}
        assert requests["ttft_ms"] == {"samples": 1, "p50": 0, "p95": 0}
        assert requests["local_429"] == 1
        assert requests["partial_usage_count"] == 1
        assert requests["upstream_429"] == 0
        assert metrics["attempts"]["upstream_429"] == 2
        assert metrics["attempts"]["usage"]["total_tokens"] == 120
        assert metrics["by_requested_model"] == {"pro": requests}
        assert {r["model"]: r["count"] for r in metrics["by_endpoint"]} == {"pro": 2, "flash": 1}
        assert (await ledger.metrics("C"))["requests"]["count"] == 0
    finally:
        await ledger.close()


async def test_failed_write_rolls_back_both_tables():
    ledger = Ledger(":memory:")
    await ledger.initialize()
    detail = attempt("r", 1, "pro")
    try:
        with pytest.raises(ValueError, match="请求 ID"):
            await ledger.record(trace("different", "A", [detail]), [detail])
        with pytest.raises(sqlite3.IntegrityError):
            await ledger.record(trace("r", "A", [detail, detail]), [detail, detail])
        assert await ledger.get("r", "A") is None
        await ledger.record(trace("r", "A", [detail]), [detail])
        assert len((await ledger.get("r", "A"))["attempt_details"]) == 1
    finally:
        await ledger.close()
