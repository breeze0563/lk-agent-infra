"""A request owns one trace. Only metadata from trusted fields enters the ledger."""

import json
import logging
import time
from datetime import UTC, datetime
from uuid import uuid4

from .config import Settings
from .ledger import Ledger, summarize
from .models import GatewayError, LLMRequest

logger = logging.getLogger("uvicorn.error.gateway")


def log(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, ensure_ascii=False))


def elapsed(start: float) -> float:
    return round((time.monotonic() - start) * 1000, 3)


class Trace:
    def __init__(self, settings: Settings, identity: str):
        self.started = time.monotonic()
        self.request_id = "req_" + uuid4().hex
        self.call_id = "call_" + uuid4().hex
        self.attempts: list[dict] = []
        self.data = dict(
            request_id=self.request_id,
            trace_id=uuid4().hex,
            identity=identity,
            timestamp=datetime.now(UTC).isoformat(),
            config_version=settings.version,
            requested_model=None,
            actual_model=None,
            run_id=None,
            step_id=None,
            prompt_name=None,
            prompt_version=None,
            prompt_hash=None,
            schema_ref=None,
            decisions=[],
            retry_count=0,
            fallback_count=0,
            repair_count=0,
            backoff_ms=0,
            generation_attempts=0,
            ttft_ms=None,
            generation_ms=None,
            finish_reason=None,
            partial_output=False,
            stream=False,
        )
        self.finished = False

    def bind(self, request: LLMRequest, settings: Settings) -> None:
        self.data.update(
            trace_id=request.trace_id or self.data["trace_id"],
            run_id=request.run_id,
            step_id=request.step_id,
            stream=request.stream,
            requested_model=request.model if request.model in settings.endpoints else "unknown",
        )

    def decision(self, name: str, reason: str) -> None:
        self.data["decisions"].append(dict(model=name, reason=reason))
        log("route", request_id=self.request_id, model=name, reason=reason)

    async def finish(self, ledger: Ledger, error: GatewayError | None = None) -> dict:
        if self.finished:
            raise RuntimeError("request already finalized")
        self.finished = True
        status = "success" if not error else ("cancelled" if error.code == "cancelled" else "failed")
        self.data.update(
            status=status,
            latency_ms=elapsed(self.started),
            attempts=len(self.attempts),
            error_code=error.code if error else None,
            **summarize(self.attempts),
        )
        log(
            "request_finished",
            request_id=self.request_id,
            status=status,
            model=self.data["actual_model"],
            attempts=len(self.attempts),
            error_code=self.data["error_code"],
            latency_ms=self.data["latency_ms"],
        )
        try:
            await ledger.record(self.data, self.attempts)
        except Exception:
            logger.error("trace_write_failed request_id=%s", self.request_id)
        public = (
            "request_id",
            "requested_model",
            "actual_model",
            "attempts",
            "generation_attempts",
            "finish_reason",
            "usage",
            "usage_status",
            "final_usage",
            "ttft_ms",
            "latency_ms",
            "retry_count",
            "repair_count",
            "fallback_count",
            "estimated_total_cost",
            "known_cost",
            "cost_status",
            "currency",
        )
        return {key: self.data[key] for key in public}
