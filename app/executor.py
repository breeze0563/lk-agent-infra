"""One executor per external request, including all attempts and at most one repair."""

import asyncio
import json
import math
import random
import time
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from decimal import Decimal
from uuid import uuid4

from .config import Settings
from .ledger import price_attempt
from .models import GatewayError, Generation, LLMRequest
from .prompts import PromptRegistry
from .routing import Route, Router
from .trace import Trace, elapsed, log

TRANSIENT = {"upstream_unavailable", "upstream_timeout", "stream_interrupted"}
RECOVERABLE = TRANSIENT | {"upstream_rate_limited"}
SKIPPABLE = {"no_healthy_route", "model_rate_limited", "capability_unsupported"}


def _deadline_error() -> GatewayError:
    return GatewayError("deadline_exceeded", "请求总时限已到", 504, retryable=True)


def _input_reserve(generation: Generation) -> int:
    # A conservative UTF-8 byte estimate plus per-message framing. Never use this for billing.
    data = [generation.system, *(m.content for m in generation.messages)]
    if generation.schema:
        data.append(json.dumps(generation.schema, ensure_ascii=False))
    return sum(len(x.encode()) for x in data) + 16 * len(data) + 256


class Executor:
    def __init__(
        self,
        settings: Settings,
        prompts: PromptRegistry,
        router: Router,
        trace: Trace,
        emit: Callable[[str], Awaitable[None]],
    ):
        self.settings = settings
        self.policy = settings.policy
        self.prompts = prompts
        self.router = router
        self.trace = trace
        self.data = trace.data
        self.emit = emit
        self.admitted: set[str] = set()
        self.committed = False
        self.invalid_text = ""
        self.reserved_tokens = 0
        self.reserved_cost = Decimal(0)

    async def execute(self, request: LLMRequest) -> dict:
        self.trace.bind(request, self.settings)
        limit = min(request.timeout_ms or self.policy.timeout_ms, self.policy.timeout_ms)
        self.deadline = self.trace.started + limit / 1000
        self.data["timeout_ms"] = limit
        try:
            async with asyncio.timeout(max(0, self.remaining())):
                return await self._generate(request)
        except TimeoutError:
            if self.trace.attempts and self.trace.attempts[-1]["status"] == "cancelled":
                self.trace.attempts[-1].update(status="failed", error_code="deadline_exceeded")
            raise _deadline_error() from None

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    async def _generate(self, request: LLMRequest) -> dict:
        output = request.max_output_tokens or self.policy.default_output_tokens
        if output > self.policy.max_output_tokens:
            raise GatewayError("invalid_request", "输出预算超过服务上限", 422)
        prepared = self.prompts.prepare(request, output)
        gen = prepared.generation
        self.data.update(
            prompt_name=prepared.prompt_name,
            prompt_version=prepared.prompt_version,
            prompt_hash=prepared.prompt_hash,
            schema_ref=gen.response_format.schema_ref,
            response_format=gen.response_format.type,
        )
        routes = self.router.candidates(request, gen, self.data["decisions"])
        self.router.check_caller(self.data["identity"])
        cap = self.policy.max_generation_attempts
        per_route = self.policy.max_attempts_per_route if len(routes) > 1 else cap
        failures: list[tuple[float, GatewayError]] = []
        for route in routes:
            for index in range(per_route):
                if self.data["generation_attempts"] >= cap:
                    break
                sent_before = len(self.trace.attempts)
                try:
                    return await self._attempt(route, gen)
                except GatewayError as error:
                    if self.committed:
                        self.data["partial_output"] = True
                        raise
                    if error.code == "output_invalid" and self.policy.max_repairs:
                        repaired = self.prompts.repair(gen, self.invalid_text, error)
                        return await self._attempt(route, repaired, repair=True)
                    sent = len(self.trace.attempts) > sent_before
                    if not sent:
                        if error.code not in SKIPPABLE | {"upstream_rate_limited"}:
                            raise
                        self.trace.decision(route.name, error.code)
                    elif not error.retryable or error.code not in RECOVERABLE:
                        raise
                    if (
                        sent
                        and index + 1 < per_route
                        and self.data["generation_attempts"] < cap
                        and await self._backoff(index, error)
                    ):
                        continue
                    # Earlier attempts may have advertised an obsolete Retry-After.
                    failures.append((self.router.clock(), error))
                    break

        if self.remaining() <= 0:
            raise _deadline_error()
        # For several exhausted model buckets, tell the caller when the first can reopen.
        if all(e.status == 429 for _, e in failures):
            now = self.router.clock()
            for failed_at, error in failures:
                if error.retry_after_ms is not None:
                    error.retry_after_ms = max(0, math.ceil(error.retry_after_ms - (now - failed_at) * 1000))
            _, earliest = min(
                failures,
                key=lambda pair: (
                    pair[1].retry_after_ms if pair[1].retry_after_ms is not None else float("inf")
                ),
            )
            raise earliest
        raise failures[-1][1]

    async def _backoff(self, index: int, error: GatewayError) -> bool:
        cap = min(self.policy.max_delay_ms, self.policy.base_delay_ms * 2**index)
        delay_ms = max(random.uniform(0, cap), error.retry_after_ms or 0)
        if delay_ms >= self.remaining() * 1000:
            return False
        log("backoff", request_id=self.trace.request_id, delay_ms=delay_ms, reason=error.code)
        started = time.monotonic()
        await asyncio.sleep(delay_ms / 1000)
        self.data["backoff_ms"] += elapsed(started)
        return True

    def _budget(self, route: Route, gen: Generation) -> tuple[int, Decimal]:
        if self.remaining() <= 0:
            raise _deadline_error()
        inputs = _input_reserve(gen)
        tokens = inputs + gen.max_output_tokens
        if tokens > route.endpoint.max_context_tokens:
            raise GatewayError("capability_unsupported", "输入和预留输出超过模型上下文", 422)
        price = route.endpoint.price
        cost = Decimal(0)
        if price:
            cost = (
                inputs * max(price.input_per_million, price.cached_input_per_million)
                + gen.max_output_tokens * price.output_per_million
            ) / 1_000_000
        if (
            self.policy.max_total_tokens
            and self.reserved_tokens + tokens > self.policy.max_total_tokens
            or self.policy.max_cost
            and self.reserved_cost + cost > self.policy.max_cost
        ):
            raise GatewayError("budget_exceeded", "本次请求剩余 Token 或费用预算不足", 422)
        return tokens, cost

    def _begin(self, route: Route, gen: Generation, repair: bool) -> dict:
        previous = self.data["actual_model"]
        if repair:
            self.data["repair_count"] += 1
            action = "repair"
        else:
            self.data["generation_attempts"] += 1
            action = "initial"
            if previous:
                action = "retry" if previous == route.name else "fallback"
                self.data[f"{action}_count"] += 1
        self.data.update(actual_model=route.name, ttft_ms=None, generation_ms=None, finish_reason=None)
        fmt = gen.response_format.type
        mode = fmt if fmt in route.adapter.capabilities else "prompt_only"
        row = dict(
            request_id=self.trace.request_id,
            attempt_no=len(self.trace.attempts) + 1,
            call_id="call_" + uuid4().hex if repair else self.trace.call_id,
            parent_call_id=self.trace.call_id if repair else None,
            action=action,
            model=route.name,
            protocol=route.endpoint.protocol,
            provider=route.endpoint.provider,
            upstream_model=route.endpoint.model,
            generation_mode=mode,
            provider_ttft_ms=None,
            status="failed",
            error_code=None,
        )
        self.trace.attempts.append(row)
        log(
            "attempt",
            request_id=self.trace.request_id,
            model=route.name,
            action=action,
            attempt=row["attempt_no"],
        )
        return row

    async def _attempt(self, route: Route, gen: Generation, repair: bool = False) -> dict:
        tokens, cost = self._budget(route, gen)
        epoch = route.acquire(self.router.clock(), self.admitted)
        started = time.monotonic()
        row = self._begin(route, gen, repair)
        healthy, terminal = None, None
        try:
            text, terminal = await self._consume(route, gen, row, started)
            healthy = True
            self.data["finish_reason"] = terminal.finish_reason
            if gen.response_format.type == "text":
                result = {} if self.data["stream"] else {"content": text}
            else:
                self.invalid_text = text
                result = {"parsed": self.prompts.validate_output(gen, text)}
            row["status"] = "success"
            return result
        except GatewayError as error:
            terminal = terminal or error
            row["error_code"] = error.code
            if error.code in TRANSIENT:
                healthy = False
            if error.code == "upstream_rate_limited" and error.retry_after_ms:
                quota = route.quota
                quota.cooldown_until = max(
                    quota.cooldown_until, self.router.clock() + error.retry_after_ms / 1000
                )
            raise
        except (asyncio.CancelledError, OSError):
            row.update(status="cancelled", error_code="cancelled")
            raise
        finally:
            route.quota.in_flight -= 1
            route.circuit.finish(epoch, healthy, self.router.clock(), self.policy)
            usage = terminal.usage if terminal else None
            row.update(
                latency_ms=elapsed(started),
                usage=usage.model_dump() if usage else None,
                provider_request_id=terminal.provider_request_id if terminal else None,
                provider_model=terminal.provider_model if terminal else None,
                finish_reason=terminal.finish_reason if terminal else None,
                **price_attempt(usage, route.endpoint.price),
            )
            self.data["finish_reason"] = row["finish_reason"]
            self.reserved_tokens += usage.total_tokens if usage else tokens
            self.reserved_cost += (
                Decimal(str(row["estimated_cost"])) if row["estimated_cost"] is not None else cost
            )

    async def _consume(self, route: Route, gen: Generation, row: dict, started: float):
        first = None
        chunks = []
        has_text = False
        async with aclosing(route.adapter.stream(gen)) as events:
            while True:
                timeout = self.policy.first_token_timeout_ms if first is None else self.policy.idle_timeout_ms
                try:
                    async with asyncio.timeout(timeout / 1000):
                        event = await anext(events)
                except TimeoutError:
                    raise GatewayError("upstream_timeout", "等待上游正文超时", 504, retryable=True) from None
                except StopAsyncIteration:
                    raise GatewayError("stream_interrupted", "上游流缺少终态", retryable=True) from None
                if event.kind == "completed":
                    if not has_text and gen.response_format.type == "text":
                        raise GatewayError(
                            "empty_output",
                            "模型没有返回正文",
                            usage=event.usage,
                            provider_request_id=event.provider_request_id,
                            provider_model=event.provider_model,
                            finish_reason=event.finish_reason,
                        )
                    return "".join(chunks), event
                has_text |= bool(event.text.strip())
                if not self.data["stream"]:
                    chunks.append(event.text)
                if first is None:
                    first = time.monotonic()
                    row["provider_ttft_ms"] = elapsed(started)
                    self.data["ttft_ms"] = elapsed(self.trace.started)
                self.data["generation_ms"] = elapsed(first)
                if self.data["stream"]:
                    self.committed = True
                    await self.emit(event.text)
