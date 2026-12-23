"""In-process routing and admission. State transitions never await on the event loop."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from .adapters import ModelAdapter
from .config import Endpoint, Policy, Settings
from .models import GatewayError, Generation, LLMRequest


class Bucket:
    def __init__(self, rpm: int, burst: int):
        self.rate = rpm / 60
        self.capacity = burst
        self.tokens = float(burst)
        self.updated = 0.0

    def take(self, now: float, code: str) -> None:
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens < 1:
            wait = math.ceil((1 - self.tokens) / self.rate * 1000)
            raise GatewayError(code, "请求超过速率限制", 429, retryable=True, retry_after_ms=wait)
        self.tokens -= 1


@dataclass
class Quota:
    bucket: Bucket
    in_flight: int = 0
    cooldown_until: float = 0


@dataclass
class Circuit:
    failures: int = 0
    opens_until: float = 0
    probing: bool = False
    epoch: int = 0

    def check(self, now: float) -> None:
        if self.probing or self.opens_until > now:
            raise GatewayError("no_healthy_route", "模型端点处于熔断状态", 503, retryable=True)

    def begin(self) -> int:
        self.probing = bool(self.opens_until)
        return self.epoch

    def finish(self, epoch: int, result: bool | None, now: float, policy: Policy) -> None:
        # Ignore late results from concurrent calls made before the circuit opened.
        if epoch != self.epoch:
            return
        probe, self.probing = self.probing, False
        if result is True:
            self.failures = 0
            self.opens_until = 0
        elif result is False:
            self.failures += 1
            if probe or self.failures >= policy.failure_threshold:
                self.opens_until = now + policy.cooldown_ms / 1000
                self.epoch += 1


@dataclass(frozen=True)
class Route:
    name: str
    endpoint: Endpoint
    adapter: ModelAdapter
    circuit: Circuit
    quota: Quota

    def acquire(self, now: float, admitted: set[str]) -> int:
        self.circuit.check(now)
        if self.quota.cooldown_until > now:
            raise GatewayError(
                "upstream_rate_limited",
                "上游额度冷却中",
                429,
                retryable=True,
                retry_after_ms=math.ceil(1000 * (self.quota.cooldown_until - now)),
            )
        if self.quota.in_flight >= self.endpoint.limit.concurrency:
            raise GatewayError(
                "model_rate_limited", "当前模型并发已满", 429, retryable=True, retry_after_ms=1000
            )
        group = self.endpoint.group
        if group not in admitted:
            self.quota.bucket.take(now, "model_rate_limited")
            admitted.add(group)
        self.quota.in_flight += 1
        return self.circuit.begin()


class Router:
    def __init__(
        self, config: Settings, adapters: dict[str, ModelAdapter], clock: Callable[[], float] = time.monotonic
    ):
        self.clock = clock
        self.routes: dict[str, Route] = {}
        self.quotas: dict[str, Quota] = {}
        self.caller_buckets: dict[str, Bucket] = {}
        self.caller_rpm = config.policy.caller_rpm
        for name, endpoint in config.endpoints.items():
            limits = endpoint.limit
            quota = self.quotas.setdefault(endpoint.group, Quota(Bucket(limits.rpm, limits.burst)))
            self.routes[name] = Route(name, endpoint, adapters[name], Circuit(), quota)

    def check_caller(self, identity: str) -> None:
        if self.caller_rpm:
            self.caller_buckets.setdefault(identity, Bucket(self.caller_rpm, self.caller_rpm)).take(
                self.clock(), "caller_rate_limited"
            )

    def candidates(self, request: LLMRequest, generation: Generation, decisions: list[dict]) -> list[Route]:
        primary = self.routes.get(request.model)
        if primary is None:
            raise GatewayError("unknown_model", "模型不在允许列表内", 400)
        fmt = generation.response_format
        native_required = fmt.require_native or fmt.type in primary.adapter.capabilities
        names = [primary.name]
        if request.allow_fallback:
            names.extend(primary.endpoint.fallbacks)
        routes = []
        for name in names:
            route = self.routes[name]
            caps = route.adapter.capabilities
            if request.stream and "stream" not in caps:
                reason = "stream_unsupported"
            elif native_required and fmt.type not in caps:
                reason = "native_format_required"
            elif generation.max_output_tokens > route.endpoint.max_output_tokens:
                reason = "output_limit_exceeded"
            else:
                routes.append(route)
                reason = "candidate"
            decisions.append({"model": name, "reason": reason})
        if not routes:
            raise GatewayError("capability_unsupported", "没有端点满足请求的输出约束或预算", 422)
        return routes
