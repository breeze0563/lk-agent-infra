"""FastAPI boundary. Commit HTTP headers only when the first text delta is ready."""

import asyncio
import hashlib
import json
import logging
import math
import os
import secrets
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.security import HTTPBearer
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from .adapters import build_adapter
from .config import Settings
from .executor import Executor
from .ledger import Ledger
from .models import GatewayError, LLMRequest
from .prompts import PromptRegistry
from .routing import Router
from .trace import Trace, log

logger = logging.getLogger("uvicorn.error.gateway")


def secret(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value or not value.isascii() or not value.isprintable():
        raise ValueError(f"请设置有效的环境变量 {name}")
    return value


def error_response(error: GatewayError, body: dict) -> JSONResponse:
    headers = {"X-Request-ID": body["request_id"]}
    if error.retry_after_ms is not None:
        headers["Retry-After"] = str(max(1, math.ceil(error.retry_after_ms / 1000)))
    if error.status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse({**body, "error": error.public()}, status_code=error.status, headers=headers)


class Ingress:
    """Authenticate before reading potentially large bodies. Bound even chunked uploads."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            await self.app(scope, receive, send)
            return
        state = scope["app"].state
        auth = Headers(scope=scope).get("authorization", "")
        scheme, _, credential = auth.partition(" ")
        authorized = scheme.lower() == "bearer" and secrets.compare_digest(
            credential.encode(), state.authorization
        )
        identity = state.identity if authorized else "anonymous"
        scope.setdefault("state", {})["identity"] = identity
        trace = Trace(state.settings, identity)
        scope["state"]["trace"] = trace
        if not authorized:
            log("authentication_failed", request_id=trace.request_id)
            error = GatewayError("authentication_failed", "网关密钥无效", 401)
            response = error_response(error, {"request_id": trace.request_id})
            await response(scope, receive, send)
            return
        size = 0

        async def bounded_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > state.settings.policy.max_body_bytes:
                raise HTTPException(413)
            return message

        await self.app(scope, bounded_receive, send)


class GenerationResponse(Response):
    """One ASGI response for JSON or SSE, with disconnect monitoring during prefetch too."""

    def __init__(self, request: Request, payload: LLMRequest):
        super().__init__()
        self.state = request.app.state
        self.trace = request.state.trace
        self.payload = payload
        self.seq = 0
        self.started = False

    async def _sse(self, event: str, body: dict, *, final: bool = False) -> None:
        self.seq += 1
        data = {"type": event, "seq": self.seq, "request_id": self.trace.request_id, **body}
        frame = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, allow_nan=False)}\n\n"
        async with asyncio.timeout(self.state.settings.policy.write_timeout_ms / 1000):
            if not self.started:
                self.started = True
                await self.send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"text/event-stream; charset=utf-8"),
                            (b"cache-control", b"no-cache, no-transform"),
                            (b"x-accel-buffering", b"no"),
                            (b"x-request-id", self.trace.request_id.encode()),
                        ],
                    }
                )
            await self.send({"type": "http.response.body", "body": frame.encode(), "more_body": not final})

    async def _emit(self, text: str) -> None:
        try:
            await self._sse("content.delta", {"delta": text})
        except TimeoutError as exc:
            raise OSError("downstream write timeout") from exc

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        self.send = send
        executor = Executor(
            self.state.settings, self.state.prompts, self.state.router, self.trace, self._emit
        )
        task = asyncio.create_task(executor.execute(self.payload))

        async def watch_disconnect() -> None:
            while True:
                if (await receive())["type"] == "http.disconnect":
                    task.cancel()
                    return

        watcher = asyncio.create_task(watch_disconnect())
        result = {}
        error = None
        try:
            result = await task
        except GatewayError as exc:
            error = exc
        except (asyncio.CancelledError, OSError):
            error = GatewayError("cancelled", "客户端已中断", 499)
        except Exception:
            logger.error("internal_error request_id=%s", self.trace.request_id)
            error = GatewayError("internal_error", "网关内部错误", 500)
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

        self.trace.data["partial_output"] = self.started and error is not None
        summary = await self.trace.finish(self.state.ledger, error)
        if error and error.code == "cancelled":
            return
        try:
            if self.started:
                if error:
                    summary["error"] = error.public(partial=True)
                await self._sse("response.failed" if error else "response.completed", summary, final=True)
                return
            response = (
                error_response(error, summary)
                if error
                else JSONResponse({**summary, **result}, headers={"X-Request-ID": self.trace.request_id})
            )
            async with asyncio.timeout(self.state.settings.policy.write_timeout_ms / 1000):
                await response(scope, receive, send)
        except (TimeoutError, OSError):
            # The generation is already final. Never replay it after a delivery failure.
            log("delivery_failed", request_id=self.trace.request_id)


def create_app(
    settings: Settings | None = None, *, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = app.state
        default = Path(__file__).resolve().parents[1] / "gateway.yaml"
        config = settings or Settings.load(Path(os.getenv("GATEWAY_CONFIG", default)))
        state.settings = config
        key = secret("GATEWAY_API_KEY")
        state.authorization = key.encode()
        state.identity = hashlib.sha256(key.encode()).hexdigest()
        state.prompts = PromptRegistry(config.prompt_registry)
        timeout = httpx.Timeout(None, connect=config.policy.connect_timeout_ms / 1000)
        async with httpx.AsyncClient(transport=transport, timeout=timeout, trust_env=False) as client:
            adapters = {
                name: build_adapter(endpoint, secret(endpoint.api_key_env), client)
                for name, endpoint in config.endpoints.items()
            }
            state.router = Router(config, adapters)
            state.ledger = Ledger(config.database)
            await state.ledger.initialize()
            try:
                yield
            finally:
                await state.ledger.close()

    app = FastAPI(title="lk-llm-gateway", version="0.1.0", lifespan=lifespan)
    app.add_middleware(Ingress)
    # Ingress checks the credential before body parsing. Advertise it in OpenAPI too.
    api = APIRouter(prefix="/v1", dependencies=[Depends(HTTPBearer(auto_error=False))])

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(HTTPException)
    async def invalid(request: Request, exc: Exception):
        status = exc.status_code if isinstance(exc, HTTPException) else 422
        error = GatewayError(
            "invalid_request", "请求体过大" if status == 413 else "请检查路径、请求格式和字段约束", status
        )
        if not hasattr(request.state, "trace"):
            return JSONResponse({"error": error.public()}, status_code=status)
        trace = request.state.trace
        summary = await trace.finish(app.state.ledger, error)
        return error_response(error, summary)

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @api.get("/models")
    async def models():
        return {
            "data": [
                {
                    "model": route.name,
                    "capabilities": sorted(route.adapter.capabilities),
                    "ready": await route.adapter.healthcheck(),
                    "fallbacks": route.endpoint.fallbacks,
                }
                for route in app.state.router.routes.values()
            ]
        }

    @api.post("/llm", responses={200: {"content": {"text/event-stream": {}}}})
    async def call(request: Request, payload: LLMRequest) -> Response:
        return GenerationResponse(request, payload)

    @api.get("/traces/{request_id}")
    async def trace_detail(request_id: str, request: Request):
        data = await app.state.ledger.get(request_id, request.state.identity)
        if data is None:
            return error_response(
                GatewayError("trace_not_found", "请求记录不存在", 404),
                {"request_id": request.state.trace.request_id},
            )
        return data

    @api.get("/metrics")
    async def metrics(request: Request):
        summary = await app.state.ledger.metrics(request.state.identity)
        summary["in_flight"] = {key: quota.in_flight for key, quota in app.state.router.quotas.items()}
        return summary

    app.include_router(api)
    return app


app = create_app()
