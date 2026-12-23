"""Single-attempt DeepSeek client. Retry and routing belong to the executor."""

import json
import math
import time
from collections.abc import AsyncGenerator
from email.utils import parsedate_to_datetime

import httpx

from app.config import Endpoint
from app.models import GatewayError, Generation, ModelEvent

from .base import ModelAdapter
from .codecs import MessagesCodec, ResponsesCodec
from .sse import frames


def _retry_after_ms(header: str | None) -> int | None:
    if not header:
        return None
    try:
        if header.isdecimal() and len(header) <= 12:
            return int(header) * 1000
        delta = parsedate_to_datetime(header).timestamp() - time.time()
        return max(0, math.ceil(delta * 1000))
    except (ValueError, OverflowError, TypeError, OSError):
        return None


def _failure(status: int, retry_after: str | None = None) -> GatewayError:
    # The upstream body can contain credentials or user input. Never expose it.
    if status in {401, 403}:
        return GatewayError("upstream_auth_failed", "上游认证或权限校验失败")
    if status == 429:
        return GatewayError(
            "upstream_rate_limited",
            "上游限流",
            429,
            retryable=True,
            retry_after_ms=_retry_after_ms(retry_after),
        )
    if status in {408, 504}:
        return GatewayError("upstream_timeout", "上游响应超时", 504, retryable=True)
    if status in {500, 502, 503, 529}:
        return GatewayError(
            "upstream_unavailable",
            "上游服务暂不可用",
            503,
            retryable=True,
            retry_after_ms=_retry_after_ms(retry_after),
        )
    return GatewayError("upstream_request_rejected", "请求被上游拒绝")


def _stream_failure(error: dict) -> GatewayError:
    # Errors arriving inside a 200 SSE response need the same classification as HTTP failures.
    code = error.get("code") or error.get("type")
    if code in {"content_filter", "content_policy_violation", "refusal"}:
        return GatewayError("content_refused", "上游拒绝生成该内容", 422)
    status = {
        "authentication_error": 401,
        "permission_error": 403,
        "rate_limit_error": 429,
        "rate_limit_exceeded": 429,
        "overloaded_error": 503,
        "server_error": 503,
        "api_error": 500,
        "timeout": 504,
        "request_timeout": 504,
    }.get(code)
    if status:
        return _failure(status)
    return GatewayError("upstream_failed", "上游生成失败")


class DeepSeekAdapter(ModelAdapter):
    def __init__(self, endpoint: Endpoint, api_key: str, client: httpx.AsyncClient):
        self.endpoint = endpoint
        self._api_key = api_key
        self.client = client
        self._codec = {"responses": ResponsesCodec, "messages": MessagesCodec}[endpoint.protocol]

    @property
    def capabilities(self) -> frozenset[str]:
        allowed = {"text"}
        if self.endpoint.stream:
            allowed.add("stream")
        if self.endpoint.protocol == "responses":
            allowed.update(self.endpoint.native_formats & {"json_object", "json_schema"})
        return frozenset(allowed)

    async def healthcheck(self) -> bool:
        return bool(self._api_key) and not self.client.is_closed

    def _request(self, request: Generation) -> tuple[str, dict, dict]:
        fmt = request.response_format
        native = fmt.type != "text" and fmt.type in self.capabilities
        system = request.system
        if fmt.type != "text":
            if fmt.require_native and not native:
                raise GatewayError("capability_unsupported", "当前模型不支持所需的原生输出约束", 422)
            system += "\n只返回一个合法的 JSON 对象，不要使用 Markdown 围栏或附加解释。"
            if not native and request.schema:
                system += "\n严格遵守以下 JSON Schema：\n" + json.dumps(request.schema, ensure_ascii=False)

        body = self._codec.encode(request, system.strip(), native)
        body.update(model=self.endpoint.model, stream=True)
        headers = {"Accept": "text/event-stream"}
        if self.endpoint.protocol == "responses":
            path = "/responses"
            headers["Authorization"] = f"Bearer {self._api_key}"
            body["reasoning"] = {"effort": "none"}
        else:
            path = "/anthropic/v1/messages"
            headers.update({"x-api-key": self._api_key, "anthropic-version": "2023-06-01"})
            body["thinking"] = {"type": "disabled"}
        return f"{self.endpoint.base_url}{path}", headers, body

    async def stream(self, request: Generation) -> AsyncGenerator[ModelEvent, None]:
        url, headers, body = self._request(request)
        codec = self._codec()
        try:
            async with self.client.stream(
                "POST", url, json=body, headers=headers, follow_redirects=False
            ) as response:
                codec.request_id = response.headers.get("x-request-id") or response.headers.get("request-id")
                if not response.is_success:
                    raise _failure(response.status_code, response.headers.get("retry-after"))
                async for frame in frames(response):
                    event = codec.decode(frame)
                    if codec.error is not None:
                        raise _stream_failure(codec.error)
                    if frame.get("error") or frame.get("type") == "error":
                        # DeepSeek Messages can time out before generation with an unnamed data frame.
                        if (
                            isinstance(codec, MessagesCodec)
                            and not frame.get("type")
                            and set(frame["error"]) == {"message"}
                        ):
                            raise _failure(504)
                        raise _stream_failure(frame.get("error") or frame)
                    if event is not None:
                        yield event
                        if event.kind == "completed":
                            return
                raise GatewayError("stream_interrupted", "上游流缺少完成事件", retryable=True)
        except httpx.TimeoutException:
            error = _failure(504)
        except (httpx.ReadError, httpx.RemoteProtocolError):
            error = GatewayError("stream_interrupted", "上游传输中断", retryable=True)
        except httpx.HTTPError:
            error = _failure(503)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            error = GatewayError("upstream_protocol_error", "上游事件格式无效")
        except GatewayError as exc:
            error = exc
        error.provider_request_id = codec.request_id
        error.provider_model = codec.model
        error.finish_reason = codec.reason
        error.usage = codec.usage
        raise error from None
