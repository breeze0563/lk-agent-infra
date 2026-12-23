"""Exercise the two wire protocols below the adapter boundary without external credentials."""

import asyncio
import json
from contextlib import aclosing
from dataclasses import replace

import httpx
import pytest

from app.adapters import DeepSeekAdapter, ModelAdapter
from app.config import Endpoint
from app.models import GatewayError, Generation, Message, ResponseFormat

REQUEST = Generation("只回答问题", [Message(role="user", content="问题")], 100, ResponseFormat())


def adapter(client: httpx.AsyncClient, protocol: str) -> ModelAdapter:
    endpoint = Endpoint(
        model="deepseek-v4-pro" if protocol == "responses" else "deepseek-flash",
        protocol=protocol,
        base_url="https://deepseek.test",
        native_formats=frozenset({"json_object", "json_schema"}) if protocol == "responses" else frozenset(),
        stream=True,
    )
    return DeepSeekAdapter(endpoint, "dummy-key", client)


def sse(*events: dict) -> bytes:
    return "".join("data: " + json.dumps(e, ensure_ascii=False) + "\r\n\r\n" for e in events).encode()


class Fragments(httpx.AsyncByteStream):
    def __init__(self, *parts: bytes):
        self.parts = parts
        self.closed = False

    async def __aiter__(self):
        for part in self.parts:
            yield part

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("protocol", ["responses", "messages"])
async def test_protocol_contract_and_usage_normalization(protocol):
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    generation = replace(
        REQUEST,
        response_format=ResponseFormat(type="json_schema", schema_ref="name@v1"),
        schema=schema,
    )
    delta = '{"name":"中文"}'
    if protocol == "responses":
        frames = sse(
            {"type": "response.created", "response": {"id": "provider-id"}},
            {"type": "response.reasoning_text.delta", "delta": "private"},
            {"type": "response.output_text.delta", "delta": ""},
            {"type": "response.output_text.delta", "delta": delta},
            {"type": "response.output_text.done", "text": delta},
            {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "model": "deepseek-v4-pro",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "input_tokens_details": {"cached_tokens": 30},
                        "output_tokens_details": {"reasoning_tokens": 8},
                    },
                },
            },
        )
    else:
        frames = sse(
            {
                "type": "message_start",
                "message": {
                    "id": "provider-id",
                    "model": "deepseek-flash",
                    "usage": {"input_tokens": 68, "output_tokens": 0},
                },
            },
            {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "private"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": delta}},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {
                    "input_tokens": 68,
                    "cache_read_input_tokens": 30,
                    "cache_creation_input_tokens": 2,
                    "output_tokens": 20,
                },
            },
            {"type": "message_stop"},
        )
    boundary = frames.index("中".encode()) + 1
    stream = Fragments(
        b": keep-alive\r\n\r\nevent: ping\r\ndata: {}\r\n\r\n", frames[:boundary], frames[boundary:]
    )
    calls = []

    def send(request):
        calls.append(request)
        return httpx.Response(200, stream=stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
        model = adapter(client, protocol)
        assert await model.healthcheck()
        assert ("json_schema" in model.capabilities) == (protocol == "responses")
        assert not calls
        text, completed = await model.complete(generation)
    assert stream.closed
    assert text == delta and completed.finish_reason == "stop"
    assert completed.provider_request_id == "provider-id"
    assert completed.usage.input_tokens == 100
    assert completed.usage.cached_input_tokens == 30
    assert completed.usage.total_tokens == 120
    (request,) = calls
    body = json.loads(request.content)
    assert request.method == "POST" and body["stream"] is True and body["model"] == completed.provider_model
    messages = [{"role": "user", "content": "问题"}]
    if protocol == "responses":
        assert request.url.path == "/responses"
        assert request.headers["Authorization"] == "Bearer dummy-key" and "x-api-key" not in request.headers
        assert body["input"] == messages and body["max_output_tokens"] == 100
        assert body["instructions"].startswith(REQUEST.system)
        assert body["text"]["format"]["schema"] == schema
        assert body["reasoning"] == {"effort": "none"}
        assert "messages" not in body and completed.usage.reasoning_tokens == 8
    else:
        assert request.url.path == "/anthropic/v1/messages"
        assert request.headers["x-api-key"] == "dummy-key" and "authorization" not in request.headers
        assert body["messages"] == messages and body["max_tokens"] == 100
        assert body["system"].startswith(REQUEST.system) and "name" in body["system"]
        assert not {"input", "response_format", "output_config"} & body.keys()
        assert body["thinking"] == {"type": "disabled"}
        assert completed.usage.cache_creation_input_tokens == 2


async def test_sse_event_and_multiline_data_without_usage():
    raw = (
        b'event: response.output_text.delta\ndata: {\ndata: "delta":"hello"}\n\n'
        b'event: response.completed\ndata: {"response":{"status":"completed"}}\n\n'
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=raw))
    ) as client:
        text, done = await adapter(client, "responses").complete(REQUEST)
    assert text == "hello" and done.usage is None


async def test_json_object_on_responses_and_native_requirement_on_messages():
    generation = replace(REQUEST, response_format=ResponseFormat(type="json_object", require_native=True))
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        events = sse(
            {"type": "response.output_text.delta", "delta": '{"x":"\u2028"}'},
            {"type": "response.completed", "response": {"status": "completed"}},
        )
        # Split before every LF and within multi-byte characters.
        return httpx.Response(200, stream=Fragments(*(bytes([v]) for v in events)))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        text, _ = await adapter(client, "responses").complete(generation)
        with pytest.raises(GatewayError) as exc:
            await adapter(client, "messages").complete(generation)
    assert json.loads(text) == {"x": "\u2028"}
    assert len(calls) == 1 and calls[0]["text"] == {"format": {"type": "json_object"}}
    assert exc.value.code == "capability_unsupported"


@pytest.mark.parametrize(
    ("error", "code"), [(httpx.ConnectError, "upstream_unavailable"), (httpx.ReadTimeout, "upstream_timeout")]
)
async def test_transport_error_is_retryable_and_sanitized(error, code):
    def handler(request):
        raise error("private")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GatewayError) as exc:
            await adapter(client, "responses").complete(REQUEST)
    assert exc.value.retryable and exc.value.code == code and "private" not in str(exc.value)


async def test_refusal_before_eof_is_not_retryable_and_its_usage_is_preserved():
    events = sse(
        {"type": "message_start", "message": {"id": "id1"}},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "refusal"},
            "usage": {"input_tokens": 20, "output_tokens": 1},
        },
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=events))
    ) as client:
        with pytest.raises(GatewayError) as exc:
            await adapter(client, "messages").complete(REQUEST)
    assert exc.value.code == "content_refused" and not exc.value.retryable
    assert exc.value.provider_request_id == "id1" and exc.value.usage.total_tokens == 21


@pytest.mark.parametrize(
    ("status", "code", "retryable"),
    [
        (400, "upstream_request_rejected", False),
        (401, "upstream_auth_failed", False),
        (403, "upstream_auth_failed", False),
        (429, "upstream_rate_limited", True),
        (503, "upstream_unavailable", True),
        (504, "upstream_timeout", True),
    ],
)
async def test_http_error_is_classified_and_never_retried_by_adapter(status, code, retryable):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status, text="private", headers={"Retry-After": "2", "x-request-id": "p1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(GatewayError) as exc:
            await adapter(client, "messages").complete(REQUEST)
    assert len(calls) == 1
    assert exc.value.provider_request_id == "p1"
    assert exc.value.code == code and exc.value.retryable is retryable
    assert "private" not in str(exc.value.public())
    if status == 429:
        assert exc.value.retry_after_ms == 2000


@pytest.mark.parametrize(
    ("protocol", "events", "code", "retryable"),
    [
        ("responses", b": keep-alive\n\n", "stream_interrupted", True),
        ("messages", sse({"type": "ping"}), "stream_interrupted", True),
        ("messages", sse({"error": {"message": "private"}}), "upstream_timeout", True),
        (
            "messages",
            sse({"type": "error", "error": {"type": "overloaded_error"}}),
            "upstream_unavailable",
            True,
        ),
        ("messages", sse({"type": "message_stop"}), "upstream_protocol_error", False),
        (
            "messages",
            sse({"type": "message_delta", "delta": {"stop_reason": "refusal"}}, {"type": "message_stop"}),
            "content_refused",
            False,
        ),
        (
            "messages",
            sse({"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, {"type": "message_stop"}),
            "output_truncated",
            False,
        ),
        (
            "responses",
            sse({"type": "response.failed", "response": {"error": {"code": "server_error"}}}),
            "upstream_unavailable",
            True,
        ),
        (
            "responses",
            sse(
                {
                    "type": "response.incomplete",
                    "response": {"incomplete_details": {"reason": "content_filter"}},
                }
            ),
            "content_refused",
            False,
        ),
        (
            "responses",
            sse(
                {
                    "type": "response.incomplete",
                    "response": {"incomplete_details": {"reason": "max_output_tokens"}},
                }
            ),
            "output_truncated",
            False,
        ),
        ("responses", b"data: broken\n\n", "upstream_protocol_error", False),
    ],
)
async def test_stream_errors(protocol, events, code, retryable):
    stream = Fragments(events)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
    ) as client:
        with pytest.raises(GatewayError) as exc:
            await adapter(client, protocol).complete(REQUEST)
    assert stream.closed
    assert exc.value.code == code and exc.value.retryable is retryable


async def test_abort_closes_stream_without_reading_ahead():
    class SlowStream(Fragments):
        async def __aiter__(self):
            yield sse({"type": "response.output_text.delta", "delta": "hello"})
            await asyncio.Event().wait()

    stream = SlowStream()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=stream))
    ) as client:
        async with aclosing(adapter(client, "responses").stream(REQUEST)) as events:
            first = await asyncio.wait_for(anext(events), timeout=1)
            assert first.text == "hello"
        assert stream.closed
