"""Wire formats. Each stream gets a fresh codec, including its own usage snapshot."""

from dataclasses import dataclass
from typing import Any

from app.models import GatewayError, Generation, ModelEvent, Usage


def _tokens(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _response_usage(raw: dict) -> Usage | None:
    inputs = _tokens(raw.get("input_tokens"))
    outputs = _tokens(raw.get("output_tokens"))
    if inputs is None or outputs is None:
        return None
    # Cached and reasoning tokens are subsets. Ignore impossible provider details
    # rather than calculating a negative number of uncached input tokens.
    cached = _tokens((raw.get("input_tokens_details") or {}).get("cached_tokens"))
    reasoning = _tokens((raw.get("output_tokens_details") or {}).get("reasoning_tokens"))
    return Usage(
        input_tokens=inputs,
        output_tokens=outputs,
        cached_input_tokens=cached if cached is not None and cached <= inputs else None,
        reasoning_tokens=reasoning if reasoning is not None and reasoning <= outputs else None,
    )


def _message_usage(raw: dict) -> Usage | None:
    inputs = _tokens(raw.get("input_tokens"))
    outputs = _tokens(raw.get("output_tokens"))
    if inputs is None or outputs is None:
        return None
    # Messages reports three disjoint input counters.
    cached = _tokens(raw.get("cache_read_input_tokens"))
    written = _tokens(raw.get("cache_creation_input_tokens"))
    return Usage(
        input_tokens=inputs + (cached or 0) + (written or 0),
        output_tokens=outputs,
        cached_input_tokens=cached,
        cache_creation_input_tokens=written,
    )


def _delta(text: str) -> ModelEvent | None:
    if not isinstance(text, str):
        raise GatewayError("upstream_protocol_error", "上游正文增量格式无效")
    text.encode("utf-8")  # JSON can also encode unpaired surrogates. Reject before committing SSE.
    return ModelEvent(kind="delta", text=text) if text else None


@dataclass
class StreamState:
    request_id: str | None = None
    model: str | None = None
    usage: Usage | None = None
    reason: str | None = None
    error: dict | None = None

    def identify(self, message: dict) -> None:
        if isinstance(message.get("id"), str):
            self.request_id = self.request_id or message["id"]
        if isinstance(message.get("model"), str):
            self.model = self.model or message["model"]

    def check_stop_reason(self) -> None:
        if self.reason in ("refusal", "content_filter", "content_policy_violation"):
            raise GatewayError("content_refused", "上游拒绝生成该内容", 422)
        if self.reason in ("max_tokens", "max_output_tokens", "length", "incomplete"):
            raise GatewayError("output_truncated", "输出被截断，请检查输入长度与输出预算", 422)

    def terminal(self) -> ModelEvent:
        self.check_stop_reason()
        if self.reason not in {"completed", "end_turn", "stop_sequence"}:
            raise GatewayError("upstream_protocol_error", "不支持的上游结束原因")
        return ModelEvent(
            kind="completed",
            usage=self.usage,
            finish_reason="stop",
            provider_request_id=self.request_id,
            provider_model=self.model,
        )


class ResponsesCodec(StreamState):
    @staticmethod
    def encode(request: Generation, system: str, native: bool) -> dict:
        payload = {
            "input": [m.model_dump() for m in request.messages],
            "max_output_tokens": request.max_output_tokens,
        }
        if system:
            payload["instructions"] = system
        if native:
            fmt = {"type": request.response_format.type}
            if request.response_format.type == "json_schema":
                fmt.update(name="gateway_result", schema=request.schema)
            payload["text"] = {"format": fmt}
        return payload

    def decode(self, frame: dict) -> ModelEvent | None:
        kind = frame.get("type")
        if kind == "response.output_text.delta":
            return _delta(frame["delta"])
        if kind in {"response.refusal.delta", "response.refusal.done"}:
            self.reason = "refusal"
            self.check_stop_reason()
        response = frame.get("response") or {}
        self.identify(response)
        if kind not in {"response.completed", "response.incomplete", "response.failed"}:
            return None
        self.usage = _response_usage(response.get("usage") or {})
        if kind == "response.failed" or response.get("status") == "failed" or response.get("error"):
            self.reason = self.reason or "failed"
            self.error = response.get("error") or frame.get("error") or {}
            return None
        if not response:
            raise GatewayError("upstream_protocol_error", "缺少上游响应对象")
        if any(
            block.get("type") == "refusal"
            for item in response.get("output") or []
            for block in item.get("content") or []
        ):
            self.reason = "refusal"
        if kind == "response.incomplete" or response.get("status") == "incomplete":
            details = response.get("incomplete_details") or {}
            self.reason = self.reason or details.get("reason") or "incomplete"
        self.reason = self.reason or response.get("status", "completed")
        return self.terminal()


class MessagesCodec(StreamState):
    @staticmethod
    def encode(request: Generation, system: str, native: bool) -> dict:
        payload = {
            "messages": [m.model_dump() for m in request.messages],
            "max_tokens": request.max_output_tokens,
        }
        if system:
            payload["system"] = system
        return payload

    def decode(self, frame: dict) -> ModelEvent | None:
        match frame.get("type"):
            case "message_start":
                self.identify(frame["message"])
            case "content_block_start":
                block = frame["content_block"]
                if block.get("type") == "text":
                    return _delta(block.get("text", ""))
            case "content_block_delta":
                delta = frame["delta"]
                if delta.get("type") == "text_delta":
                    return _delta(delta["text"])
            case "message_delta":
                # DeepSeek supplies a cumulative snapshot, not an increment.
                if frame.get("usage"):
                    self.usage = _message_usage(frame["usage"])
                self.reason = frame["delta"].get("stop_reason") or self.reason
                # A refusal must win even if the peer then times out before message_stop.
                self.check_stop_reason()
            case "message_stop":
                return self.terminal()
        return None
