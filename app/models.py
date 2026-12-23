"""Public request contract and the provider-independent generation boundary."""

from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

Name = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")]
CorrelationID = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_./:-]{1,128}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Message(StrictModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=32768)


class PromptRef(StrictModel):
    name: Name
    version: Name | None = None
    variables: dict[str, Any] = Field(default_factory=dict, max_length=32)


class ResponseFormat(StrictModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    schema_ref: str | None = Field(default=None, max_length=128)
    require_native: bool = False

    @model_validator(mode="after")
    def check_schema(self) -> Self:
        if (self.type == "json_schema") != (self.schema_ref is not None):
            raise ValueError("仅 json_schema 模式要求 schema_ref")
        if self.type == "text" and self.require_native:
            raise ValueError("文本无需指定原生结构化能力")
        return self


class LLMRequest(StrictModel):
    model: Name
    messages: list[Message] | None = Field(default=None, min_length=1, max_length=64)
    prompt: PromptRef | None = None
    stream: bool = False
    response_format: ResponseFormat | None = None
    allow_fallback: bool = False
    max_output_tokens: int | None = Field(default=None, gt=0)
    timeout_ms: int | None = Field(default=None, gt=0)
    run_id: CorrelationID | None = None
    step_id: CorrelationID | None = None
    trace_id: CorrelationID | None = None

    @model_validator(mode="after")
    def check_input(self) -> Self:
        if (self.messages is None) == (self.prompt is None):
            raise ValueError("messages 和 prompt 必须且只能提供一项")
        if self.messages and (
            self.messages[-1].role != "user" or any(not m.content.strip() for m in self.messages)
        ):
            raise ValueError("消息不能为空，最后一条须为 user")
        return self


class Usage(StrictModel):
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    cache_creation_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)

    @computed_field
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class Generation:
    system: str
    messages: list[Message]
    max_output_tokens: int
    response_format: ResponseFormat
    schema: dict | None = None


@dataclass(frozen=True)
class ModelEvent:
    kind: Literal["delta", "completed"]
    text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None
    provider_request_id: str | None = None
    provider_model: str | None = None


class GatewayError(Exception):
    """Only safe, application-owned messages go into this error."""

    def __init__(
        self,
        code: str,
        message: str,
        status: int = 502,
        *,
        retryable: bool = False,
        retry_after_ms: int | None = None,
        usage: Usage | None = None,
        provider_request_id: str | None = None,
        provider_model: str | None = None,
        finish_reason: str | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable
        self.retry_after_ms = retry_after_ms
        self.usage = usage
        self.provider_request_id = provider_request_id
        self.provider_model = provider_model
        self.finish_reason = finish_reason

    def public(self, partial: bool = False) -> dict:
        return dict(
            code=self.code,
            message=self.message,
            retryable=self.retryable and not partial,
            retry_after_ms=self.retry_after_ms,
            partial_output=partial,
        )
