"""Validated, non-secret configuration. All paths are relative to the YAML file."""

import hashlib
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, field_validator, model_validator

from .models import Name


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(node.value) != len(result):
            raise ValueError(f"配置中存在重复键，行 {node.start_mark.line + 1}")
        return result


def load_yaml(path: Path) -> dict:
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    if not isinstance(data, dict):
        raise ValueError("YAML 顶层必须是映射")
    return data


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Price(Config):
    version: str
    currency: str = "CNY"
    period: str = "peak"
    input_per_million: Decimal = Field(ge=0)
    cached_input_per_million: Decimal = Field(ge=0)
    output_per_million: Decimal = Field(ge=0)


class Limit(Config):
    rpm: PositiveInt = 60
    burst: PositiveInt = 10
    concurrency: PositiveInt = 8


class Endpoint(Config):
    provider: Name = "deepseek"
    model: Name
    protocol: Literal["responses", "messages"]
    base_url: str = "https://api.deepseek.com"
    api_key_env: str = Field(default="DEEPSEEK_API_KEY", pattern=r"^[A-Z_][A-Z_0-9]*$")
    stream: bool = True
    native_formats: frozenset[Literal["json_object", "json_schema"]] = frozenset()
    fallbacks: list[Name] = Field(default_factory=list)
    quota_group: Name | None = None
    limit: Limit = Field(default_factory=Limit)
    max_context_tokens: PositiveInt = 128000
    max_output_tokens: PositiveInt = 4096
    price: Price | None = None

    @field_validator("base_url")
    @classmethod
    def trusted_url(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            not url.hostname
            or url.port == 0
            or url.username is not None
            or url.query
            or url.fragment
            or any(c.isspace() for c in value)
            or "\\" in value
        ):
            raise ValueError("无效的模型服务地址")
        if url.scheme != "https" and not (
            url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        ):
            raise ValueError("非本地模型地址必须使用 HTTPS")
        return value.rstrip("/")

    @model_validator(mode="after")
    def check_endpoint(self) -> Self:
        if self.provider == "deepseek" and self.protocol == "messages" and self.native_formats:
            raise ValueError("DeepSeek Messages 尚未支持原生结构化输出")
        if self.max_context_tokens < self.max_output_tokens:
            raise ValueError("输出上限不能超过上下文窗口")
        return self

    @property
    def group(self) -> str:
        return self.quota_group or self.model


class Policy(Config):
    timeout_ms: PositiveInt = 30000
    connect_timeout_ms: PositiveInt = 5000
    first_token_timeout_ms: PositiveInt = 15000
    idle_timeout_ms: PositiveInt = 10000
    write_timeout_ms: PositiveInt = 10000
    default_output_tokens: PositiveInt = 1024
    max_output_tokens: PositiveInt = 4096
    max_body_bytes: PositiveInt = 524288
    max_generation_attempts: int = Field(4, ge=1, le=4)
    max_attempts_per_route: int = Field(2, ge=1, le=4)
    max_repairs: int = Field(1, ge=0, le=1)
    base_delay_ms: int = Field(250, ge=0)
    max_delay_ms: PositiveInt = 2000
    failure_threshold: PositiveInt = 5
    cooldown_ms: PositiveInt = 30000
    caller_rpm: PositiveInt | None = None
    max_cost: Annotated[Decimal, Field(gt=0)] | None = None
    max_total_tokens: PositiveInt | None = None

    @model_validator(mode="after")
    def check_limits(self) -> Self:
        if self.default_output_tokens > self.max_output_tokens or self.max_delay_ms < self.base_delay_ms:
            raise ValueError("默认值不可超过配置上限")
        return self


class Settings(Config):
    endpoints: dict[Name, Endpoint] = Field(min_length=1)
    policy: Policy = Field(default_factory=Policy)
    database: str = "data/gateway.sqlite3"
    prompt_registry: Path = Path("prompts/registry.yaml")
    version: str = "local"

    @model_validator(mode="after")
    def validate_routes(self) -> Self:
        currencies = set()
        limits = {}
        groups = {}
        for name, endpoint in self.endpoints.items():
            routes = endpoint.fallbacks
            if not set(routes) <= self.endpoints.keys() or len({name, *routes}) != 1 + len(routes):
                raise ValueError(f"{name} 备用路由不存在、重复或指向自己")
            if endpoint.price:
                currencies.add(endpoint.price.currency)
            elif self.policy.max_cost is not None:
                raise ValueError("启用成本预算时每个端点都必须配置价格")
            model_id = (endpoint.provider, endpoint.model)
            if groups.setdefault(model_id, endpoint.group) != endpoint.group:
                raise ValueError("同一模型的别名必须共享限流组")
            if limits.setdefault(endpoint.group, endpoint.limit) != endpoint.limit:
                raise ValueError("同一限流组必须使用相同额度")
        if len(currencies) > 1:
            raise ValueError("请使用同一币种的价格表")
        return self

    @classmethod
    def load(cls, path: Path) -> Self:
        data = load_yaml(path)
        root = path.resolve().parent
        data["prompt_registry"] = root / data.get("prompt_registry", "prompts/registry.yaml")
        if data.get("database") != ":memory:":
            data["database"] = str(root / data.get("database", "data/gateway.sqlite3"))
        data["version"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        return cls.model_validate(data)
