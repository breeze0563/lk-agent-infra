from collections.abc import Callable

import httpx

from app.config import Endpoint

from .base import ModelAdapter
from .codecs import MessagesCodec, ResponsesCodec
from .deepseek import DeepSeekAdapter

__all__ = ["DeepSeekAdapter", "MessagesCodec", "ModelAdapter", "ResponsesCodec", "build_adapter"]

# YAML selects an explicitly registered provider. Never import arbitrary classes from config.
PROVIDERS: dict[str, Callable[[Endpoint, str, httpx.AsyncClient], ModelAdapter]] = {
    "deepseek": DeepSeekAdapter,
}


def build_adapter(endpoint: Endpoint, api_key: str, client: httpx.AsyncClient) -> ModelAdapter:
    factory = PROVIDERS.get(endpoint.provider)
    if factory is None:
        raise ValueError(f"未注册的厂商 {endpoint.provider}")
    adapter = factory(endpoint, api_key, client)
    if not endpoint.native_formats <= adapter.capabilities:
        raise ValueError(f"{endpoint.model} 声明的原生格式超出适配器能力")
    return adapter
