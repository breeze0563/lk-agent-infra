"""Public provider boundary. Adapters can share the streaming implementation of complete()."""

from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Protocol

from app.models import GatewayError, Generation, ModelEvent


class ModelAdapter(Protocol):
    @property
    def capabilities(self) -> frozenset[str]: ...

    async def healthcheck(self) -> bool: ...

    def stream(self, request: Generation) -> AsyncGenerator[ModelEvent, None]: ...

    async def complete(self, request: Generation) -> tuple[str, ModelEvent]:
        parts = []
        async with aclosing(self.stream(request)) as events:
            async for event in events:
                if event.kind == "completed":
                    return "".join(parts), event
                parts.append(event.text)
        raise GatewayError("stream_interrupted", "上游流缺少完成事件", retryable=True)
