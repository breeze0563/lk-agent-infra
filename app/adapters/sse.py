"""Incremental Server-Sent Events decoding shared by provider adapters."""

import json
import re
from collections.abc import AsyncIterator

import httpx

from app.models import GatewayError

_MAX_FRAME_SIZE = 4 * 1024 * 1024


async def _lines(response: httpx.Response) -> AsyncIterator[str]:
    # SSE only allows CR, LF and CRLF as separators. str.splitlines() would also
    # split a valid JSON string containing U+2028. Decode after joining fragments.
    pending = bytearray()
    trailing_cr = False
    async for chunk in response.aiter_bytes():
        if trailing_cr:
            chunk = chunk.removeprefix(b"\n")
        trailing_cr = chunk.endswith(b"\r")
        start = 0
        for end in re.finditer(rb"\r\n|\r|\n", chunk):
            pending.extend(chunk[start : end.start()])
            if len(pending) > _MAX_FRAME_SIZE:
                raise GatewayError("upstream_protocol_error", "上游单行数据过长")
            yield pending.decode("utf-8")
            pending.clear()
            start = end.end()
        pending.extend(chunk[start:])
        if len(pending) > _MAX_FRAME_SIZE:
            raise GatewayError("upstream_protocol_error", "上游单行数据过长")


async def frames(response: httpx.Response) -> AsyncIterator[dict]:
    data = []
    event = ""
    size = 0
    async for line in _lines(response):
        if line:
            field, _, value = line.partition(":")
            if field == "event":
                event = value.strip()
            elif field == "data":
                size += len(value) + 1
                if size > _MAX_FRAME_SIZE:
                    raise GatewayError("upstream_protocol_error", "上游单条事件超出大小限制")
                data.append(value.removeprefix(" "))
            continue
        if data and event != "ping":
            payload = json.loads("\n".join(data))
            if not isinstance(payload, dict):
                raise GatewayError("upstream_protocol_error", "无效的上游事件")
            payload.setdefault("type", event)
            yield payload
        data.clear()
        event = ""
        size = 0
