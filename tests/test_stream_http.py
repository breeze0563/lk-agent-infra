"""A TCP client must see the first delta before our upstream is allowed to finish."""

import asyncio
import json
import socket
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn

from app.config import Settings
from app.main import create_app


class GatedStream(httpx.AsyncByteStream):
    def __init__(self):
        self.release = asyncio.Event()
        self.closed = asyncio.Event()

    async def __aiter__(self):
        yield b": keep-alive\n\n"
        yield 'data: {"type":"response.output_text.delta","delta":"第一段"}\n\n'.encode()
        await self.release.wait()
        yield 'data: {"type":"response.output_text.delta","delta":"第二段"}\n\n'.encode()
        yield b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'

    async def aclose(self):
        self.closed.set()


@asynccontextmanager
async def local_http(app):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, ws="none"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}",
                headers={"Authorization": "Bearer test-gateway"},
                trust_env=False,
                timeout=3,
            ) as client:
                yield client
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


@pytest.mark.parametrize("disconnect", [False, True])
async def test_real_http_stream_delivery_and_cancel(config, disconnect):
    upstream = GatedStream()
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=upstream))
    app = create_app(Settings(**config), transport=transport)
    async with local_http(app) as client:
        payload = {
            "model": "pro",
            "stream": True,
            "allow_fallback": True,
            "messages": [{"role": "user", "content": "慢上游"}],
        }
        async with client.stream("POST", "/v1/llm", json=payload) as response:
            request_id = response.headers["x-request-id"]
            lines = response.aiter_lines()
            assert await anext(lines) == "event: content.delta"
            first = json.loads((await anext(lines)).removeprefix("data: "))
            assert first["delta"] == "第一段" and first["seq"] == 1 and not upstream.release.is_set()
            if not disconnect:
                upstream.release.set()
                tail = [json.loads(line[6:]) async for line in lines if line.startswith("data: ")]
                assert [d["seq"] for d in tail] == [2, 3]
                assert tail[0]["delta"] == "第二段" and tail[-1]["type"] == "response.completed"

        await asyncio.wait_for(upstream.closed.wait(), 2)
        async with asyncio.timeout(2):
            while True:
                trace = await client.get(f"/v1/traces/{request_id}")
                if trace.status_code == 200:
                    break
                await asyncio.sleep(0.01)
        expected = "cancelled" if disconnect else "success"
        detail = trace.json()
        print(f"  TCP SSE expected={expected} actual={detail['status']} request_id={request_id}")
        assert detail["status"] == expected
        assert detail["attempts"] == 1 and detail["attempt_details"][0]["status"] == expected
        assert app.state.router.routes["pro"].quota.in_flight == 0


async def test_verification_script_over_two_local_protocols(config):
    """Exercise real HTTP on both sides without contacting a provider."""
    from fastapi import FastAPI, Request
    from starlette.responses import StreamingResponse

    from scripts.verify import CASES, PROTOCOLS, verify_case

    provider = FastAPI()
    paths = []

    @provider.post("/responses")
    @provider.post("/anthropic/v1/messages")
    async def generate(request: Request):
        body = await request.json()
        paths.append(request.url.path)
        assert body["stream"] is True
        if request.url.path == "/responses":
            assert request.headers["authorization"] == "Bearer test-upstream"
            assert "messages" not in body and body["model"] == "deepseek-v4-pro"
            text = '{"ok":true}' if body.get("text") else "测试"
            frames = [
                {"type": "response.output_text.delta", "delta": text},
                {
                    "type": "response.completed",
                    "response": {
                        "status": "completed",
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 3,
                            "input_tokens_details": {"cached_tokens": 2},
                        },
                    },
                },
            ]
        else:
            assert request.headers["x-api-key"] == "test-upstream" and "authorization" not in request.headers
            assert "input" not in body and body["model"] == "deepseek-flash"
            text = '{"ok":true}' if "JSON" in body.get("system", "") else "测试"
            frames = [
                {"type": "message_start", "message": {"id": "msg-1"}},
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {
                        "input_tokens": 8,
                        "cache_read_input_tokens": 2,
                        "output_tokens": 3,
                    },
                },
                {"type": "message_stop"},
            ]

        async def pieces():
            for frame in frames:
                yield ("data: " + json.dumps(frame, ensure_ascii=False) + "\n\n").encode()

        return StreamingResponse(pieces(), media_type="text/event-stream")

    def verify_all(url):
        with httpx.Client(
            base_url=url, headers={"Authorization": "Bearer test-gateway"}, trust_env=False
        ) as http:
            for model in PROTOCOLS:
                for case in CASES:
                    assert verify_case(http, model, case)

    async with local_http(provider) as upstream:
        for endpoint in config["endpoints"].values():
            endpoint["base_url"] = str(upstream.base_url)
        async with local_http(create_app(Settings(**config))) as client:
            print("  本地模拟双协议端点，检查六个 HTTP 调用和验收脚本")
            await asyncio.to_thread(verify_all, client.base_url)
            assert paths == ["/responses"] * 3 + ["/anthropic/v1/messages"] * 3
            assert (await client.get("/v1/metrics")).json()["requests"]["success"] == 6
