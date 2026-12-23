"""Every upstream request must go through our test transport, including retries."""

from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(monkeypatch, tmp_path):
    monkeypatch.setenv("GATEWAY_API_KEY", "test-gateway")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-upstream")
    defaults = Settings.load(ROOT / "gateway.yaml").model_dump()
    defaults["database"] = str(tmp_path / "test.db")
    defaults["policy"]["base_delay_ms"] = 0
    return defaults


@pytest.fixture
def gateway(config):
    @asynccontextmanager
    async def opened(*answers):
        calls = []

        async def handler(request):
            calls.append(request)
            answer = answers[len(calls) - 1]
            if isinstance(answer, int):
                return httpx.Response(answer, text="private upstream diagnostic")
            if callable(answer):
                return await answer(request)
            return answer

        instance = create_app(Settings(**config), transport=httpx.MockTransport(handler))
        async with instance.router.lifespan_context(instance):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=instance),
                headers={"Authorization": "Bearer test-gateway"},
                base_url="http://test",
            ) as client:
                yield client, calls, instance.state

    return opened
