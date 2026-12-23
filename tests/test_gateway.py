"""Exercise the public HTTP contract, both wire formats, and the persisted evidence."""

import asyncio
import json

import httpx
import pytest

from app import executor

QUESTION = {"model": "pro", "messages": [{"role": "user", "content": "private question"}]}
FLEX = {**QUESTION, "allow_fallback": True}
JSON = {"type": "json_object"}


def wire(*events: dict):
    return "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()


def pro(text="回答", status="completed", **details):
    response = dict(
        status=status,
        usage={"input_tokens": 1000, "output_tokens": 100, "input_tokens_details": {"cached_tokens": 0}},
        **details,
    )
    return httpx.Response(
        200,
        content=wire(
            {"type": "response.output_text.delta", "delta": text},
            {"type": "response." + status, "response": response},
        ),
    )


def flash(text="回答"):
    return httpx.Response(
        200,
        content=wire(
            {"type": "message_start", "message": {"id": "upstream-id"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"input_tokens": 1000, "cache_read_input_tokens": 0, "output_tokens": 200},
            },
            {"type": "message_stop"},
        ),
    )


async def evidence(client, response, expected=200):
    rid = response.headers["x-request-id"]
    detail = (await client.get(f"/v1/traces/{rid}")).json()
    print(
        f"  expected={expected} actual={response.status_code} request_id={rid} "
        f"model={detail['actual_model']} attempts={detail['attempts']} status={detail['status']}"
    )
    assert response.status_code == expected
    assert detail["request_id"] == rid
    assert len(detail["attempt_details"]) == detail["attempts"]
    for secret in ("test-upstream", "test-gateway", "private question", "private upstream diagnostic"):
        assert secret not in json.dumps(detail) and secret not in response.text
    return detail


@pytest.mark.parametrize(
    ("model", "protocol", "path"),
    [("pro", "responses", "/responses"), ("flash", "messages", "/anthropic/v1/messages")],
)
async def test_live_contract_offline(gateway, model, protocol, path):
    from scripts.verify import CASES, parse_stream, verify_trace

    reply = pro if model == "pro" else flash
    async with gateway(reply(), reply(), reply('{"ok":true}')) as (client, calls, _):
        for case, data in CASES.items():
            res = await client.post("/v1/llm", json={"model": model, **data})
            trace = await evidence(client, res)
            result = parse_stream(res, trace["request_id"]) if case == "stream" else res.json()
            assert result["usage_status"] == "complete"
            assert protocol in verify_trace(trace, result, model, case)
            if case == "json":
                assert result["parsed"] == {"ok": True}
            assert calls[-1].url.path == path
            assert "test-gateway" not in str(calls[-1].headers.raw)
        assert json.loads(calls[0].content) != json.loads(calls[1].content)
        assert (await client.get("/v1/metrics")).json()["requests"]["success"] == 3


async def test_auth_validation_and_privacy(gateway, config):
    config["policy"]["max_body_bytes"] = 512
    async with gateway() as (client, calls, _):
        assert (await client.get("/healthz", headers={"Authorization": ""})).status_code == 200
        for path in ("/v1/models", "/v1/metrics", "/v1/traces/other"):
            assert (await client.get(path, headers={"Authorization": "bad"})).status_code == 401
        for data, status in [
            ({**QUESTION, "base_url": "private question"}, 422),
            ({**QUESTION, "model": "not-registered"}, 400),
            ({"model": "flash", "prompt": {"name": "explain"}}, 422),
            ({"model": "flash", "prompt": {"name": "explain", "version": "v3"}}, 422),
            ({**QUESTION, "response_format": JSON, "stream": True}, 422),
            ({**QUESTION, "model": "flash", "response_format": {**JSON, "require_native": True}}, 422),
            ({**QUESTION, "huge": "!" * 1024}, 413),
        ]:
            response = await client.post("/v1/llm", json=data)
            trace = await evidence(client, response, status)
            assert trace["attempts"] == 0 and trace["error_code"] == response.json()["error"]["code"]
        assert not calls


async def test_upstream_429_retry_then_fallback(gateway):
    async with gateway(429, 429, flash()) as (client, calls, _):
        response = await client.post("/v1/llm", json=FLEX)
        trace = await evidence(client, response)
        assert [r.url.path for r in calls] == ["/responses", "/responses", "/anthropic/v1/messages"]
        assert (trace["retry_count"], trace["fallback_count"], trace["actual_model"]) == (1, 1, "flash")
        assert trace["usage_status"] == trace["cost_status"] == "partial"
        assert trace["known_cost"] == 0.0036 and trace["estimated_total_cost"] is None
        assert (await client.get("/v1/metrics")).json()["attempts"]["upstream_429"] == 2


async def test_failed_attempt_cost_not_repriced_as_flash(gateway, config):
    config["policy"]["max_attempts_per_route"] = 1
    failure = pro("丢弃", status="failed", error={"code": "server_error"})
    async with gateway(failure, flash()) as (client, _, _):
        response = await client.post("/v1/llm", json=FLEX)
        trace = await evidence(client, response)
        assert response.json()["content"] == "回答"
        assert trace["estimated_total_cost"] == 0.0153
        assert trace["usage"]["total_tokens"] == 2300
        assert trace["final_usage"]["total_tokens"] == 1200


async def test_shared_budget_plus_exactly_one_repair(gateway):
    body = {
        "model": "flash",
        "allow_fallback": True,
        "run_id": "r1",
        "trace_id": "external-trace",
        "step_id": "s2",
        "prompt": {"name": "knowledge_decision", "variables": {"question": "private question"}},
    }
    valid = '{"action":"search_docs", "query":"资料", "answer":null}'
    async with gateway(503, 503, 503, pro('{"action":"finish","query":null,"answer":null}'), pro(valid)) as (
        client,
        calls,
        _,
    ):
        response = await client.post("/v1/llm", json=body)
        trace = await evidence(client, response)
        assert response.json()["parsed"] == json.loads(valid)
        assert (trace["run_id"], trace["step_id"], trace["prompt_version"]) == ("r1", "s2", "v2")
        assert trace["trace_id"] == "external-trace"
        assert (trace["generation_attempts"], trace["retry_count"], trace["repair_count"]) == (4, 2, 1)
        attempts = trace["attempt_details"]
        assert [a["action"] for a in attempts] == ["initial", "retry", "fallback", "retry", "repair"]
        assert attempts[-1]["parent_call_id"] == attempts[0]["call_id"] != attempts[-1]["call_id"]
        assert len(calls) == 5 and len(json.loads(calls[4].content)["input"]) == 2
        assert trace["usage"]["total_tokens"] == 2200


@pytest.mark.parametrize(
    ("pair", "code", "status"),
    [
        ([401], "upstream_auth_failed", 502),
        ([403], "upstream_auth_failed", 502),
        ([400], "upstream_request_rejected", 502),
        (
            [pro("{", "incomplete", incomplete_details={"reason": "max_output_tokens"})],
            "output_truncated",
            422,
        ),
        ([pro("", output=[{"content": [{"type": "refusal"}]}])], "content_refused", 422),
        ([pro("invalid"), pro("[]")], "output_invalid", 502),
        ([pro("invalid"), 503], "upstream_unavailable", 503),
    ],
)
async def test_no_implicit_fallback_or_repair_loop(gateway, pair, code, status):
    async with gateway(*pair) as (client, calls, _):
        response = await client.post("/v1/llm", json={**FLEX, "response_format": JSON})
        detail = await evidence(client, response, status)
        assert len(calls) == len(pair) and detail["error_code"] == code
        assert detail["fallback_count"] == 0 and detail["retry_count"] == 0
        assert any(d["reason"] == "native_format_required" for d in detail["decisions"])


async def test_exponential_jitter_and_cap(gateway, config, monkeypatch):
    config["policy"]["base_delay_ms"] = 250
    windows = []
    monkeypatch.setattr(executor.random, "uniform", lambda low, high: windows.append((low, high)) or 0)
    async with gateway(503, 503, 503, 503) as (client, calls, _):
        response = await client.post("/v1/llm", json=QUESTION)
        detail = await evidence(client, response, 503)
        assert len(calls) == detail["attempts"] == 4
        assert windows == [(0, 250), (0, 500), (0, 1000)]
        assert detail["retry_count"] == 3 and detail["repair_count"] == 0


async def test_retry_after_does_not_reset_deadline(gateway):
    async with gateway(
        httpx.Response(429, headers={"Retry-After": "0"}), httpx.Response(429, headers={"Retry-After": "60"})
    ) as (client, calls, _):
        response = await client.post("/v1/llm", json={**QUESTION, "timeout_ms": 1000, "stream": True})
        await evidence(client, response, 429)
        assert len(calls) == 2 and response.headers["retry-after"] == "60"


async def test_model_limits_and_local_switch(gateway, config):
    config["endpoints"]["pro"]["limit"]["burst"] = 1
    config["endpoints"]["flash"]["limit"]["burst"] = 2
    async with gateway(pro(), flash(), flash()) as (client, calls, state):
        state.router.clock = lambda: 100
        for body, expected in [
            (QUESTION, 200),
            (QUESTION, 429),
            ({**QUESTION, "model": "flash"}, 200),
            (FLEX, 200),
            (FLEX, 429),
        ]:
            result = await client.post("/v1/llm", json=body)
            trace = await evidence(client, result, expected)
            if expected == 429:
                assert "retry-after" in result.headers and not trace["attempts"]
            elif body.get("allow_fallback"):
                assert trace["actual_model"] == "flash" and trace["estimated_total_cost"] == 0.0036
        assert len(calls) == 3
        assert (await client.get("/v1/metrics")).json()["requests"]["local_429"] == 2


async def test_caller_limit_across_models(gateway, config):
    config["policy"]["caller_rpm"] = 1
    async with gateway(pro()) as (client, calls, _):
        await client.post("/v1/llm", json=QUESTION)
        result = await client.post("/v1/llm", json={**FLEX, "model": "flash"})
        trace = await evidence(client, result, 429)
        assert trace["error_code"] == "caller_rate_limited" and len(calls) == 1


async def test_circuit_isolation_and_recovery(gateway, config):
    config["policy"].update(max_generation_attempts=1, failure_threshold=1)
    async with gateway(503, flash(), pro()) as (client, calls, state):
        state.router.clock = lambda: 5
        await evidence(client, await client.post("/v1/llm", json=QUESTION), 503)
        rejected = await evidence(client, await client.post("/v1/llm", json=QUESTION), 503)
        assert rejected["error_code"] == "no_healthy_route" and rejected["attempts"] == 0
        assert (await client.post("/v1/llm", json=FLEX)).json()["actual_model"] == "flash"
        state.router.clock = lambda: 36
        await evidence(client, await client.post("/v1/llm", json=QUESTION))
        assert len(calls) == 3 and state.router.routes["pro"].circuit.failures == 0


async def test_only_heartbeat_can_recover_but_midstream_cannot(gateway, config):
    config["policy"]["max_attempts_per_route"] = 1
    heartbeat = httpx.Response(200, content=b": keep-alive\n\n")
    broken = httpx.Response(200, content=wire({"type": "response.output_text.delta", "delta": "第一段"}))
    async with gateway(heartbeat, flash(), broken) as (client, calls, _):
        res = await client.post("/v1/llm", json={**FLEX, "stream": True})
        trace = await evidence(client, res)
        assert trace["attempt_details"][0]["provider_ttft_ms"] is None
        assert trace["actual_model"] == "flash" and res.text.count("event: response.completed") == 1
        res = await client.post("/v1/llm", json={**FLEX, "stream": True})
        trace = await evidence(client, res)
        assert trace["status"] == "failed" and trace["partial_output"]
        assert len(calls) == 3 and res.text.count("第一段") == 1
        assert res.text.count("event: response.failed") == 1 and "response.completed" not in res.text


async def test_total_deadline_stops_waiting(gateway):
    async def slow(request):
        await asyncio.Event().wait()

    async with gateway(slow) as (client, calls, state):
        res = await client.post("/v1/llm", json={**FLEX, "stream": True, "timeout_ms": 50})
        trace = await evidence(client, res, 504)
        assert trace["error_code"] == "deadline_exceeded" and len(calls) == 1
        assert state.router.routes["pro"].quota.in_flight == 0


@pytest.mark.parametrize("restriction", [{"max_cost": "0.000001"}, {"max_total_tokens": 128}])
async def test_run_budget_rejected_before_sending(gateway, config, restriction):
    config["policy"].update(restriction)
    async with gateway() as (client, calls, _):
        result = await client.post("/v1/llm", json=FLEX)
        detail = await evidence(client, result, 422)
        assert not calls and detail["error_code"] == "budget_exceeded"


async def test_docs_and_readiness(gateway):
    async with gateway() as (client, calls, _):
        schema = (await client.get("/openapi.json")).json()
        assert schema["paths"]["/v1/llm"]["post"]["security"]
        res = await client.get("/v1/models")
        assert all(model["ready"] for model in res.json()["data"])
        assert "test-upstream" not in res.text and not calls


async def test_concurrent_admission_without_blocking_flash(gateway, config):
    config["endpoints"]["pro"]["limit"]["concurrency"] = 1
    entered, release = asyncio.Event(), asyncio.Event()

    async def held(request):
        entered.set()
        await release.wait()
        return pro()

    async with gateway(held, flash()) as (client, calls, state):
        running = asyncio.create_task(client.post("/v1/llm", json=QUESTION))
        await asyncio.wait_for(entered.wait(), 2)
        try:
            assert (await client.post("/v1/llm", json=QUESTION)).status_code == 429
            assert (await client.post("/v1/llm", json=FLEX)).json()["actual_model"] == "flash"
            assert len(calls) == 2
        finally:
            release.set()
            assert (await running).status_code == 200
        assert state.router.routes["pro"].quota.in_flight == 0


async def test_upstream_auth_failure_never_uses_eligible_backup(gateway):
    async with gateway(401) as (client, calls, _):
        res = await client.post("/v1/llm", json={**FLEX, "stream": True})
        trace = await evidence(client, res, 502)
        assert trace["error_code"] == "upstream_auth_failed"
        assert len(calls) == 1 and trace["fallback_count"] == 0


async def test_repair_does_not_ignore_token_budget(gateway, config):
    config["policy"]["max_total_tokens"] = 2000
    async with gateway(pro("invalid")) as (client, calls, _):
        res = await client.post("/v1/llm", json={**QUESTION, "response_format": JSON})
        trace = await evidence(client, res, 422)
        assert trace["error_code"] == "budget_exceeded" and trace["repair_count"] == 0
        assert len(calls) == 1


async def test_second_provider_can_share_the_responses_codec(gateway, config, monkeypatch):
    from app.adapters import PROVIDERS, ModelAdapter, ResponsesCodec
    from app.adapters.sse import frames

    class FixtureProvider(ModelAdapter):
        capabilities = frozenset({"text", "stream"})

        def __init__(self, endpoint, api_key, client):
            self.model = endpoint.model
            self.client = client

        async def healthcheck(self):
            return True

        async def stream(self, request):
            codec = ResponsesCodec()
            body = codec.encode(request, request.system, False)
            body["model"] = self.model
            async with self.client.stream("POST", "https://fixture.test/responses", json=body) as response:
                async for frame in frames(response):
                    if event := codec.decode(frame):
                        yield event

    monkeypatch.setitem(PROVIDERS, "fixture", FixtureProvider)
    config["endpoints"]["flash"].update(provider="fixture", protocol="responses", model="fixture-model")
    config["policy"]["max_attempts_per_route"] = 1
    async with gateway(503, pro("来自第二家厂商")) as (client, calls, _):
        res = await client.post("/v1/llm", json=FLEX)
        trace = await evidence(client, res)
        assert res.json()["content"] == "来自第二家厂商"
        assert [a["provider"] for a in trace["attempt_details"]] == ["deepseek", "fixture"]
        assert [r.url.host for r in calls] == ["api.deepseek.com", "fixture.test"]


async def test_invalid_provider_fails_at_startup(config, gateway):
    config["endpoints"]["flash"]["provider"] = "missing"
    with pytest.raises(ValueError, match="未注册的厂商"):
        async with gateway():
            pytest.fail("unregistered provider accepted")
