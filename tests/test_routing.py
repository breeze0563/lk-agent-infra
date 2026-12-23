from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import Policy, Settings
from app.models import GatewayError, Generation, LLMRequest, Message, ResponseFormat
from app.routing import Circuit, Router

PRO = {"model": "pro-id", "protocol": "responses", "limit": {"burst": 1, "rpm": 60, "concurrency": 1}}
FLASH = {"model": "flash-id", "protocol": "messages", "max_output_tokens": 64}


@pytest.fixture
def router():
    settings = Settings(
        endpoints={
            "pro": {**PRO, "fallbacks": ["flash"]},
            "alias": PRO,
            "flash": {**FLASH, "fallbacks": ["pro"]},
        },
        policy=Policy(caller_rpm=1),
    )
    pro = SimpleNamespace(capabilities=frozenset({"text", "stream", "json_object"}))
    flash = SimpleNamespace(capabilities=frozenset({"text"}))
    return Router(settings, {"pro": pro, "alias": pro, "flash": flash}, clock=lambda: 0)


def test_shared_bucket_refill_and_request_scoped_retry(router):
    pro, alias = router.routes["pro"], router.routes["alias"]
    admitted = set()
    pro.acquire(0, admitted)
    with pytest.raises(GatewayError) as busy:
        alias.acquire(0, admitted)
    assert busy.value.status == 429
    pro.quota.in_flight -= 1
    pro.acquire(0, admitted)  # 同请求再试不重复扣入口令牌
    pro.quota.in_flight -= 1
    with pytest.raises(GatewayError) as full:
        alias.acquire(0.25, set())
    assert full.value.retry_after_ms == 750
    router.routes["flash"].acquire(0.25, set())
    alias.acquire(1, set())


def test_quota_cooldown_and_caller_buckets(router):
    router.check_caller("one")
    router.check_caller("two")
    with pytest.raises(GatewayError) as denied:
        router.check_caller("one")
    assert denied.value.code == "caller_rate_limited"
    router.routes["pro"].quota.cooldown_until = 2
    with pytest.raises(GatewayError) as cooling:
        router.routes["alias"].acquire(1.5, set())
    assert cooling.value.code == "upstream_rate_limited"
    assert cooling.value.retry_after_ms == 500
    router.routes["alias"].acquire(2, set())


def test_only_one_half_open_probe_and_ignore_stale_completion():
    circuit, policy = Circuit(), Policy(failure_threshold=2, cooldown_ms=1000)
    late, a, b = circuit.begin(), circuit.begin(), circuit.begin()
    circuit.finish(a, False, 0, policy)
    circuit.finish(b, False, 0, policy)
    with pytest.raises(GatewayError):
        circuit.check(0.99)
    circuit.check(1)
    probe = circuit.begin()
    circuit.finish(late, True, 1, policy)
    with pytest.raises(GatewayError):
        circuit.check(1)  # 旧请求成功不能提早释放半开名额
    circuit.finish(probe, None, 1, policy)
    circuit.check(1)
    circuit.finish(circuit.begin(), False, 1, policy)
    with pytest.raises(GatewayError):
        circuit.check(1.99)
    circuit.check(2)
    circuit.finish(circuit.begin(), True, 2, policy)
    assert not circuit.probing and circuit.opens_until == 0 and circuit.failures == 0


@pytest.mark.parametrize(
    "model,fmt,stream,limit,reasons",
    [
        ("pro", ResponseFormat(type="json_object"), False, 64, ["candidate", "native_format_required"]),
        (
            "flash",
            ResponseFormat(type="json_object", require_native=True),
            False,
            64,
            ["native_format_required", "candidate"],
        ),
        ("flash", ResponseFormat(), True, 64, ["stream_unsupported", "candidate"]),
        ("flash", ResponseFormat(), False, 65, ["output_limit_exceeded", "candidate"]),
    ],
)
def test_capability_filtering_and_fixed_model(router, model, fmt, stream, limit, reasons):
    messages = [Message(role="user", content="Hello")]
    req = LLMRequest(model=model, messages=messages, stream=stream, allow_fallback=True)
    gen = Generation("", messages, limit, fmt)
    decisions = []
    assert [r.name for r in router.candidates(req, gen, decisions)] == ["pro"]
    assert [d["reason"] for d in decisions] == reasons
    if model == "flash":
        with pytest.raises(GatewayError) as exc:
            router.candidates(req.model_copy(update={"allow_fallback": False}), gen, [])
        assert exc.value.code == "capability_unsupported"


@pytest.mark.parametrize(
    "override",
    [
        {"fallbacks": ["missing"]},
        {"fallbacks": ["alias"]},
        {"quota_group": "other"},
        {"limit": {"burst": 2}},
        {"base_url": "http://example.org"},
        {"base_url": "https://example.org:invalid"},
        {"base_url": "https://example.org:65536"},
        {"base_url": "https://bad domain"},
    ],
)
def test_invalid_routes_and_quota_aliases(override):
    with pytest.raises(ValidationError):
        Settings(endpoints={"pro": PRO, "alias": {**PRO, **override}})


def test_duplicate_yaml_keys_are_not_silently_overwritten(tmp_path):
    path = tmp_path / "gateway.yaml"
    path.write_text("endpoints:\n  pro: {}\n  pro: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复键"):
        Settings.load(path)
