"""默认运行离线验收。显式 --live 才向本机网关发出六个可能计费的请求。"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = {"pro": "responses", "flash": "messages"}
CASES = {
    "text": {"prompt": {"name": "explain", "version": "v1", "variables": {"topic": "SSE"}}},
    "stream": {
        "prompt": {"name": "explain", "version": "v2", "variables": {"topic": "SSE"}},
        "stream": True,
    },
    "json": {
        "messages": [{"role": "user", "content": '仅返回这个 JSON 对象 {"ok":true}'}],
        "response_format": {"type": "json_object"},
    },
}


def local_url(url: str) -> str:
    match = re.fullmatch(r"http://(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?/?", url)
    if not match or not 1 <= int(match[2] or 80) <= 65535:
        raise argparse.ArgumentTypeError("仅支持本地 HTTP 地址和可选端口")
    return url.rstrip("/")


class CheckFailed(Exception):
    """Only include fixed diagnostics, never upstream text, secrets or exception payloads."""


def check(condition: bool, reason: str) -> None:
    if not condition:
        raise CheckFailed(reason)


def parse_stream(response: httpx.Response, request_id: str) -> dict:
    check(response.headers.get("content-type", "").startswith("text/event-stream"), "响应并非 SSE")
    event = ""
    lines = []
    seq = None
    terminal = None
    has_text = False
    for line in response.iter_lines():
        if line:
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                lines.append(line[5:].lstrip())
            continue
        if not lines:  # 心跳注释
            continue
        check(terminal is None, "终态后仍有事件")
        data = json.loads("\n".join(lines))
        check(data["request_id"] == request_id, "SSE 请求 ID 变化")
        check(type(data["seq"]) is int and (seq is None or data["seq"] == seq + 1), "SSE 序号不连续")
        seq = data["seq"]
        if event == "content.delta":
            check(isinstance(data["delta"], str) and bool(data["delta"]), "正文增量无效")
            has_text |= bool(data["delta"].strip())
        elif event == "response.completed":
            terminal = data
        else:
            raise CheckFailed("收到失败或未知事件")
        event = ""
        lines.clear()
    check(has_text and terminal is not None and not lines, "缺少正文或唯一完整的成功终态")
    return terminal


def verify_trace(trace: dict, result: dict, model: str, case: str) -> str:
    check(trace["status"] == "success", "Trace 未标为成功")
    check(trace["request_id"] == result["request_id"], "Trace 请求 ID 不匹配")
    check(trace["actual_model"] == trace["requested_model"] == result["actual_model"] == model, "模型不符")
    attempts = trace["attempt_details"]
    check(attempts and all(a["protocol"] == PROTOCOLS[model] for a in attempts), "调用协议不符")
    check(len(attempts) == trace["attempts"] and trace["fallback_count"] == 0, "发送次数或切换次数不符")
    prompt = CASES[case].get("prompt", {})
    check(
        trace["prompt_name"] == prompt.get("name") and trace["prompt_version"] == prompt.get("version"),
        "模板名称或版本不符",
    )
    usage = trace["usage"]
    check(usage == result["usage"] and attempts[-1]["usage"] is not None, "用量缺失或不一致")
    inputs, outputs = usage["input_tokens"], usage["output_tokens"]
    check(inputs > 0 and outputs > 0 and usage["total_tokens"] == inputs + outputs, "Token 统计不符")
    known = sum(a["usage"]["total_tokens"] for a in attempts if a["usage"] is not None)
    check(known == usage["total_tokens"], "尝试明细与总消耗不符")
    ttft, latency = trace["ttft_ms"], trace["latency_ms"]
    check(0 <= ttft <= latency, "TTFT 或延迟无效")
    return (
        f"模型={model} 协议={PROTOCOLS[model]} 发送={len(attempts)} "
        f"输入={inputs} 输出={outputs} 总量={known} TTFT={ttft}ms 总延迟={latency}ms"
    )


def verify_case(client: httpx.Client, model: str, case: str) -> bool:
    request_id = "-"
    expected = f"{model}/{case} 预期={PROTOCOLS[model]} + 200 + 成功 Trace"
    body = {"model": model, "allow_fallback": False, "max_output_tokens": 256, **CASES[case]}
    try:
        with client.stream("POST", "/v1/llm", json=body) as response:
            candidate = response.headers.get("x-request-id", "")
            if re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", candidate):
                request_id = candidate
            check(response.status_code == 200, f"HTTP {response.status_code}")
            check(request_id != "-", "缺少合法的 X-Request-ID")
            if case == "stream":
                result = parse_stream(response, request_id)
            else:
                result = json.loads(response.read())
                check(result["request_id"] == request_id, "响应请求 ID 不匹配")
                if case == "json":
                    check(result["parsed"]["ok"] is True, "未得到预期的 JSON 对象")
                else:
                    check(bool(result["content"].strip()), "返回文本为空")
        trace = client.get(f"/v1/traces/{request_id}")
        check(trace.status_code == 200, f"Trace HTTP {trace.status_code}")
        actual = verify_trace(trace.json(), result, model, case)
    except (CheckFailed, httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
        message = str(exc) if isinstance(exc, CheckFailed) else type(exc).__name__
        print(f"[FAIL] {expected} 实际={message} request_id={request_id}")
        return False
    print(f"[PASS] {expected} 实际={actual} request_id={request_id}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="运行离线 pytest（默认）")
    modes.add_argument("--live", action="store_true", help="验证已启动的网关，可能产生真实模型费用")
    parser.add_argument("--base-url", type=local_url, default="http://127.0.0.1:8000", help="本机网关地址")
    args = parser.parse_args()
    if not args.live:
        print("离线验收，检查协议、模板、结构化结果、流式、恢复、限流及用量。未验证真实模型。", flush=True)
        return subprocess.run([sys.executable, "-m", "pytest", "-v", "-s", "tests"], cwd=ROOT).returncode

    key = os.getenv("GATEWAY_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        print("未验证真实模型，请设置有效的 GATEWAY_API_KEY 并启动本机网关。", file=sys.stderr)
        return 2
    print("真实验收，向本机网关发送六个请求，可能产生上游费用。", flush=True)
    with httpx.Client(
        base_url=args.base_url,
        headers={"Authorization": f"Bearer {key}"},
        trust_env=False,
        follow_redirects=False,
        timeout=httpx.Timeout(45, connect=3),
    ) as client:
        passed = sum(verify_case(client, model, case) for model in PROTOCOLS for case in CASES)
    print(f"真实验收通过 {passed}/6")
    return 0 if passed == 6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
