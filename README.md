# lk-llm-gateway

第一周作业，使用 Python、FastAPI 和 Pydantic 实现。调用方只访问 `POST /v1/llm`，修改 `model` 即可切换两种上游协议。网关负责鉴权、模板版本、JSON 校验、实时 SSE、模型独立限流、错误恢复和用量记录。

| 逻辑模型 | 实际模型 | 上游协议与路径 | 结构化生成 |
| --- | --- | --- | --- |
| `pro` | `deepseek-v4-pro` | [OpenAI Responses](https://api-docs.deepseek.com/zh-cn/guides/responses_api/) · `/responses` | `text.format` 原生 JSON / Schema，加本地校验 |
| `flash` | `deepseek-flash` | [Anthropic Messages](https://api-docs.deepseek.com/zh-cn/guides/anthropic_api/) · `/anthropic/v1/messages` | 提示约束，加本地校验 |

两个端点使用同一厂商的不同协议。[DeepSeek 模型说明](https://api-docs.deepseek.com/zh-cn/) 已将课程旧名 `deepseek-v4-flash` 指向新版 Flash。网关保留稳定的逻辑名，实际模型在 [gateway.yaml](gateway.yaml) 中配置。

## 1. 先跑离线验收

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.12。在仓库根目录执行以下命令。uv 按 `.python-version` 选择解释器，并按 `uv.lock` 安装依赖。

```bash
uv sync --frozen
uv run --frozen python scripts/verify.py --offline
```

离线验收不需要模型密钥，不访问外部模型。测试使用临时 SQLite 数据库，会在 `127.0.0.1` 的随机端口短暂启动 Uvicorn 和模拟上游，需要允许本地监听。脚本打印测试名称、关键请求 ID、预期和实际结果，失败时退出码非零。它还通过本机 HTTP 跑一遍下文六个联调用例。模拟响应只能证明网关行为，供应商可用性需另跑第 4 节。

## 2. 启动服务

首次使用时复制配置样例，在本机编辑 `.env`。已有配置可直接沿用。环境文件和默认运行数据库均已加入 Git 忽略规则。

```bash
cp -n .env.example .env
```

- `GATEWAY_API_KEY` 由你为本地网关设置，建议使用随机长字符串。调用方只需这个密钥。
- `DEEPSEEK_API_KEY` 取自 [DeepSeek 开放平台](https://platform.deepseek.com/)，仅供网关调用上游。两个密钥应不同。
- `GATEWAY_CONFIG` 默认指向仓库的 `gateway.yaml`。自定义时可复制成 `gateway.local.yaml` 并修改环境变量，模板和数据库的相对路径基于该配置文件解析。

```bash
uv run --frozen --env-file .env uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

服务启动时检查配置、密钥和模板，不会发起付费探测。访问 [交互文档](http://127.0.0.1:8000/docs) 后通过 Authorize 输入网关密钥。以下命令在另一个终端运行，先将与服务端相同的网关密钥导入当前终端，示例只从本地受信任的 `.env` 读取这一项。

```bash
export GATEWAY_API_KEY="$(uv run --frozen --env-file .env python -c 'import os; print(os.environ["GATEWAY_API_KEY"])')"
BASE=http://127.0.0.1:8000
AUTH="Authorization: Bearer $GATEWAY_API_KEY"
curl -sS "$BASE/healthz"
curl -sS -H "$AUTH" "$BASE/v1/models"
```

## 3. 调用示例

`messages` 和 `prompt` 二选一。直接消息只接受 user / assistant 文本，最后一条必须是 user。系统规则由网关维护。可选的 `run_id`、`step_id`、`trace_id` 由 Agent 传入，独立调用可省略。未传 `trace_id` 时网关自动生成。所有 `/v1/` 接口都需要网关密钥。

### 普通文本和模型切换

```bash
curl -sS -i "$BASE/v1/llm" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"model":"pro","messages":[{"role":"user","content":"用一句话解释什么是 Agent Loop"}],"max_output_tokens":256,"run_id":"run-01","step_id":"step-01"}'

curl -sS "$BASE/v1/llm" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"model":"flash","messages":[{"role":"user","content":"用一句话解释什么是 Agent Loop"}],"max_output_tokens":256}'
```

成功响应的 `content` 是正文，`requested_model` 和 `actual_model` 分别表示请求与实际使用的逻辑模型。响应头 `X-Request-ID` 与正文 `request_id` 一致。固定模型为默认模式，允许切换时增加 `"allow_fallback":true`。

### SSE 与版本化模板

```bash
curl -N -i "$BASE/v1/llm" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"model":"flash","stream":true,"allow_fallback":true,"prompt":{"name":"explain","version":"v2","variables":{"topic":"首 Token 延迟"}}}'
```

把 `version` 改为 `v1` 可切换至一句话解释，`v2` 使用两点解释。省略版本时使用 [模板清单](prompts/registry.yaml) 中的 `active`。模板只在启动时加载，发布新版本时保留旧文件并修改清单，重启后生效。变量只在用户消息中渲染一次。沙箱、变量类型与长度限制降低模板注入风险，业务授权仍由调用方执行。

每个 SSE 帧含事件名及 JSON 数据。按 `seq` 拼接 `content.delta` 的 `delta`。只有 `response.completed` 表示完成，包含用量和延迟。流中出现 `response.failed` 或缺少完成事件时，已收到的内容只能视为部分结果。客户端断开时网关取消上游，记录 `cancelled`。首段正文发出前可恢复临时故障，发出后不会换模型重写。

### JSON 对象和注册的 Pydantic Schema

```bash
curl -sS "$BASE/v1/llm" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"model":"flash","messages":[{"role":"user","content":"提取城市和日期，返回 JSON 对象。周五去上海。"}],"response_format":{"type":"json_object"}}'

curl -sS "$BASE/v1/llm" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"model":"pro","prompt":{"name":"knowledge_decision","version":"v2","variables":{"question":"报销需要哪些资料？","context":"现行政策要求提供行程单和发票。"}},"response_format":{"type":"json_schema","schema_ref":"agent_decision@v1","require_native":true}}'
```

结构化响应直接读取 `parsed` 对象。`json_object` 拒绝围栏、前后说明、重复键、数组及非标准数字。`knowledge_decision` 已绑定 `agent_decision@v1`，也可省略 `response_format` 继承该约束。业务决策只允许以下两种组合。

| action | query | answer |
| --- | --- | --- |
| `search_docs` | 非空查询 | null |
| `finish` | null | 非空答案 |

`require_native=true` 只允许原生约束。Flash 固定模式不支持该要求。网关对两个模型的结果都做本地验证。第一周不支持流式 JSON，以下请求应在调用上游前返回 422，`attempts=0`。

```bash
curl -i "$BASE/v1/llm" -H "$AUTH" -H 'Content-Type: application/json' \
  -d '{"model":"pro","stream":true,"messages":[{"role":"user","content":"输出 JSON"}],"response_format":{"type":"json_object"}}'
```

### 查询一次调用及聚合指标

```bash
REQUEST_ID='替换为上面返回的 req_...'
curl -sS -H "$AUTH" "$BASE/v1/traces/$REQUEST_ID"
curl -sS -H "$AUTH" "$BASE/v1/metrics"
```

- `attempt_details` 每次真实上游调用一条，含协议、动作、模型、上游请求 ID、耗时、错误和单价。模板版本、摘要和路由跳过原因在请求摘要中。普通日志和 SQLite 默认不保存正文或密钥。
- `ttft_ms` 从入口计到最终交付尝试的首个正文增量。上游心跳和推理块不计入。普通请求也从上游流聚合，客户端收到完整结果的时间通常更晚。`latency_ms` 包含重试、退避、修复和校验，截止于网关生成终态。
- `usage` 累加各次已知消耗，`final_usage` 仅含最后成功结果，二者不要相加。输入含缓存，输出含推理。断流未报告消耗时看 `usage_status` 和 `cost_status`。成本不完整时 `estimated_total_cost` 为空，`known_cost` 为已知小计。
- `/v1/metrics` 分别统计请求和上游发送，含分类 Token、成功与失败、429、重试、切换、修复、在途并发及 P50/P95 延迟。按当前网关密钥隔离查询，换密钥后不能直接查看旧记录。

## 4. 真实双模型验收

确认服务已按第 2 节配置真实上游并运行，在第二个终端执行以下命令。会发送六次网关请求，重试和修复可能带来额外上游费用。

```bash
uv run --frozen --env-file .env python scripts/verify.py --live
```

脚本固定模型并关闭切换，分别检查 Pro、Flash 的普通文本、实时流、JSON 对象，核对模板版本、协议、实际模型、请求 ID、用量和延迟。成功应看到六行 `[PASS]` 和 `6/6`。联调脚本只访问本机网关，可用 `--base-url http://127.0.0.1:9000` 改端口。缺网关密钥时退出码为 2，调用或断言失败时为 1。重试、熔断、限流和异常输出使用离线故障注入验证，避免故意耗尽真实配额。

| 验收项 | 可复查的离线证据 |
| --- | --- |
| 双协议、鉴权、Token 口径 | [协议测试](tests/test_adapters.py) 检查两种出站请求、分帧、用量、停止原因和错误映射 |
| 真实流式传输 | [本机 HTTP 测试](tests/test_stream_http.py) 在客户端读到首段前阻止模拟上游发送尾段，另测断连释放、六个联调场景 |
| 模板与结构化 | [模板测试](tests/test_prompts.py) 覆盖版本与摘要、缺参、恶意输入、严格 JSON、跨字段校验 |
| 退避、限流、切换、修复 | [网关集成测试](tests/test_gateway.py) 验证连续 503、Retry-After、Pro/Pro/Flash 的 200/429/200、调用方总限额、独立修复与共享截止时间 |
| 路由与熔断 | [路由测试](tests/test_routing.py) 检查配额恢复、别名共享、半开只放一个探测和能力过滤 |
| 可观测性与费用 | [账本测试](tests/test_ledger.py) 验证失败尝试单独计价、未知消耗、持久化与身份隔离 |

## 5. 策略与运行边界

配置见 [gateway.yaml](gateway.yaml)，设计推演见 [第一章设计稿](docs/week01-llm-gateway-design.md)。更改策略后重启服务。

| 策略 | 默认行为 |
| --- | --- |
| 调用预算 | 总时限 30 秒，连接 5 秒，首段 15 秒，随后正文空闲 10 秒。调用方的 `timeout_ms` 仅能缩短总时限 |
| 重试 | HTTPX 单次发送。原始生成含首次最多 4 次，有合格备用时每路最多 2 次。指数退避上界从 250 ms 翻倍，最大 2 秒，并加入随机抖动，遵守上游 `Retry-After` |
| 修复 | 仅完整输出校验失败后在同端点额外修复 1 次。最多 4 次生成加 1 次修复。拒答、截断、认证失败和已交付正文不进入修复 |
| 限流 | 每模型独立令牌桶及并发限制。一次外部请求在同一配额组最多扣一次入口令牌，每次发送都占并发名额。限流返回 429 和 `Retry-After` |
| 切换 | 显式允许后才选用合格备用模型并检查其额度。调用方总额度耗尽时不切换。不会把 Pro 的原生结构化约束降为提示约束 |
| 熔断 | 端点连续 5 次临时故障后打开 30 秒，冷却后单探测。认证、拒答、业务校验和 429 不计入故障次数 |
| 成本 | 按每次尝试的实际端点和价格快照估算。YAML 使用[高峰时段示例单价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)，不自动更新价格或判断节假日。以供应商账单为准 |

失败响应按 `error.code` 判断，`error.retryable` 表示是否适合稍后重新发起。常见情况有请求或能力不匹配 400/422、网关密钥错误 401、限流 429、上游密钥错误或无效输出 502、临时不可用 503 和超时 504。HTTP 已开始流式传输时检查 SSE 错误终态。

首版面向单进程教学环境。令牌桶、并发与熔断保存在内存，重启后重置。SQLite 持久化请求及尝试，指标按历史记录聚合。输入预算按 UTF-8 字节和协议余量保守估算，`max_total_tokens` 与 `max_cost` 是可选的发送前检查，无法替代服务商账单限额。生产多实例需改用共享状态与独立指标存储。

## 6. 源码阅读顺序

1. [入口及 SSE 交付](app/main.py) 与 [统一模型契约](app/models.py)
2. [模板注册、Schema 和修复](app/prompts.py)
3. [路由、令牌桶、熔断](app/routing.py) 与 [调用执行器](app/executor.py)
4. [厂商适配器](app/adapters/deepseek.py)、[协议编解码](app/adapters/codecs.py) 与 [SSE 解析](app/adapters/sse.py)
5. [请求 Trace](app/trace.py) 与 [SQLite 账本](app/ledger.py)

```bash
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -q
```
