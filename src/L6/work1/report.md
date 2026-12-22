# L6 P178–194 智能体循环中的输出截断处理：故障注入与最小修复

## 任务与验收条件

PPT 第 178–194 页是一道建议必做的小组作业（2–3 人一组），要求把一个可观察行为接到真实程序的执行路径上，完成“固定版本与入口 → 正常路径 → 受控故障 → 最小补丁 → 回归复验 → 跨框架对比”。每个结论都要能对应到固定提交中的路径、符号、测试或产物。

我选的可观察行为是 **Pi v1.6.0 在模型输出被 token 上限截断时的处理**。验收条件在动手前定为：

| 验收项 | 可观察标准 | 对应证据 |
|---|---|---|
| 正常工具路径 | 模型返回工具调用时，工具被执行，结果写回 transcript | `agent-loop.test.ts` 的“should handle tool calls and results”；`evidence/normal.txt` |
| 截断工具调用保护 | `stopReason=length` 且带工具调用时，调用全部标记失败、不执行 | `agent-loop.test.ts` 的“should not execute tool calls from a length-truncated assistant message”；`evidence/tool_truncation.txt` |
| 纯文本截断故障 | 补丁前只调用 1 次模型并静默结束；补丁后调用 2 次，transcript 包含 `part one`、续写消息和 `part two` | `evidence/before.txt`、`evidence/after.txt`、`test/length-continuation.test.ts` |
| 续写次数守卫 | 连续两次返回 `length` 时最多续写一次，避免无限循环 | `test/length-continuation.test.ts` 的“stops after one continuation…” |
| 正常停止 | `stopReason=stop` 时不追加续写，只调用 1 次模型 | `test/length-continuation.test.ts` 的“does not add a continuation…” |
| HTTP provider 集成 | 本地 OpenAI-compatible SSE 服务返回 `finish_reason=length` → `stop`，Agent 发出 2 次 HTTP 请求，第 2 次请求体含续写指令 | `test/provider-length-integration.test.ts`、`evidence/provider_integration.txt` |
| 全量回归 | `packages/agent` 7 个测试文件、100 个测试全部通过 | `evidence/after.txt` |

## 版本与调用路径

固定版本：Pi v1.6.0（`faac585`）；对读 OpenClaw v2026.11.7（`e31bbf0`）和 DeepSeek Harness `dsh-v0.2.3-alpha.2`（`4b399c3`）。

Pi 的正常调用路径在 `packages/agent/src/agent-loop.ts`：

- `agentLoop`（第 47 行）→ `runAgentLoop`（第 111 行）→ `runLoop`（第 172 行）。
- 每轮请求后，第 269 行从 assistant 消息中过滤出 `toolCall`。
- 若 `toolCalls.length > 0`：`stopReason === "length"` 时走 `failToolCallsFromTruncatedMessage`（第 505 行），把截断消息里的每个工具调用标成错误结果而不执行；否则走 `executeToolCalls`（第 535 行起），结果以 `toolResult` 形式写回上下文。
- 既有保护只覆盖 `toolCalls.length > 0` 的路径。若 `toolCalls.length === 0` 且 `stopReason === "length"`，补丁前循环会落到 `turn_end` → `agent_end`，把半截文本当成完整回合结束。

正常基线用现有测试“should handle tool calls and results”验证：模型返回工具调用后，`tool_execution_start/end` 事件和 `toolResult` 都出现，测试通过（`evidence/normal.txt`）。

## 故障注入与复验

`test/length-continuation.test.ts` 构造了一个单变量模拟流：第一次返回 `stopReason="length"`、纯文本 `part one`；第二次返回 `stopReason="stop"`、`part two`。补丁前（只放了测试、未改循环）结果是：

```text
AssertionError: expected 1 to be 2
Test Files  1 failed (1)
Tests       1 failed (1)
```

即循环只调用 1 次模型就静默结束（`evidence/before.txt`）。补丁后同一测试通过：调用 2 次，transcript 中出现 `part one`、一段包含 “truncated” 的续写 user 消息和 `part two`。

复验分三层：

1. **单元测试**：`test/length-continuation.test.ts` 覆盖一次续写、连续两次 `length` 的守卫、正常 `stop` 不续写。
2. **HTTP provider 集成**：`test/provider-length-integration.test.ts` 启动本地 OpenAI-compatible HTTP 服务，按 SSE 返回 `finish_reason=length` 和 `finish_reason=stop`，通过 Pi 的 `streamSimple` + `Agent` 发出真实 HTTP 请求，断言请求数为 2，且第二次请求体包含续写指令（`evidence/provider_integration.txt`）。
3. **回归与全量测试**：截断工具调用的既有测试仍通过（`evidence/tool_truncation.txt`）；补齐缺失模型元数据后，`packages/agent` 全量 7 个测试文件、100 个测试通过（`evidence/after.txt`）。

## 最小补丁与关键取舍

补丁在 `packages/agent/src/agent-loop.ts`，并在 `patches/0001-length-continuation.patch` 中保存：

1. 第 190 行：每轮内层循环增加 `lengthContinuationUsed` 标志，保证最多续写一次。
2. 第 288 行：在工具调用分支之后增加 `else if (message.stopReason === "length" && !lengthContinuationUsed)`：构造一条 user 续写消息，发出 `message_start/message_end` 事件，写入 `currentContext.messages` 和 `newMessages`，并置 `hasMoreToolCalls = true`。

有三条关键取舍：

- **只续写一次，而不是循环到 `stop`**：避免模型卡在 token 上限无限续写；代价是持续截断时用户仍只看到部分答案。测试“stops after one continuation…”验证最多续写一次。
- **只在没有工具调用时触发**：带工具调用的截断继续走原有的 `failToolCallsFromTruncatedMessage`，不改变“截断参数不能执行”的保护；既有测试“should not execute tool calls from a length-truncated assistant message”仍通过。
- **直接写 `currentContext`/`newMessages`，不写 `pendingMessages`**：第一次实现把续写消息放进 `pendingMessages`，测试仍然只调用 1 次模型；原因是 turn 结束前 `pendingMessages = (await config.getSteeringMessages?.()) || []` 会把它重新赋值覆盖。改为直接写上下文并在循环继续时携带续写消息后才通过。这是一次实际的错误预测修正，也是补丁中最有价值的发现。

补丁除循环分支外还包含两个新增测试文件；`patch` 另含 `package.json` 对 `@earendil-works/pi-telemetry` 的依赖声明，因为测试运行需要该 workspace 包。核心源码改动只在 `agent-loop.ts` 的两处。

## 跨框架同机制对读

对读材料来自仓库固定版本下的已拉取源码，不是实跑复现：

- **Pi**：小内核、进程内事件流；失败在单次 `agentLoop`/`runLoop` 内处理。本次补丁只增加一次 `length` 续写，不引入持久化状态。
- **OpenClaw**：已读 `src/cron/active-jobs.ts` 的 `bindCronJobAdmittedRun`/`captureCronJobMessageAuthority` 与 `src/cron/completion-status.ts` 的 `resolveCronCompletionStatus`，以及 `cron-state-contracts.e2e.test.ts` 的 reload 去重测试；它把失败/重复执行放在 cron admission、run history 和完成状态层。
- **DeepSeek Harness（DSH）**：已读 `packages/core/agent-loop/README.md` 与 `packages/core/agent-loop/src/agent.ts` 中的 durable session、inbox event、回滚初始化和 resume 逻辑；它把失败恢复放在持久会话与事件回放层。

严格说，OpenClaw 和 DSH 的已拉取目录里没有找到与 Pi “纯文本 `length` 注入续写”完全等价的分支：它们把同一类可靠性问题放在调度/会话状态层处理。因此这里能支持的是架构层面取舍——局部续写适合 Pi 这种单次交互小内核，跨重启/常驻任务需要 admission、run history 或 durable session；不能把它写成两套框架的实跑对照。Claude Code 公开材料也没有深入对读，这是覆盖上的不足。

## 个人与模型分工、局限

我负责选择 Pi 的截断缺口、固定版本、阅读主循环关键分支、设计模拟故障、编写测试与补丁、补齐模型数据类型并逐项核对数字；大模型辅助检索部分符号、解释不熟悉的 API 和起草报告文字。报告中的关键主张都对照了源文件、测试名称和实际输出（`evidence/*.txt`），没有把模型生成的解释直接当作运行结果。

局限有四点：其一，这次是单人完成的可复现切片，原作业要求的 2–3 人真实协作和现场答辩没有完成；`defense.md` 只给出分工建议、时间线和预设问答，不能替代真实小组验证。其二，provider 集成是本地 OpenAI-compatible HTTP 服务，验证了 SSE 与 `finish_reason` 协议层，但没有接真实厂商 API 和真实 token 上限。其三，补丁只续写一次，重复截断仍会结束。其四，OpenClaw/DSH 只做了代码级对读，没有实跑同一截断故障；Claude Code 未深入对读。

下一步应接一个带凭证的真实 provider 做 `finish_reason=length` 端到端验证，把续写次数和截断原因写入 `coding-agent` 事件总线/遥测，并请小组同伴复核补丁、证据映射表与答辩问题。

## 结论

Pi v1.6.0 对截断工具调用已有 fail-fast，但纯文本 `length` 截断会静默结束。构造单变量故障后，补丁前只调用 1 次模型且测试失败；补丁在一次截断后注入一条续写消息并限制最多一次，之后调用 2 次，新增测试、HTTP provider 集成测试、连续截断守卫、正常停止回归和既有截断工具保护均通过。`packages/agent` 全量 7 个测试文件、100 个测试通过；跨框架对读表明局部续写适合 Pi 的小内核，跨重启恢复需要持久状态层。

## 复现

完整入口见 [README.md](README.md)：先在 `third_party/pi/packages/agent` 安装依赖并补齐 `packages/ai/src/providers/data/` 的模型元数据，再依次运行正常工具调用、故障/修复测试、截断工具调用回归、HTTP provider 集成测试和全量测试；各命令对应的输出保存在 `evidence/`。

## 代码

https://github.com/virtualxiaoman/PKUcourseLLM/tree/main/src/L6/work1
