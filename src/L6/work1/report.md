# L6 作业1：智能体系统的代码研读与改造——Pi 的输出截断处理

**核心结论：Pi 对“截断的工具调用”已有 fail-fast 保护，但纯文本被 `length` 截断时会静默结束；本次补丁在 `agent-loop.ts` 注入一次“继续”消息，并加了单次续写保护。故障测试从 `expected 1 to be 2` 的失败变为通过；补了 HTTP provider 层 `finish_reason=length` 集成测试、连续截断与正常停止回归测试后，`packages/agent` 全量 7 个测试文件、100 个测试全部通过。**

## 1. 任务与仓库版本

作业要求选择一个开源主项目，完成“代码定位 → 受控故障 → 最小补丁 → 回归复验”的工程过程。本次选择 Pi 为主项目，OpenClaw 与 DeepSeek Harness（DSH）做同一机制的设计对读。

| 项目 | 版本/提交 | 作用 |
|---|---|---|
| Pi | v1.6.0 / faac585 | 主项目：小内核、参数校验、工具事件 |
| OpenClaw | v2026.11.7 / e31bbf0 | 对读：常驻任务、调度、状态持久化 |
| DeepSeek Harness | dsh-v0.2.3-alpha.2 / 4b399c3 | 对读：插件装配、执行管线、事件回放 |

源码放在 `third_party/{pi,openclaw,dsh}`，采用 `--depth 1 --filter=blob:none --sparse` 稀疏克隆；只读取需要的目录，不写 G 盘。完整路径与行号见 [notes/code-map.md](notes/code-map.md)；小组分工、两周时间线与预设答辩问答见 [defense.md](defense.md)。

## 2. 代码路径与缺口

### 2.1 正常路径

Pi 的主循环在 `packages/agent/src/agent-loop.ts`：

- `agentLoop`（第47行）/ `runAgentLoop`（第111行）→ `runLoop`（第176行）。
- 每轮请求后，第267行从 assistant 消息中过滤 `toolCall`。
- 第279行：若 `stopReason === "length"`，调用 `failToolCallsFromTruncatedMessage`（第505行），把该消息里的每个工具调用都标记为错误，避免用可能截断的参数执行；否则调用 `executeToolCalls`。
- 工具执行会依次发出 `tool_execution_start`、`tool_execution_end` 与 `toolResult` 消息。

这条路径的假设是：**输出被截断时，至少能解析出工具调用**。于是可以给每个调用返回一条“未执行，请重新发起”的错误结果。

### 2.2 缺口

如果模型只是输出了一段长文本、在 token 上限处被截断，消息里**没有工具调用**，那么：

- `toolCalls.length === 0`，不会进入 `failToolCallsFromTruncatedMessage`；
- 也不会进入 `executeToolCalls`；
- 循环把这条部分回答当成完成回合，`turn_end` 后直接 `agent_end`。

结果是用户看到半句话，模型没有机会续写，也没有任何错误提示。这是“观测缺口”，不是参数校验 bug：工具调用的保护已经存在，纯文本截断没有被覆盖。

## 3. 故障注入与复现

新增测试 `test/length-continuation.test.ts` 覆盖三件事：

- 第一次 mock 响应：assistant 文本 `part one`，`stopReason: "length"`；第二次 `part two`、`stopReason: "stop"`。期望模型调用 2 次，transcript 含 `part one`、一条包含 “truncated” 的续写 user 消息和 `part two`。
- 连续两次都返回 `length` 时，只续写一次（总共 2 次模型调用）就结束，验证守卫不会无限续写。
- 正常 `stop` 时不额外续写（只调用 1 次）。

此外新增 `test/provider-length-integration.test.ts`：启动一个本地 OpenAI-compatible HTTP 服务，按真实 SSE 协议返回 `finish_reason=length` 和 `finish_reason=stop`，通过 Pi 的 provider 层（`streamSimple` + `Agent`）验证第一次响应被截断后会发出第二次 HTTP 请求，且第二次请求中带有续写指令。

**补丁前**（`evidence/before.txt`）：

```
AssertionError: expected 1 to be 2
Test Files  1 failed (1)
Tests       1 failed (1)
```

即：只调用 1 次，循环静默结束，缺口复现。

**补丁后**（`evidence/after.txt`，完整输出）：

```
Test Files  7 passed (7)
Tests       100 passed (100)
Duration    2.08s
```

其中包含原有的 5 个测试文件，以及新增的 `length-continuation.test.ts` 和 `provider-length-integration.test.ts`。

## 4. 最小补丁

补丁在 `third_party/pi/packages/agent/src/agent-loop.ts` 增加两处：

1. 第190行：在每轮内层循环增加 `lengthContinuationUsed` 标志，保证最多续写一次。
2. 第288行：在工具调用分支之后增加 `else if (message.stopReason === "length" && !lengthContinuationUsed)`：

```ts
} else if (message.stopReason === "length" && !lengthContinuationUsed) {
    lengthContinuationUsed = true;
    const continuation: AgentMessage = {
        role: "user",
        content:
            "The previous response was truncated by the output token limit. Continue exactly where it stopped; do not repeat the beginning.",
        timestamp: Date.now(),
    };
    await emit({ type: "message_start", message: continuation });
    await emit({ type: "message_end", message: continuation });
    currentContext.messages.push(continuation);
    newMessages.push(continuation);
    hasMoreToolCalls = true;
}
```

**为什么直接写上下文，而不是 `pendingMessages.push(...)`？** 第一次实现用了 `pendingMessages`，测试仍然只调用 1 次。原因是 turn 结束前会执行：

```ts
pendingMessages = (await config.getSteeringMessages?.()) || [];
```

`getSteeringMessages` 未配置时，这个赋值会把刚注入的消息覆盖成空数组。直接写入 `currentContext` / `newMessages`，并置 `hasMoreToolCalls = true`，才能让内层循环稳定进入下一轮。这是一个真实的实现不变量，也是补丁过程中最有价值的发现。

补丁文件：[patches/0001-length-continuation.patch](patches/0001-length-continuation.patch)（328 行，包含源码修改、两个测试文件和 `package.json` 依赖声明）。

## 5. 回归与验证

- **原有行为**：`agent-loop.test.ts` 40 个测试全部通过，包括“截断的工具调用不执行”的既有测试；新增分支只在 `toolCalls.length === 0` 时触发，不改变工具有关路径。
- **新增行为**：文本截断时只续写一次；第二次仍是 `length` 时不继续，避免无限循环；正常 `stop` 不受影响。
- **provider 集成**：本地 OpenAI-compatible HTTP 服务按 SSE 返回 `finish_reason=length` → `stop`，Agent 实际发出两次 HTTP 请求，第二次请求携带续写消息。
- **全量测试**：`npx vitest --run` 共 7 个测试文件、100 个测试全部通过。此前缺失的 `packages/ai/src/providers/data/*.json`（43 个数据文件加 `.manifest.json`）已从本地安装的 `pi-ai` 包 `dist/providers/data` 补齐，两个测试文件不再在收集阶段失败。

## 6. 设计对比：Pi / OpenClaw / DSH

| 维度 | Pi | OpenClaw | DSH |
|---|---|---|---|
| 持久化单位 | 进程内事件流 + transcript | cron job/run + 持久化 run history | durable session + inbox event log |
| 重复执行 | 单进程内由循环控制 | `active-jobs.ts` 跟踪执行，`bindCronJobAdmittedRun` 绑定 exact admission；reload 后仍去重 | 原子 claim + durable turn，重试复用已提交历史 |
| 失败处理 | fail-fast：截断工具调用全部报错 | admission/authority + completion status（`succeeded/failed/unknown`） | rollback 初始化 + resume + event replay |
| 恢复能力 | 单次会话内继续 | 常驻任务可恢复 | 断点/resume，事件可重放 |
| 代价 | 内核小，跨进程恢复弱 | 状态机复杂，测试成本高 | 插件/事件模型重，学习曲线高 |

**对读结论：**

- Pi 把“失败”当作一次事件，强调小内核和快速返回；本补丁延续这个哲学：只多问一次“继续”，不引入持久化状态。
- OpenClaw 把“失败”当作状态机问题：先 admit 一次运行，再用 active marker 与 completion status 保证不重复、可判定。它适合常驻任务，但状态与测试成本明显更高。
- DSH 把“失败”当作可回放事件：inbox 变更、assistant 消息、resume 都落到 durable session；重试复用已提交历史。它适合跨会话/跨重启，但把“一切都变成插件与事件”。

因此，本次补丁适合 Pi 的定位；若要解决跨进程的截断恢复，应借鉴 OpenClaw/DSH 的 admission 与 durable history，而不是继续在小内核里堆状态。

## 7. 结论与下一步

本次完成了一个可复验的最小工程闭环：定位 `agent-loop.ts` 的截断分支，构造“纯文本截断”故障，复现静默结束，补一次续写，补齐 HTTP provider 集成与守卫测试，跑通 `agent` 包全量 7 个测试文件、100 个测试。补丁的价值不在代码量，而在发现了 `pendingMessages` 会被 steering 轮询覆盖这一实现不变量。

**局限：** 没有接真实厂商的远程 API，provider 集成测试用的是本地 OpenAI-compatible HTTP 服务（验证了 SSE 与 `finish_reason` 协议层，不验证真实模型的截断行为）；只续写一次，重复截断时仍会结束；未深入对读 Claude Code 公开材料；未组成真实 2–3 人小组。

**下一步：** 接一个真实 provider（带凭证、真实模型和 token 限制）做 `finish_reason=length` 端到端验证；把“续写一次仍截断”转成用户可见警告；在 `coding-agent` 的事件总线里补一个 `turn_truncated` 事件，供 UI 与遥测消费。

## 附录：复现命令

```bash
# 依赖（在 packages/agent 内，使用已发布的 pi-ai/schema/telemetry）
cd third_party/pi/packages/agent
npm install --ignore-scripts --workspaces=false --no-audit --no-fund
# 补齐测试所需的生成模型数据（复制自已安装的 pi-ai 包）
cp -a node_modules/@earendil-works/pi-ai/dist/providers/data/. ../ai/src/providers/data/
npx vitest --run

# 证据
src/L6/work1/evidence/before.txt
src/L6/work1/evidence/after.txt
src/L6/work1/patches/0001-length-continuation.patch
```
