# L6 P178–194 智能体循环中的输出截断处理

## 摘要

大语言模型的输出可能在达到 token 上限时被截断。如果截断消息里带有工具调用，智能体循环可以拒绝执行；如果消息只有纯文本，循环却可能把半句回答当成完整回合结束。本文以 Pi v1.6.0 为对象，构造“第一次返回 `length` 纯文本、第二次返回完整回答”的受控故障，检验这一缺口并提出局部修复：在检测到纯文本截断后注入一次续写消息，并用一次性的守卫限制续写次数。实验表明，修复前只调用 1 次模型并静默结束，修复后调用 2 次并在 transcript 中保留两段回答、续写消息和完整结果；连续截断、正常停止和截断工具调用保护等回归测试均通过，`packages/agent` 全量 7 个测试文件、101 个测试通过。对 OpenClaw、DeepSeek Harness 和 Claude Code v2.1.88 的对读表明，三者都把输出上限视为可识别的失败状态：OpenClaw 在 attempt 恢复层做带预算的一次续写，DSH 将 `max-tokens` 标为回合结束原因，Claude Code 的流式路径会扣留错误并最多自动续写 3 次；但 Claude Code 的非流式回退路径在 v2.1.299 之前仍会静默结束，说明缺口的关键在于截断状态是否被传播到循环。Pi 的局部单次续写是更轻量的一种实现。

## 1 问题与背景

智能体循环把模型的流式输出转换成可执行动作：正常工具路径中，模型返回 `toolCall`，循环执行工具、把结果写回上下文并继续下一轮；带有截断工具调用的消息则需要特殊保护，避免用不完整的参数执行工具。Pi 在 `packages/agent/src/agent-loop.ts` 中已经实现了后一种保护：当 `stopReason === "length"` 且消息包含工具调用时，循环调用 `failToolCallsFromTruncatedMessage`，把该消息中的每个工具调用标记为错误结果，而不执行它们。

这条保护留下了一个空白：当模型只输出一段纯文本、在 token 上限处被截断时，消息中没有任何 `toolCall`，现有的 `length` 分支不会触发。循环随后把这段不完整文本视为正常完成的回合，直接进入 `turn_end` 和 `agent_end`。用户会看到半句话，模型也没有机会继续生成。对一个以“把工作流、工具、状态和反馈接到真实执行路径”为目标的智能体系统来说，这是失败处理在单次交互内的缺口。

本文研究两个问题：纯文本 `length` 截断是否会让循环静默结束，以及能否在不改变既有截断工具保护的前提下，用最小改动让循环获得一次续写机会。进一步地，我把 Pi 的处理方式与 OpenClaw、DeepSeek Harness 以及 Claude Code v2.1.88 的输出上限处理比较，讨论局部续写、错误状态传播与持久化状态各自的适用范围。

## 2 方法与实验设计

### 2.1 对象与正常基线

主对象是 Pi v1.6.0（commit `faac585`），对读 OpenClaw v2026.11.7（`e31bbf0`）、DeepSeek Harness `dsh-v0.2.3-alpha.2`（`4b399c3`）以及 Claude Code CLI v2.1.88（公开源码镜像与官方错误文档）。Pi 的主路径为 `agentLoop` → `runAgentLoop` → `runLoop`：循环过滤 assistant 消息中的 `toolCall`，有工具调用时按 `stopReason` 走 `executeToolCalls` 或 `failToolCallsFromTruncatedMessage`，把结果以 `toolResult` 写回上下文。

正常基线使用已有的 `should handle tool calls and results` 测试：模型返回一次工具调用后，循环应执行工具、产生 `tool_execution_start`/`tool_execution_end` 事件和 `toolResult`，再返回最终回答。另一条基线是截断工具调用保护测试 `should not execute tool calls from a length-truncated assistant message`，用来确认新增逻辑不会改变原有行为。

### 2.2 故障注入

我使用一个可控的模拟流，把条件尽量压缩到一个变量：第一次 assistant 响应为纯文本 `part one`、`stopReason="length"`，消息里不含工具调用；如果循环提出第二次请求，第二次返回 `part two`、`stopReason="stop"`。补丁前先只运行该测试，观察循环是否只调用一次模型就静默结束；补丁后重复相同输入，检查模型调用次数、transcript 是否包含两段文本与续写消息，以及工具是否被误执行。

### 2.3 最小修复

修复放在 `runLoop` 内，核心是在工具调用分支之后增加纯文本截断分支：当 `stopReason === "length"`、没有工具调用、且本次内层循环尚未续写过时，构造一条 user 续写消息并发出 `message_start`/`message_end` 事件，把消息写入 `currentContext.messages` 和 `newMessages`，再把 `hasMoreToolCalls` 置为真，让循环进入下一轮。一个只生效一次的标记 `lengthContinuationUsed` 保证每轮最多续写一次，第二次仍是 `length` 时按原逻辑结束。

实现时有一条需要注意的约束：第一次把续写消息放进 `pendingMessages` 时，测试仍然只调用 1 次模型。原因是 turn 结束前会执行 `pendingMessages = (await config.getSteeringMessages?.()) || []`，未配置 steering 时会把刚注入的消息覆盖掉。把续写消息直接写入上下文和 `newMessages` 后问题才消失。这说明补丁不只是增加一个分支，还必须与循环原有的状态更新顺序一致。

### 2.4 验证设置

补充验证包括四部分：一是 `length-continuation.test.ts` 中的一次续写、连续两次 `length` 的守卫和正常 `stop` 不追加续写；二是本地 OpenAI-compatible HTTP 服务按 SSE 返回 `finish_reason=length` 再返回 `stop`，通过 Pi 的 `streamSimple` 与 `Agent` 检查实际 HTTP 请求次数和请求体；同一服务还测试了正常 `stop` 基线只发出 1 次请求且不追加续写；三是既有的截断工具调用保护测试；四是补齐稀疏克隆缺少的模型数据文件后，运行 `packages/agent` 全量测试。

## 3 结果

正常基线与截断工具调用保护测试均通过。补丁前的纯文本截断测试失败，断言 `expected 1 to be 2`，即循环只请求了一次模型就结束。加入修复后的结果如下：

| 条件 | 模型调用次数 | 结果 |
|---|---:|---|
| 补丁前 | 1 | 测试失败，循环静默结束 |
| 补丁后 | 2 | transcript 含 `part one`、续写消息和 `part two` |
| 连续两次 `length` | 2 | 只续写一次后结束 |
| 正常 `stop` | 1 | 不追加续写 |
| 本地 HTTP provider 集成 | 2 次 HTTP 请求 | 第二次请求体包含续写指令 |
| 全量回归 | — | 7 个测试文件、101 个测试通过 |

在模拟流中，补丁后的 transcript 不仅保留了第一段 `part one` 和第二段 `part two`，还包含一条说明前文被截断并要求继续的 user 消息，这与循环实际发出的请求一致。HTTP provider 集成测试确认，修复并不依赖内存中的 `createAssistantMessageEventStream` 模拟：通过 SSE 收到 `finish_reason=length` 后，Agent 会真正发出第二次请求，且第二次请求带上了续写消息。同一测试文件中的正常停止基线则只发出 1 次请求并返回完整答案，说明续写分支只在 `finish_reason=length` 时触发。

## 4 讨论

这个修复解决的是单次响应被截断后的静默结束。它把“截断后还能不能再问一次”放在 agent loop 的事件层处理，不引入新的持久化状态，因而与 Pi 的小内核定位一致。只续写一次而不是循环到 `stop`，避免了模型在 token 上限处无限循环；代价是持续截断时用户仍可能只看到部分答案。只在没有工具调用时触发，则保留了原有的 fail-fast 保护：带工具调用的截断仍然全部报错、不执行。

`pendingMessages` 被 steering 逻辑覆盖的现象是这次实验中最有价值的实现发现。它说明在一个有状态循环里，补丁的有效性不仅取决于分支条件是否正确，还取决于消息写入时机和状态更新顺序。这个发现也解释了为什么第一次实现看起来逻辑正确，实际却完全没有改变模型调用次数。

为了比较四个系统的处理方式，我把关键差异整理如下：

| 系统 | 截断如何被识别 | 后续动作 | 状态与提示 | 所在层 |
|---|---|---|---|---|
| Pi（原版/本次补丁） | 原版 agent loop 无纯文本 `length` 分支；补丁检查 `stopReason === "length"` 且无工具调用 | 补丁注入一次续写消息，守卫最多 1 次 | transcript 保留续写消息；原版静默结束 | `runLoop` 内 |
| OpenClaw | `isSettledTurnCutOffByOutputLimit` 检查 `stopReason === "length"`，对应 `output_limit` | `resolveSettledToolTerminalContinuation` 安排续写，恢复层有单次预算 | `recordOutputLimitNotice` 记录 `max_output_tokens` 运行时提示 | attempt/failover runner |
| DeepSeek Harness | `stream.ts` 将 `length` 映射为 `{ kind: "max-tokens" }` | 不自动续写；外部 steering 消息可继续 | `turn/end` 原因为 `max-tokens`，不是 `completed` | agent-loop 状态/事件 |
| Claude Code v2.1.88 | 流式 `stopReason === "max_tokens"` 生成 `apiError: "max_output_tokens"` 错误 | `query.ts` 扣留错误并注入续写消息，最多 3 次，可选 8k→64k 升级重试 | 流式路径有显式错误与恢复；非流式回退只记录 stopReason | query/API 层；非流式回退在 v2.1.299 前静默结束 |

Pi 的补丁最接近 OpenClaw 的“单次续写预算”，但放在更轻量的循环内，没有 runner 恢复层和运行时提示。DeepSeek Harness 选择把 `max-tokens` 暴露为回合结束原因，由外部 steering 决定是否继续；Claude Code 则在流式路径上做了更完整的自动恢复（最多 3 次），但它的非流式回退路径在 v2.1.299 之前没有沿用 `max_output_tokens` 标记，被截断的回复会像完整回复一样结束轮次。

Claude Code 这个历史缺口与 Pi 的原始缺口形态相同：某一类执行路径没有把“输出到上限”传播给循环。四套系统的共同点是先把截断变成可识别的失败状态：有的自动续写（Pi 补丁、OpenClaw、Claude Code 流式路径），有的交给上层或用户（DSH、Claude Code 文档中的 `continue`）。差别在于恢复发生的位置和状态是否需要跨重启保留。

本次验证覆盖正常工具路径、纯文本截断、截断工具保护、连续截断守卫、正常停止和 HTTP provider 集成。provider 是本地 OpenAI-compatible 服务，验证的是 SSE 与 `finish_reason` 协议层，尚未接入远程厂商 API 和真实 token 上限；补丁只续写一次，重复截断仍会结束。OpenClaw、DSH 和 Claude Code 均为源码/文档级对读，没有运行其完整测试或复现历史版本行为（Claude Code 使用的是公开 v2.1.88 源码镜像和官方错误文档）。原作业为 2–3 人小组作业，本次交付为单人可复现切片；分工建议、时间线和预设问答见 `defense.md`。

## 5 结论

Pi v1.6.0 已经对截断的工具调用做了 fail-fast，但纯文本 `length` 截断会让循环把半截回答当成完整回合。针对这一缺口，在检测到纯文本截断后注入一次续写消息并用一次性守卫限制续写次数，可以在不改变既有工具保护的前提下修复静默结束。实验上，补丁前测试只调用 1 次模型并失败，补丁后调用 2 次并通过；连续截断、正常停止、截断工具调用保护和本地 HTTP provider 集成测试均通过，`packages/agent` 全量测试达到 7 个测试文件、101 个测试通过。实验也表明，实现补丁必须尊重循环的状态更新顺序，而跨重启恢复应交给 OpenClaw/DSH 那样的持久状态层。

## 附录

**固定版本与关键位置**

| 项目 | 版本 | 关键路径/符号 |
|---|---|---|
| Pi | v1.6.0 / faac585 | `packages/agent/src/agent-loop.ts`：`agentLoop`（L47）、`runAgentLoop`（L111）、`runLoop`（L172）、`failToolCallsFromTruncatedMessage`（L505） |
| OpenClaw | v2026.11.7 / e31bbf0 | `src/agents/embedded-agent-runner/run/incomplete-turn-recovery.ts`、`session-prompt-state.ts`、`attempt-recovery.test.ts` |
| DeepSeek Harness | dsh-v0.2.3-alpha.2 / 4b399c3 | `packages/llm/llm-pi-ai/src/stream.ts`、`packages/core/agent-loop/src/agent.ts`、`tests/loop.spec.ts` |
| Claude Code CLI | v2.1.88（公开源码镜像） | `src/query.ts`（`MAX_OUTPUT_TOKENS_RECOVERY_LIMIT`、`isWithheldMaxOutputTokens`）、`src/services/api/claude.ts`（`stopReason === "max_tokens"`、`MAX_NON_STREAMING_TOKENS`）；官方文档 “Response exceeded the output token maximum” |

**材料来源**：Claude Code v2.1.88 使用公开源码镜像 `Liuq24/claude-code-source-code`（2026-12-22 读取）；官方行为核对使用 `code.claude.com/docs/zh-CN/errors` 的 “Response exceeded the output token maximum” 一节（2026-12-22 读取）。

**主张与证据对应**

| 主张 | 代码/符号 | 测试或产物 |
|---|---|---|
| 正常工具调用会执行并写回结果 | `runLoop` 的 `executeToolCalls` 分支 | `test/agent-loop.test.ts` > `should handle tool calls and results`；`evidence/normal.txt` |
| 截断工具调用不执行 | `failToolCallsFromTruncatedMessage` | `test/agent-loop.test.ts` > `should not execute tool calls from a length-truncated assistant message`；`evidence/tool_truncation.txt` |
| 补丁前纯文本截断静默结束 | 修复前 `runLoop` 缺失纯文本 `length` 分支 | `evidence/before.txt`：`expected 1 to be 2` |
| 补丁后一次续写并拼接两段文本 | `agent-loop.ts` L190、L288 | `test/length-continuation.test.ts`；`evidence/after.txt` |
| 连续截断不会无限续写 | `lengthContinuationUsed` 守卫 | `test/length-continuation.test.ts` > `stops after one continuation…` |
| HTTP 层 `finish_reason=length` 触发第二次请求、正常 `stop` 只请求一次 | `streamSimple` + `Agent` | `test/provider-length-integration.test.ts`（2 个测试）；`evidence/provider_integration.txt` |
| 全量回归通过 | `packages/agent` | `evidence/after.txt`：7 test files、101 tests passed |

**关键运行记录摘要**

- `evidence/before.txt`（补丁前，`test/length-continuation.test.ts`）：`continues once instead of ending silently` 失败，`AssertionError: expected 1 to be 2`，1 failed (1)。
- `evidence/normal.txt`（正常工具调用基线）：`should handle tool calls and results` 通过（1 passed / 39 skipped）。
- `evidence/tool_truncation.txt`（截断工具调用保护）：`should not execute tool calls from a length-truncated assistant message` 通过（1 passed / 39 skipped）。
- `evidence/provider_integration.txt`（本地 HTTP provider）：2 个测试通过；`continues once after a real HTTP provider returns finish_reason=length` 与 `returns the answer with one HTTP request when the provider stops normally` 均通过。
- `evidence/after.txt`（全量回归）：`Test Files 7 passed (7)`，`Tests 101 passed (101)`；其中 `length-continuation.test.ts` 的 3 个测试和 `provider-length-integration.test.ts` 的 2 个测试均通过。

**Claude Code 来源摘录**

- `src/query.ts:164`：`const MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3`；`:175` 的 `isWithheldMaxOutputTokens` 判断 `msg.type === "assistant" && msg.apiError === "max_output_tokens"`。
- `src/query.ts:1226`：恢复时注入的 meta user 消息以 `Output token limit hit. Resume directly — no apology, no recap of what you were doing.` 开头，要求从断点继续，最多恢复 3 次；开启相关特性开关时可先把上限从 8k 提升到 64k 重试一次。
- `src/services/api/claude.ts:2266`：流式响应 `stopReason === "max_tokens"` 时生成 `apiError: "max_output_tokens"` 的助手错误；`:3354` 定义 `MAX_NON_STREAMING_TOKENS = 64_000`，`:2823` 的非流式回退只记录 `stopReason = fallbackMessage.message.stop_reason`。
- 官方文档 “Response exceeded the output token maximum” 说明：非流式重发请求的输出上限为 64,000 token，且 v2.1.299 之前该类请求上被截断的回复会在不显示消息的情况下结束轮次，看起来像回复完整；文档建议的恢复方式包括在交互会话中回复 `continue`、设置 `CLAUDE_CODE_MAX_OUTPUT_TOKENS` 或拆分输出。

**个人与工具分工**

我负责选择问题、固定版本、阅读主循环关键分支、构造模拟故障、设计并实现补丁与测试、补齐模型元数据、核对所有数字和结论；大模型辅助检索符号、解释不熟悉的 API、提供测试思路和起草文字。

**复现入口**

`src/L6/work1/README.md` 给出正常路径、故障/修复、截断工具调用回归、HTTP provider 集成和全量测试的命令；`patches/0001-length-continuation.patch` 保存源码、测试和依赖声明的完整差异。

## 复现

完整入口见 [README.md](README.md)：先在 `third_party/pi/packages/agent` 安装依赖并补齐 `packages/ai/src/providers/data/` 的模型元数据，再依次运行正常工具调用、故障/修复测试、截断工具调用回归、HTTP provider 集成测试（含正常 stop 基线）和全量测试；各命令对应的输出保存在 `evidence/`。

## 代码

https://github.com/virtualxiaoman/PKUcourseLLM/tree/main/src/L6/work1
