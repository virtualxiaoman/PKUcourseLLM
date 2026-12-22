# Claude Code v2.1.88 输出上限处理对读笔记

来源：
- 公开的 Claude Code v2.1.88 源码镜像 `Liuq24/claude-code-source-code`（main 分支，通过 jsDelivr 读取，2026-12-22）。
- 官方文档 `code.claude.com/docs/zh-CN/errors` 的 “Response exceeded the output token maximum” 一节（2026-12-22 读取）。

## 源码证据（v2.1.88）

### 1. 流式路径会标记 `max_output_tokens`

`src/services/api/claude.ts:2266`：当流式响应的 `stopReason === 'max_tokens'` 时，生成一条 assistant API 错误消息：

```ts
yield createAssistantAPIErrorMessage({
  content: `${API_ERROR_MESSAGE_PREFIX}: Claude's response exceeded the ${
    maxOutputTokens
  } output token maximum. To configure this behavior, set the CLAUDE_CODE_MAX_OUTPUT_TOKENS environment variable.`,
  apiError: 'max_output_tokens',
  error: 'max_output_tokens',
})
```

同一文件在 `model_context_window_exceeded` 时也复用 `apiError: 'max_output_tokens'`，注释说明两者对模型而言都是“回复被截断，需要从断点继续”。

### 2. `query.ts` 会扣留错误并自动续写

`src/query.ts:164`：

```ts
const MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3
```

`src/query.ts:175` 的 `isWithheldMaxOutputTokens` 判断 `msg.type === 'assistant' && msg.apiError === 'max_output_tokens'`；在 `src/query.ts:1188` 命中后：

- 若特性开关 `tengu_otk_slot_v1` 打开且没有环境变量覆盖，可把默认上限从 8k 提升到 64k 重试一次（`max_output_tokens_escalate`）；
- 否则最多恢复 3 次（`MAX_OUTPUT_TOKENS_RECOVERY_LIMIT`），每次追加一条 `isMeta: true` 的 user 消息：

```text
Output token limit hit. Resume directly — no apology, no recap of what you were doing.
Pick up mid-thought if that is where the cut happened. Break remaining work into smaller pieces.
```

恢复耗尽后才把之前的错误消息 yield 出去。

### 3. 非流式回退路径的上限与缺口线索

`src/services/api/claude.ts:3354`：

```ts
export const MAX_NON_STREAMING_TOKENS = 64_000
```

流式失败后重试非流式请求时，`adjustParamsForNonStreaming` 把 `max_tokens` 截到 64,000（并相应压低 thinking budget）。在 `claude.ts:2823`，回退路径只把 `stopReason = fallbackMessage.message.stop_reason` 记下来；而流式分支里 `stopReason === 'max_tokens'` 的错误构造（`:2266`）在这条回退路径上没有对应执行。

## 官方文档证据

`code.claude.com/docs/zh-CN/errors` 的 “Response exceeded the output token maximum”：

- 错误文本包括 `Claude's response exceeded the ... output token maximum`，以及特指非流式重发请求的 `... 64000 output token maximum for a request sent without streaming`；
- 文档说明：提及 `a request sent without streaming` 表示流式请求失败后 Claude Code 以非流式方式重发，该重发上限是 64,000 输出 token；**在 v2.1.299 之前，此类重新发送的请求上被截断的回复会在不显示此消息的情况下结束轮次，就像回复已经完整一样**；
- 文档给出的恢复办法是：如果被截断前已经输出了一些文本，在交互式会话中回复 `continue` 请求剩余内容（已有文本保留在对话中）；或设置 `CLAUDE_CODE_MAX_OUTPUT_TOKENS`；或让模型分多次、小段输出。

## 对本次实验的对照意义

- Claude Code v2.1.88 在**流式路径**上已经具备显式的 `max_output_tokens` 标记、错误扣留和最多 3 次自动续写，机制上比 Pi v1.6.0（原版）更完整。
- 但它的**非流式回退路径**（流式失败后重发、上限 64k）没有沿用同一标记/恢复；官方文档确认 v2.1.299 之前这条路径的截断回复会静默结束，和 Pi 的“某条路径没有把 `length` 失败状态传播给循环”属于同一类缺口。
- 对比此前三家：
  - Pi（打补丁前）：纯文本 `length` 无标记 → 静默结束；补丁后循环内最多自动续写 1 次。
  - OpenClaw：attempt/failover 层识别 `output_limit`，记录运行时提示并在进度后允许 1 次续写预算。
  - DeepSeek Harness：把 `length` 映射成 `max-tokens` 回合结束原因，不自动续写，需外部 steering。
  - Claude Code v2.1.88：流式路径自动恢复最多 3 次（并有 8k→64k 升级选项）；非流式回退路径在 v2.1.299 前缺少提示/恢复。
