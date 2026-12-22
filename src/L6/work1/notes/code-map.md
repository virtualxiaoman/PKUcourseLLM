# L6 作业1：代码路径与机制笔记

## 仓库与版本

| 项目 | 仓库 | 固定版本 | 稀疏目录 |
|---|---|---|---|
| Pi（主项目） | github.com/earendil-works/pi | v1.6.0 / faac585 | `packages/agent`、`packages/coding-agent`、`packages/ai`、`packages/telemetry`、`packages/schema` |
| OpenClaw（对读） | github.com/openclaw/openclaw | v2026.11.7 / e31bbf0 | `src/cron`、`src/gateway`、`src/daemon`、`src/agents`、`src/flows`、`src/decisions`、`src/cli`、`packages/agent-core`、`packages/llm-core`、`docs`、`test` |
| DeepSeek Harness（对读） | github.com/deepseek-ai/deepseek-harness | dsh-v0.2.3-alpha.2 / 4b399c3 | `packages/core`、`packages/session`、`packages/jobs`、`packages/schedule`、`packages/context`、`packages/boot`、`packages/llm`、`packages/api`、`docs` |

## Pi：小内核 + 事件流

- `packages/agent/src/agent-loop.ts:47` `agentLoop`，`:111` `runAgentLoop`，`:172` `runLoop`。
- 正常工具路径：`:269` 过滤 `toolCall`；`:277–280` 对 `stopReason === "length"` 的调用走 `failToolCallsFromTruncatedMessage`（`:505`），否则 `executeToolCalls`（`:535`）。
- 现有保护：截断消息里的每个工具调用都返回错误结果，避免用不完整参数执行工具。
- 缺口：若 `stopReason === "length"` 但消息里**没有工具调用**，循环把部分文本当成完整回合，直接结束，不提示模型续写。
- 补丁：`agent-loop.ts:190` 增加 `lengthContinuationUsed`；`:288` 增加文本截断分支，注入一次 user 续写消息，并把 `hasMoreToolCalls` 置 true。
- 关键不变量：不能把续写消息 push 到 `pendingMessages`——turn 结束前它会被 `getSteeringMessages()` 重新赋值覆盖（`:306` 附近），直接写入 `currentContext`/`newMessages` 才稳定。
- 测试：`length-continuation.test.ts` 含 3 个测试（续写一次、连续截断守卫、正常停止）；`provider-length-integration.test.ts` 用本地 OpenAI-compatible HTTP 服务验证真实 SSE 的 `finish_reason=length` → `stop`。全量 `npx vitest --run` 为 7 个测试文件、101 个测试通过。
- 测试数据：稀疏克隆缺少 gitignored 的 `packages/ai/src/providers/data/*.json`，已从本地安装的 `pi-ai` 包 `dist/providers/data` 复制 43 个 JSON 与 `.manifest.json` 补齐。

## OpenClaw：常驻调度 + 去重/状态

- `src/cron/active-jobs.ts:1`：注释明确“跟踪进程内 cron 执行，避免调度器与唤醒路径重复运行”。
- `active-jobs.ts:35` `bindCronJobAdmittedRun`、`:47` `captureCronJobMessageAuthority`：把一次运行绑定到 exact admission（instanceId/runId）与权限断言；权限变更不能被 retry 或 A→B→A 编辑撤销（`:394`）。
- `src/cron/completion-status.ts:14` 定义 `succeeded/failed/unknown`；`:17` `resolveCronCompletionStatus` 把执行状态、投递状态与“是否需要投递”合成为完成状态；`:49` 用本次运行被 admit 的投递契约解析。
- `src/cron/cron-state-contracts.e2e.test.ts:13`：测试“调度执行与持久化 run history 在 reload 后仍然去重”。

## DeepSeek Harness：万物皆插件 + 持久会话

- `packages/core/agent-loop/README.md:12`：fresh/resume agents，驱动 turn/step、流式响应、工具执行与 durable session history；取消保留已交付文本。
- `:52–53`：`sessionId` / `resumeSessionId`，remount 恢复 materialized history。
- `:71`：每次 inbox 变更提交一个 `agent/inbox/spliced` 事件，projection 同步折叠；插入、编辑、删除、claim、取消都走同一 splice 坐标。
- `:112`：fresh creation 与 resume 共用 rollback 保护的初始化，失败保留已恢复的 inbox 与已存事件。
- `:122`：turn boundary 打开 durable turn，原子 claim pending next-step input；重试复用已提交历史，不重复 assembly/pre-step/user admission。
- `packages/core/agent-loop/src/agent.ts:124`：loop 是否已追加 initial/resume request anchor；`:669`：resume/compaction 时标记新 series。

## 设计对比

| 维度 | Pi | OpenClaw | DSH |
|---|---|---|---|
| 持久化单位 | 进程内事件流 + transcript | cron job/run + 持久化 run history | durable session + inbox event log |
| 故障处理 | fail-fast：截断工具调用全部报错 | admission/authority + 去重 + completion status | rollback 初始化 + resume + event replay |
| 恢复能力 | 单次会话内继续 | reload 后仍去重，常驻任务可恢复 | 断点/resume，事件可重放 |
| 代价 | 内核小，跨进程恢复弱 | 状态机复杂，测试成本高 | 插件/事件模型重，学习曲线高 |

结论：Pi 适合“单次交互内快速失败”，OpenClaw/DSH 适合“跨重启的长期任务”。本次补丁只补 Pi 的局部缺口，不试图把 DSH 的 durable 机制塞进小内核。

## 同机制：输出上限的处理

- **OpenClaw**：`src/agents/embedded-agent-runner/run/incomplete-turn-recovery.ts` 的 `isSettledTurnCutOffByOutputLimit` 判断 `stopReason === "length"`；`resolveSettledToolTerminalContinuation` 安排输出上限后的续写；`session-prompt-state.ts` 的 `recordOutputLimitNotice` 追加 `reason: "max_output_tokens"` 运行时提示；`attempt-recovery.test.ts` 与 `failover-retry-controller.test.ts` 验证单次续写预算。
- **DeepSeek Harness**：`packages/llm/llm-pi-ai/src/stream.ts` 将 `stopReason: "length"` 映射为 `{ kind: "max-tokens" }`；`packages/core/agent-loop/src/agent.ts` 在该 finish kind 下返回 `{ kind: "max-tokens" }` 回合结束原因；`tests/loop.spec.ts` 验证无工具调用时默认停止并标记 `max-tokens`。

## 同机制：Claude Code v2.1.88

- `src/query.ts:164` `MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3`；`:175` `isWithheldMaxOutputTokens` 识别 `apiError === "max_output_tokens"`；`:1223` 起注入 meta user 续写消息，最多恢复 3 次；开启 feature flag 时可先尝试把 8k 上限提升到 64k 重试一次。
- `src/services/api/claude.ts:2266` 流式 `stopReason === "max_tokens"` / `model_context_window_exceeded` 时生成 `apiError: "max_output_tokens"` 的助手错误；`:3354` `MAX_NON_STREAMING_TOKENS = 64_000`，`:2823` 非流式回退只记录 stopReason，未走上述错误构造。
- 官方文档 `code.claude.com/docs/zh-CN/errors` “Response exceeded the output token maximum”：说明非流式重发上限 64,000，并说明 v2.1.299 之前该类截断回复会在不显示消息的情况下结束轮次；恢复方式是用户回复 `continue` 或设置 `CLAUDE_CODE_MAX_OUTPUT_TOKENS`。
- 详细摘录见 `notes/claude-code-v2.1.88.md`。
