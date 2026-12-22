# L6 作业1：答辩材料与小组分工

## 1. 两周时间线（实际执行版）

| 阶段 | 工作 | 产物 |
|---|---|---|
| 第 1 周前半 | 锁定 Pi v1.6.0/faac585；稀疏克隆；列出 `agent-loop` 入口、工具事件、截断分支 | `notes/code-map.md` |
| 第 1 周后半 | 复现正常工具路径；构造文本截断 mock；确认静默结束 | `evidence/before.txt` |
| 第 2 周前半 | 写补丁（一次续写 + 守卫）；补测试；跑回归 | `patches/0001-length-continuation.patch`、`evidence/after.txt` |
| 第 2 周后半 | 补 HTTP provider 集成测试、守卫与正常停止回归；补齐模型数据；对读 OpenClaw/DSH；整理报告与答辩 | `report.md`、`defense.md`、7 个测试文件共 101 个测试通过 |

## 2. 关键取舍与一次错误预测修正

1. **只续写一次，而不是循环到 `stop`**：避免持续截断时无限循环；代价是将持续截断交给上层/用户处理。由 `test/length-continuation.test.ts` 的“连续两次 length 只调用 2 次模型”测试验证。
2. **只在 `toolCalls.length === 0` 时触发续写**：保留原有“截断的工具调用全部报错、不执行”的保护；由 `agent-loop.test.ts` 的“should not execute tool calls from a length-truncated assistant message”回归测试验证。
3. **续写消息直接写入 `currentContext`/`newMessages`，不写 `pendingMessages`**：turn 结束前 `pendingMessages = (await config.getSteeringMessages?.()) || []` 会覆盖刚注入的消息；这是第一次补丁“expected 1 to be 2”失败的根因，也是本次最有价值的错误预测修正。

## 3. 小组分工（2–3 人时的可执行切分）

| 角色 | 负责 | 可检查产物 |
|---|---|---|
| A 代码定位 | 追通 `agentLoop → runLoop → 工具执行/截断`；标出事件与失败出口 | 代码路径笔记、行号、正常路径日志 |
| B 故障与补丁 | 构造 mock 截断、写最小补丁、补回归与 HTTP 集成测试 | 失败测试、补丁、7 个测试文件共 101 个通过测试 |
| C 对读与验收 | 读 OpenClaw cron 去重、DSH durable session；写设计对比与答辩 | 对比表、报告、答辩提纲 |

本次为单人可复现切面：A/B/C 的产物由同一人完成，但按上述切分组织，便于小组复核与拆分。

## 4. 预设问答

**Q1：为什么选 Pi，而不是 OpenClaw 或 DSH？**
Pi 的小内核最适合“单次交互内的失败处理”：代码路径短、事件流清楚，可以用 mock 流和本地 HTTP provider 复现截断。OpenClaw 的 cron 去重与 DSH 的 durable session 更适合跨重启任务，学习/运行成本更高。

**Q2：这个补丁会不会导致无限续写？**
不会。`lengthContinuationUsed` 在每轮内层循环只允许一次续写；第二次仍 `length` 时不再注入，循环按原逻辑结束。已补“连续两次 length 只调用 2 次模型”的测试。

**Q3：为什么不用 `pendingMessages.push`？**
turn 结束前会执行 `pendingMessages = (await config.getSteeringMessages?.()) || []`，没配置 steering 时会把刚注入的消息覆盖成空数组。直接写入 `currentContext`/`newMessages` 并置 `hasMoreToolCalls=true`，才不依赖这个会被重置的变量。

**Q4：补丁是否改变了截断工具调用的既有保护？**
没有。分支条件是 `toolCalls.length === 0`；有工具调用时仍走 `failToolCallsFromTruncatedMessage`，原有“截断工具调用不执行”的测试仍通过。

**Q5：重复截断怎么办？**
当前只续写一次，避免模型在 token 上限处反复循环；第二次截断会结束。生产上应加一个 `turn_truncated` 事件/用户可见警告，并把连续截断计入遥测，提示用户缩短输入或提高输出上限。

**Q6：证据是否只是内存 mock？**
不只是在内存 mock 里测了。`provider-length-integration.test.ts` 启动本地 OpenAI-compatible HTTP 服务，通过真实 SSE 返回 `finish_reason=length` 再返回 `stop`，由 Pi 的 provider 层和 `Agent` 发出两次 HTTP 请求并携带续写指令。局限是它仍不是远程商业 API，无法验证不同厂商对截断的具体实现。

**Q7：全量测试现在怎么样？**
`packages/agent` 全量 7 个测试文件、101 个测试全部通过。之前缺少的 `packages/ai/src/providers/data/*.json` 和 `.manifest.json` 已从本地安装的 `pi-ai` 包补齐，不再有测试文件收集失败。

**Q8：OpenClaw、DSH 和 Claude Code 怎样处理输出上限？**
OpenClaw 在 `incomplete-turn-recovery.ts` 中以 `isSettledTurnCutOffByOutputLimit` 检查 `stopReason === "length"`，通过 `resolveSettledToolTerminalContinuation` 安排续写，`session-prompt-state.ts` 会记录 `max_output_tokens` 的运行提示，`attempt-recovery.test.ts` 验证了单次续写预算。DSH 在 `llm-pi-ai/src/stream.ts` 把 `length` 映射为 `max-tokens`，`agent.ts` 以 `{kind: "max-tokens"}` 结束回合而不是 `completed`，`loop.spec.ts` 验证无工具调用时需外部 steering 才继续。Claude Code v2.1.88 的 `src/query.ts` 用 `MAX_OUTPUT_TOKENS_RECOVERY_LIMIT = 3` 和 `isWithheldMaxOutputTokens` 最多自动续写 3 次，`src/services/api/claude.ts` 在流式 `stopReason === "max_tokens"` 时生成 `max_output_tokens` 错误；但非流式回退路径上限为 `MAX_NON_STREAMING_TOKENS = 64_000`，未走该错误构造，官方文档确认 v2.1.299 之前该路径会静默结束。Pi 的补丁是在循环内自动做最小的一次续写。

**Q9：如果让你继续做一周，你做什么？**

接一个带凭证的真实 provider，在真实 token 上限下验证 `finish_reason=length`；把续写次数/截断原因写入事件总线与遥测；对 OpenClaw 的 active-job 去重做一次真实 reload 复现；把 DSH 的 resume 事件回放与 Pi 的 transcript 做逐项对照。

## 5. 未预告条件预演

| 可能变更的条件 | 预期行为 | 验证 |
|---|---|---|
| 第二次响应仍然是 `length` | 只续写一次，第二次后停止，不再追加消息 | `length-continuation.test.ts` > `stops after one continuation…` |
| `length` 消息带工具调用 | 不注入续写，按既有路径把工具调用全部标错、不执行 | `agent-loop.test.ts` > `should not execute tool calls from a length-truncated assistant message` |
| provider 正常返回 `stop` | 不续写，只发出 1 次请求 | `length-continuation.test.ts` > `does not add a continuation…`；`provider-length-integration.test.ts` 正常停止基线 |
| HTTP 层第一次 `finish_reason=length`、第二次 `stop` | 发出 2 次 HTTP 请求，第二次请求体含续写指令 | `provider-length-integration.test.ts`；`evidence/provider_integration.txt` |

## 6. 效度威胁

- **单仓库**：只验证 Pi 的 `agent` 包，不外推到所有 agent 框架。
- **本地 provider**：HTTP 集成测试验证协议层，未验证不同厂商的 finish_reason 行为差异。
- **只续写一次**：对“模型持续截断”的场景只保证不静默，不保证最终完整。
- **Claude Code 对读范围**：使用公开的 v2.1.88 源码镜像和官方错误文档，没有运行其 CLI 或复现历史版本行为。
- **单人执行**：小组分工是组织建议，未经过真实多人并行验证。
