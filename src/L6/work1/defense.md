# L6 作业1：答辩材料与小组分工

## 1. 两周时间线（实际执行版）

| 阶段 | 工作 | 产物 |
|---|---|---|
| 第 1 周前半 | 锁定 Pi v1.6.0/faac585；稀疏克隆；列出 `agent-loop` 入口、工具事件、截断分支 | `notes/code-map.md` |
| 第 1 周后半 | 复现正常工具路径；构造文本截断 mock；确认静默结束 | `evidence/before.txt` |
| 第 2 周前半 | 写补丁（一次续写 + 守卫）；补测试；跑回归 | `patches/0001-length-continuation.patch`、`evidence/after.txt` |
| 第 2 周后半 | 对读 OpenClaw/DSH；整理设计对比、报告与答辩 | `report.md`、`defense.md` |

## 2. 小组分工（2–3 人时的可执行切分）

| 角色 | 负责 | 可检查产物 |
|---|---|---|
| A 代码定位 | 追通 `agentLoop → runLoop → 工具执行/截断`；标出事件与失败出口 | 代码路径笔记、行号、正常路径录屏/日志 |
| B 故障与补丁 | 构造 mock 截断、写最小补丁、补回归 | 失败测试、补丁、41 个通过测试 |
| C 对读与验收 | 读 OpenClaw cron 去重、DSH durable session；写设计对比与答辩 | 对比表、报告、答辩提纲 |

本次为单人可复现切面：A/B/C 的产物由同一人完成，但按上述切分组织，便于小组复核与拆分。

## 3. 预设问答

**Q1：为什么选 Pi，而不是 OpenClaw 或 DSH？**
Pi 的小内核最适合“单次交互内的失败处理”：代码路径短、事件流清楚、可以用 mock 流复现截断。OpenClaw 的 cron 去重与 DSH 的 durable session 更适合跨重启任务，学习/运行成本更高；本次要验证的是“局部截断处理”，Pi 的切面更干净。

**Q2：这个补丁会不会导致无限续写？**
不会。`lengthContinuationUsed` 在每轮内层循环只允许一次续写；第二次仍 `length` 时不再注入，循环按原逻辑结束。测试覆盖“第一次 length、第二次 stop”。

**Q3：为什么不用 `pendingMessages.push`？**
turn 结束前会执行 `pendingMessages = (await config.getSteeringMessages?.()) || []`，没配置 steering 时会把刚注入的消息覆盖成空数组。直接写入 `currentContext`/`newMessages` 并置 `hasMoreToolCalls=true`，才不依赖这个会被重置的变量。

**Q4：补丁是否改变了截断工具调用的既有保护？**
没有。分支条件是 `toolCalls.length === 0`；有工具调用时仍走 `failToolCallsFromTruncatedMessage`，原有“截断工具调用不执行”的测试仍通过。

**Q5：重复截断怎么办？**
当前只续写一次，避免模型在 token 上限处反复循环；第二次截断会结束。生产上应加一个 `turn_truncated` 事件/用户可见警告，并把连续截断计入遥测，提示用户缩短输入或提高输出上限。

**Q6：证据是否只是 mock？**
本次证据是 mock stream 的 `length` 语义，能稳定复现“纯文本截断”，但不能替代真实 provider 的 `finish_reason=length` 集成测试。报告已把“接真实 provider”列为下一步，而不是把 mock 结果外推为所有 provider 行为。

**Q7：为什么全量测试有 2 个文件收集失败？**
稀疏克隆没有拉取 `models.generated.ts` 等生成资产；`agent-loop.test.ts` 与新增测试不受影响。报告把环境限制与补丁效果分开陈述，不把收集失败算作回归失败。

**Q8：如果让你继续做一周，你做什么？**
接真实 OpenAI-compatible provider 的 `length` 集成测试；把续写次数/截断原因写入事件总线与遥测；对 OpenClaw 的 active-job 去重做一次真实 reload 复现；把 DSH 的 resume 事件回放与 Pi 的 transcript 做逐项对照。

## 4. 效度威胁

- **单模型/单仓库**：只验证 Pi 的 `agent-loop`，不外推到所有 agent 框架。
- **mock 语义**：`length` 是课程/仓库测试语义，真实 provider 的字段可能不同。
- **只续写一次**：对“模型持续截断”的场景只保证不静默，不保证最终完整。
- **稀疏克隆**：全量测试不完整；结论只基于 `agent-loop` 套件与新增测试。
- **单人执行**：小组分工是组织建议，未经过真实多人并行验证。
