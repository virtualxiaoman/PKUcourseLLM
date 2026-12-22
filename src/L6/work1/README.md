# L6 work1 复现入口

固定版本：Pi v1.6.0（commit `faac585`）。补丁文件：`patches/0001-length-continuation.patch`。

## 1. 依赖与测试数据

```bash
cd third_party/pi/packages/agent
# 如果没有 node_modules，按仓库原来的方式安装依赖
npm install --ignore-scripts --workspaces=false --no-audit --no-fund
# 稀疏克隆缺少 gitignored 的模型元数据，从已安装的 pi-ai 包补齐
cp -a node_modules/@earendil-works/pi-ai/dist/providers/data/. ../ai/src/providers/data/
```

## 2. 正常路径基线

```bash
NO_COLOR=1 node node_modules/vitest/vitest.mjs --run test/agent-loop.test.ts \
  -t "should handle tool calls and results" --reporter=verbose
```

对应证据：`evidence/normal.txt`（1 passed）。

## 3. 故障与修复

**故障前**：在未打补丁的 Pi v1.6.0 上放入 `test/length-continuation.test.ts`，运行同一条测试会静默结束，只调用 1 次模型。历史输出见 `evidence/before.txt`：

```text
AssertionError: expected 1 to be 2
```

**打补丁后**：

```bash
NO_COLOR=1 node node_modules/vitest/vitest.mjs --run test/length-continuation.test.ts --reporter=verbose
```

该文件现在覆盖：一次续写、连续两次 `length` 的守卫、正常 `stop` 不追加续写。对应证据见 `evidence/after.txt` 中的同名测试。

## 4. 回归与 provider 集成

```bash
# 截断工具调用仍然全部报错、不执行
NO_COLOR=1 node node_modules/vitest/vitest.mjs --run test/agent-loop.test.ts \
  -t "should not execute tool calls from a length-truncated assistant message" --reporter=verbose

# 本地 OpenAI-compatible HTTP provider：finish_reason=length -> stop 与正常 stop 基线
NO_COLOR=1 node node_modules/vitest/vitest.mjs --run test/provider-length-integration.test.ts --reporter=verbose

# 全量测试
NO_COLOR=1 node node_modules/vitest/vitest.mjs --run --reporter=verbose
```

对应证据：`evidence/tool_truncation.txt`、`evidence/provider_integration.txt`（2 个 provider 测试）、`evidence/after.txt`（7 个测试文件、101 个测试通过）。

## 文件索引

- `report.md`：完整报告
- `defense.md`：分工、时间线、取舍与预设问答
- `notes/code-map.md`：代码路径与行号
- `notes/claude-code-v2.1.88.md`：Claude Code v2.1.88 输出上限处理来源摘录
- `evidence/before.txt`：补丁前故障测试失败输出
- `evidence/normal.txt`：正常工具路径测试输出
- `evidence/tool_truncation.txt`：截断工具调用保护测试输出
- `evidence/provider_integration.txt`：HTTP provider 集成测试输出
- `evidence/after.txt`：补丁后全量测试输出
- `patches/0001-length-continuation.patch`：源码、测试与依赖声明的最小补丁
