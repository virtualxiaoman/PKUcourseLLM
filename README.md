# PKUcourseLLM

《大语言模型与应用实践》课程作业的代码与学术实验报告。

## 目录

- `src/`：各讲作业的代码、数据准备、评测脚本与结果 JSON。
- `reports/`：44 份学术报告，命名 `L讲-题号.md`（如 `L1-1.md`）；报告索引见 `reports/README.md`。
- 报告正文按“PT 问题摘要 → 分析与思路 → 实验结果与分析 → 结论 → 代码”组织；工程细节与复现命令在附录。

## 环境

- Python 3.12，PyTorch 2.11 + CUDA 12.8（RTX 5080 Laptop 16GB）。
- 主要依赖见 `requirements.txt`。
- 模型与大数据不随仓库提交；代码中的路径按本机环境配置。

## 报告

从 `reports/README.md` 开始。每份报告末尾附有对应的 `src/` 目录链接。
