# L2 作业3：HuggingFace Datasets 与 Tokenizers 练习

**核心结论：在本地人民日报语料上，ByteLevel BPE 的词表从 8k 扩到 32k，测试集 tokens/char 从 0.701 降到 0.584（少 16.7% 的 token），且没有 UNK；WordPiece 21k 为 0.654、UNK 率 0.088%；本地 BERT 分词器为 0.996、UNK 率 1.22%。词表越大越省 token，但嵌入/输出层参数与稀有 token 的训练机会也越多，选择应由 token 预算与部署成本共同决定。**

## 1. 问题与数据

作业要求完成 HuggingFace NLP Course 第 5 章 Datasets 与第 6 章 Tokenizers 的练习。这里不用外部数据，直接用 L1 作业3 清洗后的人民日报语料：

- **第 5 章**：`Dataset.from_json` 加载 1 月字级语料，`map` 统计字符数，`filter` 去掉短句，`train_test_split` 切分，`save_to_disk` / `load_from_disk` 验证本地持久化。
- **第 6 章**：用 1 月前 183 万字符训练 BPE（8k/16k/32k）与 WordPiece（21,128），在 2 月留出的 20 万字符上比较 tokens/char、chars/token、UNK 率与编码速度；并与本地 `bert-base-chinese` 分词器对照。

## 2. Datasets 管线结果

| 步骤 | 结果 |
|---|---|
| 原始行数 | 19,312 |
| 过滤 `n_chars >= 20` 后 | 14,324 |
| train / test | 12,891 / 1,433（90/10，seed=42） |
| 平均字符数 | 94.9 |
| 最长句 | 1,019 字符 |
| 保存/重载 | `data/hf_demo` 可正常 `load_from_disk` |

这一步验证了第 5 章的核心操作：`map` 批量处理、`filter` 条件筛选、`train_test_split` 切分、`save_to_disk` 本地持久化。它们是把“原始 JSONL”变成“可复用数据集”的最小闭环。

## 3. Tokenizers 结果

测试集：2 月前 2,136 句、200,100 字符；所有指标都在同一测试集上计算。

| 分词器 | 词表 | tokens/char | chars/token | UNK 率 | 编码速度（字符/秒） |
|---|---:|---:|---:|---:|---:|
| BPE 8k | 8,000 | 0.701 | 1.43 | 0.000% | 1.38M |
| BPE 16k | 16,000 | 0.634 | 1.58 | 0.000% | 1.44M |
| BPE 32k | 32,000 | **0.584** | **1.71** | 0.000% | 1.40M |
| WordPiece 21,128 | 21,128 | 0.654 | 1.53 | 0.088% | 1.40M |
| BERT 本地词表 | 21,128 | 0.996 | 1.00 | 1.22% | 0.85M |

三个观察：

- **词表越大，token 越少。** BPE 8k→32k，tokens/char 从 0.701 降到 0.584；同样一段文本少 16.7% 的 token。代价是嵌入/输出层从 8k×d 增到 32k×d，稀有 token 的训练机会也更少。
- **ByteLevel BPE 没有 UNK。** 它按字节回退，任何字符都能编码；代价是词表小时中文会被拆成更多 token。WordPiece/BERT 依赖字符词表，遇到生僻字或特殊符号会产生 UNK（BERT 1.22%）。
- **编码速度不是瓶颈。** 四种分词器都在 0.85M–1.44M 字符/秒量级；BERT 的 Python 实现略慢，但相对模型前向可以忽略。

`tokens/char < 1` 说明一个 token 可能覆盖多个汉字（BPE/WordPiece 的合并），不是错误；它正是“用词表换序列长度”的体现。

## 4. 解释：词表选择的 trade-off

这段结果与第二讲“切分长度对成本的连锁影响”一致：

- 序列长度直接决定注意力与 KV 成本。BPE 32k 比 BERT 词表少约 41% 的 token（0.584 vs 0.996），长文档的上下文预算更宽松。
- 但词表扩大不是免费的：嵌入矩阵、输出投影、softmax 都随词表线性增长；低频 token 的梯度更稀疏，训练不充分时反而浪费容量。
- UNK 不是唯一的“覆盖”指标。ByteLevel BPE 没有 UNK，但如果词表太小，同一段中文会被拆得很碎，实际 token 成本可能高于一个字符级词表。
- 中文与英文不同：汉字字符本身信息密度高，字符级词表（BERT）已经接近 1 token/char；BPE 的收益主要来自多字词合并，而不是“覆盖更多字符”。

## 5. 结论

在本地语料上，BPE 32k 是 token 效率最高的配置（0.584 tokens/char、0 UNK），WordPiece 21k 居中（0.654、0.088% UNK），BERT 字符词表最“贵”（0.996、1.22% UNK）但实现最简单、与现有模型兼容。若目标是压缩长上下文成本，优先考虑 32k 级 BPE；若目标是复用现成 BERT 权重，字符级词表仍是合理起点。

下一步可以把分词器放进一个真实任务（如 L2 作业10 的标点恢复）比较端到端吞吐，而不仅看 tokens/char；同时报告词表大小、嵌入参数与稀有 token 覆盖率。

## 复现

```bash
.venv/Scripts/python.exe src/L2/work3/hf_pipeline.py
.venv/Scripts/python.exe src/L2/work3/train_tokenizers.py
```

结果：`src/L2/work3/datasets_stats.json`、`src/L2/work3/tokenizer_results.json`、`models/tokenizers/`。
