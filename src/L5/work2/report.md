# L5 作业2：2026 高性能与主流嵌入模型调研

**核心结论：在“44 个作业小节 + 12 道精确问题”的本地检索上，TF-IDF 的 R@1 为 0.833，bge-m3 为 0.667，Qwen3-Embedding-0.6B 为 0.583；R@5 分别为 0.917、0.917、0.833。稠密嵌入没有超过稀疏基线，主要原因是查询很短、答案依赖精确术语与小节 ID，且 Qwen3-Embedding 未加检索指令。选型不能只看“模型是否新”，要看任务、查询形式与是否使用推荐的 query instruction。**

## 1. 调研范围

| 模型 | 类型 | 代表规格 | 部署/许可 | 适用判断 |
|---|---|---|---|---|
| OpenAI text-embedding-3-large / small | 云端闭源 | 高维（large 3072，可裁剪）、8191 token | API 付费 | 通用检索、多语言；成本与数据出境需评估 |
| Gemini Embedding | 云端闭源 | 高维、多语言 | API 付费 | 搜索/检索；与 Google 生态集成 |
| Cohere Embed v3 | 云端闭源 | 1024 维、512 token、英语/多语言 | API 付费 | 跨语言检索服务；长文档需切分 |
| Qwen3-Embedding-8B / 0.6B | 开源 | 0.6B/8B，1024/更高维，长上下文 | Apache-2.0 | 可自部署；大模型上限高、成本高 |
| bge-m3 | 开源 | 1024 维、8192 token、多语言 | MIT | 稠密+稀疏+多向量混合；长文档友好 |
| stella_en_1.5B_v5 | 开源 | 1.5B 级 | 需核对模型卡许可 | 英文检索强；部署成本中等 |
| embeddinggemma-300m | 开源 | 300M 级、较小维度 | Gemma 许可 | 资源受限、边缘部署 |

这张表只给“选型坐标”，不把榜单分数当作唯一依据；同一模型在不同语言、领域、查询长度上的表现会变化。

## 2. 本地评测设置

- 语料：`homework/作业汇总.md` 的 44 个作业小节，每节包含 ID、标题、正文。
- 查询：L4 作业7 的 12 道可答题（gold section 已知）。
- 方法：
  - TF-IDF：字符 2–4 gram，余弦相似度；
  - bge-m3：SentenceTransformer 稠密向量，L2 归一化；
  - Qwen3-Embedding-0.6B：SentenceTransformer 稠密向量，L2 归一化；
  - 指标：Recall@1/3/5、MRR。
- 运行：CPU，仅编码 44 节 + 12 问；不涉及生成。

## 3. 结果

| 方法 | R@1 | R@3 | R@5 | MRR | 维度 |
|---|---:|---:|---:|---:|---:|
| TF-IDF char 2–4 | **0.833** | **0.917** | **0.917** | **0.875** | — |
| bge-m3 | 0.667 | **0.917** | **0.917** | 0.792 | 1024 |
| Qwen3-Embedding-0.6B | 0.583 | 0.667 | 0.833 | 0.649 | 1024 |

TF-IDF 的 R@1 最高；bge-m3 在 R@3/R@5 追平；Qwen3-Embedding-0.6B 在这组查询上最低。

## 4. 解释

**查询短、答案依赖精确术语。** 12 道题都带“L2 作业10”“L3 作业7”这类 ID 与具体名词；TF-IDF 的字符 n-gram 能直接匹配这些词。稠密模型把长小节压成一个向量，短查询的区分信号容易被稀释。

**Qwen3-Embedding 需要按模型卡使用 query instruction。** 该模型在检索任务上推荐给查询加任务指令（例如“Given a web search query, retrieve relevant passages…”）；本次直接编码原问题，没有加 instruction，可能低估了它。bge-m3 对短查询更“即插即用”，但同样受长文档压缩影响。

**长文档需要切分或混合检索。** 44 个 section 有的很长（L3-7、L6-1），一个向量难以覆盖所有细节。bge-m3 本身支持稠密+稀疏+多向量，本次只用稠密；若启用稀疏/ColBERT 或多向量，R@1 可能提升。TF-IDF 的优势说明：在“精确术语 + 小节 ID”场景，稀疏信号仍然很重要。

**榜单分数不能直接迁移。** MTEB 等榜单多用段落级、语义匹配查询；本任务是“短问题找长小节”，分布不同。选型应做小规模领域评测，而不是只看排行榜。

## 5. 结论

在本任务上，**TF-IDF 是强基线，bge-m3 在 R@3/R@5 追平，Qwen3-Embedding-0.6B 需要正确的 query instruction 才能发挥**。如果目标是低成本、可解释的课程问答，TF-IDF + 小节 ID 已经够用；如果要跨语言、语义改写或长文档，优先试 bge-m3 的混合模式，并按模型卡给 Qwen3-Embedding 加检索指令。

下一步：对长小节做切分后重测；加入 bge-m3 稀疏/多向量；用 bge-reranker 对 top-20 重排，比较 R@1 与延迟。这些改动都应固定同一问题集与 gold，避免“换了模型也换了评价”。

## 复现

```bash
# CPU 运行，避免占用 GPU
EMBED_DEVICE=cpu .venv/Scripts/python.exe src/L5/work2/run_embedding_eval.py
```

结果：`src/L5/work2/results.json`。
