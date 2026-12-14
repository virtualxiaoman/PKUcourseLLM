# L2 作业12：nanoGPT 学习路径与字符级小 GPT

**核心结论：用 nanoGPT 在 tiny shakespeare 上训练一个 0.80M 参数的字符级 GPT，1200 步把 val loss 从 4.18 降到 1.88（字符级困惑度约 6.53）；样例能学到说话人标签、英文词形与局部短语，但长程语义仍不连贯。nanoGPT 是理解“训练循环 + 注意力块 + 采样”的最小入口，但小模型/短训练不能替代真正的语言建模。**

## 1. 学习路径选择

PPT 备注给出 nanoGPT / minGPT / nanochat / microgpt / minbpe 的对比。本次选 **nanoGPT**：

- 代码约 300 行级，模型定义与训练脚本分开，适合逐行读懂；
- 自带 tiny shakespeare 字符级数据准备与采样脚本，闭环最短；
- 比 minGPT 更贴近真实训练流程（数据打包、学习率调度、checkpoint、采样）；
- 比 nanochat 轻，先把“一个 GPT 怎么训”跑通，再谈完整 ChatGPT 管线。

## 2. 实验设置

| 项 | 值 |
|---|---|
| 仓库 | `third_party/nanogpt`（Karpathy，浅克隆） |
| 数据 | tiny shakespeare，1,115,394 字符，65 词表 |
| 模型 | 4 层、4 头、d=128、block=128，0.80M 参数 |
| 训练 | batch 32，bf16，AdamW，300 步 + 续训到 1200 步 |
| 设备 | RTX 5080 Laptop 16GB |
| 输出 | `out-shakespeare-char/` |

数据准备脚本下载并生成了 `train.bin` / `val.bin` / `meta.pkl`；模型从头初始化，没有加载 GPT-2 权重。

## 3. 结果

| 步数 | train loss | val loss | 字符级 PPL |
|---:|---:|---:|---:|
| 0 | 4.1831 | 4.1802 | 65.4 |
| 300 | 2.7122 | 2.7272 | 15.3 |
| 800 | 2.1444 | 2.1668 | 8.73 |
| 1200 | 1.7350 | 1.8765 | **6.53** |

（PPL = exp(loss)，字符级。）

采样（`start="ROMEO:"`，温度默认，250 token）：

> ROMEO:  
> You before witwiled is the the a see bube to take O-3  
> MANGEIUS:  
> Far Hapher's he hert?  
> MethaDor:e away, my fearst to zongure of the of it.  
> PEEDWARD:  
> You, ae misters, I in latiHNG drove the death preant.  
> WARWICKII:  
> That all the my now by pray; an

以及：

> ROMEO:  
> As nety. The made may peak a down my like to thake onWichond,  
> I pricksee a morrurious greadence poor of his but  
> That nobrurief son; wor the father in exontation Pried my of.  
> HENRY VI:  
> Will is a adard acchare staiding mistear?

这些样例已经学到：大写说话人标签、换行结构、常见英文词形与莎士比亚式人名；但句子语义不连贯，局部词串有拼写错误。这是 0.8M 参数、1200 步、字符级模型的预期水平。

## 4. 解释

**loss 下降说明模型学到了字符分布与局部结构。** 从 4.18 到 1.88，模型已经掌握空格、标点、大写、常见词形和说话人格式；PPL 6.53 远低于随机（65），也低于 L1 作业3 的字符级 n-gram（6 个月语料 PPL 40.8），但两者数据/任务不同，不能直接当作“神经模型一定更好”的证据。

**样例的失败在长程语义。** 模型会重复“the the”、拼出“witwiled”“zongure”这类伪词，说明它主要在局部 n-gram 统计上工作；要生成连贯对话，需要更大模型、更长训练、更多数据，或更强的结构先验。

**MFU 很低（0.3%–0.8%）。** 0.8M 模型太小，GPU 大部分时间在等 kernel/CPU；这提醒我们：小模型实验的瓶颈往往不是算力，而是框架开销。要测吞吐，应该增大 batch/模型或使用编译。

## 5. 结论

nanoGPT 适合作为“从零理解 GPT”的第一站：数据准备、训练循环、checkpoint、采样都能在几十分钟内跑通；1200 步的 0.8M 模型已经能生成有说话人标签和英文词形的文本，但长程语义仍不成立。下一步可以：

1. 增大模型（6 层、d=256）或训练到 5000 步，观察 PPL 与样例质量；
2. 换成词级/BPE 分词，比较序列长度与 PPL；
3. 用同一数据与 L1 的 n-gram 做固定测试集对照，控制分词口径；
4. 读 `model.py` 的 CausalSelfAttention 与 `train.py` 的 `get_batch`，把“注意力块 + 训练循环”讲清楚。

## 复现

```bash
cd third_party/nanogpt
python data/shakespeare_char/prepare.py
python train.py --dataset=shakespeare_char --out_dir=out-shakespeare-char \
  --max_iters=1200 --eval_interval=400 --eval_iters=50 --log_interval=100 \
  --batch_size=32 --block_size=128 --n_layer=4 --n_head=4 --n_embd=128 \
  --compile=False --always_save_checkpoint=True --wandb_log=False \
  --device=cuda --dtype=bfloat16
python sample.py --out_dir=out-shakespeare-char --start="ROMEO:" \
  --num_samples=2 --max_new_tokens=250 --device=cuda --dtype=bfloat16
```
