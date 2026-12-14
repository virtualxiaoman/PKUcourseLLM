# L1 作业1：PyTorch 中 NLL 的实现与工程细节

**核心结论：NLL 的正确实现是“因果 shift + log_softmax + 按有效 token 归约”。PPT 中 Qwen 代码在单序列、无 padding 的玩具例子上数值正确；用于因果语言模型时，缺少 shift、padding 掩码和 reduction 说明，会产生训练泄漏或错误的损失尺度。**

## 1. 问题

实际训练中，如何用 PyTorch 实现负对数似然（NLL）？PPT 第109页给出两段代码：一段用 `log_softmax + gather + sum`，一段用 `cross_entropy + shift + ignore_index + mean`。问题是：它们等价吗？差异在哪里？

这个问题值得认真回答，因为 NLL 同时承担三个角色：训练目标、困惑度的来源、以及不同实验之间的比较口径。其中任何一个环节错位，损失曲线仍然“能跑”，但结论会失真。

## 2. 正确口径

对单个位置，NLL 是 `-log P(target)`。对自回归语言模型，位置 t 的 logits 只能用于预测 t+1，因此必须做因果 shift：

```python
B, T, V = logits.shape
loss = F.cross_entropy(
    logits[:, :-1].reshape(-1, V),   # 位置 0..T-2 的预测
    input_ids[:, 1:].reshape(-1),    # 位置 1..T-1 的目标
    ignore_index=-100,               # padding 不参与损失
    reduction="mean",                # 按有效 token 取平均
)
ppl = torch.exp(loss)
```

`F.cross_entropy` 接受未归一化的 logits，内部用 `log_softmax`，因此不需要先做 `softmax`。若需要逐位置 NLL 或自定义归约，可以写成：

```python
logp = F.log_softmax(logits[:, :-1], dim=-1)
nll = -logp.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
mask = input_ids[:, 1:] != -100
loss_sum = (nll * mask).sum()
loss_mean = loss_sum / mask.sum()
```

## 3. 证据

脚本 `nll_demo.py` 用可复现的小实验逐项检查：

| 实验 | 结果 | 说明 |
|---|---|---|
| 玩具分布 `[0.8, 0.15, 0.05]`，目标为第一类 | NLL = 0.22314，PPL = 1.25 | 与 `-log(0.8)` 一致；三种写法在单序列上等价 |
| 2×4 随机 logits | NLL 总和 15.130，均值 1.891，比值 8.0 | Qwen 代码的 `sum` 与 `cross_entropy` 默认 `mean` 相差“有效 token 数” |
| 模型完美复制当前 token | 不 shift 损失 0.00018；shift 后 10.0 | 不 shift 时模型在偷看答案，损失接近 0 |
| targets 含 -100 | `gather` 报错 `index -100 is out of bounds` | padding 必须先掩码；`cross_entropy(ignore_index=-100)` 才能正确跳过 |
| T=1、B=3 | `squeeze()` 把 `[3,1]` 压成 `[3]` | 逐样本结构被压平；应使用 `squeeze(-1)` |
| logits `[1000, -1000]` | `log_softmax` 得 `[0, -2000]`；`log(softmax)` 得 `[0, -inf]` | `softmax` 后再取对数会下溢，`log_softmax` 稳定 |

玩具例子说明：在“单序列、无 padding、无 shift 需求”的狭窄条件下，Qwen 的 `log_softmax + gather` 公式是对的。真正的差异出现在语言模型的实际训练条件里。

## 4. 对 Qwen 代码的逐项核查

**正确的部分。** `log_softmax` 后 `gather` 取目标位置，逐位置 NLL 的定义正确；玩具分布上与 `cross_entropy` 数值一致。使用 `log_softmax` 而不是 `log(softmax)`，避开了下溢。

**需要修正的部分。**

1. **缺少因果 shift。** 代码直接把 `model(input_ids)` 的 logits 与同一位置的 `targets` 对齐。标准因果 LM 的输出对齐输入位置，必须用 `logits[:, :-1]` 预测 `input_ids[:, 1:]`。不 shift 时，模型在预测当前 token，损失会异常低；复制任务中我们从 10.0 降到 0.00018。
2. **没有 padding 掩码。** `gather` 遇到 `-100` 直接报错；若把 pad 当成普通 token，pad 位置会进入损失并改变均值。正确做法是 `ignore_index=-100`，或先构造 mask 再归约。
3. **`sum` 与 `mean` 不一致。** Qwen 的 `nll` 是所有位置之和，`F.cross_entropy` 默认是按有效 token 取平均。两者只有在除以 token 数后才等价；2×4 例子中比值正好是 8。
4. **`.squeeze()` 不是 `.squeeze(-1)`。** T=1 且 B>1 时，`[B,1]` 被压成 `[B]`，逐样本损失结构丢失；若后面按样本加权或做对比，口径就错了。
5. **`probs` 计算了但未使用。** 这不是数值错误，但说明代码路径没有想清楚；若改成 `torch.log(probs)`，在极端 logits 下会得到 `-inf`。
6. **设备与 dtype 未处理。** `targets = torch.tensor(...)` 默认在 CPU；logits 在 GPU 时 `gather` 会因设备不一致报错。targets 应与 logits 同设备。
7. **`pad_id` 的取值要小心。** 若 pad_id 取 0 且 0 是合法 token，`ignore_index=0` 会误伤真实 token；常见做法是用 -100，或确保 pad_id 不在词表内。
8. **`view` 与 `reshape`。** 经过转置或切片后的张量可能非连续，`view` 会报错；`reshape` 更稳妥。

## 5. 结论

NLL 的实现可以压缩成一句话：**对因果 LM，先 shift，再用 `log_softmax`（或直接 `cross_entropy`）取目标位置，最后按有效 token 数归约。** 训练损失用 `mean`，困惑度用 `exp(mean NLL)`；若要报告序列级损失，则先对 token 求和，再除以序列数。Qwen 代码给出了正确的单点公式，但缺少把公式接到真实训练条件上的四个工程环节：shift、mask、reduction 和形状/设备处理。

## 复现

```bash
.venv/Scripts/python.exe src/L1/work1/nll_demo.py
```

结果保存在 `src/L1/work1/nll_results.json`。
