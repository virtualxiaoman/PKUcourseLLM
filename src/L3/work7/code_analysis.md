# TRL 后训练代码走读：从公式到程序

版本：`trl==1.20.0`、`transformers==5.27.1`。路径均相对于 `.venv/Lib/site-packages/`。

## 1. SFT：把“只学答案”落到 loss mask

- 入口：`trl/trainer/sft_trainer.py:1682` `SFTTrainer.compute_loss`。
- 关键行：`per_token_loss = -outputs.log_probs`（第1732行），然后 `loss = per_token_loss.sum() / num_tokens`（第1738行）。
- `outputs.log_probs` 在 ignored 位置为 0；`num_tokens` 来自 `outputs.label_mask.sum()`。因此 prompt token 被 `-100` 掩码后，不进入梯度。
- 配置入口：`SFTConfig.completion_only_loss`（默认 `None`，由数据格式推断）。这正是作业1讨论的“shift + ignore_index + 按有效 token 归约”的工程实现。

**对应关系：** 论文里的 SFT 目标 `-Σ log π(y_t | x, y_<t)` 在代码中拆成三件事：模型内部 shift、label mask、按有效 token 平均。

## 2. DPO：偏好对如何变成二分类损失

- 入口：`trl/trainer/dpo_trainer.py:1416` `DPOTrainer._compute_loss`。
- 前向：`outputs = model(**model_kwargs, labels=labels, fused_lm_head=True)`（第1430行），`per_token_logps = outputs.log_probs[:, -seq_len:]`（第1433行）。
- 序列对数概率：`logps = per_token_logps.sum(dim=1)`（第1435行），随后 `chosen_logps, rejected_logps = logps.chunk(2, dim=0)`（第1447行）。
- 参考模型：若使用 PEFT，代码通过临时禁用 adapter 得到参考模型输出（第1459–1467行），不必单独存一份参考权重。
- 对数比率：`chosen_logratios = chosen_logps - ref_chosen_logps`，`rejected_logratios = rejected_logps - ref_rejected_logps`（第1481–1482行）。
- sigmoid 损失：`per_sequence_loss = -F.logsigmoid(self.beta * delta_score)`（第1519行）。

**对应关系：** DPO 的 `-log σ(β[log π(y_w)/π_ref(y_w) - log π(y_l)/π_ref(y_l)])` 在代码中就是“chosen/rejected 各自减参考 logps、作差、乘 β、过 logsigmoid”。`f_divergence_type` 还支持 forward KL、JS、alpha 散度等变体，说明“DPO”已经发展成方法族。

## 3. GRPO：组内比较、裁剪与可选 KL

### 3.1 生成与打分

- 入口：`trl/trainer/grpo_trainer.py:2578` `_generate_and_score_completions`。
- 每个 prompt 生成 `num_generations` 个 completion；奖励由 `_calculate_rewards`（第1779行）调用奖励函数/奖励模型得到。
- 组内标准化（第2981–3003行）：

```python
mean_grouped_rewards = torch.nanmean(rewards.view(-1, num_generations), dim=1)
std_rewards = nanstd(rewards.view(-1, num_generations), dim=1)
advantages = rewards - mean_grouped_rewards
advantages = advantages / (std_rewards + 1e-4)
```

这就是 GRPO 去掉价值模型的关键：用同一问题的组内均值/标准差作为基线，而不是训练一个 value model。

### 3.2 损失

- 入口：`grpo_trainer.py:3117` `compute_loss` → `:3198` `_compute_loss`。
- 取 completion 的 per-token logps：`per_token_logps, entropies, aux_loss = self._get_per_token_logps_and_entropies(...)`（第3208行）。
- 重要性比率：`log_ratio = per_token_logps - old_per_token_logps`（第3313行），`coef_1 = torch.exp(log_importance_weights)`（第3325行）。
- 可选 KL：`beta != 0` 时计算 `per_token_kl`（第3328–3332行）。
- 裁剪损失：`loss_type` 支持 `grpo`、`dapo`、`cispo`、`vespo` 等；`cispo` 分支在第3340行之后，使用 `torch.clamp(coef_1, max=epsilon_high)`。

**对应关系：** GRPO 的“组内优势 + PPO 式裁剪”在代码中分成两个阶段：采样阶段算 `advantages`，损失阶段算 `ratio` 并裁剪。`beta=0` 时不做 KL，纯靠奖励与裁剪约束；`beta>0` 时把参考模型拉回来。

### 3.3 实现中值得注意的细节

- **零方差组。** 若同一 prompt 的 4 个 completion 全对或全错，`std=0`，标准化后优势接近 0；这一组不提供梯度。GRPO 的采样难度要与模型当前能力匹配。
- **长度与格式。** `max_completion_length` 限制生成长度；若奖励只看最终答案，模型可能学会“短答案”或“只写 boxed”，需要格式/过程奖励或长度惩罚配合。
- **重要性采样。** 用 vLLM 采样时，`vllm_importance_sampling_ratio` 修正采样器与训练模型的分布差异（第3245–3296行）；不使用 vLLM 时该分支关闭。
- **离线策略掩码。** `off_policy_mask_threshold` 对应 DeepSeek-V3.2 的 OPSM：负优势且 KL 过大的序列会被丢弃（第3123–3146行），这是 2026 年方法族的一个具体演化点。

## 4. 论文、代码与实验的对应

| 论文概念 | 代码位置 | 检查点 |
|---|---|---|
| SFT 的答案 NLL | `sft_trainer.py:1732–1738` | prompt 是否被 mask；分母是否为有效 token |
| DPO 的参考模型 | `dpo_trainer.py:1459–1478` | PEFT 时是否临时禁用 adapter |
| DPO 的 sigmoid 损失 | `dpo_trainer.py:1519` | `beta` 是否与 config 一致 |
| GRPO 的组内优势 | `grpo_trainer.py:2981–3003` | 组大小、零方差处理 |
| GRPO 的裁剪 | `grpo_trainer.py:3325` 起 | `epsilon`、`loss_type` |
| RLVR 的验证器 | 用户自定义 `reward_funcs` | 验证器是否覆盖失败模式 |

代码走读的价值在于：它把“方法名”拆成可以逐项检查的实现选择。同一个 GRPO，在不同 `loss_type`、`beta`、组大小和奖励函数下，行为可能明显不同；报告实验结果时必须记录这些配置。
