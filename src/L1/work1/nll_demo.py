"""L1 作业1：PyTorch 中 NLL 的正确实现与常见坑。

对照对象：PPT 第109页备注中 Qwen 生成的代码。
本脚本用可复现的小实验回答四个问题：
1) NLL 与 cross_entropy、perplexity 的关系；
2) 为什么自回归语言模型必须 shift；
3) padding 与 reduction 如何改变损失；
4) log_softmax 与 softmax+log 的数值稳定性差异。
"""

from __future__ import annotations

import json
import math

import torch
import torch.nn.functional as F

torch.manual_seed(0)


def manual_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """逐位置 NLL：-log P(target)，返回形状与 targets 一致。"""
    log_probs = F.log_softmax(logits, dim=-1)
    return -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def qwen_style_sum(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """复现 PPT 中 Qwen 代码的核心路径：log_softmax + gather + squeeze + sum。"""
    probs = F.softmax(logits, dim=-1)  # 原代码计算了但未使用
    _ = probs
    log_probs = F.log_softmax(logits, dim=-1)
    predicted_log_probs = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze()
    return float(-predicted_log_probs.sum())


def correct_causal_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    pad_id: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """标准因果语言模型损失：logits[:, :-1] 预测 input_ids[:, 1:]。"""
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        input_ids[:, 1:].reshape(-1),
        ignore_index=pad_id,
        reduction=reduction,
    )


def experiment_toy():
    """PPT 中的 0.8/0.15/0.05 例子。"""
    logits = torch.log(torch.tensor([[0.8, 0.15, 0.05]]))
    targets = torch.tensor([0])
    per_token = manual_nll(logits, targets)
    return {
        "name": "toy_distribution",
        "manual_nll": float(per_token.item()),
        "qwen_style_sum": qwen_style_sum(logits, targets),
        "cross_entropy_mean": float(F.cross_entropy(logits, targets, reduction="mean")),
        "cross_entropy_sum": float(F.cross_entropy(logits, targets, reduction="sum")),
        "perplexity": float(torch.exp(per_token.mean()).item()),
    }


def experiment_reduction():
    """sum 与 mean 的差别：Qwen 代码是 sum，cross_entropy 默认是 mean。"""
    logits = torch.randn(2, 4, 5)
    targets = torch.randint(0, 5, (2, 4))
    per_token = manual_nll(logits, targets)
    total = float(per_token.sum())
    mean = float(per_token.mean())
    return {
        "name": "reduction",
        "num_tokens": int(targets.numel()),
        "manual_sum": total,
        "manual_mean": mean,
        "ratio_sum_over_mean": total / mean,
        "qwen_style_sum": qwen_style_sum(logits, targets),
        "cross_entropy_default_mean": float(
            F.cross_entropy(logits.reshape(-1, 5), targets.reshape(-1))
        ),
    }


def experiment_shift_leakage():
    """模型只会复制当前 token：不 shift 时损失接近 0，shift 后损失很高。"""
    input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
    vocab = 5
    logits = F.one_hot(input_ids, num_classes=vocab).float() * 10.0

    no_shift = F.cross_entropy(logits.reshape(-1, vocab), input_ids.reshape(-1))
    shifted = correct_causal_loss(logits, input_ids)
    return {
        "name": "shift_leakage",
        "no_shift_loss": float(no_shift),
        "shifted_loss": float(shifted),
        "note": "模型被构造成完美复制当前 token；no_shift 接近 0，shifted 才是真实下一词预测。",
    }


def experiment_padding():
    """padding 位置若参与损失，会稀释均值；ignore_index 才是正确做法。"""
    logits = torch.randn(2, 4, 5)
    targets_with_pad = torch.tensor([[1, 2, -100, -100], [4, 3, 2, 1]])
    valid = targets_with_pad != -100
    per_token = manual_nll(logits, targets_with_pad.clamp(min=0))
    correct_mean = float((per_token * valid).sum() / valid.sum())
    naive_mean = float(per_token.mean())

    try:
        qwen_style_sum(logits, targets_with_pad)
        gather_error = None
    except RuntimeError as exc:
        gather_error = str(exc).splitlines()[0]

    return {
        "name": "padding",
        "valid_tokens": int(valid.sum()),
        "all_positions": int(valid.numel()),
        "correct_mean_ignore_pad": correct_mean,
        "naive_mean_including_pad": naive_mean,
        "gather_with_minus100_error": gather_error,
        "cross_entropy_ignore_index": float(
            F.cross_entropy(logits.reshape(-1, 5), targets_with_pad.reshape(-1),
                            ignore_index=-100)
        ),
    }


def experiment_squeeze_shape():
    """T=1 时 squeeze() 会把 [B,1] 压成 [B]；若 B>1，逐样本损失被合并。"""
    logits = torch.randn(3, 1, 5)
    targets = torch.randint(0, 5, (3, 1))
    per_token = manual_nll(logits, targets)
    squeezed = per_token.squeeze()
    return {
        "name": "squeeze_shape",
        "per_token_shape": list(per_token.shape),
        "squeezed_shape": list(squeezed.shape),
        "sum_after_squeeze": float(-F.log_softmax(logits, dim=-1)
                                   .gather(-1, targets.unsqueeze(-1))
                                   .squeeze().sum()),
        "note": "squeeze() 不是 squeeze(-1)；T=1 且 B>1 时逐样本结构被压平。",
    }


def experiment_numerical_stability():
    """极端 logits 下 softmax+log 会下溢，log_softmax 保持有限。"""
    logits = torch.tensor([[1000.0, -1000.0]])
    stable = F.log_softmax(logits, dim=-1)
    unstable = torch.log(F.softmax(logits, dim=-1))
    return {
        "name": "numerical_stability",
        "log_softmax": stable.tolist(),
        "log_of_softmax": unstable.tolist(),
        "note": "log(softmax) 在第二类上得到 -inf；log_softmax 得到 -2000，仍可计算 NLL。",
    }


def main():
    results = [
        experiment_toy(),
        experiment_reduction(),
        experiment_shift_leakage(),
        experiment_padding(),
        experiment_squeeze_shape(),
        experiment_numerical_stability(),
    ]

    for r in results:
        print(f"\n== {r['name']} ==")
        for key, value in r.items():
            if key == "name":
                continue
            print(f"  {key}: {value}")

    with open("src/L1/work1/nll_results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print("\nwrote src/L1/work1/nll_results.json")


if __name__ == "__main__":
    main()
