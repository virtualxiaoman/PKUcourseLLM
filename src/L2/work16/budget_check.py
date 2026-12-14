"""第二讲作业16：缩放方案 A/B/C 的预算与可行性检查。

对应 PPT：L2-part2 第157页。
给定：C <= 6e21 FLOPs，单设备纯权重 <= 16 GB，唯一数据 100B token。
A = 10B x 100B，B = 5B x 200B，C = 同 B 但提高专业数据比例。
"""

from dataclasses import dataclass

FLOP_LIMIT = 6e21
WEIGHT_LIMIT_GB = 16.0
UNIQUE_TOKENS = 100e9
BYTES_PER_PARAM = 2  # BF16


@dataclass(frozen=True)
class Plan:
    name: str
    params: float
    tokens: float
    note: str


PLANS = (
    Plan("A", 10e9, 100e9, "10B 参数 x 100B token"),
    Plan("B", 5e9, 200e9, "5B 参数 x 200B token"),
    Plan("C", 5e9, 200e9, "同 B，但提高专业数据比例"),
)


def train_flops(plan: Plan) -> float:
    """训练主项近似 6ND（一次乘加计 2 FLOPs）。"""
    return 6.0 * plan.params * plan.tokens


def weight_gb(plan: Plan) -> float:
    return plan.params * BYTES_PER_PARAM / 1e9


def exposure_epochs(plan: Plan) -> float:
    """以唯一语料为 100B token 计，200B 曝光至少意味着两轮。"""
    return plan.tokens / UNIQUE_TOKENS


def main() -> None:
    print(f"约束：FLOPs <= {FLOP_LIMIT:.2e}，纯权重 <= {WEIGHT_LIMIT_GB:.0f} GB，"
          f"唯一数据 = {UNIQUE_TOKENS / 1e9:.0f}B token，精度 = BF16\n")
    header = f"{'方案':<4}{'6ND FLOPs':>13}{'FLOP 余量':>13}{'纯权重 GB':>11}{'权重可行':>9}{'曝光/唯一':>10}"
    print(header)
    print("-" * len(header))

    for plan in PLANS:
        flops = train_flops(plan)
        weights = weight_gb(plan)
        flop_slack = FLOP_LIMIT - flops
        weight_ok = weights <= WEIGHT_LIMIT_GB
        epochs = exposure_epochs(plan)
        print(f"{plan.name:<4}{flops:>13.3e}{flop_slack:>13.3e}{weights:>11.2f}"
              f"{'是' if weight_ok else '否':>9}{epochs:>9.1f}x")

    print("\n分析：")
    print("1) 三个方案的 6ND 都等于 6e21，算术预算本身无法区分 A/B/C。")
    print("2) BF16 下 A 的纯权重约 20 GB，超过 16 GB 上限，应排除；B/C 约 10 GB，通过权重检查。")
    print("3) B/C 需要 200B 曝光，而唯一语料只有 100B token：至少两轮重复，或引入新数据。")
    print("4) C 提高专业数据比例后，各来源实际轮次不同，专业库可能被更多重复。")
    print("5) 现有信息只能排除 A；B 与 C 的取舍取决于目标任务质量，不能由 FLOPs 相同推出等价。")
    print("6) 下一步最有价值的测量：能区分 B/C 的目标任务（如专业否定关系抽取）+ 通用能力退化检查。")


if __name__ == "__main__":
    main()
