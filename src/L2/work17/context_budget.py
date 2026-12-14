"""第二讲作业17：长上下文能否放下、是否够快。

对应 PPT：L2-part2 第223页，解析见第224页。
假想设备：40 GB，100 TFLOP/s，1 TB/s；7B GQA：L=32，d=4096，h_KV=8，d_h=128；
权重与 KV 均为 BF16；B=4，s=32768。
"""

from dataclasses import dataclass

DEVICE_GB = 40.0
COMPUTE_TFLOP_S = 100.0
BANDWIDTH_TB_S = 1.0
BYTES = 2  # BF16

N_PARAMS = 7e9
L = 32
D = 4096
H_KV = 8
D_H = 128
B = 4
S = 32768


@dataclass(frozen=True)
class Case:
    label: str
    batch: int
    seq_len: int


def kv_bytes(batch: int, seq_len: int) -> int:
    """标准 GQA 缓存：2（K/V）* L * B * s * h_KV * d_h * 字节数。"""
    return 2 * L * batch * seq_len * H_KV * D_H * BYTES


def weight_bytes() -> int:
    return int(N_PARAMS * BYTES)


def step_flops(batch: int, seq_len: int) -> float:
    """单步主项：2BN（权重） + 4LBsd（查询访问历史）。"""
    return 2.0 * batch * N_PARAMS + 4.0 * L * batch * seq_len * D


def evaluate(case: Case) -> dict:
    w_bytes = weight_bytes()
    kv_b = kv_bytes(case.batch, case.seq_len)
    total_bytes = w_bytes + kv_b
    flops = step_flops(case.batch, case.seq_len)
    t_compute_ms = flops / (COMPUTE_TFLOP_S * 1e12) * 1e3
    t_mem_ms = total_bytes / (BANDWIDTH_TB_S * 1e12) * 1e3
    return {
        "case": case,
        "weight_gb": w_bytes / 1e9,
        "kv_gib": kv_b / 2**30,
        "kv_gb": kv_b / 1e9,
        "total_gb": total_bytes / 1e9,
        "fits": total_bytes / 1e9 <= DEVICE_GB,
        "flops_g": flops / 1e9,
        "t_compute_ms": t_compute_ms,
        "t_mem_ms": t_mem_ms,
        "lower_bound_ms": max(t_compute_ms, t_mem_ms),
    }


def main() -> None:
    cases = (Case("B=4, s=32768", B, S), Case("B=4, s=65536", B, 2 * S))
    for result in map(evaluate, cases):
        c = result["case"]
        print(f"\n== {c.label} ==")
        print(f"权重: {result['weight_gb']:.2f} GB")
        print(f"KV  : {result['kv_gib']:.2f} GiB = {result['kv_gb']:.2f} GB")
        print(f"合计: {result['total_gb']:.2f} GB / 设备 {DEVICE_GB:.0f} GB -> "
              f"{'放得下' if result['fits'] else '放不下'}")
        print(f"单步计算: {result['flops_g']:.2f} GFLOPs -> {result['t_compute_ms']:.3f} ms（理想）")
        print(f"单步流量: {result['total_gb']:.2f} GB -> {result['t_mem_ms']:.3f} ms（理想）")
        print(f"时间下界: max(计算, 流量) = {result['lower_bound_ms']:.3f} ms")

    print("\n分析：")
    print("1) s 未翻倍时，权重 + KV 主项约 31.18 GB < 40 GB，容量必要条件通过；")
    print("   但计算下界约 1.25 ms，流量下界约 31.18 ms，性能主要受显存带宽限制。")
    print("2) s 翻倍后 KV 主项翻倍，合计约 48.36 GB > 40 GB；最先确定的结论是容量不够，")
    print("   此时讨论毫秒数没有意义。")
    print("3) 可行方向：减小 B、KV 量化、分片/卸载、缩短上下文。每项都会改变吞吐、精度或通信。")
    print("4) 提高计算峰值只能改善 1.25 ms 那一侧，无法把 48.36 GB 放进 40 GB。")


if __name__ == "__main__":
    main()
