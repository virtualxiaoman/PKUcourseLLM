"""第二讲作业18：资源账本。

对应 PPT：L2-part2 第225页，答案与反例检验见第226页。
给定：N=7B（含嵌入）、D=140B 曝光 token、V=32000、d=4096；
标准 GQA：L=32、B=1、s=8192、h_KV=8、d_h=128、BF16。
"""

BYTES = 2
N_PARAMS = 7e9
D_TOKENS = 140e9
VOCAB = 32000
D_MODEL = 4096
L = 32
H_KV = 8
D_H = 128
SEQ_LEN = 8192


def train_flops(n_params: float, d_tokens: float) -> float:
    """6ND 主项，忽略注意力、重计算等。"""
    return 6.0 * n_params * d_tokens


def weight_gb(n_params: float) -> float:
    return n_params * BYTES / 1e9


def kv_bytes(batch: int, seq_len: int) -> int:
    """2 已包含 K 与 V，不能再额外乘 2。"""
    return 2 * L * batch * seq_len * H_KV * D_H * BYTES


def report(batch: int) -> None:
    kv_b = kv_bytes(batch, SEQ_LEN)
    weights = weight_gb(N_PARAMS)
    total = weights + kv_b / 1e9
    print(f"\n== 并发 B={batch} ==")
    print(f"训练 FLOPs : {train_flops(N_PARAMS, D_TOKENS):.3e}")
    print(f"BF16 权重  : {weights:.3f} GB")
    print(f"KV 缓存    : {kv_b / 2**30:.3f} GiB = {kv_b / 1e9:.9f} GB")
    print(f"权重 + KV  : {total:.9f} GB")
    if batch == 1:
        print(f"相对 16 GB 余量: {16.0 - total:.9f} GB（未计激活、临时空间与运行库）")
    else:
        print("B 翻倍后 KV 翻倍、权重不变；不能把总显存整体乘 2。")
        print(f"是否超过 16 GB: {'是' if total > 16.0 else '否'}")


def main() -> None:
    embed_params = VOCAB * D_MODEL
    print("== 嵌入参数 ==")
    print(f"V x d = {VOCAB} x {D_MODEL} = {embed_params:,} 参数")
    print("若输入/输出共享权重，只计一次；若给定 N 已包含嵌入，不能重复加入总 N。")

    report(batch=1)
    report(batch=2)

    print("\n分析：")
    print("1) 6ND = 5.880e21 FLOPs；BF16 纯权重 14 GB；B=1 时标准 GQA 缓存恰为 1 GiB。")
    print("2) 主项合计约 15.074 GB，名义余量约 0.926 GB，但不能据此宣布可运行。")
    print("3) B=2 时合计约 16.147 GB，已超过 16 GB，说明小余量很容易被动态状态吃掉。")
    print("4) 反例：把 D=140B 唯一 token 换成同量重复曝光，6ND 不变但数据覆盖不同，")
    print("   证明算术预算相同不能推出学习结果相同。")


if __name__ == "__main__":
    main()
