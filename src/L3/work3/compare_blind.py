"""比较作者 rubric 与 Qwen3.5-2B 盲评的排序/相关性。"""

from __future__ import annotations

import json
from pathlib import Path

AUTHOR = {
    ("du_mu_farewell", "A_direct"): 11,
    ("du_mu_farewell", "B_standard"): 14,
    ("du_mu_farewell", "C_example"): 8,
    ("wang_wei_deer_park", "A_direct"): 13,
    ("wang_wei_deer_park", "B_standard"): 20,
    ("wang_wei_deer_park", "C_example"): 15,
    ("li_bai_quiet_night", "A_direct"): 16,
    ("li_bai_quiet_night", "B_standard"): 14,
    ("li_bai_quiet_night", "C_example"): 19,
}


def main() -> None:
    data = json.loads(Path("src/L3/work3/blind_eval.json").read_text(encoding="utf-8"))
    rows = [r for r in data["rows"] if r["scores"]]
    pairs = []
    for r in rows:
        total = sum(r["scores"].values())
        author = AUTHOR.get((r["poem"], r["version"]))
        if author is not None:
            pairs.append((author, total, r["poem"], r["version"]))

    n = len(pairs)
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    cov = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    sx = sum((p[0] - mx) ** 2 for p in pairs) ** 0.5
    sy = sum((p[1] - my) ** 2 for p in pairs) ** 0.5
    pearson = cov / (sx * sy) if sx and sy else 0.0

    # Spearman on totals (ties broken by order; no ties in author totals here)
    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        r = [0] * len(values)
        for rank, idx in enumerate(order, 1):
            r[idx] = rank
        return r

    rx = ranks([p[0] for p in pairs])
    ry = ranks([p[1] for p in pairs])
    mxr, myr = sum(rx) / n, sum(ry) / n
    covr = sum((a - mxr) * (b - myr) for a, b in zip(rx, ry))
    sxr = sum((a - mxr) ** 2 for a in rx) ** 0.5
    syr = sum((b - myr) ** 2 for b in ry) ** 0.5
    spearman = covr / (sxr * syr) if sxr and syr else 0.0

    print(f"n={n} pearson={pearson:.3f} spearman={spearman:.3f}")
    for author, blind, poem, version in sorted(pairs):
        print(f"{poem:<20} {version:<10} author={author:>2} blind={blind:>2}")

    Path("src/L3/work3/blind_agreement.json").write_text(
        json.dumps({"n": n, "pearson": pearson, "spearman": spearman,
                    "pairs": [{"poem": p[2], "version": p[3], "author": p[0], "blind": p[1]} for p in pairs]},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote src/L3/work3/blind_agreement.json")


if __name__ == "__main__":
    main()
