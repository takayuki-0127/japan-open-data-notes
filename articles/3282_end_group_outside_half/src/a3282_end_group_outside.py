"""3282 両端の組と真ん中の組とで、すき間が±0.5の外に出る割合は何倍違い、全体の割合だけを見ると端の組をどれだけ低く見るのか？（部品の相手選び）

共通の場（場の種3273）を±2の等分で5組に分け、組んだ対のうち、すき間が±0.5の外に出る割合を組ごとに数える。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, even_cuts, by_cuts, by_rank, pair_up, boot_band, field_check, rounded, FIELD_EXPECTED,
                    SD_HOLE, SD_SHAFT, RES, DATA, save, BLUE, ORANGE, INK)

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
REMAKES = (327301, 327302, 327303, 327304, 327305)
LINE = 0.5


def even(H, A, g=5, reach=2.0):
    c = even_cuts(g, reach); return pair_up(H, A, by_cuts(H, c), by_cuts(A, c), g)


def outside(P, line=LINE):
    """回×組の、±line の外に出た対の数と、組んだ対の数"""
    g = P["made"].shape[1]
    return np.bincount(P["lot"] * g + P["group"], np.abs(P["gap"]) > line, minlength=P["made"].size).reshape(-1, g), P["made"]


def compare(P, line=LINE):
    """両端・真ん中・全体の割合（%）と、倍・差（どれも幅つき）"""
    o, m = outside(P, line); mid = o.shape[1] // 2
    e, w, c, v, a, b = o[:, [0, -1]].sum(1), m[:, [0, -1]].sum(1), o[:, mid], m[:, mid], o.sum(1), m.sum(1)
    pct = lambda x, y: 100 * x / y
    r = {"ends": boot_band(pct, e, w), "middle": boot_band(pct, c, v), "whole": boot_band(pct, a, b),
         "ends_minus_whole": boot_band(lambda p, q, s, t: 100 * (p / q - s / t), e, w, a, b),
         "ends_minus_middle": boot_band(lambda p, q, s, t: 100 * (p / q - s / t), e, w, c, v),
         "by_group": (100 * o.sum(0) / m.sum(0)).tolist(),
         "sd_by_group": [float(P["gap"][P["group"] == k].std()) for k in range(o.shape[1])],
         "ends_share_of_pairs_pct": float(100 * w.sum() / b.sum()), "ends_share_of_outside_pct": float(100 * e.sum() / a.sum())}
    if c.sum(): r["ratio"] = boot_band(lambda p, q, s, t: p / q / (s / t), e, w, c, v)
    return r


def cdf(x):
    return np.array([.5 * (1 + math.erf(v / math.sqrt(2))) for v in x])


def formula(g=5, reach=2.0, line=LINE, n=4000):
    """組の中で寸法を見ずに組むときの、±line の外に出る割合（%、式）。穴の寸法を細かく刻んで足し上げる"""
    e = [-8.0, *even_cuts(g, reach), 8.0]; out = []
    for lo, hi in zip(e[:-1], e[1:]):
        h = lo + (np.arange(n) + .5) * (hi - lo) / n; w = np.exp(-h * h / (2 * SD_HOLE ** 2)); w /= w.sum()
        F = lambda t: cdf(np.clip(t, lo, hi) / SD_SHAFT); whole = cdf([hi / SD_SHAFT])[0] - cdf([lo / SD_SHAFT])[0]
        out.append(float(100 * (1 - (w * (F(h + line) - F(h - line))).sum() / whole)))
    return out


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def flat(name, r):
    d = {"setting": name}
    for k in ("ends", "middle", "whole", "ends_minus_middle", "ends_minus_whole"):
        d[k], d[k + "_low"], d[k + "_high"] = r[k]
    d["ratio"], d["ratio_low"], d["ratio_high"] = r.get("ratio", ("", "", "")); d["ends_share_of_pairs_pct"] = r["ends_share_of_pairs_pct"]
    return d


def panels(items, name, title, note, ylim, colors=None):
    fig, axes = plt.subplots(1, len(items), figsize=(10, 3.9), sharey=True)
    for i, (ax, (t, r)) in enumerate(zip(axes, items)):
        v = r["by_group"]; ax.bar(range(1, 6), v, color=(colors or [BLUE] * len(items))[i], width=.7)
        ax.axhline(r["whole"][0], color=INK, ls=":", lw=1.4, label="全体の割合" if i == 0 else None)
        for k, z in enumerate(v): ax.text(k + 1, z + ylim * .012, f"{z:.1f}", ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=.6))
        ax.set_title(t, fontsize=11); ax.set(xticks=range(1, 6), ylim=(0, ylim), xlabel="組の番号")
    fig.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(.99, 1.0))
    fig.suptitle(title, y=1.06, fontsize=13); fig.tight_layout()
    return fig, axes


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    H, A = make_field(); P = even(H, A); m = compare(P); m["formula_by_group"] = formula(); m["formula_ratio"] = m["formula_by_group"][0] / m["formula_by_group"][2]; out["main"] = m

    out["by_line"] = {str(l): (m if l == LINE else compare(P, l)) for l in (.3, .5, .7, 1.0)}
    write(RES / "by_line.csv", [flat(f"±{l}", r) for l, r in out["by_line"].items()])
    out["by_reach"] = {}
    for T in (1.5, 2.0, 2.5, 3.0, 4.0):
        r = m if T == 2 else compare(even(H, A, 5, T)); r["formula_by_group"] = formula(5, T); out["by_reach"][f"{T:g}"] = r
    write(RES / "by_reach.csv", [flat(f"±{t}を5等分", r) for t, r in out["by_reach"].items()])
    out["by_other"] = {"±2を3等分": compare(even(H, A, 3)), "±2を10等分": compare(even(H, A, 10)),
                       "等しい個数の5組": compare(pair_up(H, A, by_rank(H), by_rank(A))), "軸の散らばり1.0・±2を5等分": compare(even(H, A / SD_SHAFT))}
    write(RES / "by_other.csv", [flat(k, r) for k, r in out["by_other"].items()])
    out["remake"] = []
    for s in REMAKES:
        h, a = make_field(s); r = compare(even(h, a)); q = compare(even(h, a, 5, 4.0))
        out["remake"].append({"seed": s, "ends": r["ends"][0], "middle": r["middle"][0], "whole": r["whole"][0], "ratio": r["ratio"][0],
                              "ends_minus_whole": r["ends_minus_whole"][0], "reach4_ends_minus_middle": q["ends_minus_middle"][0]})
    json.dump(out, open(RES / "a3282_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    o, n = outside(P)
    write(DATA / "groups_by_lot.csv", [{"lot": i + 1, **{f"outside_{k + 1}": int(o[i, k]) for k in range(5)}, **{f"pairs_{k + 1}": int(n[i, k]) for k in range(5)}} for i in range(len(o))])

    # 図
    fig, ax = plt.subplots(figsize=(7.6, 4.4)); v = m["by_group"]; g = np.arange(1, 6)
    ax.bar(g, v, color=BLUE, width=.65)
    for k, z in enumerate(v): ax.text(k + 1, z + .8, f"{z:.1f}%", ha="center", fontsize=10)
    ax.axhline(m["whole"][0], color=INK, ls=":", lw=1.5, label=f"全体の割合 {m['whole'][0]:.1f}%")
    ax.set_xticks(g, ["組1\n−1.2より下", "組2\n−1.2〜−0.4", "組3\n−0.4〜+0.4", "組4\n+0.4〜+1.2", "組5\n+1.2以上"]); ax.set(ylim=(0, 52), ylabel="±0.5の外に出た対の割合（%）")
    ax.legend(frameon=False, loc="upper center"); ax.set_title("±2を等分した5組では、全体の割合は端の組より低い"); save(fig, "a3282_by_group.png", SRC + "。割合は組んだ対のうち", y=-.04)

    fig, axes = panels([(f"±{t}を等分", out["by_reach"][t]) for t in ("2", "2.5", "3", "4")], "", "±2の等分では端の組、±4の等分では真ん中の組の方が多い", "", 54)
    axes[0].set_ylabel("±0.5の外に出た対の割合（%）"); save(fig, "a3282_by_reach.png", SRC + "。どれも5組。軸の散らばり1.3")
    fig, axes = panels([(f"±{l}の外", out["by_line"][l]) for l in ("0.3", "0.5", "0.7", "1.0")], "", "±2の等分では、線を遠くに置くほど内側の組が0に近づく", "", 72)
    axes[0].set_ylabel("線の外に出た対の割合（%）"); save(fig, "a3282_by_line.png", SRC + "。±2を等分した5組")


if __name__ == "__main__":
    main()
