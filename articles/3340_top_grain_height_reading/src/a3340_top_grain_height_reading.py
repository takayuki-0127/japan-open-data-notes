"""3340 いちばん高い粒のてっぺんで高さを読むと、上をならした高さで読むより占める割合を何ポイント低く見て、粒が40個と250個とでその差は何倍違うのか？（粒の詰まり方）

共通の場（場の種3333）の粒の列を使う。場面の乱数は使わない。
この場面だけ、占める割合＝粒の面積の合計÷（容器の幅×読んだ高さ）で出す。「ならす」は高さの読み方で、粒は動かさない。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (REPS, FIELD_SEED, FIELD_EXPECTED, LOWEST, ABOVE, ROLL, WIDTH, RES, DATA, BLUE, GRAY, INK,
                    draws, spread_size, mixed_size, pack, worst_overlap, top_height, level_height, mean_band, boot_band, field_check, rounded, save)

SRC = "出典：作成者が置いた架空の容器と粒（乱数の種 3333）。平らな（2次元の）容器の値"
REMAKE = (333301, 333302, 333303, 333304, 333305)


def read_two(n, kind="spread", W=WIDTH, mode=LOWEST, seed=FIELD_SEED, check=False, keep=None):
    u, v, x = draws(seed, REPS, n); D = spread_size(u) if kind == "spread" else mixed_size(v); X, Y = pack(D, x, W, mode)
    A = (math.pi / 4 * D ** 2).sum(1); H, L = top_height(Y, D), level_height(X, Y, D, W); a, b = 100 * A / (W * H), 100 * A / (W * L)
    r = {"grains": n, "top_pct": mean_band(a), "level_pct": mean_band(b), "low_point": mean_band(b - a), "top_height": float(H.mean()),
         "level_height": float(L.mean()), "gap": mean_band(H - L), "low_point_sway": float((b - a).std(ddof=1))}
    if check:
        r["worst_overlap"] = worst_overlap(X, Y, D, W)
    if keep is not None:
        keep += [[n, i + 1, "%.6f" % d, "%.6f" % p, "%.6f" % q, "%.6f" % H[0], "%.6f" % L[0]] for i, (d, p, q) in enumerate(zip(D[0], X[0], Y[0]))]
    return r, b - a


def pair(**k):
    (r, a), (s, b) = read_two(40, **k), read_two(250, **k)
    return {"n40": r, "n250": s, "times": boot_band(lambda p, q: p.mean() / q.mean(), a, b)}


def compute():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("共通の場の確かめ", out["field_check"]["all_equal"], flush=True)
    sample, by, low = [], {}, {}
    for n in (20, 40, 80, 130, 250, 500):
        by[str(n)], low[n] = read_two(n, check=n in (40, 250), keep=sample if n in (40, 250) else None)
    out["by_grains"] = by; out["times"] = boot_band(lambda p, q: p.mean() / q.mean(), low[40], low[250])
    out["formula"] = {"grain_ratio": 250 / 40, "top_height_ratio": by["250"]["top_height"] / by["40"]["top_height"],
                      "low_point_from_mean_heights": {k: r["level_pct"][0] * r["gap"][0] / r["top_height"] for k, r in by.items()}}
    out["variants"] = {}
    for label, k in (("幅3.5", dict(W=3.5)), ("幅10", dict(W=10.0)), ("大小のまざった粒", dict(kind="mixed")), ("上から届く所だけ", dict(mode=ABOVE, check=True)), ("落とした所の近くで止まる", dict(mode=ROLL, check=True))):
        out["variants"][label] = pair(**k); print(label, flush=True)
    out["remake"] = {str(s): pair(seed=s) for s in REMAKE}
    z = out["remake"].values(); q = lambda f: [min(map(f, z)), max(map(f, z))]
    out["remake_range"] = {"times": q(lambda r: r["times"][0]), "low_point_40": q(lambda r: r["n40"]["low_point"][0]), "low_point_250": q(lambda r: r["n250"]["low_point"][0])}
    with open(RES / "a3340_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = [["主（幅5）"] + line(r) for r in by.values()] + [[t] + line(p[m]) for t, p in out["variants"].items() for m in ("n40", "n250")]
    with open(RES / "by_grains.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["置き方", "粒の数", "てっぺんで読む%", "ならして読む%", "低く見る分", "幅の下", "幅の上", "てっぺんの高さ", "ならした高さ", "高さの差"]); w.writerows(rows)
    with open(DATA / "sample_run1.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["粒の数", "番号", "直径", "横", "高さ", "てっぺんの高さ", "ならした高さ"]); w.writerows(sample)


def line(r):
    return [r["grains"]] + ["%.4f" % z for z in (r["top_pct"][0], r["level_pct"][0], *r["low_point"], r["top_height"], r["level_height"], r["gap"][0])]


def draw():
    out = json.load(open(RES / "a3340_main.json", encoding="utf-8")); by = out["by_grains"]; nd = lambda a, k=2: "%.*f" % (k, rounded({"a": a}, k)["a"])
    rows = np.loadtxt(DATA / "sample_run1.csv", delimiter=",", skiprows=1)
    # 図1：2つの高さの読み方
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.6))
    for ax, n in zip(axes, (40, 250)):
        g = rows[rows[:, 0] == n]; H, L = g[0, 5], g[0, 6]
        for _, _, d, a, b, _, _ in g:
            ax.add_patch(Circle((a, b), d / 2, fc=BLUE, ec="white", lw=0.7))
        ax.plot([0, 0], [0, H + 0.6], color=INK, lw=1.5); ax.plot([5, 5], [0, H + 0.6], color=INK, lw=1.5); ax.plot([0, 5], [0, 0], color=INK, lw=1.5)
        ax.plot([-0.1, 5.3], [H, H], color=INK, lw=1.3); ax.plot([-0.1, 5.3], [L, L], color=INK, lw=1.3, ls="--")
        ax.text(5.4, H, "てっぺん %s" % nd(H), va="bottom", fontsize=10); ax.text(5.4, L, "ならした高さ %s" % nd(L), va="top", fontsize=10)
        ax.set_aspect("equal"); ax.set_xlim(-0.3, 8.6); ax.set_ylim(H - 9.6, H + 0.8); ax.set_xticks([0, 5]); ax.spines["bottom"].set_visible(False)
        ax.set_title("粒%d個%s" % (n, "" if n == 40 else "（上の方だけ）"), fontsize=12); ax.set_ylabel("高さ（粒の直径の平均＝1）")
    fig.suptitle("2つの線の間は、粒が多くても広がらない（1回分）", y=0.99); fig.tight_layout()
    save(fig, "a3340_sample.png", SRC)
    # 図2：2つの読み
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); ks = ("40", "130", "250")
    for j, (k, lab, fc) in enumerate((("top_pct", "てっぺんで読む", BLUE), ("level_pct", "ならして読む（白抜き）", "white"))):
        for i, n in enumerate(ks):
            a, lo, hi = by[n][k]; ax.bar(i + (j - .5) * .36, a, .34, color=fc, ec=BLUE, lw=1.6, label=lab if i == 0 else None); ax.plot([i + (j - .5) * .36] * 2, [lo, hi], color=INK, lw=1.2)
            ax.text(i + (j - .5) * .36, a + 1.2, nd(a), ha="center", fontsize=9.5)
    for i, n in enumerate(ks):
        ax.text(i, 87, "差%sポイント" % nd(by[n]["low_point"][0]), ha="center", fontsize=11)
    ax.set_xticks(range(3)); ax.set_xticklabels(["粒%s個" % n for n in ks]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("粒の面積の合計÷（幅×高さ）（%）")
    ax.legend(frameon=False, ncol=2, loc="upper center"); ax.set_title("てっぺんで読むと低く出る。差は粒が少ないほど大きい")
    save(fig, "a3340_two_readings.png", SRC + "。幅5、1,000回の平均")
    # 図3：高さの差と、低く見る分
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3)); n = [int(k) for k in by]
    for i, k in enumerate(by):
        axes[0].bar(i, by[k]["gap"][0], .6, color=BLUE); axes[0].plot([i, i], by[k]["gap"][1:], color=INK, lw=1.3); axes[0].text(i, by[k]["gap"][0] + .025, nd(by[k]["gap"][0], 3), ha="center", fontsize=9.5)
    axes[0].set_xticks(range(len(n))); axes[0].set_xticklabels(n); axes[0].set_ylim(0, .8); axes[0].set_xlabel("粒の数"); axes[0].set_ylabel("てっぺん−ならした高さ"); axes[0].set_title("高さの差は、ほぼ同じ", fontsize=12)
    t = np.linspace(20, 500, 300); axes[1].plot(t, by["250"]["low_point"][0] * 250 / t, color=GRAY, lw=2, label="粒の数に反比例する線（250個の値から）")
    axes[1].plot(n, [by[k]["low_point"][0] for k in by], "o", color=BLUE, ms=7, label="数えた値")
    for k in by:
        axes[1].annotate(nd(by[k]["low_point"][0]), (int(k), by[k]["low_point"][0]), xytext=(6, 6), textcoords="offset points", fontsize=9.5)
    axes[1].set_ylim(0, 12.5); axes[1].set_xlim(0, 530); axes[1].set_xlabel("粒の数"); axes[1].set_ylabel("低く見る分（ポイント）"); axes[1].legend(frameon=False, fontsize=9.5); axes[1].set_title("低く見る分は、粒が多いほど小さい", fontsize=12)
    fig.tight_layout(); save(fig, "a3340_gap_and_low.png", SRC + "。幅5、1,000回の平均")


if __name__ == "__main__":
    compute(); draw()
