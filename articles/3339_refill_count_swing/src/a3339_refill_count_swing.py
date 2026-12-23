"""3339 同じ容器に±20%ばらつく粒を詰め直すたびに、入る個数は平均の何%ずつ振れるのか？（粒の詰まり方）

共通の場（場の種3333）の粒の列を使う。詰め直すたびに、粒は同じ作り方の別の粒になる。場面の乱数は使わない。
振れ＝1,000回の個数の標準偏差÷平均。
"""
import csv
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from common import (REPS, FIELD_SEED, FIELD_EXPECTED, LOWEST, ABOVE, ROLL, WIDTH, LID, RES, DATA, BLUE, INK,
                    draws, spread_size, pack, worst_overlap, count_in, mean_band, boot_band, q_inv, field_check, rounded, save)

SRC = "出典：作成者が置いた架空の容器と粒（乱数の種 3333）。平らな（2次元の）容器の値"
REMAKE = (333301, 333302, 333303, 333304, 333305)


def summ(n):
    return {"mean": mean_band(n), "sd": boot_band(lambda a: a.std(ddof=1), n), "sway_pct": boot_band(lambda a: 100 * a.std(ddof=1) / a.mean(), n),
            "min": int(n.min()), "max": int(n.max()), "q025": int(q_inv(n, .025)), "q975": int(q_inv(n, .975)),
            "min_from_mean_pct": float(100 * (n.min() / n.mean() - 1)), "max_from_mean_pct": float(100 * (n.max() / n.mean() - 1))}


def fill(D, x, W=WIDTH, lid=LID, mode=LOWEST):
    X, Y = pack(D, x, W, mode)
    return count_in(Y, D, lid), X, Y


def same_sets(u, block=10):
    """10個ごとに、大きさの組をどの回も同じ10通りにする（10個の中の順だけがでたらめ）"""
    k = u.shape[1] // block
    return (np.argsort(np.argsort(u.reshape(len(u), k, block), 2), 2).reshape(len(u), -1) + 0.5) / block


def write(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def compute():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("共通の場の確かめ", out["field_check"]["all_equal"], flush=True)
    u, v, x = draws(FIELD_SEED, REPS, 160); D = spread_size(u); n, X, Y = fill(D, x)
    out["main"] = summ(n); out["main"]["worst_overlap"] = worst_overlap(X, Y, D, WIDTH)
    # 面積の合計だけで個数が決まるとしたら
    A = np.cumsum(math.pi / 4 * D ** 2, 1); room = A[np.arange(len(D)), n - 1].mean(); m = (A <= room).sum(1)
    out["by_area_only"] = {"area_room": float(room), "mean": float(m.mean()), "sd": float(m.std(ddof=1)), "correlation": float(np.corrcoef(m, n)[0, 1])}
    k, a, b = fill(spread_size(same_sets(u)), x); out["same_sets"] = summ(k)
    out["variants"] = {}
    for label, W, lid, s, mode in (("幅5・高さ10", 5.0, 10.0, .2, LOWEST), ("幅3.5・高さ20", 3.5, 20.0, .2, LOWEST), ("幅10・高さ20", 10.0, 20.0, .2, LOWEST),
                                   ("幅5・高さ40", 5.0, 40.0, .2, LOWEST), ("±10%ばらつく粒", 5.0, 20.0, .1, LOWEST), ("±30%ばらつく粒", 5.0, 20.0, .3, LOWEST),
                                   ("上から届く所だけ", 5.0, 20.0, .2, ABOVE), ("落とした所の近くで止まる", 5.0, 20.0, .2, ROLL)):
        g = 160 if W * lid == 100 else int(W * lid * 1.4) + 12
        p, q, r = draws(FIELD_SEED, REPS, g); E = spread_size(p, s); c, X2, Y2 = fill(E, r, W, lid, mode); out["variants"][label] = summ(c)
        if mode != LOWEST:
            out["variants"][label]["worst_overlap"] = worst_overlap(X2, Y2, E, W)
        print(label, flush=True)
    out["remake"] = {}
    for s in REMAKE:
        p, q, r = draws(s, REPS, 160); out["remake"][str(s)] = summ(fill(spread_size(p), r)[0])
    z = out["remake"].values(); q = lambda k: [min(r[k][0] for r in z), max(r[k][0] for r in z)]
    out["remake_range"] = {"sway_pct": q("sway_pct"), "mean": q("mean"), "sd": q("sd")}
    lo, hi = int(n.argmin()), int(n.argmax())
    out["sample_runs"] = {"fewest": [lo + 1, int(n[lo]), float(D[lo, :n[lo]].mean())], "most": [hi + 1, int(n[hi]), float(D[hi, :n[hi]].mean())]}
    with open(RES / "a3339_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write(RES / "variants.csv", ["置き方", "平均の個数", "標準偏差", "平均の何%", "幅の下", "幅の上", "いちばん少ない回", "いちばん多い回"],
          [[t, "%.4f" % r["mean"][0], "%.4f" % r["sd"][0]] + ["%.4f" % c for c in r["sway_pct"]] + [r["min"], r["max"]]
           for t, r in [("主（幅5・高さ20）", out["main"]), ("大きさの組をそろえる", out["same_sets"])] + list(out["variants"].items())])
    write(DATA / "counts.csv", ["回", "入った個数", "大きさの組をそろえたときの個数"], [[i + 1, int(p), int(q)] for i, (p, q) in enumerate(zip(n, k))])
    write(DATA / "sample_runs.csv", ["回", "番号", "直径", "横", "高さ"],
          [[t + 1, i + 1, "%.6f" % D[t, i], "%.6f" % X[t, i], "%.6f" % Y[t, i]] for t in (lo, hi) for i in range(n[t])])


def draw():
    out = json.load(open(RES / "a3339_main.json", encoding="utf-8")); c = np.loadtxt(DATA / "counts.csv", delimiter=",", skiprows=1, dtype=int)
    r2 = lambda a: "%.2f" % rounded({"a": a}, 2)["a"]
    # 図1：個数の散らばり
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.8), sharex=True, sharey=True)
    for ax, j, r, t in ((axes[0], 1, out["main"], "詰め直すたびに別の粒（主な場）"), (axes[1], 2, out["same_sets"], "10個ごとの大きさの組をそろえ、順だけでたらめ")):
        k, h = np.unique(c[:, j], return_counts=True); ax.bar(k, h, 0.82, color=BLUE); ax.axvline(r["mean"][0], color=INK, ls=":", lw=1.4)
        ax.set_title("%s：平均%s個、振れ%s%%" % (t, r2(r["mean"][0]), r2(r["sway_pct"][0])), fontsize=12); ax.set_ylabel("回数")
    axes[1].set_xlabel("高さ20の容器に入った個数"); axes[1].set_xticks(range(86, 104, 2))
    fig.tight_layout(); save(fig, "a3339_histogram.png", SRC + "。1,000回。点線＝平均")
    # 図2：容器の大きさと振れ
    v = out["variants"]; pts = [("幅5・高さ10", v["幅5・高さ10"]), ("幅3.5・高さ20", v["幅3.5・高さ20"]), ("幅5・高さ20（主）", out["main"]), ("幅5・高さ40", v["幅5・高さ40"]), ("幅10・高さ20", v["幅10・高さ20"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, k, t, fmt in ((axes[0], "sd", "個数の振れ（標準偏差、個）", "%s個"), (axes[1], "sway_pct", "平均の何%か", "%s%%")):
        for i, (lab, r) in enumerate(pts):
            a, lo, hi = r[k]; ax.barh(i, a, 0.6, color=BLUE); ax.plot([lo, hi], [i, i], color=INK, lw=1.6); ax.text(hi + 0.06, i, fmt % r2(a), va="center", fontsize=10)
        ax.set_title(t, fontsize=12); ax.set_xlim(0, 5)
    axes[0].set_yticks(range(5)); axes[0].set_yticklabels(["%s\n平均%s個" % (t, r2(r["mean"][0])) for t, r in pts], fontsize=9.5); axes[0].invert_yaxis()
    fig.suptitle("たくさん入る容器は、個数の振れが大きく、割合の振れは小さい", y=1.02)
    save(fig, "a3339_by_container.png", SRC + "。黒い線＝95%の幅")
    # 図3：いちばん少ない回と多い回
    rows = np.loadtxt(DATA / "sample_runs.csv", delimiter=",", skiprows=1)
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 7.6), sharey=True)
    for ax, k, t in ((axes[0], "fewest", "いちばん少ない回"), (axes[1], "most", "いちばん多い回")):
        no, cnt, dm = out["sample_runs"][k]; g = rows[rows[:, 0] == no]
        for _, _, d, a, b in g:
            ax.add_patch(Circle((a, b), d / 2, fc=BLUE, ec="white", lw=0.6))
        ax.plot([0, 0, 5, 5], [20, 0, 0, 20], color=INK, lw=1.4); ax.plot([0, 5], [20, 20], color=INK, ls=":", lw=1.2); ax.set_aspect("equal")
        ax.set_xlim(-0.3, 5.3); ax.set_ylim(-0.3, 20.4); ax.set_xticks([0, 5]); ax.set_yticks(range(0, 21, 5)); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_visible(False)
        ax.set_title("%s\n%d個（直径の平均%s）" % (t, cnt, r2(dm)), fontsize=11)
    axes[0].set_ylabel("高さ（粒の直径の平均＝1）"); fig.suptitle("同じ容器でも、入った粒の大きさが違う", y=0.98, fontsize=13)
    save(fig, "a3339_sample.png", SRC + "。\n点線＝容器のふち。初めてふちをはみ出した粒の手前まで", y=0.05)


if __name__ == "__main__":
    compute(); draw()
