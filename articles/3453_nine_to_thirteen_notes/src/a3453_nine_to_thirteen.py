"""3453 上がる・下がる・同じだけの書き方で、続く音を9音から13音に増やすと、5,000曲のうち残る曲は何分の1になるのか？（旋律の探し方）

共通の場（場の種3453）を使う。続けて口ずさむ音を5〜18音に替え、残る曲の数を数えて、式の値・素朴な見込みと並べる。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import *

SRC = "出典：作成者が置いた架空の曲の目録（乱数の種 3453）"
BIAS = (("弱い", WEAK), ("主", MAIN), ("強い", STRONG))
REMAKES = tuple(345301 + i for i in range(5))


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pct(v):
    """印（回ごと）の割合（%）と幅。幅は0〜100%で止める"""
    m, lo, hi = mean_band(v)
    return [100 * m, max(100 * lo, 0.0), min(100 * hi, 100.0)]


def times(a, b):
    """平均どうしの比（a÷b）と幅"""
    return list(boot_band(lambda x, y: x / y, a, b))


def lab(x, nd):
    """図に書く数（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def edge(ax, x, t):
    ax.vlines(x, t[1], t[2], color=INK, lw=1.3, zorder=5)


def left(songs, who, at, n, way, bias):
    """続く n 音を口ずさんだときの残る曲の数（回ごと）と、式の値"""
    x = sing(songs, who, at, n)
    return find(songs[:SONGS], x, way, who)[0], float(expect_left(x, way, bias=bias).mean())


def row(r, f):
    return {"left": list(mean_band(r)), "formula": f, "median": int(q_inv(r, .5)), "q90": int(q_inv(r, .9)), "max": int(r.max())}


def naive(songs, who, at):
    """割合の表を使わない見込み。9音と13音の残る曲と、何分の1か"""
    f = np.bincount(moves(songs[:SONGS], THREE).ravel(), minlength=3) / (SONGS * (LEN - 1)); g = {"share_pct": (100 * f).tolist(), "one_place": 3 ** 4}
    for nm, way in (("equal", lambda n: np.array([3. ** (1 - n)])), ("shares", lambda n: f[moves(sing(songs, who, at, n), THREE)].prod(1))):
        r = [float(1 + (SONGS - 1) * (1 - (1 - way(n)) ** (LEN - n + 1)).mean()) for n in (9, 13)]
        g[nm] = {"left_9": r[0], "left_13": r[1], "times": r[0] / r[1]}
    return g


def main():
    out = checked(); out["by_bias"] = {}; rows = []; data = []
    for nm, b in BIAS:
        s, w, a, _ = make_field(bias=b); T, W = {}, {}; g = {"three": {}, "width": {}}
        for n in range(5, 19):
            T[n], f = left(s, w, a, n, THREE, b); g["three"][str(n)] = row(T[n], f)
            W[n], f = left(s, w, a, n, WIDTH, b); g["width"][str(n)] = row(W[n], f)
        for k, r in (("three", T), ("width", W)):
            g[k + "_step"] = {f"{n}-{n + 1}": times(r[n], r[n + 1]) for n in range(5, 18)}
            for p, q in ((9, 13), (5, 9)):
                g[f"{k}_times_{p}_{q}"] = times(r[p], r[q]); g[f"{k}_times_{p}_{q}_formula"] = g[k][str(p)]["formula"] / g[k][str(q)]["formula"]
            if k == "three": g["three_times_9_13_others"] = times(r[9] - 1, r[13] - 1)      # 本当の1曲を除く
            rows += [{"bias": b, "way": k, "notes": n, "left_mean": v["left"][0], "left_lo": v["left"][1], "left_hi": v["left"][2], "formula": v["formula"], "median": v["median"], "q90": v["q90"], "max": v["max"]} for n, v in g[k].items()]
        if b == MAIN:
            out["naive"] = naive(s, w, a); data = [{"ask": i + 1, "song": int(w[i]) + 1, "start": int(a[i]) + 1, "left_9": int(T[9][i]), "left_13": int(T[13][i])} for i in range(ASKS)]
        out["by_bias"][nm] = g
    out["remake"] = []
    for z in REMAKES:
        s, w, a, _ = make_field(z); r = {n: left(s, w, a, n, THREE, MAIN)[0] for n in (9, 13)}
        q = {n: left(s, w, a, n, WIDTH, MAIN)[0] for n in (5, 9, 13)}
        out["remake"].append({"seed": z, "left_9": float(r[9].mean()), "left_13": float(r[13].mean()), "times": float(r[9].mean() / r[13].mean()),
                              "median_9": int(q_inv(r[9], .5)), "median_13": int(q_inv(r[13], .5)),
                              "width_times_9_13": float(q[9].mean() / q[13].mean()), "width_times_5_9": float(q[5].mean() / q[9].mean())})
    dump(out, "a3453_main.json"); write(RES / "a3453_by_notes.csv", rows); write(DATA / "a3453_asks.csv", data)
    M = out["by_bias"]["主"]; N = list(range(5, 19))

    # 図1：音の数と残る曲
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    for k, c, mk, l in (("three", BLUE, "o", "3通りの書き方：数えた値"), ("width", ORANGE, "s", "音の幅の書き方：数えた値")):
        ax.plot(N, [M[k][str(n)]["left"][0] for n in N], "-" + mk, color=c, label=l)
        ax.plot(N, [M[k][str(n)]["formula"] for n in N], ":", color=INK, lw=1.3, zorder=4, label="割合の表から出した式の値" if k == "width" else None)
    for n, d in ((9, 1.3), (13, 1.3)):
        ax.text(n + .1, M["three"][str(n)]["left"][0] * d, lab(M["three"][str(n)]["left"][0], 1) + "曲", fontsize=10)
        ax.text(n + .1, M["width"][str(n)]["left"][0] * 1.25, lab(M["width"][str(n)]["left"][0], 2) + "曲", fontsize=10)
    ax.set_yscale("log"); ax.set_yticks((1, 10, 100, 1000, 5000), ["1", "10", "100", "1,000", "5,000"]); ax.minorticks_off(); ax.set_ylim(.8, 7000)
    ax.set_xticks(N); ax.set(xlabel="続けて口ずさんだ音の数", ylabel="残る曲の平均（曲、対数の目盛り）"); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("音を足すと残る曲は減るが、減り方は書き方と音の数で違う"); save(fig, "a3453_left_by_notes.png", SRC + "。目録5,000曲、4,000回の平均。主の偏り")

    # 図2：1音足すごとに何分の1か
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, k, c, l in ((axs[0], "three", BLUE, "3通りの書き方"), (axs[1], "width", ORANGE, "音の幅の書き方")):
        for (nm, _), ls, mk in zip(BIAS, (":", "-", "--"), ("o", "s", "^")):
            v = [out["by_bias"][nm][k + "_step"][f"{n}-{n + 1}"][0] for n in range(5, 18)]
            ax.plot(range(5, 18), v, ls + mk, color=c, ms=5, label=f"{nm}偏り" if nm != "主" else "主の偏り")
        ax.set_xticks(range(5, 18), [f"{n}→{n + 1}" for n in range(5, 18)], fontsize=8.5, rotation=45); ax.set(title=l, xlabel="足した1音", ylabel="残る曲の平均が何分の1になるか", ylim=(0, None)); ax.legend(frameon=False, fontsize=9)
    axs[0].axhline(3, color=INK, ls=":", lw=1); axs[0].text(17, 3.05, "3つが同じ割合なら3分の1", ha="right", fontsize=9); axs[0].set_ylim(0, 3.6)
    fig.suptitle("1音足したときの減り方は、一定ではない", fontsize=13); fig.tight_layout(); save(fig, "a3453_step.png", SRC + "。目録5,000曲、4,000回の平均どうしの比")

    # 図3：9音→13音で何分の1か。見込みと数えた値
    v = out["naive"]; t = M["three_times_9_13"]; w9, w5 = M["width_times_9_13"], M["width_times_5_9"]
    L = [("素朴な見込み：1か所だけを見て\n3つが同じ割合", 81.), ("曲の中の探す所と、本当の1曲も数え\n3つが同じ割合", v["equal"]["times"]), ("3つの割合を使い\n動きどうしは関係ないとする", v["shares"]["times"]), ("割合の表から出した式", M["three_times_9_13_formula"]), ("数えた値（3通りの書き方）", t[0]), ("数えた値（音の幅の書き方）", w9[0])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (_, x) in enumerate(L):
        ax.barh(i, x, .62, color=(BLUE if i == 4 else ORANGE) if i > 3 else "white", ec=INK if i < 4 else "none", ls=":" if i < 4 else "-", lw=1.2); ax.text(x + 1.6, i, lab(x, 1 if i else 0) + "分の1", va="center", fontsize=10)
    for i, q in ((4, t), (5, w9)): ax.hlines(i, q[1], q[2], color=INK, lw=1.3)
    ax.set_yticks(range(6), [l for l, _ in L], fontsize=9.5); ax.invert_yaxis(); ax.set(xlim=(0, 95), xlabel="9音から13音に足したとき、残る曲が何分の1になるか")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, ls=":"), plt.Rectangle((0, 0), 1, 1, fc=BLUE), plt.Rectangle((0, 0), 1, 1, fc=ORANGE)], labels=["式・見込み", "数えた値：3通り", "数えた値：音の幅"], frameon=False, fontsize=9, loc="lower right")
    ax.set_title("81分の1にはならない：見込みを詰めると、数えた値に近づく"); save(fig, "a3453_naive.png", SRC + "。目録5,000曲、主の偏り。細い線は95%の幅")


if __name__ == "__main__":
    main()
