"""3046 でたらめに選んだ2人に共通の先祖が初めて現れるのは平均何代前で、集まりが200人と1,000人とで何代違うのか？（先祖の数）

共通の場（場の種3045）の系図で、2人の先祖が初めて重なる代を数え、枝の組の数から出す式と比べる。
作り直しの乱数の種は 304601〜304605。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import ORANGE, GRAY, INK, DATA, RES, save

R = c.round_half_up
SRC = "出典：作成者が置いた架空のデータ（記事3046）。乱数の種 3045"
SIZES = (100, 200, 500, 1000)
REDO = (304601, 304602, 304603, 304604, 304605)


def B(v, nd=4):
    """回ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def D(x, y, nd=4):
    """別々に作った2つの場の平均の差と幅［差, 下, 上］"""
    d = x.mean() - y.mean(); h = 1.96 * (x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)) ** .5
    return [R(z, nd) for z in (d, d - h, d + h)]


def formula(n, start=4, gens=30):
    """近い式：t 代前には、2人の枝の組が start×4^(t−1) あり、1組が同じ人になる割合を 1÷n と見る。
    t 代前までに重ならない割合＝exp(−(1〜t 代前の組の合計)÷n)。start は、2人ずつの組から親を選ぶとき2"""
    s = np.cumsum([start * 4.0 ** (t - 1) for t in range(1, gens + 1)]); no = np.r_[1.0, np.exp(-s / n)]
    return float(no.sum()), 100 * (no[:-1] - no[1:])


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(z) for z in r) + "\n")


def check():
    got = c.rounded(c.field_check())
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def first(n, seed=c.FIELD_SEED, **how):
    a = c.first_shared(n, 40, seed=seed, **how); assert a.min() > 0
    return a


def main():
    t0 = time.time(); out = {"field_check": check()}; A = {n: first(n) for n in SIZES}; r = {n: a.mean(1) for n, a in A.items()}
    out["first_shared"] = {n: {"mean": B(r[n]), "formula": R(formula(n)[0], 4), "q10": int(c.q_inv(A[n], .1)), "median": int(c.q_inv(A[n], .5)), "q90": int(c.q_inv(A[n], .9)), "min": int(A[n].min()), "max": int(A[n].max())} for n in SIZES}
    d = D(r[1000], r[200]); raw = r[1000].mean() - r[200].mean()
    out["difference_1000_200"] = {"counted": d, "formula": R(formula(1000)[0] - formula(200)[0], 4), "how_many_times_4_makes_5": R(np.log(5) / np.log(4), 4), "per_doubling": R(raw / np.log2(5), 4), "ratio": R(r[1000].mean() / r[200].mean(), 4)}
    P = {n: first(n, how="pair") for n in (200, 1000)}; p = {n: a.mean(1) for n, a in P.items()}
    out["pair"] = {"200": B(p[200]), "1000": B(p[1000]), "difference": D(p[1000], p[200]), "formula_200": R(formula(200, 2)[0], 4), "formula_1000": R(formula(1000, 2)[0], 4), "minus_main_200": B(p[200] - r[200]), "minus_main_1000": B(p[1000] - r[1000])}
    redo = []
    for s in REDO:
        x, y = first(200, s).mean(1), first(1000, s).mean(1); redo.append([s, B(x)[0], B(y)[0]] + D(y, x))
    wcsv(RES / "redo.csv", ["seed", "mean_200", "mean_1000", "difference", "low", "high"], redo)
    out["redo"] = {k: [min(z[i] for z in redo), max(z[i] for z in redo)] for k, i in (("200", 1), ("1000", 2), ("difference", 3))}
    dist = []
    for n in SIZES:
        f = formula(n)[1]
        for t in range(1, A[n].max() + 1):
            dist.append([n, t, R(100 * (A[n] == t).mean(), 4), R(f[t - 1], 4), R(100 * (A[n] <= t).mean(), 4)])
    wcsv(RES / "by_generation.csv", ["people", "generation", "pct_first_shared", "formula_pct", "pct_so_far"], dist)
    (RES / "a3046_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "runs_first_shared.csv", ["run"] + ["n%d_pair%d" % (n, k + 1) for n in SIZES for k in range(5)], [[i + 1] + [int(z) for n in SIZES for z in A[n][i]] for i in range(c.RUNS)])

    # ---- 図1：代ごとの割合 ----
    fig, ax = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    for x, n in zip(ax, (200, 1000)):
        v = [100 * (A[n] == t).mean() for t in range(1, 9)]; x.bar(range(1, 9), v, color=ORANGE, width=.6, label="数えた割合（5,000組）"); x.plot(range(1, 9), formula(n)[1][:8], "x", color=GRAY, ms=9, mew=2, label="枝の組の数から出した式")
        for t, z in enumerate(v, 1):
            if z > 0:
                x.text(t, max(z, formula(n)[1][t - 1]) + 4.2, "%.1f%%" % R(z, 1), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
        m = r[n].mean(); x.axvline(m, color=INK, ls=":", lw=1.3); x.set_ylim(0, 72); x.set_ylabel("組の割合（%）"); x.set_title("集まりが%s人（点線は平均 %.2f代前）" % (format(n, ","), R(m, 2)), fontsize=11, loc="left")
        x.set_xlim(.4, 8.6)
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper right"); ax[1].set_xticks(range(1, 9)); ax[1].set_xlabel("共通の先祖が初めて現れる代（何代前か）")
    fig.suptitle("2人の先祖が初めて重なる代", y=.97); save(fig, "a3046_by_generation.png", SRC)

    # ---- 図2：人数ごとの平均 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); g = np.geomspace(90, 1100, 60)
    ax.plot(g, [formula(n)[0] for n in g], "-", color=GRAY, lw=1.6, label="枝の組の数から出した式"); ax.plot(SIZES, [r[n].mean() for n in SIZES], "o", color=ORANGE, ms=9, label="数えた平均（1,000回）")
    for n in SIZES:
        ax.text(n, r[n].mean() + .22, "%.2f代前" % R(r[n].mean(), 2), ha="center", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(["%s人" % format(n, ",") for n in SIZES]); ax.minorticks_off(); ax.set_xlim(85, 1200); ax.set_ylim(0, 6.2)
    ax.set_xlabel("集まりの人数（同じ倍率が同じ間隔）"); ax.set_ylabel("初めて共通の先祖が現れる代（平均）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("人数が2倍になるごとに、約0.5代ずつ遠くなる"); save(fig, "a3046_by_size.png", SRC)

    # ---- 図3：差の確かめ ----
    L = [("主な場", d), ("2人ずつの組から親を選ぶ", out["pair"]["difference"])] + [("場の作り直し%d" % (i + 1), z[3:]) for i, z in enumerate(redo)]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, (name, z) in enumerate(L):
        ax.plot(z[1:], [i, i], color=INK, lw=1.3); ax.plot(z[0], i, "o", color=ORANGE, ms=9, label="平均の差（線は幅）" if i == 0 else None); ax.text(1.263, i, "%.3f代" % R(z[0], 3), va="center", fontsize=10)
    ax.axvline(out["difference_1000_200"]["formula"], color=GRAY, ls="--", lw=1.6, label="枝の組の数から出した式"); ax.set_yticks(range(len(L))); ax.set_yticklabels([z[0] for z in L]); ax.invert_yaxis(); ax.set_xlim(1.0, 1.3)
    ax.set_xlabel("1,000人と200人の差（代。軸は1.0から）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.16), ncol=2); ax.set_title("置き方と場を変えても、差は1代あまり"); save(fig, "a3046_difference.png", SRC, y=-.09)
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
