"""3047 集まりの人数が200人から1,000人へ5倍になると、全員に共通の先祖が初めて現れる代は5倍さかのぼるのか、何代しか延びないのか？（先祖の数）

共通の場（場の種3045）で、いまの全員の先祖である人が初めて1人以上いる代を、50〜1,000人の集まりで数える。
作り直しの乱数の種は 304701〜304705。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import GREEN, GRAY, INK, DATA, RES, save

R = c.round_half_up
SRC = "出典：作成者が置いた架空のデータ（記事3047）。乱数の種 3045"
SIZES = (50, 100, 200, 500, 1000)
REDO = (304701, 304702, 304703, 304704, 304705)
GENS = {50: 14, 100: 14, 200: 14, 500: 14, 1000: 14}      # 全部の回で現れるまでさかのぼれる代の数（下で確かめる）


def B(v, nd=4):
    """回ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def D(x, y, nd=4):
    """別々に作った2つの場の平均の差と幅［差, 下, 上］"""
    d = x.mean() - y.mean(); h = 1.96 * (x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)) ** .5
    return [R(z, nd) for z in (d, d - h, d + h)]


def swing(v, nd=4):
    """1回ごとの振れ（10%点・真ん中・90%点・最小・最大）"""
    return dict(zip(("q10", "median", "q90", "min", "max"), [R(z, nd) for z in (c.q_inv(v, .1), c.q_inv(v, .5), c.q_inv(v, .9), v.min(), v.max())]))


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
    r = c.trace_all(n, seed, gens=GENS[n], **how); assert r["first"].min() > 0
    return r["first"].astype(float), r["full"]


def main():
    t0 = time.time(); out = {"field_check": check()}; Z = {n: first(n) for n in SIZES}; r = {n: Z[n][0] for n in SIZES}
    out["first_all"] = {n: {"mean": B(r[n]), **swing(r[n]), "times_2_to_reach_people": R(np.log2(n), 4)} for n in SIZES}
    # 初めて現れた代に、全員の先祖が何人いるか
    out["how_many_at_first"] = {n: B(Z[n][1][r[n].astype(int) - 1, np.arange(c.RUNS)]) for n in SIZES}
    raw = r[1000].mean() - r[200].mean()
    out["difference_1000_200"] = {"counted": D(r[1000], r[200]), "ratio": [R(z, 4) for z in c.boot_band(lambda x, y: x / y, r[1000], r[200])], "per_doubling": R(raw / np.log2(5), 4), "if_5_times": R(5 * r[200].mean(), 4)}
    steps = [[a, b, R(b / a, 4)] + D(r[b], r[a]) + [R((r[b].mean() - r[a].mean()) / np.log2(b / a), 4)] for a, b in zip(SIZES, SIZES[1:])]
    wcsv(RES / "each_step.csv", ["people_from", "people_to", "times", "difference", "low", "high", "per_doubling"], steps)
    p = {n: first(n, how="pair")[0] for n in (200, 1000)}; out["pair"] = {"200": B(p[200]), "1000": B(p[1000]), "difference": D(p[1000], p[200])}
    redo = []
    for s in REDO:
        x, y = first(200, s)[0], first(1000, s)[0]; redo.append([s, B(x)[0], B(y)[0]] + D(y, x) + [int(y.min()), int(y.max())])
    wcsv(RES / "redo.csv", ["seed", "mean_200", "mean_1000", "difference", "low", "high", "min_1000", "max_1000"], redo)
    out["redo"] = {k: [min(z[i] for z in redo), max(z[i] for z in redo)] for k, i in (("200", 1), ("1000", 2), ("difference", 3))}
    wcsv(RES / "by_generation.csv", ["people", "generation", "pct_first"], [[n, t, R(100 * (r[n] == t).mean(), 4)] for n in SIZES for t in range(int(r[n].min()), int(r[n].max()) + 1)])
    (RES / "a3047_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "runs_first_all.csv", ["run"] + ["n%d" % n for n in SIZES], [[i + 1] + [int(r[n][i]) for n in SIZES] for i in range(c.RUNS)])
    m = {n: r[n].mean() for n in SIZES}

    # ---- 図1：5倍さかのぼる見込みと数えた代 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); g = np.linspace(200, 1000, 50)
    ax.plot(g, m[200] * g / 200, "--", color=GRAY, lw=1.8, label="人数と同じ倍率でさかのぼると見たとき（200人から）"); ax.plot(SIZES, [m[n] for n in SIZES], "-o", color=GREEN, lw=1.8, ms=8, label="数えた平均（1,000回）")
    for n, dx in zip(SIZES, (0, 0, 0, 0, 0)):
        ax.text(n + dx, m[n] + (1.3 if n not in (50, 200) else -2.6), "%.2f" % R(m[n], 2), ha="center", fontsize=10)
    ax.text(985, 5 * m[200] + .9, "%.1f" % R(5 * m[200], 1), ha="right", fontsize=10)
    ax.set_xlim(0, 1050); ax.set_ylim(0, 45); ax.set_xticks(SIZES); ax.set_xticklabels(["50", "100", "200", "500", "1,000"]); ax.set_xlabel("集まりの人数（人）"); ax.set_ylabel("初めて現れる代（何代前か）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("人数が5倍でも、延びは約2.6代"); save(fig, "a3047_by_size.png", SRC)

    # ---- 図2：1回ごとの代 ----
    fig, axs = plt.subplots(len(SIZES), 1, figsize=(8.4, 6.8), sharex=True)
    for ax, n in zip(axs, SIZES):
        for t in range(4, 13):
            v = 100 * (r[n] == t).mean()
            if v > 0:
                ax.bar(t, v, color=GREEN, width=.6, label="全員に共通の先祖が初めて現れた回の割合" if t == int(r[n].min()) else None); ax.text(t, v + 5, "%.1f%%" % R(v, 1), ha="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=.6))
        ax.axvline(m[n], color=INK, ls=":", lw=1.2); ax.set_ylim(0, 125); ax.set_yticks([0, 50, 100]); ax.set_xlim(3.5, 13.8); ax.text(12.35, 55, "%s人\n平均 %.2f" % (format(n, ","), R(m[n], 2)), fontsize=10, va="center")
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.62, 1.1)); axs[2].set_ylabel("回の割合（%）"); axs[-1].set_xticks(range(4, 13)); axs[-1].set_xlabel("初めて現れる代（何代前か）。点線は平均"); fig.suptitle("人数が50人から1,000人に増えても、初めて現れる代は5代ほどしか動かない", y=.93); save(fig, "a3047_each_run.png", SRC)

    # ---- 図3：差の確かめ ----
    L = [("主な場", out["difference_1000_200"]["counted"]), ("2人ずつの組から親を選ぶ", out["pair"]["difference"])] + [("場の作り直し%d" % (i + 1), z[3:6]) for i, z in enumerate(redo)]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, (name, z) in enumerate(L):
        ax.plot(z[1:], [i, i], color=INK, lw=1.3); ax.plot(z[0], i, "o", color=GREEN, ms=9, label="平均の差（線は幅）" if i == 0 else None); ax.text(2.765, i, "%.3f代" % R(z[0], 3), va="center", fontsize=10)
    ax.axvline(np.log2(5), color=GRAY, ls="--", lw=1.6, label="2を何回掛けると5倍か（2.32回）"); ax.set_yticks(range(len(L))); ax.set_yticklabels([z[0] for z in L]); ax.invert_yaxis(); ax.set_xlim(2.2, 2.82)
    ax.set_xlabel("1,000人と200人の差（代。軸は2.2から）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.16), ncol=2); ax.set_title("置き方と場を変えても、差は2.5〜2.7代ほど"); save(fig, "a3047_difference.png", SRC, y=-.09)
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
