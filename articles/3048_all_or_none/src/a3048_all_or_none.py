"""3048 昔の人が「いまの全員の先祖」か「いまのだれの先祖でもない」のどちらかに分かれるのは平均何代前で、そのとき全員の先祖は何%なのか？（先祖の数）

共通の場（場の種3045）で、代ごとに、全員の先祖・だれの先祖でもない人・どちらでもない人を数え、分かれ切る代を出す。
作り直しの乱数の種は 304801〜304803。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import GREEN, LIGHT, GRAY, INK, DATA, RES, save

R = c.round_half_up
SRC = "出典：作成者が置いた架空のデータ（記事3048）。乱数の種 3045"
REDO = (304801, 304802, 304803)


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


def share_formula(n=None):
    """全員の先祖の割合の式。x＝1−exp(−2x)（人数が多いとき）。n を渡すと人数を入れた x＝1−(1−2x÷n)^n。%で返す"""
    x = .5
    for _ in range(500):
        x = 1 - np.exp(-2 * x) if n is None else 1 - (1 - 2 * x / n) ** n
    return 100 * x


def none_formula(n, gens):
    """だれの先祖でもない人の割合を1代ずつ出す式（%）。下の代に、いまのだれかの先祖である人が n(1−z) 人いれば、その全員に選ばれない割合は (1−2÷n)^(n(1−z))"""
    z, out = 0.0, []
    for _ in range(gens):
        z = (1 - 2 / n) ** (n * (1 - z)); out.append(100 * z)
    return out


def main():
    t0 = time.time(); out = {"field_check": check()}; T = {n: c.trace_all(n) for n in c.SIZES}; rows = []

    def summary(r):
        s, f = r["split"].astype(float), r["first"].astype(float)
        return {"split": B(s), "split_swing": swing(s), "share_pct": B(r["at_split"]), "share_swing": swing(r["at_split"]), "none_pct": R(100 - r["at_split"].mean(), 4), "first": B(f), "first_to_split": B(s - f)}
    out["by_size"] = {n: summary(T[n]) for n in c.SIZES}
    out["formula_share_pct"] = {"many_people": R(share_formula(), 4), **{n: R(share_formula(n), 4) for n in c.SIZES}}
    out["size_difference_1000_200"] = {"share_points": D(T[1000]["at_split"], T[200]["at_split"]), "split": D(T[1000]["split"], T[200]["split"])}
    for n in c.SIZES:
        r = T[n]; g = none_formula(n, len(r["full"]))
        for t in range(1, len(r["full"]) + 1):
            f, z = r["full"][t - 1], r["none"][t - 1]; mid = n - f - z
            rows.append([n, t, R(100 * f.mean() / n, 4), R(100 * z.mean() / n, 4), R(100 * mid.mean() / n, 4), R(mid.mean(), 4), R(100 * (r["split"] <= t).mean(), 4), R(g[t - 1], 4)])
        gap = [R(abs(100 * r["none"][t].mean() / n - g[t]), 4) for t in range(len(g))]; out.setdefault("none_formula_gap", {})[n] = {"max_abs_points": max(gap), "generation": gap.index(max(gap)) + 1, "generations": len(g)}
    wcsv(RES / "by_generation.csv", ["people", "generation", "all_pct", "none_pct", "between_pct", "between_people", "runs_split_pct", "none_formula_pct"], rows)
    M = T[1000]; mid = 1000 - M["full"] - M["none"]; cut = lambda k: (mid <= k).argmax(0) + 1.0
    out["remaining_1000"] = {"under_10pct": B(cut(100)), "under_1pct": B(cut(10)), "from_10pct_to_split": B(M["split"] - cut(100)), "generations_traced": int(len(M["full"]))}
    p = c.trace_all(1000, how="pair"); out["pair"] = {**summary(p), "split_minus_main": B(p["split"] - M["split"] * 1.0), "share_minus_main": B(p["at_split"] - M["at_split"])}
    redo = [[s] + B(q["split"]) + B(q["at_split"]) for s in REDO for q in [c.trace_all(1000, s)]]
    wcsv(RES / "redo.csv", ["seed", "split", "split_low", "split_high", "share_pct", "share_low", "share_high"], redo)
    out["redo"] = {"split": [min(z[1] for z in redo), max(z[1] for z in redo)], "share_pct": [min(z[4] for z in redo), max(z[4] for z in redo)]}
    (RES / "a3048_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "runs_split.csv", ["run"] + ["%s_%d" % (k, n) for n in c.SIZES for k in ("first", "split", "share_pct")], [[i + 1] + [z for n in c.SIZES for z in (int(T[n]["first"][i]), int(T[n]["split"][i]), R(T[n]["at_split"][i], 4))] for i in range(c.RUNS)])

    # ---- 図1：代ごとの3つの割合 ----
    G = 24; x = np.arange(1, G + 1); f = 100 * M["full"][:G].mean(1) / 1000; z = 100 * M["none"][:G].mean(1) / 1000
    fig, ax = plt.subplots(figsize=(9.2, 4.9)); plt.rcParams["hatch.linewidth"] = .6
    ax.bar(x, f, color=GREEN, width=.8, label="いまの全員の先祖"); ax.bar(x, 100 - f - z, bottom=f, color="white", edgecolor=INK, lw=.7, width=.8, label="どちらでもない"); ax.bar(x, z, bottom=100 - z, color=LIGHT, edgecolor=INK, lw=.7, hatch="///", width=.8, label="いまのだれの先祖でもない")
    ax.axvline(M["split"].mean(), color=INK, ls=":", lw=1.4); ax.text(M["split"].mean(), 102, "分かれ切る代の平均\n%.2f代前" % R(M["split"].mean(), 2), ha="center", fontsize=9.5)
    ax.axvline(M["first"].mean(), color=INK, ls=":", lw=1.4); ax.text(M["first"].mean(), 102, "全員の先祖が初めて\n現れる代の平均 %.2f代前" % R(M["first"].mean(), 2), ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xlim(.3, G + .7); ax.set_ylim(0, 100); ax.set_xlabel("何代前か"); ax.set_ylabel("その代の1,000人のうち（%、1,000回の平均）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3); ax.set_title("15代前までに9割あまりが2つに分かれ、残りが分かれ切るのは20代前あたり", pad=42); save(fig, "a3048_by_generation.png", SRC, y=-.09)

    # ---- 図2：初めて現れる代と分かれ切る代 ----
    fig, ax = plt.subplots(3, 1, figsize=(8.8, 6), sharex=True)
    for a, n in zip(ax, c.SIZES):
        k = np.arange(6, 31); fi, sp = [np.array([100 * (T[n][q] == t).mean() for t in k]) for q in ("first", "split")]
        a.bar(k[fi > 0], fi[fi > 0], color=GREEN, width=.7, label="全員の先祖が初めて現れる代"); a.bar(k[sp > 0], sp[sp > 0], color="white", edgecolor=GREEN, lw=1, width=.7, label="分かれ切る代"); a.set_xlim(5.3, 30.7); a.set_ylim(0, 100); a.set_yticks([0, 50, 100])
        a.text(23.8, 52, "%s人\n平均 %.2f代前 → %.2f代前" % (format(n, ","), R(T[n]["first"].mean(), 2), R(T[n]["split"].mean(), 2)), fontsize=10)
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.32), ncol=2); ax[1].set_ylabel("回の割合（%）"); ax[2].set_xticks(range(6, 31, 2)); ax[2].set_xlabel("何代前か"); fig.suptitle("分かれ切る代は、初めて現れる代よりずっと振れが大きい", y=1.0); save(fig, "a3048_first_and_split.png", SRC + "。割合の低い白ぬきの棒は、縁だけで緑に見える（12代前より昔はどれも分かれ切る代）")

    # ---- 図3：分かれ切ったときの割合 ----
    L = [("%s人" % format(n, ","), out["by_size"][n]["share_pct"], out["by_size"][n]["share_swing"]) for n in c.SIZES] + [("1,000人・2人ずつの組\nから親を選ぶ", out["pair"]["share_pct"], out["pair"]["share_swing"])]
    fig, ax = plt.subplots(figsize=(8.4, 4))
    for i, (name, v, s) in enumerate(L):
        ax.plot([s["q10"], s["q90"]], [i, i], color=INK, lw=1.3, label="1回ごとの振れ（10%点〜90%点）" if i == 0 else None); ax.plot(v[0], i, "o", mfc="white", mec=GREEN, mew=2, ms=10, label="平均" if i == 0 else None); ax.text(83.6, i, "%.2f%%" % R(v[0], 2), va="center", fontsize=10)
    ax.axvline(share_formula(), color=GRAY, ls="--", lw=1.6, label="式（79.68%）"); ax.set_yticks(range(len(L))); ax.set_yticklabels([z[0] for z in L]); ax.set_ylim(3.5, -.5); ax.set_xlim(75, 84.8)
    ax.set_xlabel("分かれ切った代の、全員の先祖の割合（%。軸は75から）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.17), ncol=3); ax.set_title("平均は人数でほとんど変わらず、1回の振れは小さい集まりほど大きい"); save(fig, "a3048_share.png", SRC, y=-.11)
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
