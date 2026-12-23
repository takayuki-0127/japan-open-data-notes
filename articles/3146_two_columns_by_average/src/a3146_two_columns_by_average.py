"""3146 2列に並べた図で、相手の位置の平均の順に並べかえるのを1往復だけすると、交差は何割減り、入れかえを1,500回した図にどこまで近づくのか？（図の線の交差）

共通の場（場の種3141、図1,000枚）の2列のつながり（左10個と右10個、線40本）。1往復＝右の列を左の相手の位置の平均の順に、
次に左の列を右の相手の位置の平均の順に並べる。どこまで近づく＝1往復で減った数÷1,500回の入れかえで減った数。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3146
SEEDS = (314101, 314102, 314103, 314104, 314105)     # 場を作り直す確かめの種
SRC = "出典：作成者が置いた架空のつながり%s（記事%d、乱数の種 3141）"


def avg(v):
    """図ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def less(new, old):
    """old より new が何%少ないか（1,000枚の合計どうし）と幅"""
    r, lo, hi = ratio_band(new, old)
    return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)):
                o.update({k: v[0], k + "_low": v[1], k + "_high": v[2]})
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)


def err(v):
    """[平均, 下, 上] の並びを、棒の高さと誤差の形にする"""
    v = np.array(v, float)
    return v[:, 0], np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])


def t(x, nd=1):
    """図の中の数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def by_average(E, place, rounds=1, first="right", half=False, k=NODES // 2):
    """相手の位置の平均の順に並べかえる。相手のない丸は今の位置を平均の代わりにし、同じ値なら今の順を残す。half=True は先の列だけ"""
    p = place.copy(); F = len(E); r = np.arange(F)[:, None]
    for _ in range(rounds):
        for side in ((1, 0) if first == "right" else (0, 1))[:1 if half else 2]:
            me, you = E[..., side], E[..., 1 - side]; y = p[r, you] % k; s = np.zeros((F, 2 * k)); d = np.zeros((F, 2 * k))
            np.add.at(s, (r, me), y); np.add.at(d, (r, me), 1); i = np.arange(k) + side * k; now = p[:, i] % k
            key = np.where(d[:, i] > 0, s[:, i] / np.maximum(d[:, i], 1), now)
            o = np.stack([np.lexsort((now[f], np.round(key[f], 9))) for f in range(F)])
            z = np.empty_like(now); np.put_along_axis(z, o, np.broadcast_to(np.arange(k), (F, k)), 1); p[:, i] = z + side * k
    return p


def plain_by_average(E, place, k=NODES // 2):
    """確かめ：1往復を1枚ずつ、分数で素朴に並べかえる"""
    from fractions import Fraction
    p = [int(x) for x in place]
    for side in (1, 0):
        L = []
        for v in range(side * k, side * k + k):
            z = [p[int(e[1 - side])] % k for e in E if int(e[side]) == v]
            L.append((Fraction(sum(z), len(z)) if z else Fraction(p[v] % k), p[v] % k, v))
        for i, (_, _, v) in enumerate(sorted(L)): p[v] = i + side * k
    return p


def share(c0, c, c1):
    """1,500回の入れかえで減った数の何%まで減ったか"""
    return [100 * x for x in ratio_band(c0 - c, c0 - c1)]


def scene(m, seed, full=True, marks=MARKS):
    T = make_table(spots_columns()); a, b = tries(seed=seed, columns=True); E, p = links_columns(m, seed=seed), start_columns(seed=seed)
    q = improve(E, p, T, a, b, marks=marks); N = lambda z: crossings(E, z, T); c0, c1 = N(p), N(q[MOVES]); one = by_average(E, p); z = N(one)
    f = 100 * (c0 - z) / (c0 - c1)
    R = {"lines": m, "formula_start": m * (m - 1) / 2 * 8100 / (100 * 99) / 2, "start": avg(c0), "one_round": avg(z), "swaps_100": avg(N(q[100])), "swaps_1500": avg(c1),
         "one_round_less_pct": less(z, c0), "swaps_100_less_pct": less(N(q[100]), c0), "swaps_1500_less_pct": less(c1, c0), "one_round_share_pct": share(c0, z, c1), "one_round_minus_1500": avg(z - c1),
         "one_round_minus_100": avg(z - N(q[100])), "one_round_over_1500_times": list(ratio_band(z, c1)),
         "figs_one_round_fewer_pct": 100 * float((z < c1).mean()), "figs_same_pct": 100 * float((z == c1).mean()), "figs_one_round_more_pct": 100 * float((z > c1).mean()),
         "figs_worse_than_start": int((z > c0).sum()), "share_per_fig_10_50_90": [float(q_inv(f, x)) for x in (.1, .5, .9)]}
    if full:
        v = N(by_average(E, p, half=True)); R["right_column_only_less_pct"] = less(v, c0); R["right_column_only_share_pct"] = share(c0, v, c1)
        v = N(by_average(E, p, first="left")); R["left_first_less_pct"] = less(v, c0); R["left_first_share_pct"] = share(c0, v, c1)
        w = N(improve(E, one, T, a, b, marks=(MOVES,))[MOVES]); R["one_round_then_1500"] = avg(w); R["one_round_then_1500_minus_1500"] = avg(w - c1)
        R["rounds"] = []; x = p
        for i in range(11):
            v = N(x); nx = by_average(E, x); R["rounds"].append({"rounds": i, "crossings": avg(v), "less_pct": less(v, c0), "share_pct": share(c0, v, c1), "figs_no_more_change_pct": 100 * float((nx == x).all(1).mean())}); x = nx
    return R, (E, p, one, q, c0, z, c1, T)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    M, (E, p, one, q, c0, z, c1, T) = scene(40, FIELD_SEED); res["main"] = M
    res["plain_check"] = {"figs": 50, "all_equal": all(plain_by_average(E[f], p[f]) == one[f].tolist() for f in range(50))}
    res["lines_20_60"] = [scene(m, FIELD_SEED)[0] for m in (20, 60)]
    res["remake"] = [{"seed": s, **scene(40, s, False)[0]} for s in SEEDS]
    X = np.stack([c0, z, c1], 1).astype(float); i = int((np.abs(X - X.mean(0)) / X.std(0)).sum(1).argmin())
    res["example_fig"] = {"fig": i + 1, "start": int(c0[i]), "one_round": int(z[i]), "swaps_1500": int(c1[i])}
    json.dump(res, open(RES / "a3146_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "rounds.csv", [{"lines": r["lines"], **w} for r in [M] + res["lines_20_60"] for w in r["rounds"]])
    write_csv(DATA / "figs.csv", [{"fig": f + 1, "start": int(c0[f]), "one_round": int(z[f]), "swaps_1500": int(c1[f])} for f in range(FIGS)])
    src = SRC % ("1,000枚", NO)

    # 図1：交差の数
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); y, e = err([M[k] for k in ("start", "one_round", "swaps_100", "swaps_1500")])
    ax.bar(range(4), y, .6, yerr=e, color=[ORANGE, GREEN, LIGHT, BLUE], edgecolor=["none", "none", INK, "none"], lw=.8, error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3})
    for x in range(4): ax.text(x, y[x] + 7, t(y[x], 1), ha="center")
    ax.set_xticks(range(4), ["でたらめな\n始めの並び", "平均の順に\n1往復", "入れかえを\n100回試す", "入れかえを\n1,500回試す"]); ax.set_ylabel("交差の数（1枚の平均、か所）"); ax.set_ylim(0, 350)
    ax.set_title("2列・40本では、平均の順の1往復は、入れかえ100回とほぼ同じ所まで減る"); save(fig, "a3146_crossings.png", src + "。細い線は平均の幅")

    # 図2：往復を重ねる
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for r, ls, mk in zip([res["lines_20_60"][0], M, res["lines_20_60"][1]], ("--", "-", ":"), ("s", "o", "^")):
        y, e = err([w["share_pct"] for w in r["rounds"]]); ax.errorbar(range(11), y, yerr=e, color=GREEN, ls=ls, marker=mk, mfc=GREEN if r is M else "white", ecolor=INK, elinewidth=1, label=f"平均の順に並べかえる（線{r['lines']}本）")
    ax.axhline(100, color=BLUE, lw=1.6, label="入れかえを1,500回試した後（100%）"); y = M["rounds"]
    ax.annotate("線40本の1往復：" + t(y[1]["share_pct"][0]) + "%", (1, y[1]["share_pct"][0]), xytext=(14, -26), textcoords="offset points", fontsize=10.5)
    ax.text(10.3, 103, "線40本の10往復：" + t(y[10]["share_pct"][0]) + "%", fontsize=10.5, ha="right")
    ax.set_xticks(range(11)); ax.set_ylim(0, 112); ax.set_xlabel("往復の回数"); ax.set_ylabel("1,500回で減る分の何%まで減ったか"); ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_title("1往復で8割近く、10往復でも平均では1,500回の入れかえに届かない"); save(fig, "a3146_rounds.png", src + "。数字は線40本の値。細い線は幅")

    # 図3：見本の1枚
    fig, axs = plt.subplots(1, 3, figsize=(10.4, 5.2)); S = spots_columns() / UNIT; g = res["example_fig"]
    for ax, pl, c, k, nm in zip(axs, (p, one, q[MOVES]), (ORANGE, GREEN, BLUE), ("start", "one_round", "swaps_1500"), ("始め", "1往復", "入れかえ1,500回")):
        for u, v in E[i]: ax.plot(S[pl[i][[u, v]], 0] * 6, S[pl[i][[u, v]], 1], color=c, lw=1.2, alpha=.8, zorder=1)
        ax.scatter(S[:, 0] * 6, S[:, 1], s=250, color=INK, zorder=2)
        for v in range(20): ax.text(S[pl[i][v], 0] * 6, S[pl[i][v], 1], str(v), color="white", fontsize=9, ha="center", va="center", zorder=3)
        ax.set_title(f"{nm}：交差{g[k]}か所", fontsize=12); ax.axis("off"); ax.set_xlim(-.6, 6.6); ax.set_ylim(9.6, -.6)
    fig.suptitle(f"見本の1枚（{i + 1}枚目）。数字は丸の番号、線は40本", fontsize=12); fig.tight_layout(); save(fig, "a3146_example.png", src)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
