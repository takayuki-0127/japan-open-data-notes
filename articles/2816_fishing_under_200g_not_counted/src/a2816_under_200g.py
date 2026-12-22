"""2816 200gに届かない魚は数えない決まりを置くと、匹数の順位と合計の順位はそれぞれ何位動き、腕前の順との合い方はどう変わるのか？（釣り大会の重さ）

共通の場（場の種2805）の1,000大会。199g 以下を匹数にも合計にも入れない（200g ちょうどは入れる）。
動き＝決まりの前後の順位の差の大きさ（上下を問わない）の、100人×1,000大会の平均。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from math import erf, log, sqrt, lgamma
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2816）。架空の場の乱数の種 2805"
QS = ("count", "total")


def under_formula(g):
    """g に届かない魚の割合（%、式）。g の整数に四捨五入したあとで g−1 以下"""
    return 50 * (1 + erf(log((g - 0.5) / c.W_MED) / c.W_SIG / sqrt(2)))


def count_agree_formula(skill, keep=1.0):
    """匹数の順と腕前の順の合い方（%、式）。keep は数える魚の割合（釣れる速さがその割合に減るのと同じ）"""
    n = np.arange(0, 60); lg = np.array([lgamma(k + 1) for k in n])
    s = np.sort(skill)[::-1]
    P = np.array([np.exp(-6 * keep * a + n * np.log(6 * keep * a) - lg) for a in s])
    half = np.cumsum(P, axis=1) - P / 2                   # 相手が自分より少ない割合＋同じ割合の半分
    A = P @ half.T
    i, j = np.triu_indices(len(s), 1)
    return float(A[i, j].mean() * 100)


def base(f):
    w = c.catch(f); s = {"count": (w > 0).sum(2), "total": w.sum(2)}
    return w, s, {q: c.rank_avg(s[q]) for q in QS}, {q: c.agree_pct(s[q], f["skill"]) for q in QS}


def run(f, g, B, keep=False):
    w, s, r, a = B
    w2 = np.where(w >= g, w, 0); s2 = {"count": (w2 > 0).sum(2), "total": w2.sum(2)}
    fish = w[w > 0]
    o = {"min_g": g, "fish_under_pct": float((fish < g).mean() * 100), "weight_under_pct": float(fish[fish < g].sum() / fish.sum() * 100), "formula_fish_under_pct": under_formula(g),
         "no_fish_left_pct": float((s2["count"] == 0).mean() * 100)}
    ds = {}
    for q in QS:
        d = np.abs(c.rank_avg(s2[q]) - r[q]); ds[q] = d; b = c.agree_pct(s2[q], f["skill"]); ch = b - a[q]; per = d.mean(1)
        o[q] = {"move": float(d.mean()), "move_se": float(per.std(ddof=1) / len(per) ** .5), "move_median": float(c.q_inv(d, .5)), "move_q90": float(c.q_inv(d, .9)), "moved_pct": float((d > 0).mean() * 100),
                "agree_before": float(a[q].mean()), "agree_after": float(b.mean()), "agree_change": float(ch.mean()), "agree_change_se": float(ch.std(ddof=1) / len(ch) ** .5),
                "top10_swap": float(10 - (c.top_k(s[q]) & c.top_k(s2[q])).sum(1).mean())}
    return (o, ds, s2) if keep else o


def flat(name, o):
    x = {"variant": name, **{k: v for k, v in o.items() if not isinstance(v, dict)}}
    for q in QS:
        x.update({f"{q}_{k}": v for k, v in o[q].items()})
    return x


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as g:
        g.write(",".join(ks) + "\n")
        for x in rows:
            g.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    f = c.make_field(); B = base(f)
    m, ds, s2 = run(f, 200, B, keep=True)
    out["main"] = m
    # 同じ匹数の人がいる割合（自分のほかに同じ匹数の人が1人以上）と、同じ匹数の組の割合
    i, j = np.triu_indices(100, 1)
    out["count_tie_pairs_pct"] = {"before": float((B[1]["count"][:, i] == B[1]["count"][:, j]).mean() * 100), "after": float((s2["count"][:, i] == s2["count"][:, j]).mean() * 100)}
    fa0 = count_agree_formula(f["skill"]); fa = {g: count_agree_formula(f["skill"], 1 - under_formula(g) / 100) for g in (100, 200, 300, 400)}
    out["formula_count_agree"] = {"all_fish": fa0, **{f"min{g}": v for g, v in fa.items()}, "change_200": fa[200] - fa0}
    by = {200: m}
    for g in (100, 300, 400):
        by[g] = run(f, g, B)
    rows = [("200g（主な置き方）", m)] + [(f"{g}g", by[g]) for g in (100, 300, 400)]
    for k in range(1, 6):
        ff = c.make_field(seed=281600 + k); rows.append((f"200g・場を作り直す（乱数の種 {281600 + k}）", run(ff, 200, base(ff))))
    out["robust"] = [{"variant": a, **b} for a, b in rows]
    json.dump(out, open(RES / "a2816_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", [flat(a, b) for a, b in rows])
    edges = np.arange(0, 101, 5)
    hist = {q: [float((ds[q] == 0).mean() * 100)] + [float(((ds[q] > lo) & (ds[q] <= lo + 5)).mean() * 100) for lo in edges[:-1]] for q in QS}
    wcsv(DATA / "move_hist.csv", [{"move": "0" if k == 0 else f"{edges[k - 1]}< <={edges[k]}", "count_pct": hist["count"][k], "total_pct": hist["total"][k]} for k in range(len(edges))])
    wcsv(DATA / "agree_by_border.csv", [{"min_g": g, "count_agree": by[g]["count"]["agree_after"] if g else m["count"]["agree_before"], "total_agree": by[g]["total"]["agree_after"] if g else m["total"]["agree_before"],
                                         "count_agree_formula": fa[g] if g else fa0, "count_move": by[g]["count"]["move"] if g else 0.0, "total_move": by[g]["total"]["move"] if g else 0.0} for g in (0, 100, 200, 300, 400)])

    R = c.round_half_up; J = {"count": "匹数の順位", "total": "合計の順位"}; COL = {"count": BLUE, "total": ORANGE}
    # 図1：動いた順位の分布
    fig, ax = plt.subplots(figsize=(8.4, 4.2)); K = 7; x = np.arange(K)
    for q, dx in (("count", -.2), ("total", .2)):
        y = hist[q][:K - 1] + [sum(hist[q][K - 1:])]
        ax.bar(x + dx, y, width=.38, color=COL[q], label=f"{J[q]}（平均{R(m[q]['move'], 4)}位）")
        for a, b in zip(x + dx, y): ax.text(a, b + .7, f"{R(b, 1)}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["動かない", "5位以内", "5位より大\n10位以内", "10位より大\n15位以内", "15位より大\n20位以内", "20位より大\n25位以内", "25位より大"], fontsize=9)
    ax.set_ylabel("選手の割合（%、100人×1,000大会）"); ax.set_ylim(0, max(max(hist["count"]), max(hist["total"])) * 1.15); ax.set_xlabel("順位の動き（上下を問わない）")
    ax.set_title("200gに届かない魚を数えないと、匹数の順位のほうが大きく動く"); ax.legend(frameon=False)
    save(fig, "a2816_move_hist.png", SRC, y=-0.08)

    # 図2：境ごとの動き
    fig, ax = plt.subplots(figsize=(8, 4.2)); x = np.arange(4); gs = (100, 200, 300, 400)
    for q, dx in (("count", -.2), ("total", .2)):
        y = [by[g][q]["move"] for g in gs]; ax.bar(x + dx, y, width=.38, color=COL[q], label=J[q])
        for a, b in zip(x + dx, y): ax.text(a, b + .25, f"{R(b, 4)}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{g}g\n（届かない魚{R(by[g]['fish_under_pct'], 1)}%）" for g in gs]); ax.set_ylim(0, 19); ax.set_ylabel("順位の動きの平均（位）"); ax.set_xlabel("数えない魚の境")
    ax.set_title("境を上げるほど、どちらの順位も大きく動く"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a2816_move_by_border.png", SRC, y=-0.08)

    # 図3：合い方
    fig, ax = plt.subplots(figsize=(8, 4.4)); g5 = (0,) + gs
    for q, mk in (("count", "o"), ("total", "s")):
        y = [m[q]["agree_before"]] + [by[g][q]["agree_after"] for g in gs]
        ax.plot(range(5), y, marker=mk, color=COL[q], lw=2.2, ms=7, label=J[q])
        for a, b in enumerate(y): ax.text(a, b + (.28 if q == "count" else -.62), f"{R(b, 4)}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(5)); ax.set_xticklabels(["全部数える"] + [f"{g}g" for g in gs]); ax.set_ylim(57, 65); ax.set_xlabel("数えない魚の境"); ax.set_ylabel("腕前の順との合い方（%）")
    ax.set_title("境を上げるほど、腕前の順との合い方は下がる"); ax.legend(frameon=False)
    save(fig, "a2816_agree_by_border.png", SRC + "。縦軸は57%から（でたらめなら50%）。腕前は釣れる速さだけに掛かると置いた場")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
