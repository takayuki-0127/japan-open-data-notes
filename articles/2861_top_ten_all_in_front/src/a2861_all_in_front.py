"""2861 前へ戻す並べ方で、よく使う10個がそろって前から10番以内にある割合は何%なのか？（前に戻す並べ方）

主な値は式（front_all_top）。数えた値はその確かめで、回を1つの単位にした幅を付ける。場の種2853。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import (RES, DATA, RUNS, USES, SETTLED, save, make_field, run_rule, Shelf, shares, shares_two_level, mean_band,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NAME = {"front": "前へ戻す", "swap": "1つ前と入れかえる", "count": "使った回数の順"}
SRC = "出典：作成者が置いた架空の場（物100・使う回数100,000回を100回。乱数の種 2853）"


def band(v):
    m, lo, hi = mean_band(v)
    return {"mean": m, "lo": lo, "hi": hi}


def start():
    got = c.field_check(); ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in r) + "\n")


MS = (1, 2, 3, 5, 10)


def all_top_by_subsets(p, m):
    """式の別の計算：Σ_S (−1)^|S| × 残りの合計÷(残りの合計＋S の合計)。S は上位 m 個から選ぶ全部の組。数の積分を使わない"""
    p = np.sort(p)[::-1]; rest = p[m:].sum(); s = np.zeros(1); g = np.ones(1)
    for v in p[:m]:
        s = np.concatenate([s, s + v]); g = np.concatenate([g, -g])
    return float((g * rest / (rest + s)).sum())


def count_all_top(F):
    """落ち着いた後の並び全部（50,000×100回）で、上位 m 個がそろって前から m 番以内にある並びの数（m→回ごと）"""
    s = Shelf(F["pos0"], "front"); n = {m: np.zeros(RUNS, int) for m in MS}
    for t in range(USES):
        s.use(F["x"][t])
        if t >= SETTLED:
            q = s.pos[:, :10]
            for m in MS:
                n[m] += (q[:, :m] < m).all(axis=1)
    return n


def count_inside(F, rule):
    """落ち着いた後の5回おきの並びで、前から10番以内にある上位10個の数の分布（前半・後半×回×0〜10個）"""
    s = Shelf(F["pos0"], rule); h = np.zeros((2, RUNS, 11), int); r = np.arange(RUNS)
    for t in range(USES):
        s.use(F["x"][t])
        if t >= SETTLED and t % 5 == 4:
            h[int(t >= 75_000), r, (s.pos[:, :10] < 10).sum(1)] += 1
    return h


def main():
    t0 = time.time(); out = start(); p = shares(); F = make_field()
    out["formula_pct"] = {m: c.front_all_top(p, m) * 100 for m in MS}
    out["formula_by_subsets_pct"] = {m: all_top_by_subsets(p, m) * 100 for m in MS}
    out["one_in"] = 100 / out["formula_pct"][10]

    # ---- 数えた値（前へ戻す、並び500万回） ----
    rows = []; out["counted"] = {}
    for sh in (.6, .9):
        G = F if sh == .6 else make_field(share=sh); n = count_all_top(G); d = {}
        for m in MS:
            d[m] = {**band(n[m] / (USES - SETTLED) * 100), "hits": int(n[m].sum()), "runs_with_hit": int((n[m] > 0).sum()),
                    "formula": c.front_all_top(G["p"], m) * 100}
            rows.append((sh, m, d[m]["formula"], d[m]["mean"], d[m]["lo"], d[m]["hi"], d[m]["hits"], d[m]["runs_with_hit"]))
        out["counted"][sh] = d; print("counted", sh, round(time.time() - t0, 1))
    wcsv(RES / "formula_vs_counted.csv", ["top10pct_share", "m", "formula_pct", "counted_pct", "lo", "hi", "hits", "runs_with_hit"], rows)

    # ---- 前から10番以内にある数の分布（3つの並べ方） ----
    out["inside"] = {}; hist = {}
    for rule in NAME:
        h = count_inside(F, rule); a = h.sum(0); n = a.sum(1); hist[rule] = a.sum(0) / a.sum() * 100
        out["inside"][rule] = {"mean_in": band((a * np.arange(11)).sum(1) / n), "all10_pct": band(a[:, 10] / n * 100),
                               "hist_pct": hist[rule].tolist(), "runs_all10_always": int((a[:, 10] == n).sum()), "runs_all10_never": int((a[:, 10] == 0).sum()),
                               "all10_pct_first_half": band(h[0, :, 10] / h[0].sum(1) * 100), "all10_pct_second_half": band(h[1, :, 10] / h[1].sum(1) * 100)}
    print("inside", round(time.time() - t0, 1))
    wcsv(DATA / "inside_hist.csv", ["number_inside", *NAME], [(i, *(float(hist[r][i]) for r in NAME)) for i in range(11)])

    # ---- 偏りを変える（式） ----
    P = {"0.3": shares(100, .3), "0.6": p, "0.9": shares(100, .9), "two_level": shares_two_level()}
    line = {k: [c.front_all_top(q, m) * 100 for m in range(1, 11)] for k, q in P.items()}
    out["formula_by_skew_all10_pct"] = {k: v[-1] for k, v in line.items()}
    out["formula_by_skew_subsets_all10_pct"] = {k: all_top_by_subsets(q, 10) * 100 for k, q in P.items()}
    wcsv(DATA / "formula_by_skew.csv", ["m", *P], [(m, *(line[k][m - 1] for k in P)) for m in range(1, 11)])
    dump("a2861_main.json", out)

    # ---- 図 ----
    d = out["counted"][.6]; x = np.arange(len(MS))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(x - .08, [out["formula_pct"][m] for m in MS], "o", color=BLUE, ms=8, label="式の値")
    y = np.array([d[m]["mean"] for m in MS]); e = np.array([[y[i] - d[m]["lo"], d[m]["hi"] - y[i]] for i, m in enumerate(MS)]).T
    ax.errorbar(x + .08, y, yerr=e, fmt="s", color=ORANGE, ms=6, capsize=4, label="数えた値と幅（500万回の並び）")
    for i, m in enumerate(MS):
        nd = {10: 5, 5: 4}.get(m, 3)
        ax.text(i - .18, out["formula_pct"][m], f"{c.round_half_up(out['formula_pct'][m], nd):.{nd}f}%", ha="right", va="center", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(3e-5, 100); ax.set_xlim(-.8, 4.5)
    ax.set_xticks(x); ax.set_xticklabels([f"上位{m}個" for m in MS]); ax.set_ylabel("そろって前にある割合（%、対数の目盛り）")
    ax.set_title("そろう数を増やすほど、割合は急に小さくなる（前へ戻す）"); ax.legend(frameon=False, loc="lower left")
    save(fig, "a2861_formula_vs_counted.png", SRC)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, (r, nm), col in zip(axes, NAME.items(), (BLUE, ORANGE, GREEN)):
        ax.bar(range(11), hist[r], color=col, width=.75); ax.set_ylim(0, 110); ax.set_xticks(range(11))
        ax.set_title(f"{nm}\n平均{c.round_half_up(out['inside'][r]['mean_in']['mean'], 4):.4f}個", fontsize=11.5); ax.set_xlabel("前から10番以内にある上位10個の数")
        i = int(np.argmax(hist[r])); ax.text(i, hist[r][i] + 2, f"{c.round_half_up(hist[r][i], 1):.1f}%", ha="center", fontsize=9)
    axes[0].set_ylabel("並びの割合（%）")
    fig.tight_layout(); save(fig, "a2861_inside_hist.png", SRC + "。落ち着いた後の5回おきの並び、100万回ぶん")

    fig, ax = plt.subplots(figsize=(8, 4.3)); m = range(1, 11)
    for k, lab, col, mk in (("0.9", "上位1割が9割", ORANGE, "s"), ("0.6", "上位1割が6割（主）", BLUE, "o"), ("two_level", "6割・上位の中は同じ割合", GREEN, "^"), ("0.3", "上位1割が3割", GRAY, "D")):
        ax.plot(m, line[k], "-" + mk, color=col, ms=5, label=lab)
    ax.set_yscale("log"); ax.set_xticks(m); ax.set_xlabel("そろう上位の数（個）"); ax.set_ylabel("そろって前にある割合（%、対数の目盛り）")
    ax.set_title("偏りが強いほどそろいやすいが、10個ではどれも1%に届かない（式）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, "a2861_by_skew.png", "出典：作成者が置いた架空の場（物100）。使われる割合だけから式で計算した値")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
