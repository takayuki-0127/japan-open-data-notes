"""2564 試験で切れた力の中央値と平均は、弱い所を含む糸がまざると何%離れ、どちらが10mの糸の強さに近いのか？（糸の強さ）

企画147の共通の場（場の種2553）。試験の長さ10cm（100万片）。
離れ＝中央値÷平均−1。10mの糸の強さ＝10mの10,000本の平均。外れ＝（中央値または平均）÷10mの平均−1。
中央値は np.median（数が偶数なら真ん中の2つの平均）。確かめに、補間しない分位点 q_inv(x, 0.5)（真ん中の2つの小さい方）でも数える。
確かめ：試験の長さ50cm・1m、30本ずつ選ぶ（default_rng(2564)、2,000回、復元抽出）、
弱い所を入れない場（make_field(with_weak=False)）での離れ。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, piece_weak, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2564）。企画147の共通の場（乱数 seed 2553）の決まり"
SEED, REPS, NS = 2564, 2000, 30
NAME = {10: "10cm", 50: "50cm", 100: "1m"}


def compare(x, true10m, L, kind):
    med, mn = float(np.median(x)), float(x.mean())
    return {"kind": kind, "length_cm": L, "n": int(x.size), "median": med, "mean": mn,
            "sep_pct": (med / mn - 1) * 100, "true_mean_10m": true10m,
            "median_off_pct": (med / true10m - 1) * 100, "mean_off_pct": (mn / true10m - 1) * 100,
            "closer": "mean" if abs(mn - true10m) < abs(med - true10m) else "median"}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    P = {L: pieces(S, L).ravel() for L in (10, 50, 100)}
    w10 = piece_weak(F, 10).ravel()
    P10m = pieces(S, 1000)[:, 0]
    true10m = float(P10m.mean())
    del F, S
    rows = [compare(P[L], true10m, L, "with_weak") for L in (10, 50, 100)]
    out["main"] = rows[0]
    out["main"]["share_broke_at_weak"] = float(w10.mean())
    out["main"]["mean_not_weak"] = float(P[10][~w10].mean())
    out["main"]["median_not_weak"] = float(np.median(P[10][~w10]))
    out["main"]["mean_weak"] = float(P[10][w10].mean())
    out["main"]["median_10m"] = float(np.median(P10m))
    out["by_length"] = rows
    # 30本ずつ
    rng = np.random.default_rng(SEED)
    xs = P[10][rng.integers(0, P[10].size, (REPS, NS))]
    mn = xs.mean(axis=1)

    def small(md):
        sep = (md / mn - 1) * 100
        closer_mean = np.abs(mn - true10m) < np.abs(md - true10m)
        return sep, {"reps": REPS, "n": NS, "seed": SEED,
                     "sep_pct": {"q10": float(q_inv(sep, 0.1)), "q50": float(q_inv(sep, 0.5)), "q90": float(q_inv(sep, 0.9)), "mean": float(sep.mean())},
                     "share_sep_zero_or_less": float((sep <= 0).mean()),
                     "share_mean_closer": float(closer_mean.mean()),
                     "median_off_pct_q50": float(q_inv((md / true10m - 1) * 100, 0.5)),
                     "mean_off_pct_q50": float(q_inv((mn / true10m - 1) * 100, 0.5))}
    md = np.median(xs, axis=1)
    sep, out["small30"] = small(md)
    _, out["small30_qinv_median"] = small(np.quantile(xs, 0.5, axis=1, method="inverted_cdf"))
    out["main_qinv_median"] = float(q_inv(P[10], 0.5))
    with open(DATA / "small30_runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["run", "median", "mean", "sep_pct"])
        for i in range(REPS):
            w.writerow([i + 1, float(md[i]), float(mn[i]), float(sep[i])])
    # 弱い所を入れない場
    G = make_field(with_weak=False)
    g = [compare(pieces(G["S"], L).ravel(), float(pieces(G["S"], 1000)[:, 0].mean()), L, "no_weak") for L in (10, 50, 100)]
    del G
    out["no_weak"] = g
    with open(RES / "by_length.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["kind", "length_cm", "n", "median", "mean", "sep_pct", "true_mean_10m", "median_off_pct", "mean_off_pct", "closer"]
        w = csv.writer(f); w.writerow(cols)
        for r in rows + g:
            w.writerow([r[c] for c in cols])
    with open(DATA / "hist_10cm.csv", "w", newline="", encoding="utf-8") as f:
        edges = np.arange(0, 122, 1)
        h, _ = np.histogram(P[10], edges); hw, _ = np.histogram(P[10][w10], edges)
        w = csv.writer(f); w.writerow(["bin_from", "bin_to", "pieces_10cm", "of_which_broke_at_weak"])
        for a, b, c, d in zip(edges[:-1], edges[1:], h, hw):
            w.writerow([int(a), int(b), int(c), int(d)])

    m = out["main"]
    # 図1：10cmの分布と中央値・平均・10mの平均
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    edges = np.arange(20, 122, 1)
    ax.hist([P[10][~w10], P[10][w10]], bins=edges, stacked=True, color=[LIGHT, ORANGE],
            label=["ふだんの所で切れた片", "弱い所で切れた片"])
    ax.set_yscale("log")
    for v, c, ls, lab in ((m["median"], BLUE, "-", f"中央値 {m['median']:.3f}"), (m["mean"], INK, "--", f"平均 {m['mean']:.3f}"),
                          (true10m, GREEN, ":", f"10mの平均 {true10m:.3f}")):
        ax.axvline(v, color=c, ls=ls, lw=1.6, label=lab)
    ax.set_xlabel("10cmの片の切れる力"); ax.set_ylabel("片の数（幅1ごと、対数の目盛り）")
    ax.set_title("10cmの片：弱い所で切れた片が左に長くのび、平均を下げる")
    ax.set_xlim(15, 115)
    ax.legend(fontsize=8.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "a2564_hist_10cm.png", SRC + "。10cmの片100万片。縦軸は対数")

    # 図2：試験の長さごとの中央値・平均・10mの平均
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xi = np.arange(3); wdt = 0.36
    b1 = ax.bar(xi - wdt / 2, [r["median"] for r in rows], wdt, color=BLUE, label="中央値")
    b2 = ax.bar(xi + wdt / 2, [r["mean"] for r in rows], wdt, color=GRAY, label="平均")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5)
    for i, r in enumerate(rows):
        ax.text(i, 104, f"離れ {r['sep_pct']:.2f}%", ha="center", fontsize=9)
    ax.axhline(true10m, color=GREEN, ls=":", lw=1.6, label=f"10mの平均 {true10m:.3f}")
    ax.set_xticks(xi); ax.set_xticklabels([NAME[r["length_cm"]] for r in rows])
    ax.set_ylim(0, 112); ax.set_xlabel("試験の長さ"); ax.set_ylabel("切れる力")
    ax.set_title("試験の片が長いほど中央値と平均は離れ、どちらも10mより高い")
    ax.legend(fontsize=8.5, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, "a2564_by_length.png", SRC + "。離れ＝中央値÷平均−1")

    # 図3：30本ずつの離れ
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(sep, bins=60, color=BLUE, alpha=0.8)
    ax.axvline(m["sep_pct"], color=ORANGE, ls="--", lw=1.4, label=f"100万片での離れ {m['sep_pct']:.2f}%")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("中央値÷平均−1（%）"); ax.set_ylabel("回数")
    ax.set_title(f"10cmの片を30本ずつ選んだときの離れ（{REPS:,}回）")
    ax.legend(fontsize=9, frameon=False)
    save(fig, "a2564_small30_sep.png", SRC + "。乱数 seed 2564 で100万片から30本を復元抽出")

    with open(RES / "a2564_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ("small30", "small30_qinv_median", "main_qinv_median")}, ensure_ascii=False, indent=1))
    print(json.dumps(out["main"], ensure_ascii=False))
    print("field all_equal", out["field_check"]["all_equal"], f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
