"""2613 物20種・重さの上限50で、軽さあたりの働きの順に取ると、全部の組を調べた最良より働きの合計は平均で何%少なく、最悪で何%少ないのか？（持ち物の重さ）

企画152の共通の場（場の種2613）の10,000組。軽さあたりの働き（働き÷重さ）の大きい順に入れ、
初めて入らない物が出たらそこでやめる決め方と、重さごとの表を作って調べた最良を比べる。
最良は表で出し、最初の20組で全部の組（2^20通り）を調べた答えと一致することを確かめる。
置き方を変える確かめで物の組を作り直すときは make_field(seed=2613×100＋k)（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, subset, best_set, brute_best, order_ratio, greedy, gap_pct, field_check, q_inv,
                    FIELD_EXPECTED, RELS, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2613
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場（物20種・10,000組、乱数 seed 2613）"


def summary(F, cap=W_CAP, skip=False):
    b = best_set(F, cap)
    g = greedy(F, order_ratio(F), cap, skip=skip)
    gp = gap_pct(b["value"], g["value"])
    return b, g, gp, {
        "n_sets": int(len(gp)), "best_mean": float(b["value"].mean()), "got_mean": float(g["value"].mean()),
        "gap_mean_pct": float(gp.mean()), "gap_max_pct": float(gp.max()),
        "gap_of_means_pct": float((1 - g["value"].mean() / b["value"].mean()) * 100),
        "equal_share_pct": float((gp == 0).mean() * 100), "got_zero_sets": int((g["value"] == 0).sum()),
        "gap_q50_pct": float(q_inv(gp, 0.5)), "gap_q90_pct": float(q_inv(gp, 0.9)), "gap_q99_pct": float(q_inv(gp, 0.99)),
    }


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field()
    b, g, gp, main_s = summary(F)
    # 最初の20組で全部の組を調べた最良と照らす
    brute = [float(brute_best(F["w"][k], F["v"][k], W_CAP)) for k in range(20)]
    main_s["brute_first20"] = brute
    main_s["brute_first20_equal"] = bool(np.array_equal(np.array(brute), b["value"][:20]))
    # 最悪の組
    k = int(np.argmax(gp))
    order = order_ratio(F)[k]
    w, v = F["w"][k].astype(int), F["v"][k].astype(int)
    taken, rem = [], W_CAP
    for i in order:
        if w[i] <= rem:
            taken.append(int(i)); rem -= w[i]
        else:
            stop_at = int(i); break
    main_s["worst"] = {
        "set_no": k + 1, "rel": int(F["rel"][k]), "best": float(b["value"][k]), "got": float(g["value"][k]),
        "gap_pct": float(gp[k]), "w": w.tolist(), "v": v.tolist(),
        "ratio_taken_items": [i + 1 for i in taken], "ratio_taken_w": [int(w[i]) for i in taken],
        "ratio_taken_v": [int(v[i]) for i in taken],
        "ratio_stop_item": stop_at + 1, "ratio_stop_w": int(w[stop_at]), "ratio_stop_v": int(v[stop_at]),
        "ratio_left_weight": int(rem),
        "best_items": [int(i) + 1 for i in np.where(b["sel"][k])[0]],
        "best_w": [int(w[i]) for i in np.where(b["sel"][k])[0]], "best_v": [int(v[i]) for i in np.where(b["sel"][k])[0]],
    }
    out["main"] = main_s
    print("main", round(time.time() - t0, 1))

    # ---- 関係ごと ----
    by_rel = []
    for r in range(3):
        m = F["rel"] == r
        x = gp[m]
        by_rel.append({"rel": r, "rel_name": RELS[r], "n_sets": int(m.sum()), "gap_mean_pct": float(x.mean()),
                       "gap_max_pct": float(x.max()), "equal_share_pct": float((x == 0).mean() * 100),
                       "gap_q90_pct": float(q_inv(x, 0.9)),
                       "gap_of_means_pct": float((1 - g["value"][m].mean() / b["value"][m].mean()) * 100)})
    out["by_rel"] = by_rel

    # ---- 確かめ：上限・飛ばして詰める・物の組の作り直し ----
    robust = []
    def row(name, s):
        return {"variant": name, "gap_mean_pct": s["gap_mean_pct"], "gap_max_pct": s["gap_max_pct"],
                "gap_of_means_pct": s["gap_of_means_pct"], "equal_share_pct": s["equal_share_pct"],
                "gap_q90_pct": s["gap_q90_pct"], "got_zero_sets": s["got_zero_sets"], "best_mean": s["best_mean"], "got_mean": s["got_mean"]}
    robust.append(row("共通の場（上限50・やめる）", main_s))
    for cap in (20, 100):
        robust.append(row(f"上限{cap}", summary(F, cap)[3]))
    robust.append(row("飛ばして詰める（記事2616の決め方）", summary(F, skip=True)[3]))
    for kk in range(1, 6):
        robust.append(row(f"物の組を作り直す（seed {NO * 100 + kk}）", summary(make_field(seed=NO * 100 + kk))[3]))
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_rel.csv", by_rel)
    wcsv(RES / "robust.csv", robust)
    edges = np.arange(0, 56, 2.5)
    hist_rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (gp > lo) & (gp <= hi)
        hist_rows.append({"gap_from_pct": float(lo), "gap_to_pct": float(hi),
                          **{f"sets_rel{r}": int((inb & (F["rel"] == r)).sum()) for r in range(3)}})
    hist_rows.insert(0, {"gap_from_pct": 0.0, "gap_to_pct": 0.0,
                         **{f"sets_rel{r}": int(((gp == 0) & (F["rel"] == r)).sum()) for r in range(3)}})
    wcsv(DATA / "gap_hist.csv", hist_rows)
    wrow = [{"item": i + 1, "weight": int(w[i]), "value": int(v[i]), "value_per_weight": float(v[i] / w[i]),
             "ratio_order_rank": int(np.where(order == i)[0][0]) + 1,
             "taken_by_ratio": int(i in taken), "in_best": int(b["sel"][k][i])} for i in range(len(w))]
    wcsv(DATA / "worst_set_items.csv", wrow)

    # ---- 図1：組ごとの差の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    cnt0 = int((gp == 0).sum())
    pos = gp[gp > 0]
    ax.hist(pos, bins=edges, color=BLUE, edgecolor="white")
    ax.bar([-1.25], [cnt0], width=2.0, color=GREEN)
    ax.text(-1.25, cnt0 * 1.02, f"差0\n{cnt0:,}組", ha="center", va="bottom", fontsize=8.5)
    ax.axvline(gp.mean(), color=ORANGE, lw=1.5, ls="--")
    ax.text(gp.mean() + 0.6, cnt0 * 0.92, f"平均 {gp.mean():.3f}%", color=ORANGE, fontsize=9)
    ax.axvline(gp.max(), color=INK, lw=1, ls=":")
    ax.text(gp.max() - 0.6, cnt0 * 0.55, f"最悪\n{gp.max():.3f}%", color=INK, fontsize=9, ha="right")
    ax.set_xlim(-3, 55); ax.set_ylim(0, cnt0 * 1.25)
    ax.set_xlabel("最良より少ない割合（組ごと、%）"); ax.set_ylabel("組の数（10,000組のうち）")
    ax.set_title("軽さあたりの順に取る決め方と最良の差（上限50）")
    save(fig, f"a{NO}_gap_hist.png", SRC + "。差0の組は左の緑の棒、ほかは2.5%刻み")

    # ---- 図2：関係ごとの差 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    x = np.arange(3)
    mean_v = [r["gap_mean_pct"] for r in by_rel]
    max_v = [r["gap_max_pct"] for r in by_rel]
    for ax, vals, tt, fmt in [(axes[0], mean_v, "差の平均", "{:.3f}%"), (axes[1], max_v, "差の最悪", "{:.3f}%")]:
        ax.bar(x, vals, color=[BLUE, ORANGE, GREEN], width=0.55)
        for xi, vv in zip(x, vals):
            ax.text(xi, vv * 1.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels([f"{RELS[r]}\n（{by_rel[r]['n_sets']:,}組）" for r in range(3)], fontsize=9)
        ax.set_ylim(0, max(vals) * 1.2); ax.set_ylabel("最良より少ない割合（%）"); ax.set_title(tt)
    fig.suptitle("重さと働きの関係ごと（上限50・軽さあたりの順）", y=1.02)
    save(fig, f"a{NO}_by_rel.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    names = ["共通の場\n上限50", "上限20", "上限100", "飛ばして\n詰める"] + [f"作り直し\n{kk}" for kk in range(1, 6)]
    vals = [r["gap_mean_pct"] for r in robust]
    cols = [BLUE, LIGHT, LIGHT, GREEN] + [GRAY] * 5
    xx = np.arange(len(vals))
    ax.bar(xx, vals, color=cols, width=0.6)
    for xi, vv in zip(xx, vals):
        ax.text(xi, vv + 0.15, f"{vv:.3f}", ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("最良より少ない割合の平均（%）"); ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title("差は上限で大きく動き、物の組を作り直しても9%前後")
    save(fig, f"a{NO}_robust.png", SRC + f"。作り直しは物の組を seed {NO}01〜{NO}05 で作り直したもの")
    out_t = round(time.time() - t0, 1)
    print("done", out_t)


if __name__ == "__main__":
    main()
