"""2616 軽さあたりの順で取ったあと、入らなかった物の代わりに入る物を次の順から詰めると、最良との差は何%まで縮むのか？（持ち物の重さ）

企画152の共通の場（場の種2613）の10,000組。軽さあたりの順に入れ、入らない物は飛ばして、残りの重さに入る物を
次の順から全部見て詰める決め方（greedy(skip=True)）を、初めて入らない物でやめる決め方（既定）と並べて、
重さごとの表を作って調べた最良と比べる。確かめに、関係ごと、上限20・100、「上限に入るいちばん働きの大きい
1個」と比べて大きい方を取る置き方、物の組の作り直し（seed 2616×100＋k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, best_set, order_ratio, greedy, gap_pct, field_check, q_inv,
                    FIELD_EXPECTED, RELS, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2616
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場（物20種・10,000組、乱数 seed 2613）"


def stats(b, got, rel=None):
    g = gap_pct(b, got)
    d = {"gap_mean_pct": float(g.mean()), "gap_max_pct": float(g.max()), "equal_share_pct": float((g == 0).mean() * 100),
         "gap_q50_pct": float(q_inv(g, 0.5)), "gap_q90_pct": float(q_inv(g, 0.9)), "gap_q99_pct": float(q_inv(g, 0.99)),
         "got_mean": float(got.mean()), "gap_of_means_pct": float((1 - got.mean() / b.mean()) * 100)}
    return d, g


def run(F, cap=W_CAP):
    b = best_set(F, cap)
    o = order_ratio(F)
    st = greedy(F, o, cap, skip=False)
    sk = greedy(F, o, cap, skip=True)
    one = np.where(F["w"] <= cap + 1e-9, F["v"], 0).max(1).astype(float)
    sk1 = np.maximum(sk["value"], one)
    return b, st, sk, sk1


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    F = make_field()
    b, st, sk, sk1 = run(F)
    B = b["value"]
    s_stop, g_stop = stats(B, st["value"])
    s_skip, g_skip = stats(B, sk["value"])
    s_one, g_one = stats(B, sk1)
    added = sk["sel"] & ~st["sel"]
    main_s = {"best_mean": float(B.mean()), "stop": s_stop, "skip": s_skip, "skip_or_best_single": s_one,
              "gap_shrink_pt": s_stop["gap_mean_pct"] - s_skip["gap_mean_pct"],
              "skip_added_items_mean": float(added.sum(1).mean()),
              "skip_added_any_share_pct": float((added.sum(1) > 0).mean() * 100),
              "skip_added_value_mean": float((F["v"] * added).sum(1).mean()),
              "weight_stop_mean": float(st["weight"].mean()), "weight_skip_mean": float(sk["weight"].mean()),
              "weight_best_mean": float(b["weight"].mean()),
              "skip_better_than_stop_share_pct": float((sk["value"] > st["value"]).mean() * 100),
              "best_single_better_share_pct": float((sk1 > sk["value"]).mean() * 100)}
    # 飛ばして詰めても差の最悪の組
    k = int(np.argmax(g_skip))
    sel_b = np.where(b["sel"][k])[0]; sel_s = np.where(sk["sel"][k])[0]
    main_s["worst_skip"] = {"set_no": k + 1, "rel": int(F["rel"][k]), "best": float(B[k]), "skip": float(sk["value"][k]),
                            "stop": float(st["value"][k]), "gap_pct": float(g_skip[k]),
                            "skip_items_w": [int(F["w"][k, i]) for i in sel_s], "skip_items_v": [int(F["v"][k, i]) for i in sel_s],
                            "best_items_w": [int(F["w"][k, i]) for i in sel_b], "best_items_v": [int(F["v"][k, i]) for i in sel_b]}
    by_rel = []
    for r in range(3):
        m = F["rel"] == r
        a1 = stats(B[m], st["value"][m])[0]; a2 = stats(B[m], sk["value"][m])[0]
        by_rel.append({"rel": r, "rel_name": RELS[r], "n_sets": int(m.sum()),
                       "stop_gap_mean_pct": a1["gap_mean_pct"], "skip_gap_mean_pct": a2["gap_mean_pct"],
                       "stop_gap_max_pct": a1["gap_max_pct"], "skip_gap_max_pct": a2["gap_max_pct"],
                       "stop_equal_share_pct": a1["equal_share_pct"], "skip_equal_share_pct": a2["equal_share_pct"]})
    out["main"] = main_s
    out["by_rel"] = by_rel
    print("main", round(time.time() - t0, 1))

    robust = []

    def row(name, FF, cap):
        bb, s1, s2, s3 = run(FF, cap)
        a1 = stats(bb["value"], s1["value"])[0]; a2 = stats(bb["value"], s2["value"])[0]; a3 = stats(bb["value"], s3)[0]
        return {"variant": name, "cap": cap, "stop_gap_mean_pct": a1["gap_mean_pct"], "skip_gap_mean_pct": a2["gap_mean_pct"],
                "skip_or_single_gap_mean_pct": a3["gap_mean_pct"], "stop_gap_max_pct": a1["gap_max_pct"],
                "skip_gap_max_pct": a2["gap_max_pct"], "skip_or_single_gap_max_pct": a3["gap_max_pct"],
                "stop_equal_share_pct": a1["equal_share_pct"], "skip_equal_share_pct": a2["equal_share_pct"]}
    robust.append(row("共通の場（上限50）", F, 50))
    for cap in (20, 100):
        robust.append(row(f"上限{cap}", F, cap))
    for kk in range(1, 6):
        robust.append(row(f"物の組を作り直す（seed {NO * 100 + kk}）", make_field(seed=NO * 100 + kk), 50))
    out["robust"] = robust
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_rel.csv", by_rel)
    wcsv(RES / "robust.csv", robust)
    edges = np.arange(0, 55, 2.5)
    hrows = [{"gap_from_pct": 0.0, "gap_to_pct": 0.0, "sets_stop": int((g_stop == 0).sum()), "sets_skip": int((g_skip == 0).sum())}]
    for lo, hi in zip(edges[:-1], edges[1:]):
        hrows.append({"gap_from_pct": float(lo), "gap_to_pct": float(hi),
                      "sets_stop": int(((g_stop > lo) & (g_stop <= hi)).sum()),
                      "sets_skip": int(((g_skip > lo) & (g_skip <= hi)).sum())})
    wcsv(DATA / "gap_hist.csv", hrows)

    # ---- 図1：組ごとの差の分かれ方（やめる・飛ばして詰める） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    cen = np.array([-1.25] + list((edges[:-1] + edges[1:]) / 2))
    hs = np.array([r["sets_stop"] for r in hrows]); hk = np.array([r["sets_skip"] for r in hrows])
    ax.bar(cen - 0.55, hs, width=1.1, color=GRAY, label=f"やめる（平均 {s_stop['gap_mean_pct']:.3f}%）")
    ax.bar(cen + 0.55, hk, width=1.1, color=BLUE, label=f"飛ばして詰める（平均 {s_skip['gap_mean_pct']:.3f}%）")
    ax.text(-1.25, max(hs[0], hk[0]) * 1.03, "差0", ha="center", fontsize=9)
    ax.set_xlim(-3.5, 54)
    ax.set_xlabel("最良より少ない割合（組ごと、%。左端は差0の組、ほかは2.5%刻み）")
    ax.set_ylabel("組の数（10,000組のうち）"); ax.set_ylim(0, max(hk.max(), hs.max()) * 1.15)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("入らない物を飛ばして詰めると、差0の組がほぼ倍に増える")
    save(fig, f"a{NO}_gap_hist.png", SRC + "。どちらも軽さあたりの順、上限50")

    # ---- 図2：関係ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    x = np.arange(3)
    for ax, ks, tt in [(axes[0], ("stop_gap_mean_pct", "skip_gap_mean_pct"), "差の平均"),
                       (axes[1], ("stop_gap_max_pct", "skip_gap_max_pct"), "差の最悪")]:
        a = [r[ks[0]] for r in by_rel]; c = [r[ks[1]] for r in by_rel]
        ax.bar(x - 0.18, a, width=0.36, color=GRAY, label="やめる")
        ax.bar(x + 0.18, c, width=0.36, color=BLUE, label="飛ばして詰める")
        top = max(a + c)
        for xi, (aa, cc) in enumerate(zip(a, c)):
            ax.text(xi - 0.18, aa + top * 0.015, f"{aa:.3f}", ha="center", fontsize=8)
            ax.text(xi + 0.18, cc + top * 0.015, f"{cc:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(RELS, fontsize=9.5); ax.set_ylim(0, top * 1.18)
        ax.set_ylabel("最良より少ない割合（%）"); ax.set_title(tt)
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("関係ごとに見ても縮む（上限50・軽さあたりの順）", y=1.02)
    save(fig, f"a{NO}_by_rel.png", SRC)

    # ---- 図3：上限・作り直し ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    names = ["上限50\n（共通の場）", "上限20", "上限100"] + [f"作り直し\n{q}" for q in range(1, 6)]
    a = [r["stop_gap_mean_pct"] for r in robust]; c = [r["skip_gap_mean_pct"] for r in robust]
    xx = np.arange(len(robust))
    ax.bar(xx - 0.18, a, width=0.36, color=GRAY, label="やめる")
    ax.bar(xx + 0.18, c, width=0.36, color=BLUE, label="飛ばして詰める")
    for xi, (aa, cc) in enumerate(zip(a, c)):
        ax.text(xi - 0.18, aa + 0.25, f"{aa:.2f}", ha="center", fontsize=7.5)
        ax.text(xi + 0.18, cc + 0.25, f"{cc:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("最良より少ない割合の平均（%）"); ax.set_ylim(0, max(a) * 1.18)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("上限を変えても、作り直しても、飛ばして詰めると差は縮む")
    save(fig, f"a{NO}_robust.png", SRC + f"。作り直しは物の組を seed {NO}01〜{NO}05 で作り直したもの（上限50）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
