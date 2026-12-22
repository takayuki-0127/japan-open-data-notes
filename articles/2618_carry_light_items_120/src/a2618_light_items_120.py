"""2618 上限に対して物が軽い（重さ1〜5・上限120）と、軽さあたりの順と最良の差は何%以下に縮むのか？（持ち物の重さ）

企画152の共通の場の作り（make_field）で、物の組を make_field(seed=2618, n=80, wmin=1, wmax=5) の10,000組にし、
重さの上限を120 にする（物80種にした理由は 企画の詳しい決まり：20種では全部入って差がゼロになる）。
最良は重さごとの表（dp_best）。決め方は軽さあたりの順・初めて入らない物でやめる（greedy, skip=False）。
比べ：共通の場（重さ1〜30・物20種・上限50）の同じ決め方。
確かめ：物40種、飛ばして詰める決め方、関係ごと、物の組の作り直し（2618×100＋1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, best_set, order_ratio, greedy, gap_pct, field_check, q_inv, round_half_up, brute_best,
                    FIELD_EXPECTED, RELS, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2618
CAP = 120
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場の作り、物の組は乱数 seed {NO}"


def stats(g):
    g = np.asarray(g, float)
    return {"mean": float(g.mean()), "max": float(g.max()), "equal_share_pct": float((g == 0).mean() * 100),
            "q50": float(q_inv(g, 0.5)), "q90": float(q_inv(g, 0.9)), "q99": float(q_inv(g, 0.99))}


def run(F, cap):
    b = best_set(F, cap)
    o = order_ratio(F)
    gs = greedy(F, o, cap)
    gk = greedy(F, o, cap, skip=True)
    return b, gs, gk


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    # ---- 共通の場（比べ） ----
    F0 = make_field()
    b0, g0s, g0k = run(F0, W_CAP)
    gap0 = gap_pct(b0["value"], g0s["value"])
    out["base_field"] = {"n_items": 20, "w_range": [1, 30], "cap": W_CAP, **stats(gap0),
                         "skip_mean": float(gap_pct(b0["value"], g0k["value"]).mean()),
                         "total_w_mean": float(F0["w"].sum(1).mean()),
                         "leftover_mean": float((W_CAP - g0s["weight"]).mean())}
    print("base", round(time.time() - t0, 1))

    # ---- 主な比べ：重さ1〜5・物80種・上限120 ----
    F = make_field(seed=NO, n=80, wmin=1, wmax=5)
    rel = F["rel"]
    b, gs, gk = run(F, CAP)
    g = gap_pct(b["value"], gs["value"])
    gsk = gap_pct(b["value"], gk["value"])
    main_ = {"n_items": 80, "w_range": [1, 5], "cap": CAP, **stats(g),
             "gap_of_means_pct": float((1 - gs["value"].mean() / b["value"].mean()) * 100),
             "best_mean": float(b["value"].mean()), "ratio_mean": float(gs["value"].mean()),
             "total_w_mean": float(F["w"].sum(1).mean()), "total_w_min": float(F["w"].sum(1).min()),
             "all_fit_share_pct": float((F["w"].sum(1) <= CAP).mean() * 100),
             "best_weight_mean": float(b["weight"].mean()), "ratio_weight_mean": float(gs["weight"].mean()),
             "leftover_mean": float((CAP - gs["weight"]).mean()), "leftover_max": float((CAP - gs["weight"]).max()),
             "best_items_mean": float(b["sel"].sum(1).mean()), "ratio_items_mean": float(gs["sel"].sum(1).mean()),
             "skip": stats(gsk),
             "by_rel": [{"rel": RELS[k], "n_sets": int((rel == k).sum()), **stats(g[rel == k]),
                         "skip_mean": float(gsk[rel == k].mean())} for k in range(3)]}
    k = int(np.argmax(g))
    main_["worst_set"] = {"set_no": k + 1, "rel": RELS[int(rel[k])], "best": float(b["value"][k]),
                          "ratio": float(gs["value"][k]), "gap_pct": float(g[k]),
                          "ratio_weight": float(gs["weight"][k]), "best_weight": float(b["weight"][k])}
    # 表の答えを全部の組で確かめるのは 2^80 で無理なので、物を先頭20種に絞った組で表と全部の組の一致を見る
    chk = []
    Fs = {kk: (val[:, :20] if isinstance(val, np.ndarray) and val.ndim == 2 else val) for kk, val in F.items()}
    bs = best_set({kk: (val[:3] if isinstance(val, np.ndarray) else val) for kk, val in Fs.items()}, 30)
    for i in range(3):
        chk.append({"set_no": i + 1, "table": float(bs["value"][i]), "brute": float(brute_best(Fs["w"][i], Fs["v"][i], 30))})
    main_["brute_check_first20items_cap30"] = chk
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [{"variant": "共通の場（重さ1〜30・物20種・上限50）", "gap_mean": out["base_field"]["mean"],
            "gap_max": out["base_field"]["max"], "q99": out["base_field"]["q99"],
            "equal_share_pct": out["base_field"]["equal_share_pct"],
            "all_fit_share_pct": float((F0["w"].sum(1) <= W_CAP).mean() * 100)},
           {"variant": "重さ1〜5・物80種・上限120（主な比べ）", "gap_mean": main_["mean"], "gap_max": main_["max"],
            "q99": main_["q99"], "equal_share_pct": main_["equal_share_pct"], "all_fit_share_pct": main_["all_fit_share_pct"]},
           {"variant": "同・飛ばして詰める", "gap_mean": main_["skip"]["mean"], "gap_max": main_["skip"]["max"],
            "q99": main_["skip"]["q99"], "equal_share_pct": main_["skip"]["equal_share_pct"],
            "all_fit_share_pct": main_["all_fit_share_pct"]}]
    F40 = make_field(seed=NO, n=40, wmin=1, wmax=5)
    b40, g40, _ = run(F40, CAP)
    gg = gap_pct(b40["value"], g40["value"])
    rob.append({"variant": "重さ1〜5・物40種・上限120", "gap_mean": float(gg.mean()), "gap_max": float(gg.max()),
                "q99": float(q_inv(gg, 0.99)), "equal_share_pct": float((gg == 0).mean() * 100),
                "all_fit_share_pct": float((F40["w"].sum(1) <= CAP).mean() * 100)})
    del F40, b40, g40
    reg = []
    for kk in range(1, 6):
        Fk = make_field(seed=NO * 100 + kk, n=80, wmin=1, wmax=5)
        bk, gk_, _ = run(Fk, CAP)
        gq = gap_pct(bk["value"], gk_["value"])
        reg.append({"seed": NO * 100 + kk, "gap_mean": float(gq.mean()), "gap_max": float(gq.max()),
                    "q99": float(q_inv(gq, 0.99)), "equal_share_pct": float((gq == 0).mean() * 100)})
        del Fk, bk
    out["robust"] = rob
    out["robust_refield"] = reg
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[q]:.6f}" if isinstance(x[q], float) else str(x[q]) for q in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(RES / "refield.csv", reg)
    wcsv(RES / "by_rel.csv", [{"rel": r["rel"], "n_sets": r["n_sets"], "gap_mean": r["mean"], "gap_max": r["max"],
                               "q99": r["q99"], "skip_gap_mean": r["skip_mean"],
                               "base_field_gap_mean": float(gap0[F0["rel"] == i].mean())}
                              for i, r in enumerate(main_["by_rel"])])
    edges = np.arange(0, 52.5, 0.5)
    h_light = np.histogram(g, bins=edges)[0]; h_base = np.histogram(gap0, bins=edges)[0]
    with open(DATA / "gap_hist.csv", "w", encoding="utf-8") as f:
        f.write("bin_from_pct,bin_to_pct,sets_light_w1_5_cap120,sets_base_w1_30_cap50\n")
        for i in range(len(edges) - 1):
            f.write(f"{edges[i]:.1f},{edges[i + 1]:.1f},{h_light[i]},{h_base[i]}\n")

    # ---- 図1：差の分かれ方（共通の場と並べる） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    ax.hist(gap0, bins=np.arange(0, 53, 1.0), color=GRAY)
    ax.set_xlim(0, 53); ax.set_title("共通の場（重さ1〜30・物20種・上限50）", fontsize=11)
    ax.set_xlabel("最良より少ない割合（%）"); ax.set_ylabel("組の数（10,000組のうち）")
    ax.text(52, ax.get_ylim()[1] * 0.85, f"平均 {round_half_up(gap0.mean(), 3):.3f}%\n最悪 {round_half_up(gap0.max(), 3):.3f}%",
            ha="right", fontsize=9)
    ax = axes[1]
    ax.hist(g, bins=np.arange(0, 3.5, 0.1), color=BLUE)
    ax.set_xlim(0, 3.5); ax.set_title("軽い物（重さ1〜5・物80種・上限120）", fontsize=11)
    ax.set_xlabel("最良より少ない割合（%）"); ax.set_ylabel("組の数（10,000組のうち）")
    ax.axvline(g.max(), color=ORANGE, lw=1.2)
    ax.text(g.max() - 0.05, ax.get_ylim()[1] * 0.85, f"平均 {round_half_up(g.mean(), 3):.3f}%\n最悪 {round_half_up(g.max(), 3):.3f}%",
            ha="right", fontsize=9)
    fig.suptitle("軽さあたりの順に取る決め方と最良の差（横軸の幅が違う）", y=1.02)
    save(fig, f"a{NO}_gap_hist.png", SRC + "。左は共通の場（乱数 seed 2613）")

    # ---- 図2：置き方ごとの平均と最悪 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    labs = ["共通の場\n重さ1〜30・20種\n上限50", "重さ1〜5・80種\n上限120\n（主な比べ）", "同・飛ばして\n詰める", "重さ1〜5・40種\n上限120"]
    x = np.arange(len(rob)); wdt = 0.36
    mv = [r["gap_mean"] for r in rob]; xv = [r["gap_max"] for r in rob]
    ax.bar(x - wdt / 2, mv, wdt, color=BLUE, label="平均")
    ax.bar(x + wdt / 2, xv, wdt, color=ORANGE, label="最悪")
    for xi, a, c in zip(x, mv, xv):
        ax.text(xi - wdt / 2, a, f"{round_half_up(a, 3):.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + wdt / 2, c, f"{round_half_up(c, 3):.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 120)
    ax.set_yticks([0, 0.5, 1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["0", "0.5", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("最良より少ない割合（%、1より上は対数の目盛り）", fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("物が上限に対して軽いと、差の平均も最悪も小さい")
    save(fig, f"a{NO}_by_variant.png", SRC + "。物40種では全部入る組が多い（results/robust.csv）")

    # ---- 図3：関係ごと ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3); wdt = 0.36
    a = [r["mean"] for r in main_["by_rel"]]; c = [r["max"] for r in main_["by_rel"]]
    ax.bar(x - wdt / 2, a, wdt, color=BLUE, label="平均")
    ax.bar(x + wdt / 2, c, wdt, color=ORANGE, label="最悪")
    for xi, p, q in zip(x, a, c):
        ax.text(xi - wdt / 2, p, f"{round_half_up(p, 3):.3f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(xi + wdt / 2, q, f"{round_half_up(q, 3):.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['rel']}\n（{r['n_sets']:,}組）" for r in main_["by_rel"]])
    ax.set_ylim(0, max(c) * 1.2); ax.set_ylabel("最良より少ない割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("重さと働きの関係ごと（重さ1〜5・物80種・上限120）")
    save(fig, f"a{NO}_by_rel.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
