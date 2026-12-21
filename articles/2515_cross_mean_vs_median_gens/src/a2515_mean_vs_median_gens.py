"""2515 珍しい特徴がそろうまでの代の数は、平均と中央値でどれだけ離れ、遅いほうの1割の人は何代以上かかるのか？（掛け合わせ）

企画143の共通の場（場の種2505）の見た目で選ぶ決まり（4つの特徴とも珍しい見た目の子が初めて生まれた代、10,000回）。
平均はそろった回だけ（そろわない回は平均に入れられない）、中央値はそろった回だけと全回（そろわない回をいちばん遅いとして含める）の両方。
「遅いほうの1割」＝全回の90%点（q_inv、補間しない）以上。
確かめ：子の出方から見抜いて選ぶ・でたらめに組む決まり（共通の場、10,000回）、場を作り直す（breed(seed=251501〜251505, runs=2000)）。
この場面は場面の乱数を使わない（場の種2505 と作り直しの種だけ）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, FIELD_EXPECTED, breed, summarize, q_inv, RULES, RULE_JP,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2515）"
NO = 2515
ROBUST_RUNS = 2000


def stats(gen):
    gen = np.asarray(gen, float)
    s = summarize(gen)
    g_all = np.where(np.isnan(gen), np.inf, gen)
    q90 = float(q_inv(g_all, 0.9))
    ok = np.isfinite(gen)
    s.update(dict(
        runs=int(len(gen)), n_reached=int(ok.sum()), n_never=int(np.isinf(gen).sum()),
        q90_all=q90, q75_all=float(q_inv(g_all, 0.75)), q95_all=float(q_inv(g_all, 0.95)),
        q75_reached=float(q_inv(gen[ok], 0.75)), q95_reached=float(q_inv(gen[ok], 0.95)),
        max_reached=float(gen[ok].max()),
        mean_minus_median_reached=s["mean_reached"] - s["median_reached"],
        share_at_or_above_q90_all=float((g_all >= q90).mean()) if np.isfinite(q90) else float("nan"),
        share_reached_at_or_above_q90_all=float((gen[ok] >= q90).mean()) if np.isfinite(q90) else float("nan"),
        share_reached_above_mean=float((gen[ok] > s["mean_reached"]).mean()),
        sd_reached=float(gen[ok].std()),
        share_at_or_below_median_all=float((g_all <= s["median_all"]).mean()),
    ))
    return s


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("field_check", fc["all_equal"], round(time.time() - t0, 1))

    G = {}
    for r in RULES:
        G[r] = breed(r)["gen"]
        print(r, round(time.time() - t0, 1))
    S = {r: stats(G[r]) for r in RULES}
    look = G["look"]; ok = np.isfinite(look)
    gmax = int(look[ok].max())
    dist = {r: [int((G[r] == k).sum()) for k in range(0, gmax + 1)] + [int(np.isinf(G[r]).sum())] for r in RULES}
    gmax_all = int(max(np.nanmax(np.where(np.isinf(G[r]), np.nan, G[r])) for r in RULES))
    dist_all = {r: [int((G[r] == k).sum()) for k in range(0, gmax_all + 1)] for r in RULES}
    never = {r: int(np.isinf(G[r]).sum()) for r in RULES}
    # 遅いほうの1割（全回で90%点以上）の内わけ
    q90 = S["look"]["q90_all"]
    slow = dict(q90_all=q90, n_at_or_above=int((np.where(np.isnan(look), np.inf, look) >= q90).sum()),
                n_reached_at_or_above=int(((look >= q90) & ok).sum()), n_never=int(np.isinf(look).sum()))

    # ---- 確かめ：場を作り直す ----
    rob = []
    for k in range(1, 6):
        sd = NO * 100 + k
        s = stats(breed("look", runs=ROBUST_RUNS, seed=sd)["gen"])
        rob.append(dict(seed=sd, runs=ROBUST_RUNS, mean_reached=s["mean_reached"], median_reached=s["median_reached"],
                        median_all=s["median_all"], mean_minus_median_reached=s["mean_minus_median_reached"],
                        q90_all=s["q90_all"], q90_reached=s["q90_reached"], never=s["never"]))
        print("robust", sd, round(time.time() - t0, 1))

    main_ = dict(look=S["look"], slow_tenth=slow,
                 mean_minus_median=S["look"]["mean_reached"] - S["look"]["median_reached"],
                 mean_over_median=S["look"]["mean_reached"] / S["look"]["median_reached"])
    out = {"field_check": fc, "main": main_, "rules": S, "dist_by_gen": dist, "robust_seeds": rob}
    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, list):
            return [conv(v) for v in o]
        if isinstance(o, float) and np.isinf(o):
            return "inf"
        return o
    with open(RES / "a2515_main.json", "w", encoding="utf-8") as f:
        json.dump(conv(out), f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            ks = list(rows[0].keys()); w = csv.writer(f, lineterminator="\n"); w.writerow(ks)
            for x in rows:
                w.writerow([f"{x[k]:.6f}" if isinstance(x[k], float) else x[k] for k in ks])
    keys = ["reached", "never", "mean_reached", "median_reached", "median_all", "mean_minus_median_reached",
            "q90_reached", "q90_all", "q95_all", "max_reached", "share_at_or_above_q90_all"]
    wcsv(RES / "rules.csv", [dict(rule=r, **{k: S[r][k] for k in keys}) for r in RULES])
    wcsv(RES / "robust_seeds.csv", rob)
    rows = [dict(gen=k, **{r: dist_all[r][k] for r in RULES}) for k in range(0, gmax_all + 1)]
    rows.append(dict(gen="never", **{r: never[r] for r in RULES}))
    wcsv(DATA / "gen_counts.csv", rows)

    # ---- 図1：見た目で選ぶ決まりの代の数の分かれ方 ----
    sl = S["look"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    xs = np.arange(0, gmax + 1)
    cnt = np.array(dist["look"][:-1])
    cols = [ORANGE if x >= q90 else BLUE for x in xs]
    ax.bar(xs, cnt, color=cols, width=0.8)
    xn = gmax + 2
    ax.bar([xn], [dist["look"][-1]], color=GRAY, width=1.2)
    ax.text(xn, dist["look"][-1] + 40, f"そろわない\n{dist['look'][-1]:,}回", ha="center", fontsize=8.5)
    ax.axvline(sl["median_reached"], color=INK, lw=1.2)
    ax.axvline(sl["mean_reached"], color=GREEN, lw=1.2, ls="--")
    ytop = max(cnt) * 1.12
    ax.text(sl["median_reached"] - 0.15, ytop * 0.97, f"中央値 {sl['median_reached']:.0f}代", ha="right", fontsize=9.5)
    ax.text(sl["mean_reached"] + 0.15, ytop * 0.97, f"平均 {sl['mean_reached']:.3f}代", ha="left", fontsize=9.5, color=GREEN)
    ax.text(q90 + 3, ytop * 0.6, f"全回の90%点 {q90:.0f}代以上（橙）と\nそろわない（灰）で、遅いほうの1割", fontsize=9, color=ORANGE)
    ax.set_xticks(list(range(0, gmax + 1, 2)) + [xn]); ax.set_xticklabels([str(k) for k in range(0, gmax + 1, 2)] + ["そろわない"], fontsize=9)
    ax.set_ylim(0, ytop * 1.05)
    ax.set_xlabel("4つの特徴が全部珍しい子が初めて生まれた代"); ax.set_ylabel("回の数（10,000回）")
    ax.set_title("見た目で選ぶ決まり：代の数は右に長く伸び、平均は中央値より右に来る", fontsize=12)
    save(fig, "a2515_gen_hist.png", SRC + "。共通の場（場の種2505）", y=-0.03)

    # ---- 図2：選び方3通りで並べる ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    xr = np.arange(3); wdt = 0.25
    vals = [("中央値（そろった回）", "median_reached", GRAY), ("平均（そろった回）", "mean_reached", GREEN), ("全回の90%点", "q90_all", ORANGE)]
    for i, (lab, k, c) in enumerate(vals):
        v = [S[r][k] for r in RULES]
        ax.bar(xr + (i - 1) * wdt, v, wdt, color=c, label=lab)
        for j, vv in enumerate(v):
            ax.text(xr[j] + (i - 1) * wdt, vv + 0.15, f"{vv:.3f}" if k == "mean_reached" else f"{vv:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(xr); ax.set_xticklabels([RULE_JP[r] + f"\n（そろわない {100 * S[r]['never']:.2f}%）" for r in RULES], fontsize=9.5)
    ax.set_ylabel("代の数"); ax.set_ylim(0, 14.5)
    ax.set_title("見た目・でたらめでは平均が中央値より遅く、見抜きでは逆。遅い1割はさらに先", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a2515_rules.png", SRC + "。共通の場、各10,000回", y=-0.03)

    # ---- 図3：場を作り直した5通り ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    lab = ["共通の場\n（10,000回）"] + [f"{x['seed']}\n（2,000回）" for x in rob]
    mr = [sl["mean_reached"]] + [x["mean_reached"] for x in rob]
    md = [sl["median_reached"]] + [x["median_reached"] for x in rob]
    q9 = [sl["q90_all"]] + [x["q90_all"] for x in rob]
    xx = np.arange(len(lab))
    ax.plot(xx, q9, "s", color=ORANGE, ms=8, label="全回の90%点")
    ax.plot(xx, mr, "D", color=GREEN, ms=7, label="平均（そろった回）")
    ax.plot(xx, md, "o", color=INK, ms=7, label="中央値（そろった回）")
    for i in range(len(lab)):
        ax.text(xx[i] + 0.12, mr[i], f"{mr[i]:.3f}", va="center", fontsize=8.5, color=GREEN)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8.5); ax.set_ylim(0, 12)
    ax.set_ylabel("代の数")
    ax.set_title("場を作り直しても、そろった回の平均は中央値（5代）より遅い", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a2515_robust_seeds.png", SRC + "。見た目で選ぶ決まり、場の種 251501〜251505 は2,000回ずつ", y=-0.03)

    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
