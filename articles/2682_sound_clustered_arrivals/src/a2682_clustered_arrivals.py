"""2682 1秒に来る音の数が平均40でも、かたまって来ると、でたらめに来る場合より消える割合は何倍になるのか？（同時に鳴る音）

でたらめに来る場合：企画157の共通の場（場の種2673、1秒に40・上限32・新しい音を鳴らさない・10,000場面）。
かたまって来る場合：cluster_field(2682, size=5, spread=0.2)。かたまりの中心が1秒に8 でたらめに来て、
1つのかたまりに5個の音が中心から0〜0.2秒（一様）の間に来る。1秒あたりの音の数の平均は40 のまま。長さは共通の場と同じ形。
かたまりの大きさ5個と広がり0.2秒は作成者が決めた置き方で、答えはこの置き方に左右されるため、
大きさ2・5・10個 × 広がり0.05・0.2・1.0秒の9通り、上限24・40、かたまりの場の作り直し（2682×100＋1〜3）も数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, cluster_field, simulate, loss_pct, scene_pct, loss_formula, field_check, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2682。でたらめに来る場は企画157の共通の場 seed 2673、かたまって来る場は seed 2682）"
SIZES = (2, 5, 10)
SPREADS = (0.05, 0.2, 1.0)


def stats(o, C):
    cnt = np.isfinite(C["t"]) & (C["t"] >= 0)
    sp = scene_pct(o)
    return {"n_mean": float(o["n"].mean()), "n_sd": float(o["n"].std()), "dur_mean": float(C["dur"][cnt].mean()),
            "lost_pct": float(loss_pct(o)), "scene_pct_mean": float(np.nanmean(sp)), "scene_pct_max": float(np.nanmax(sp))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1), flush=True)

    # ---- でたらめに来る場（共通の場） ----
    F = make_field()
    rnd = {}
    for K in (24, 32, 40):
        o = simulate(F["t"], F["dur"], K)
        rnd[K] = stats(o, F)
        if K == 32:
            sp_rnd = scene_pct(o)
    cnt = np.isfinite(F["t"]) & (F["t"] >= 0)
    dm = float(F["dur"][cnt].mean())
    del F, cnt
    print("random", round(time.time() - t0, 1), flush=True)

    # ---- かたまって来る場：大きさ×広がり（上限32） ----
    grid = []
    for size in SIZES:
        for spread in SPREADS:
            C = cluster_field(2682, size=size, spread=spread)
            o = simulate(C["t"], C["dur"], 32)
            s = stats(o, C)
            s.update({"size": size, "spread_s": spread, "limit": 32, "seed": 2682,
                      "ratio_vs_random": s["lost_pct"] / rnd[32]["lost_pct"],
                      "formula_pct": loss_formula(32, 40 * s["dur_mean"]) * 100})
            grid.append(s)
            if size == 5 and spread == 0.2:
                sp_cl = scene_pct(o)
                lc_other = {K: float(loss_pct(simulate(C["t"], C["dur"], K))) for K in (24, 40)}
            del C, o
            print("grid", size, spread, round(s["lost_pct"], 3), round(time.time() - t0, 1), flush=True)
    g = {(r["size"], r["spread_s"]): r for r in grid}
    m = g[(5, 0.2)]

    # ---- 上限24・40（大きさ5・広がり0.2秒） ----
    lim = []
    for K in (24, 32, 40):
        lc = m["lost_pct"] if K == 32 else lc_other[K]
        lim.append({"limit": K, "random_pct": rnd[K]["lost_pct"], "cluster_pct": float(lc), "ratio": float(lc / rnd[K]["lost_pct"]),
                    "diff_pt": float(lc - rnd[K]["lost_pct"]),
                    "formula_pct": loss_formula(K, 40 * dm) * 100})
    print("limits", round(time.time() - t0, 1), flush=True)

    # ---- かたまりの場の作り直し ----
    refield = []
    for k in (1, 2, 3):
        C = cluster_field(2682 * 100 + k, size=5, spread=0.2)
        o = simulate(C["t"], C["dur"], 32)
        s = stats(o, C)
        s.update({"seed": 2682 * 100 + k, "ratio_vs_random": s["lost_pct"] / rnd[32]["lost_pct"]})
        refield.append(s)
        del C
        print("refield", k, round(time.time() - t0, 1), flush=True)

    ratios = [r["ratio_vs_random"] for r in grid]
    out["main"] = {"random": rnd[32], "cluster_5_02": m, "ratio": m["ratio_vs_random"],
                   "cluster_minus_formula_pt": m["lost_pct"] - m["formula_pct"],
                   "formula_random_pct": loss_formula(32, 40 * dm) * 100, "dur_mean_random": dm,
                   "grid_ratio_min": min(ratios), "grid_ratio_max": max(ratios),
                   "share_scenes_cluster_above_random_max_pct": float(100 * np.mean(sp_cl > np.nanmax(sp_rnd)))}
    out["grid"] = grid
    out["limits"] = lim
    out["refield"] = refield
    out["random_by_limit"] = {str(k): v for k, v in rnd.items()}

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "grid_size_spread.csv", grid)
    wcsv(RES / "limits.csv", lim)
    wcsv(RES / "refield.csv", refield)
    edges = np.arange(0, 52, 2.0)
    h_r, _ = np.histogram(sp_rnd, edges)
    h_c, _ = np.histogram(sp_cl, edges)
    with open(DATA / "scene_loss_hist.csv", "w", encoding="utf-8") as f:
        f.write("bin_from_pct,bin_to_pct,random_scenes,cluster_scenes\n")
        for i in range(len(h_r)):
            f.write(f"{edges[i]:.0f},{edges[i + 1]:.0f},{h_r[i]},{h_c[i]}\n")
    out["main"]["hist_outside_range"] = int(len(sp_rnd) - h_r.sum() + len(sp_cl) - h_c.sum())
    with open(RES / "a2682_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：でたらめ と かたまり（上限24・32・40） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    vr = [r["random_pct"] for r in lim]; vc = [r["cluster_pct"] for r in lim]
    ax.bar(x - 0.2, vr, 0.4, color=GRAY, label="でたらめに来る")
    ax.bar(x + 0.2, vc, 0.4, color=ORANGE, label="5個ずつ0.2秒の間にかたまって来る")
    for i, r in enumerate(lim):
        ax.text(x[i] - 0.2, vr[i] + 0.6, f"{vr[i]:.1f}%", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.2, vc[i] + 0.6, f"{vc[i]:.1f}%\n（{r['ratio']:.2f}倍）", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"上限{r['limit']}" for r in lim])
    ax.set_ylabel("鳴らずに消えた音（%、10,000場面を合わせて）"); ax.set_ylim(0, max(vc) * 1.25)
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("1秒に平均40 は同じでも、かたまって来ると消える割合が増える", fontsize=11.5)
    save(fig, "a2682_random_vs_cluster.png", SRC + "。割合は小数1桁、倍は小数2桁に丸めた")

    # ---- 図2：置き方で何倍かが変わる ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    cols = {2: LIGHT, 5: ORANGE, 10: INK}
    w = 0.26
    for j, size in enumerate(SIZES):
        vals = [g[(size, sp)]["ratio_vs_random"] for sp in SPREADS]
        xs = np.arange(3) + (j - 1) * w
        ax.bar(xs, vals, w, color=cols[size], label=f"かたまり{size}個")
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.04, f"{v:.2f}", ha="center", fontsize=8)
    ax.axhline(1, color=GRAY, lw=0.8, ls="--")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"広がり{s}秒" for s in SPREADS])
    ax.set_ylabel("でたらめに来る場合の何倍か（上限32）"); ax.set_ylim(0, max(ratios) * 1.18)
    ax.legend(fontsize=9, frameon=False, ncol=3, loc="upper right")
    ax.set_title("何倍になるかは、かたまりの大きさと広がりの置き方しだい", fontsize=11.5)
    save(fig, "a2682_ratio_by_size_spread.png", SRC + "。主な比べは5個・0.2秒。倍は小数2桁に丸めた")

    # ---- 図3：場面ごとの消える割合の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ctr = (edges[:-1] + edges[1:]) / 2
    ax.bar(ctr - 0.45, h_r, 0.9, color=GRAY, label="でたらめに来る")
    ax.bar(ctr + 0.45, h_c, 0.9, color=ORANGE, label="5個ずつ0.2秒の間にかたまって来る")
    ax.set_xlabel("場面ごとの鳴らずに消えた音の割合（%、2%ごと）"); ax.set_ylabel("場面の数（10,000場面のうち）")
    ax.set_xlim(0, 50); ax.legend(fontsize=9, frameon=False)
    ax.set_title("場面ごとに見ても、かたまって来ると右へずれて広がる（上限32）", fontsize=11.5)
    save(fig, "a2682_scene_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
