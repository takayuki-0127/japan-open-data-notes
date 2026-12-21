"""2556 1cmごとの区間が切れない割合の掛け算で、10mの糸がある力で切れない割合を見込むと何%で、シミュレーションとどれだけ合うのか？（糸の強さ）

企画147の共通の場（場の種2553）：架空の糸10,000本×1cmの区間1,000個。
「ある力」＝40。見込み＝（場の1,000万区間のうち強さが40を超える割合）^1000。式の値 cell_survival(40)^1000 も並べる。
シミュレーション＝10m の糸10,000本のうち、切れる力が40を超える割合。
確かめに、力30・50と20〜80の並び、場の作り直し（seed 255601〜255605）、
区間どうしにつながりを入れた試しの場（common.py の外で作る。乱数 seed 2556）：
 A：ふだんの強さを隣どうし似せる（区間ごとの値を前の区間の値と相関0.9でつなぐ。1区間ごとの分かれ方は平均100・標準偏差5のまま）
 B：弱い所が5区間続けて入る（弱い所の始まりを区間ごとに0.1%の割合で置き、そこから5区間を弱い所にする。倍率は区間ごとに一様0.3〜0.7）
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, cell_survival, FIELD_EXPECTED, N_THREADS, CELLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2556）。企画147の共通の場、乱数 seed 2553"
SRC_V = "出典：作成者が置いた架空のデータ（記事2556）。共通の場は乱数 seed 2553、つながりを入れた試しの場は seed 2556"
F_MAIN = 40.0
F_LIST = (30.0, 40.0, 50.0)
F_GRID = np.arange(20.0, 80.5, 1.0)


def compare(S, f):
    m10 = pieces(S, 1000)[:, 0]
    sim = float(np.mean(m10 > f))
    cell = float(np.mean(S > f))
    prod = cell ** CELLS
    se = (sim * (1 - sim) / m10.size) ** 0.5
    return {"f": f, "sim": sim, "cell_share_field": cell, "product_field": prod, "formula": cell_survival(f) ** CELLS,
            "diff_product_minus_sim_pt": 100 * (prod - sim), "diff_formula_minus_sim_pt": 100 * (cell_survival(f) ** CELLS - sim),
            "se_sim_pt": 100 * se, "z_product": (prod - sim) / se if se > 0 else 0.0}


def variant_A(rng, rho=0.9, n=N_THREADS, cells=CELLS):
    """ふだんの強さを隣どうし似せる。乱数の順：① e＝normal(0,1,(n,cells))、② u＝random((n,cells))、③ m＝uniform(0.3,0.7,(n,cells))"""
    e = rng.normal(0.0, 1.0, (n, cells))
    z = np.empty_like(e)
    z[:, 0] = e[:, 0]
    c = (1 - rho * rho) ** 0.5
    for j in range(1, cells):
        z[:, j] = rho * z[:, j - 1] + c * e[:, j]
    del e
    S = 100.0 + 5.0 * z
    lag1 = float(np.corrcoef(z[:, :-1].ravel(), z[:, 1:].ravel())[0, 1])
    del z
    weak = rng.random((n, cells)) < 0.005
    m = rng.uniform(0.3, 0.7, (n, cells))
    S[weak] *= m[weak]
    return S, lag1


def variant_B(rng, span=5, n=N_THREADS, cells=CELLS):
    """弱い所が span 区間続けて入る。乱数の順：① base＝normal(100,5,(n,cells))、② u＝random((n,cells))（0.005/span より小さければ始まり）、
    ③ m＝uniform(0.3,0.7,(n,cells))。始まりから span 区間（糸の端で打ち切る）を弱い所にする"""
    S = rng.normal(100.0, 5.0, (n, cells))
    start = rng.random((n, cells)) < 0.005 / span
    m = rng.uniform(0.3, 0.7, (n, cells))
    weak = np.zeros_like(start)
    for k in range(span):
        weak[:, k:] |= start[:, :cells - k]
    S[weak] *= m[weak]
    return S, float(weak.mean())


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    main_rows = [compare(S, f) for f in F_LIST]
    out["main"] = {str(int(r["f"])): r for r in main_rows}
    # 力を20〜80に並べる
    m10 = pieces(S, 1000)[:, 0]
    Sf = np.sort(S, axis=None)
    curve = []
    for f in F_GRID:
        cell = 1 - np.searchsorted(Sf, f, side="right") / Sf.size
        curve.append({"f": float(f), "sim": float(np.mean(m10 > f)), "product_field": float(cell ** CELLS),
                      "formula": cell_survival(f) ** CELLS})
    del Sf, F, S, m10
    out["curve_max_abs_diff_product_pt"] = max(abs(100 * (c["product_field"] - c["sim"])) for c in curve)
    out["curve_max_abs_diff_formula_pt"] = max(abs(100 * (c["formula"] - c["sim"])) for c in curve)
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：場を作り直す（力40） ----
    reseed = []
    for k in range(1, 6):
        sd = 2556 * 100 + k
        G = make_field(seed=sd)
        reseed.append({"seed": sd, **compare(G["S"], F_MAIN)}); del G
    out["reseed_f40"] = reseed
    print("reseed", round(time.time() - t0, 1))

    # ---- 確かめ：区間どうしにつながりを入れた試しの場（common.py の外、seed 2556） ----
    rng = np.random.default_rng(2556)
    SA, lag1 = variant_A(rng)
    va = [compare(SA, f) for f in F_LIST]
    del SA
    SB, weak_share_B = variant_B(rng)
    vb = [compare(SB, f) for f in F_LIST]
    del SB
    out["variants"] = {"A_base_neighbors_similar": {"rho": 0.9, "lag1_corr_base": lag1,
                                                     "by_f": {str(int(r["f"])): r for r in va}},
                       "B_weak_runs_5cells": {"span": 5, "cell_weak_share": weak_share_B,
                                              "by_f": {str(int(r["f"])): r for r in vb}}}
    print("variants", round(time.time() - t0, 1))

    with open(RES / "a2556_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(DATA / "survival_curve.csv", curve)
    var_rows = ([{"field": "共通の場", **r} for r in main_rows] + [{"field": "A ふだんの強さを隣どうし似せる", **r} for r in va]
                + [{"field": "B 弱い所が5区間続けて入る", **r} for r in vb])
    wcsv(RES / "by_force_and_field.csv", var_rows)
    wcsv(RES / "reseed_f40.csv", reseed)

    # ---- 図1：力と切れない割合（場・掛け算・式） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    fx = [c["f"] for c in curve]
    ax.plot(fx, [100 * c["sim"] for c in curve], color=BLUE, lw=2.2, label="シミュレーション（10m の糸10,000本）")
    ax.plot(fx, [100 * c["product_field"] for c in curve], color=ORANGE, lw=1.3, ls="--", label="場の区間の割合の1,000乗")
    ax.plot(fx, [100 * c["formula"] for c in curve], color=GRAY, lw=1.1, ls=":", label="式の区間の割合の1,000乗")
    r40 = out["main"]["40"]
    ax.axvline(F_MAIN, color=LIGHT, lw=1)
    ax.annotate(f"力40：シミュレーション {100 * r40['sim']:.2f}%\n掛け算 {100 * r40['product_field']:.2f}%",
                (F_MAIN, 100 * r40["sim"]), textcoords="offset points", xytext=(12, 18), fontsize=9, color=INK)
    ax.set_xlim(20, 80); ax.set_ylim(0, 102)
    ax.set_xlabel("かける力（単位「1」）"); ax.set_ylabel("10m の糸が切れない割合（%）")
    ax.set_title("区間の割合の掛け算と、10m の糸のシミュレーション")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2556_survival_curve.png", SRC)

    # ---- 図2：力30・40・50 の差（標準誤差の幅つき） ----
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    x = np.arange(3)
    dp = [r["diff_product_minus_sim_pt"] for r in main_rows]
    df = [r["diff_formula_minus_sim_pt"] for r in main_rows]
    se = [r["se_sim_pt"] for r in main_rows]
    ax.errorbar(x, [0, 0, 0], yerr=[2 * s for s in se], fmt="none", ecolor=GRAY, capsize=8, lw=1.2)
    ax.bar(x - 0.15, dp, width=0.28, color=ORANGE, label="掛け算（場の区間の割合）−シミュレーション")
    ax.bar(x + 0.15, df, width=0.28, color=GRAY, label="掛け算（式の区間の割合）−シミュレーション")
    for i in range(3):
        ax.text(x[i] - 0.15, dp[i] + (0.04 if dp[i] >= 0 else -0.1), f"{dp[i]:+.2f}", ha="center", fontsize=9)
        ax.text(x[i] + 0.15, df[i] + (0.04 if df[i] >= 0 else -0.1), f"{df[i]:+.2f}", ha="center", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"力{int(f)}\n（シミュレーション {100 * r['sim']:.2f}%）" for f, r in zip(F_LIST, main_rows)])
    ax.set_ylim(-1.2, 1.4); ax.set_ylabel("差（ポイント）")
    ax.set_title("灰色の縦線は、10,000本の割合の揺れ（標準誤差）の±2倍")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, "a2556_diff_by_force.png", SRC)

    # ---- 図3：つながりを入れた試しの場（力40） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    labs = ["共通の場\n（区間は独立）", "A：ふだんの強さを\n隣どうし似せる", "B：弱い所が\n5区間続けて入る"]
    rr = [out["main"]["40"], va[1], vb[1]]
    sim = [100 * r["sim"] for r in rr]; prod = [100 * r["product_field"] for r in rr]
    x = np.arange(3)
    ax.bar(x - 0.18, sim, width=0.34, color=BLUE, label="シミュレーション")
    ax.bar(x + 0.18, prod, width=0.34, color=ORANGE, label="区間の割合の1,000乗")
    for i in range(3):
        ax.text(x[i] - 0.18, sim[i] + 1, f"{sim[i]:.2f}%", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, prod[i] + 1, f"{prod[i]:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, max(sim + prod) * 1.25); ax.set_ylabel("力40で10m の糸が切れない割合（%）")
    ax.set_title("区間どうしがつながると、掛け算は外れうる")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a2556_dependent_fields.png", SRC_V)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
