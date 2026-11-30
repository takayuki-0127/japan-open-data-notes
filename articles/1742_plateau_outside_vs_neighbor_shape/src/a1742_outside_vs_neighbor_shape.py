"""A1742 外から来る割合とまわりから来る割合のどちらが大きいかで、立ち上がりの形と山の月はどう変わるのか"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (check_field, make_field, expected_path, sim_path, reach_month, peak_month, first_ge, save,
                    FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, K, N_REP, MONTHS)

SCENE_SEED = 1742
TOTAL = 0.26   # 外＋まわり（共通の場の 0.01＋0.25）
MAIN = [(0.26, 0.0), (0.13, 0.13), (0.05, 0.21), (0.01, 0.25), (0.002, 0.258), (0.0005, 0.2595)]
TOTAL_ROBUST = [0.15, 0.40]
P_GRID = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
Q_GRID = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]
SRC = "出典：架空の会員制のサービス（作成者が置いた値。天井200,000人。共通の場 seed 1737、くり返しは seed 1742）"


def shape(new, cum):
    pk = peak_month(new)
    r10, r50, r90, r99 = (reach_month(cum, f) for f in (0.1, 0.5, 0.9, 0.99))
    return {"new1": float(new[0]), "peak_month": pk, "peak_new": float(new[pk - 1]),
            "peak_at_month1": bool(pk == 1),
            "reach10": r10, "reach50": r50, "reach90": r90, "reach99": r99,
            "months_10_to_90": (r90 - r10) if (r10 and r90) else None,
            "cum6_pct": float(cum[5] / K * 100), "cum12_pct": float(cum[11] / K * 100),
            "cum24_pct": float(cum[23] / K * 100)}


def rep_stats(rng, p, q):
    pk, r10, r50, r90, pn = [], [], [], [], []
    for _ in range(N_REP):
        f = sim_path(rng, p, q)
        pk.append(peak_month(f["new"])); pn.append(int(f["new"].max()))
        r10.append(reach_month(f["cum"], 0.1)); r50.append(reach_month(f["cum"], 0.5)); r90.append(reach_month(f["cum"], 0.9))
    r = {}
    for k, v in (("peak_month", pk), ("peak_new", pn), ("reach10", r10), ("reach50", r50), ("reach90", r90)):
        v = np.asarray(v)
        r.update({f"rep_{k}_q10": first_ge(v, 0.1), f"rep_{k}_q50": first_ge(v, 0.5), f"rep_{k}_q90": first_ge(v, 0.9)})
    r["rep_share_peak_month1_pct"] = float((np.asarray(pk) == 1).mean() * 100)
    return r


def main():
    out = {"field_check": check_field()}
    f = make_field()
    out["field_path"] = shape(f["new"], f["cum"])
    pd.DataFrame({"month": np.arange(1, MONTHS + 1), "ext": f["ext"], "near": f["near"], "new": f["new"],
                  "cum": f["cum"]}).to_csv(DATA / "field_path.csv", index=False)

    rng = np.random.default_rng(SCENE_SEED)   # 場を作った生成器とは別
    main_rows, curves = [], {}
    for p, q in MAIN:
        e = expected_path(p, q)
        r = {"p_out": p, "q_near": q, "outside_share_pct": p / (p + q) * 100}
        r.update(shape(e["new"], e["cum"]))
        r.update(rep_stats(rng, p, q))
        main_rows.append(r); curves[(p, q)] = e
    out["main"] = main_rows
    pd.DataFrame(main_rows).to_csv(RES / "main_total026.csv", index=False)
    cdf = pd.DataFrame({"month": np.arange(1, MONTHS + 1)})
    for (p, q), e in curves.items():
        cdf[f"new_p{p:g}_q{q:g}"] = np.round(e["new"], 3); cdf[f"cum_p{p:g}_q{q:g}"] = np.round(e["cum"], 3)
    cdf.to_csv(RES / "main_curves.csv", index=False)

    # 確かめ：合計を 0.15・0.40 にして、外の割合の配分は同じ
    rob = []
    for T in TOTAL_ROBUST:
        for p0, q0 in MAIN:
            p = p0 / TOTAL * T; q = T - p
            e = expected_path(p, q)
            r = {"total": T, "p_out": p, "q_near": q, "outside_share_pct": p / T * 100}
            r.update(shape(e["new"], e["cum"]))
            rob.append(r)
    out["robust_total"] = rob
    pd.DataFrame(rob).to_csv(RES / "robust_total.csv", index=False)

    # 外・まわりの格子（式の道）
    grid = []
    for q in Q_GRID:
        for p in P_GRID:
            e = expected_path(p, q)
            r = {"p_out": p, "q_near": q}; r.update(shape(e["new"], e["cum"]))
            grid.append(r)
    out["grid"] = grid
    gdf = pd.DataFrame(grid); gdf.to_csv(RES / "grid_pq.csv", index=False)
    out["grid_summary"] = {"n": len(grid), "n_peak_month1": int(gdf["peak_at_month1"].sum()),
                           "n_peak_month1_q_le_p": int((gdf["peak_at_month1"] & (gdf["q_near"] <= gdf["p_out"])).sum()),
                           "n_q_le_p": int((gdf["q_near"] <= gdf["p_out"]).sum()),
                           "n_peak_month1_q_gt_p": int((gdf["peak_at_month1"] & (gdf["q_near"] > gdf["p_out"])).sum())}
    (RES / "a1742_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    cols = [INK, GRAY, GREEN, BLUE, ORANGE, "#b04a9a"]
    t = np.arange(1, MONTHS + 1)
    # 図1：新規の形
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for c, r in zip(cols, main_rows):
        e = curves[(r["p_out"], r["q_near"])]
        ax.plot(t[:45], e["new"][:45], color=c, lw=1.8,
                label=f'外{r["p_out"]:g}・まわり{r["q_near"]:g}（山 {r["peak_month"]}か月目）')
    ax.set_xlabel("か月目"); ax.set_ylabel("新規（人）"); ax.set_ylim(0, 55000); ax.set_xlim(0, 45)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("合計0.26のまま配分を変えたときの新規（式の道）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a1742_new_by_mix.png", SRC)

    # 図2：累積の形
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for c, r in zip(cols, main_rows):
        e = curves[(r["p_out"], r["q_near"])]
        ax.plot(t[:45], e["cum"][:45] / K * 100, color=c, lw=1.8,
                label=f'外{r["p_out"]:g}・まわり{r["q_near"]:g}（10%→90%：{r["reach10"]}→{r["reach90"]}か月目）')
    ax.axhline(50, color=GRAY, lw=0.7, ls=":")
    ax.set_xlabel("か月目"); ax.set_ylabel("累積÷天井（%）"); ax.set_ylim(0, 105); ax.set_xlim(0, 45)
    ax.set_title("累積の形：外が多いと最初から伸び、まわりが多いとS字になる（式の道）", fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "a1742_cum_by_mix.png", SRC)

    # 図3：格子の山の月
    M = gdf.pivot(index="q_near", columns="p_out", values="peak_month").loc[Q_GRID, P_GRID].to_numpy()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    im = ax.imshow(M, cmap="Blues", aspect="auto", origin="lower", vmin=0, vmax=max(40, M.max()))
    for i in range(len(Q_GRID)):
        for j in range(len(P_GRID)):
            v = int(M[i, j]); ax.text(j, i, f"{v}", ha="center", va="center", fontsize=8.5,
                                      color="white" if v > 25 else INK)
    ax.set_xticks(range(len(P_GRID))); ax.set_xticklabels([f"{p:g}" for p in P_GRID], fontsize=8.5)
    ax.set_yticks(range(len(Q_GRID))); ax.set_yticklabels([f"{q:g}" for q in Q_GRID])
    ax.set_xlabel("外から来る割合"); ax.set_ylabel("まわりから来る割合")
    ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)
    ax.set_title("新規の山の月（式の道。1は最初の月から減るだけの形）")
    fig.colorbar(im, ax=ax, label="か月目", shrink=0.85)
    save(fig, "a1742_peak_month_grid.png", SRC)


if __name__ == "__main__":
    main()
