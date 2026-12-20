"""2424 2人の見張りの見える広さを足して見込むと、重なりの分で、見つかる割合を何%多く見るのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人に、G1（0度＝右）と G2（90度＝上）を、
どちらも止まり・90度・距離10 で当てる（2人の扇は柱 P3 の手前で重なる）。一瞬の決まり。
「足して見込む」＝G1 だけで見つかる割合＋G2 だけで見つかる割合。比べる相手＝2人いるときに見つかる割合。
数える量＝足した値÷2人の値−1。見える広さも、足した値と重なりを1回だけ数えた値の比を並べる（どちらも格子で数える）。
確かめ：距離6・8、G1 と G6 の組、G2 と G3 の組、通る人を作り直す（make_walkers(seed=242401〜242405)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, round_half_up

NO = 2424
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の見張りのゲーム、共通の場（通る人10,000人、乱数 seed 2421）"
_GRID = None


def grid_flags(g):
    """床の格子（common.visible_area と同じ 0.02 刻み・0.0071 ずらし・柱と壁の中を除く）で、見える所かどうか"""
    global _GRID
    if _GRID is None:
        _GRID = c.grid_centers(0.02)
    X, Y, a = _GRID
    gx, gy, face = c.guard_state(g, np.array([0.0]))
    return c.in_view(X, Y, gx[0], gy[0], face[0], g["angle"], g["range"]), a


def compare(pts, gA, gB, with_area=True):
    d = c.detect(pts, [gA, gB])
    fA, fB = d["by"][0], d["by"][1]
    pA, pB, pAB = fA.mean(), fB.mean(), d["found"].mean()
    res = {"A": gA["name"], "faceA": gA["face0"], "B": gB["name"], "faceB": gB["face0"], "range": gA["range"],
           "pA_pct": 100 * pA, "pB_pct": 100 * pB, "sum_pct": 100 * (pA + pB), "pAB_pct": 100 * pAB,
           "both_pct": 100 * (fA & fB).mean(), "sum_over_pct": 100 * ((pA + pB) / pAB - 1),
           "both_share_of_found_pct": 100 * (fA & fB).sum() / d["found"].sum()}
    if with_area:
        vA, a = grid_flags(gA); vB, _ = grid_flags(gB)
        aA, aB, aAB = vA.sum() * a, vB.sum() * a, (vA | vB).sum() * a
        res.update({"areaA": aA, "areaB": aB, "area_sum": aA + aB, "area_union": aAB, "area_overlap": (vA & vB).sum() * a,
                    "area_over_pct": 100 * ((aA + aB) / aAB - 1),
                    "overlap_share_of_union_pct": 100 * (vA & vB).sum() / (vA | vB).sum()})
    return res, d


def main():
    t_start = time.time()
    r = round_half_up
    got, raw = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

    wk = c.make_walkers()
    pts = c.walker_points(wk)

    # ---- 主な比べ：G1（右）＋G2（上）、止まり・90度・距離10 ----
    g1 = c.guard("G1", turn=None, rng_=10.0)
    g2 = c.guard("G2", turn=None, rng_=10.0)
    main, d = compare(pts, g1, g2)
    main["area_G1_rays"] = c.visible_area_one(g1)
    main["area_G2_rays"] = c.visible_area_one(g2)
    main["n_only_A"] = int((d["by"][0] & ~d["by"][1]).sum())
    main["n_only_B"] = int((d["by"][1] & ~d["by"][0]).sum())
    main["n_both"] = int((d["by"][0] & d["by"][1]).sum())
    main["n_found"] = int(d["found"].sum())
    main["sum_minus_pAB_pt"] = main["sum_pct"] - main["pAB_pct"]
    out["main"] = main

    # ---- 確かめ ----
    checks = []
    for rg in (6.0, 8.0):
        x, _ = compare(pts, c.guard("G1", turn=None, rng_=rg), c.guard("G2", turn=None, rng_=rg))
        x["variant"] = f"G1＋G2 距離{int(rg)}"; checks.append(x)
    x, _ = compare(pts, g1, c.guard("G6", turn=None, rng_=10.0)); x["variant"] = "G1＋G6（下向き）距離10"; checks.append(x)
    x, _ = compare(pts, g2, c.guard("G3", turn=None, rng_=10.0)); x["variant"] = "G2＋G3（左向き）距離10"; checks.append(x)
    out["checks"] = checks
    by_seed = []
    for k in range(1, 6):
        sd = NO * 100 + k
        p2 = c.walker_points(c.make_walkers(seed=sd))
        x, _ = compare(p2, g1, g2, with_area=False)
        x["seed"] = sd; by_seed.append(x)
        del p2
    out["by_seed"] = by_seed

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as fo:
            ks = list(rows[0].keys()); fo.write(",".join(ks) + "\n")
            for x in rows:
                fo.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    keys = ["pA_pct", "pB_pct", "sum_pct", "pAB_pct", "both_pct", "sum_over_pct"]
    akeys = ["areaA", "areaB", "area_sum", "area_union", "area_overlap", "area_over_pct"]
    rows = [dict(variant="G1＋G2 距離10（主な比べ）", **{k: main[k] for k in keys + akeys})]
    rows += [dict(variant=x["variant"], **{k: x[k] for k in keys + akeys}) for x in checks]
    wcsv(RES / "checks.csv", rows)
    wcsv(RES / "by_seed.csv", [dict(seed=x["seed"], **{k: x[k] for k in keys}) for x in by_seed])
    wcsv(DATA / "found_venn.csv", [{"group": "G1 だけで見つかる", "walkers": main["n_only_A"]},
                                   {"group": "G2 だけで見つかる", "walkers": main["n_only_B"]},
                                   {"group": "2人とも見つける", "walkers": main["n_both"]},
                                   {"group": "どちらにも見つからない", "walkers": pts["N"] - main["n_found"]}])

    # ---- 図1：2人の見える所と重なり ----
    cell = 0.02
    xs = np.arange(cell / 2, 32, cell); ys = np.arange(cell / 2, 32, cell)
    X, Y = np.meshgrid(xs + 0.0071, ys + 0.0071)
    px, py = X.ravel(), Y.ravel()
    vA = c.in_view(px, py, 12.0, 20.0, 0.0, 90.0, 10.0)
    vB = c.in_view(px, py, 20.0, 12.0, 90.0, 90.0, 10.0)
    lab = np.zeros(len(px), dtype=np.int8); lab[vA] = 1; lab[vB] = 2; lab[vA & vB] = 3
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.imshow(lab.reshape(X.shape), origin="lower", extent=(0.0071, 32.0071, 0.0071, 32.0071),
              cmap=ListedColormap(["#ffffff", LIGHT, "#cfe8dc", ORANGE]), vmin=0, vmax=3, interpolation="nearest")
    for (x0, x1, y0, y1), nm in zip(c.RECTS, c.RECT_NAMES):
        if y0 >= 32:
            continue
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=GRAY))
        if True:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, nm, ha="center", va="center", fontsize=6.5, color="white")
    for nm, (gx, gy) in (("G1", (12, 20)), ("G2", (20, 12))):
        ax.plot(gx, gy, "o", color=INK, ms=5); ax.text(gx - 0.6, gy + 0.6, nm, ha="right", fontsize=9)
    ax.set_xlim(2, 32); ax.set_ylim(2, 32); ax.set_aspect("equal")
    for col, nm in ((LIGHT, f"G1 だけ"), ("#cfe8dc", "G2 だけ"), (ORANGE, f"重なり {r(main['area_overlap'], 3):.3f}")):
        ax.add_patch(Rectangle((0, 0), 0, 0, color=col, label=nm))
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    ax.set_title(f"足した広さ{r(main['area_sum'], 3):.3f}、重なりを1回だけで{r(main['area_union'], 3):.3f}", fontsize=12)
    save(fig, f"a{NO}_two_fans.png", SRC + "。G1 右向き・G2 上向き、止まり、90度・距離10。格子0.02刻み", y=-0.005)

    # ---- 図2：足した見込みと2人の値（見つかる割合と見える広さ） ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axs[0]
    ax.bar(0, main["pA_pct"], 0.6, color=LIGHT, label="G1 だけを置いたとき")
    ax.bar(0, main["pB_pct"], 0.6, bottom=main["pA_pct"], color="#9fd3bb", label="G2 だけを置いたとき")
    ax.bar(1, main["pAB_pct"], 0.6, color=BLUE, label="2人いるとき")
    ax.axhline(100, color=GRAY, ls="--", lw=0.8)
    ax.text(0, main["sum_pct"] + 2, f"足すと{r(main['sum_pct'], 2):.2f}%", ha="center", fontsize=9)
    ax.text(1, main["pAB_pct"] + 2, f"{r(main['pAB_pct'], 2):.2f}%", ha="center", fontsize=9)
    ax.text(0, main["pA_pct"] / 2, f"{r(main['pA_pct'], 2):.2f}", ha="center", va="center", fontsize=8.5)
    ax.text(0, main["pA_pct"] + main["pB_pct"] / 2, f"{r(main['pB_pct'], 2):.2f}", ha="center", va="center", fontsize=8.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["足した見込み", "2人の値"]); ax.set_ylim(0, 135)
    ax.set_ylabel("見つかる割合（%）")
    ax.set_title(f"見つかる割合：{r(main['sum_over_pct'], 2):.2f}% 多く見る", fontsize=11.5)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axs[1]
    ax.bar(0, main["areaA"], 0.6, color=LIGHT); ax.bar(0, main["areaB"], 0.6, bottom=main["areaA"], color="#9fd3bb")
    ax.bar(1, main["area_union"], 0.6, color=BLUE)
    ax.text(0, main["area_sum"] + 2, f"足すと{r(main['area_sum'], 3):.3f}", ha="center", fontsize=9)
    ax.text(1, main["area_union"] + 2, f"{r(main['area_union'], 3):.3f}", ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["足した見込み", "重なりを1回だけ"]); ax.set_ylim(0, 170)
    ax.set_ylabel("見える広さ（マス²、格子で数えた値）")
    ax.set_title(f"見える広さ：{r(main['area_over_pct'], 2):.2f}% 多く見る", fontsize=11.5)
    fig.tight_layout()
    save(fig, f"a{NO}_sum_vs_union.png", SRC + "。G1 右向き・G2 上向き、止まり、90度・距離10")

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    yy = np.arange(len(rows))[::-1]
    ax.barh(yy + 0.18, [x["sum_over_pct"] for x in rows], 0.34, color=BLUE, label="見つかる割合を多く見る割合")
    ax.barh(yy - 0.18, [x["area_over_pct"] for x in rows], 0.34, color=LIGHT, label="見える広さを多く見る割合")
    for y, x in zip(yy, rows):
        ax.text(x["sum_over_pct"] + 0.8, y + 0.18, f"{x['sum_over_pct']:.2f}%", va="center", fontsize=8)
        ax.text(x["area_over_pct"] + 0.8, y - 0.18, f"{x['area_over_pct']:.2f}%", va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels([x["variant"] for x in rows], fontsize=9)
    ax.set_xlim(0, 80); ax.set_xlabel("足した見込み÷2人の値−1（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("どの組でも、見つかる割合のほうが見える広さより多く見すぎる", pad=26)
    save(fig, f"a{NO}_checks.png", SRC + "。どれも止まった見張り、90度")

    print("done", round(time.time() - t_start, 1))


if __name__ == "__main__":
    main()
