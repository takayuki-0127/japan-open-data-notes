"""2450 まっすぐの距離で線の長さを見込むと、棚や柱をよけて通路に沿って引く本当の長さを何m少なく見るのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、親の盤 (50,30)、
一様の置き方200通りの先頭100か所。
「本当の長さ」＝通路に沿う長さ（|dx|+|dy|）でいちばん短い木を作ったときの合計。
「まっすぐで見込む」＝まっすぐの距離でいちばん短い木を作ったときの合計。
放射状でも、まっすぐの合計と通路に沿う合計を比べる。参考に、まっすぐで作った木を通路に沿って引いた長さも出す。
確かめの正方形の平面（80m×80m、親の盤 (40,40)）だけ、場面の種2450で機器の位置を引き直す
（置き方ごとに x を一様 [0,80) で100個、続けて y を一様 [0,80) で100個、200通り）。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, with_hub, d_route, d_straight, dmat, mst, q_inv,
                    round_half_up, HUB, N_DEF, LAYOUTS, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2450）"
SCENE_SEED = 2450
SQ = 80.0


def summ(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def one_layout(P, hub):
    """1つの置き方の値。P は機器だけ、hub は親の盤の位置"""
    A = np.vstack([np.asarray(hub, float)[None], P])
    Dr, Ds = dmat(A, "route"), dmat(A, "straight")
    t_rt, par_rt, _ = mst(A, D=Dr)
    t_st, par_st, _ = mst(A, D=Ds)
    idx = np.arange(1, len(A))
    st_tree_routed = float(Dr[idx, par_st[idx]].sum())      # まっすぐで作った木を通路に沿って引いた長さ
    rt_tree_straight = float(Ds[idx, par_rt[idx]].sum())    # 通路で作った木の線をまっすぐで測った長さ
    same_edges = float(np.mean(par_rt[idx] == par_st[idx]))
    rad_rt = float(d_route(np.asarray(hub, float), P).sum())
    rad_st = float(d_straight(np.asarray(hub, float), P).sum())
    return [t_rt, t_st, st_tree_routed, rt_tree_straight, rad_rt, rad_st, same_edges]


COLS = ["tree_route", "tree_straight", "straight_tree_routed", "route_tree_straight", "radial_route", "radial_straight",
        "same_parent_share"]


def run(points, hub):
    """points: (layouts, n, 2)"""
    v = np.array([one_layout(P, hub) for P in points])
    d = {c: v[:, i] for i, c in enumerate(COLS)}
    tr, ts, rr, rs = d["tree_route"], d["tree_straight"], d["radial_route"], d["radial_straight"]
    res = {c + "_mean": float(d[c].mean()) for c in COLS}
    res.update({
        "tree_short_m": float(tr.mean() - ts.mean()),
        "tree_short_pct": float((1 - ts.mean() / tr.mean()) * 100),
        "tree_short_m_per_layout": summ(tr - ts), "tree_short_pct_per_layout": summ((1 - ts / tr) * 100),
        "radial_short_m": float(rr.mean() - rs.mean()),
        "radial_short_pct": float((1 - rs.mean() / rr.mean()) * 100),
        "radial_short_m_per_layout": summ(rr - rs), "radial_short_pct_per_layout": summ((1 - rs / rr) * 100),
        # 分け方：本当の長さ−まっすぐの木＝（まっすぐの木を通路で引く−まっすぐの木）−（まっすぐの木を通路で引く−本当の長さ）
        "measure_gap_m": float((d["straight_tree_routed"] - ts).mean()),
        "partner_change_m": float((d["straight_tree_routed"] - tr).mean()),
        "partner_change_pct": float((d["straight_tree_routed"].mean() / tr.mean() - 1) * 100),
        # 通路で作った木の線だけをまっすぐで測ると何%少ないか（つなぐ相手は同じ）
        "route_tree_edges_short_pct": float((1 - d["route_tree_straight"].mean() / tr.mean()) * 100),
    })
    return res, d


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = field
    n = N_DEF
    formula_pct = (1 - math.pi / 4) * 100

    main_res, d = run(uni[:, :n], HUB)
    main_res["formula_random_direction_short_pct"] = formula_pct
    out["main"] = main_res

    # 確かめ
    rng = np.random.default_rng(SCENE_SEED)
    sq = np.empty((LAYOUTS, n, 2))
    for r in range(LAYOUTS):
        sq[r, :, 0] = rng.uniform(0, SQ, n)
        sq[r, :, 1] = rng.uniform(0, SQ, n)
    variants = [
        ("一様100か所（主な比べ）", uni[:, :n], HUB),
        ("塊100か所", clu[:, :n], HUB),
        ("一様30か所", uni[:, :30], HUB),
        ("一様300か所", uni[:, :300], HUB),
        ("正方形80m×80m・100か所", sq, (SQ / 2, SQ / 2)),
    ]
    rob = {}; rows = []
    for name, pts, hub in variants:
        res = main_res if name.endswith("（主な比べ）") else run(pts, hub)[0]
        rob[name] = res
        rows.append([name, res["tree_route_mean"], res["tree_straight_mean"], res["tree_short_m"], res["tree_short_pct"],
                     res["straight_tree_routed_mean"], res["partner_change_m"], res["radial_route_mean"],
                     res["radial_straight_mean"], res["radial_short_m"], res["radial_short_pct"],
                     res["route_tree_edges_short_pct"], res["same_parent_share_mean"]])
    out["robust"] = {k: v for k, v in rob.items() if not k.endswith("（主な比べ）")}
    head = ["variant", "tree_route", "tree_straight", "tree_short_m", "tree_short_pct", "straight_tree_routed",
            "partner_change_m", "radial_route", "radial_straight", "radial_short_m", "radial_short_pct",
            "route_tree_edges_short_pct", "same_parent_share"]
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head)
        for r in rows:
            w.writerow([r[0]] + [f"{v:.6f}" for v in r[1:]])
    with open(DATA / "layouts_lengths.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["layout"] + COLS)
        for r in range(len(uni)):
            w.writerow([r + 1] + [f"{d[c][r]:.6f}" for c in COLS])

    # 図1：まっすぐと通路の合計
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.2), gridspec_kw={"wspace": 0.35})
    for ax, (ttl, a, b, extra) in zip(axes, [
            ("いちばん短い木", main_res["tree_straight_mean"], main_res["tree_route_mean"], main_res["straight_tree_routed_mean"]),
            ("放射状", main_res["radial_straight_mean"], main_res["radial_route_mean"], None)]):
        names = ["まっすぐで\n見込む", "通路に沿う\n本当の長さ"]; vals = [a, b]; cols = [GRAY, BLUE]
        if extra is not None:
            names.append("まっすぐの木を\n通路で引く"); vals.append(extra); cols.append(LIGHT)
        bars = ax.bar(names, vals, color=cols, width=0.6)
        top = max(vals)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + top * 0.015, f"{round_half_up(v, 1):,.1f}", ha="center", fontsize=9.5)
        ax.set_ylim(0, top * 1.15); ax.set_title(ttl); ax.tick_params(axis="x", labelsize=9.5)
    axes[0].set_ylabel("線の合計（m、200通りの平均）")
    fig.suptitle(f"まっすぐで見込むと、木の形で{round_half_up(main_res['tree_short_m'], 1)}m、放射状で{round_half_up(main_res['radial_short_m'], 1)}m少なく見る", y=1.02)
    save(fig, "a2450_totals.png", SRC)

    # 図2：置き方ごとの少なく見る割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    a = (1 - d["tree_straight"] / d["tree_route"]) * 100
    b = (1 - d["radial_straight"] / d["radial_route"]) * 100
    bins = np.arange(17, 25.01, 0.5)
    ax.hist(a, bins=bins, color=BLUE, alpha=0.75, label="いちばん短い木")
    ax.hist(b, bins=bins, color=ORANGE, alpha=0.6, label="放射状")
    ax.axvline(formula_pct, color=INK, ls="--", lw=1.1)
    ax.text(23.0, ax.get_ylim()[1] * 0.75, f"向きがでたらめな線の目安\n1−π/4＝{round_half_up(formula_pct, 2)}%", fontsize=8.5, va="top")
    ax.set_xlabel("まっすぐで見込んだときに少なく見る割合（%、置き方ごと）"); ax.set_ylabel("置き方の数")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("木の形のほうが、少なく見る割合はやや小さい")
    save(fig, "a2450_short_pct_hist.png", SRC)

    # 図3：確かめの置き方ごと
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    names = ["一様100か所", "塊100か所", "一様30か所", "一様300か所", "正方形100か所"]
    keys = [v[0] for v in variants]
    tv = [rob[k]["tree_short_pct"] for k in keys]; rv = [rob[k]["radial_short_pct"] for k in keys]
    x = np.arange(len(names)); wdt = 0.38
    b1 = ax.bar(x - wdt / 2, tv, wdt, color=BLUE, label="いちばん短い木")
    b2 = ax.bar(x + wdt / 2, rv, wdt, color=ORANGE, label="放射状")
    for bb, v in list(zip(b1, tv)) + list(zip(b2, rv)):
        ax.text(bb.get_x() + bb.get_width() / 2, v - 0.4, f"{round_half_up(v, 1)}", ha="center", va="top", fontsize=8.5,
                color="white")
    ax.axhline(formula_pct, color=INK, ls="--", lw=1, zorder=0, label=f"向きがでたらめな線の目安（{round_half_up(formula_pct, 2)}%）")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("少なく見る割合（%、平均どうし）"); ax.set_ylim(0, 31)
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
    ax.set_title("置き方・数・平面の形を変えても、少なく見る割合は2割前後", fontsize=12)
    save(fig, "a2450_variants.png", SRC)

    with open(RES / "a2450_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: main_res[k] for k in ("tree_straight_mean", "tree_route_mean", "tree_short_m", "tree_short_pct",
                                                "straight_tree_routed_mean", "radial_straight_mean", "radial_route_mean",
                                                "radial_short_m", "radial_short_pct")}, ensure_ascii=False))
    print("field all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
