"""2449 途中に分ける箱を4つ置くと、放射状の線の合計は何%縮み、木の形の合計にどこまで近づくのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、親の盤 (50,30)、
一様の置き方200通りの先頭100か所、線は通路に沿う長さ（|dx|+|dy|）。
箱4つを平面を4つに分けた区画の真ん中 (25,15)・(75,15)・(25,45)・(75,45) に置き、
親の盤から各箱へ1本ずつ、各機器は親の盤と4つの箱のうち通路に沿っていちばん近いものへ1本ずつつなぐ。
合計＝箱への線＋機器からの線。放射状（箱なし）・いちばん短い木と比べる。
この場面は場面の乱数を使わない（場面の種2449は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, with_hub, d_route, mst, radial, q_inv, round_half_up,
                    HUB, W, H, N_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2449）"
HUBA = np.asarray(HUB, float)


def grid_boxes(nx, ny):
    """平面を横 nx×縦 ny の等しい区画に分けた、区画の真ん中"""
    xs = (np.arange(nx) + 0.5) * W / nx
    ys = (np.arange(ny) + 0.5) * H / ny
    return np.array([[x, y] for y in ys for x in xs], float)


BOX4 = grid_boxes(2, 2)            # (25,15)・(75,15)・(25,45)・(75,45)
BOX_SETS = {2: grid_boxes(2, 1), 4: BOX4, 8: grid_boxes(4, 2), 16: grid_boxes(4, 4)}


def with_boxes(P, B):
    """箱あり：親の盤から各箱へ1本、各機器は親の盤と箱のうちいちばん近いものへ1本。
    返り値：合計、箱への線、機器からの線、機器ごとのつなぎ先（0＝親の盤、1〜＝箱）"""
    nodes = np.vstack([HUBA[None], B])
    d = d_route(P[:, None, :], nodes[None])
    to = d.argmin(axis=1)
    dev = float(d.min(axis=1).sum())
    trunk = float(d_route(HUBA, B).sum())
    return trunk + dev, trunk, dev, to


def median_boxes(P, k_init, iters=100):
    """置き方ごとの塊の真ん中：箱の位置を、区画の真ん中から始めて
    ①各機器をいちばん近い箱（通路に沿う長さ）に分ける ②箱を、分けた機器の x と y それぞれの中央値へ動かす
    を、分け方が変わらなくなるまでくり返す（通路に沿う長さの合計は中央値で最も短くなる）。乱数は使わない。"""
    B = k_init.copy(); lab = None
    for it in range(iters):
        new = d_route(P[:, None, :], B[None]).argmin(axis=1)
        if lab is not None and np.array_equal(new, lab):
            return B, it
        lab = new
        for j in range(len(B)):
            m = lab == j
            if m.any():
                B[j] = np.median(P[m], axis=0)
    return B, iters


def summ(x, nd=3):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9))}


def compare(rad, box, ms):
    """3つの合計（置き方ごと）から主な量を出す"""
    rad, box, ms = map(np.asarray, (rad, box, ms))
    return {
        "radial_mean": float(rad.mean()), "box_mean": float(box.mean()), "mst_mean": float(ms.mean()),
        "shrink_pct_of_means": float((1 - box.mean() / rad.mean()) * 100),
        "gap_closed_pct_of_means": float((rad.mean() - box.mean()) / (rad.mean() - ms.mean()) * 100),
        "box_over_mst_of_means": float(box.mean() / ms.mean()),
        "shrink_pct_per_layout": summ((1 - box / rad) * 100),
        "gap_closed_pct_per_layout": summ((rad - box) / (rad - ms) * 100),
        "box_over_mst_per_layout": summ(box / ms),
    }


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = field
    R, n = len(uni), N_DEF

    def run(pts_all, B=None, per_layout_boxes=False):
        rad, box, ms, trunk, dev, hub_share = [], [], [], [], [], []
        iters = []
        for r in range(R):
            P = pts_all[r, :n]
            if per_layout_boxes:
                Bx, it = median_boxes(P, BOX4); iters.append(it)
            else:
                Bx = B
            tot, tr, dv, to = with_boxes(P, Bx)
            rad.append(radial(P)); box.append(tot); ms.append(mst(with_hub(P))[0])
            trunk.append(tr); dev.append(dv); hub_share.append(float((to == 0).mean()))
        res = compare(rad, box, ms)
        res["trunk_mean"] = float(np.mean(trunk)); res["device_lines_mean"] = float(np.mean(dev))
        res["devices_to_hub_pct_mean"] = float(np.mean(hub_share) * 100)
        if iters:
            res["median_iters_max"] = int(max(iters))
        return res, np.array(rad), np.array(box), np.array(ms)

    main_res, rad, box4, ms = run(uni, BOX4)
    main_res["boxes"] = BOX4.tolist()
    main_res["box_lines_each"] = [float(v) for v in d_route(HUBA, BOX4)]
    out["main"] = main_res

    rows = []
    by_k = {}
    for k, B in BOX_SETS.items():
        res, _, b, _ = run(uni, B)
        res["boxes"] = B.tolist()
        by_k[k] = (res, b)
        rows.append(["一様", f"区画の真ん中に{k}個", k, res["radial_mean"], res["box_mean"], res["mst_mean"],
                     res["shrink_pct_of_means"], res["gap_closed_pct_of_means"], res["box_over_mst_of_means"],
                     res["trunk_mean"], res["devices_to_hub_pct_mean"]])
    res_med, _, box_med, _ = run(uni, per_layout_boxes=True)
    rows.append(["一様", "置き方ごとの塊の真ん中に4個", 4, res_med["radial_mean"], res_med["box_mean"], res_med["mst_mean"],
                 res_med["shrink_pct_of_means"], res_med["gap_closed_pct_of_means"], res_med["box_over_mst_of_means"],
                 res_med["trunk_mean"], res_med["devices_to_hub_pct_mean"]])
    res_c, rad_c, box_c, ms_c = run(clu, BOX4)
    rows.append(["塊", "区画の真ん中に4個", 4, res_c["radial_mean"], res_c["box_mean"], res_c["mst_mean"],
                 res_c["shrink_pct_of_means"], res_c["gap_closed_pct_of_means"], res_c["box_over_mst_of_means"],
                 res_c["trunk_mean"], res_c["devices_to_hub_pct_mean"]])
    res_cm, _, _, _ = run(clu, per_layout_boxes=True)
    rows.append(["塊", "置き方ごとの塊の真ん中に4個", 4, res_cm["radial_mean"], res_cm["box_mean"], res_cm["mst_mean"],
                 res_cm["shrink_pct_of_means"], res_cm["gap_closed_pct_of_means"], res_cm["box_over_mst_of_means"],
                 res_cm["trunk_mean"], res_cm["devices_to_hub_pct_mean"]])
    out["robust"] = {"by_box_count": {str(k): v[0] for k, v in by_k.items()},
                     "uniform_median_boxes4": res_med, "clustered_grid_boxes4": res_c, "clustered_median_boxes4": res_cm}

    head = ["layout", "boxes", "n_boxes", "radial_mean", "box_mean", "mst_mean", "shrink_pct", "gap_closed_pct",
            "box_over_mst", "trunk_mean", "devices_to_hub_pct"]
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head)
        for r in rows:
            w.writerow(r[:3] + [f"{v:.6f}" for v in r[3:]])
    with open(DATA / "layouts_totals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["layout", "radial", "box4", "mst", "box4_median_pos", "clu_radial", "clu_box4", "clu_mst"])
        for r in range(R):
            w.writerow([r + 1] + [f"{v:.6f}" for v in (rad[r], box4[r], ms[r], box_med[r], rad_c[r], box_c[r], ms_c[r])])
    with open(DATA / "by_box_count.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["n_boxes", "total_mean", "trunk_mean", "device_lines_mean"])
        w.writerow([0, f"{rad.mean():.6f}", "0.000000", f"{rad.mean():.6f}"])
        for k, (res, b) in by_k.items():
            w.writerow([k, f"{res['box_mean']:.6f}", f"{res['trunk_mean']:.6f}", f"{res['device_lines_mean']:.6f}"])

    # 図1：3つの合計
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = ["放射状（箱なし）", "箱4つ（区画の真ん中）", "いちばん短い木"]
    vals = [rad.mean(), box4.mean(), ms.mean()]
    bars = ax.bar(names, vals, color=[GRAY, BLUE, GREEN], width=0.55)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 60, f"{round_half_up(v, 1):,.1f}m", ha="center", fontsize=10)
    ax.set_ylabel("線の合計（m、200通りの平均）"); ax.set_ylim(0, 4600)
    ax.set_title("箱4つで放射状の合計は半分ほどに縮むが、木の形の約3倍が残る")
    save(fig, "a2449_totals.png", SRC)

    # 図2：箱の数と合計
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ks = [0] + list(BOX_SETS)
    tv = [rad.mean()] + [by_k[k][0]["box_mean"] for k in BOX_SETS]
    trv = [0.0] + [by_k[k][0]["trunk_mean"] for k in BOX_SETS]
    ax.plot(ks, tv, "-o", color=BLUE, label="合計（箱への線＋機器からの線）")
    ax.plot(ks, trv, "-s", color=ORANGE, label="うち親の盤から箱への線")
    ax.axhline(ms.mean(), color=GREEN, ls="--", lw=1.2, label=f"いちばん短い木（{round_half_up(ms.mean(), 1):,.1f}m）")
    for k, v in zip(ks, tv):
        ax.annotate(f"{round_half_up(v, 0):,.0f}", (k, v), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xticks(ks); ax.set_xlabel("箱の数（平面を等しく分けた区画の真ん中）"); ax.set_ylabel("線の合計（m、200通りの平均）")
    ax.set_ylim(0, 4400); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("箱を増やすと縮み方はゆるみ、箱への線が増えていく")
    save(fig, "a2449_by_box_count.png", SRC)

    # 図3：置き方1のつなぎ方
    P = uni[0, :n]; tot, tr, dv, to = with_boxes(P, BOX4)
    nodes = np.vstack([HUBA[None], BOX4])
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    for i, p in enumerate(P):
        q = nodes[to[i]]
        ax.plot([q[0], p[0], p[0]], [q[1], q[1], p[1]], color=LIGHT, lw=0.8, zorder=1)
    for b in BOX4:
        ax.plot([HUBA[0], b[0], b[0]], [HUBA[1], HUBA[1], b[1]], color=ORANGE, lw=1.6, zorder=2)
    ax.scatter(P[:, 0], P[:, 1], s=10, color=INK, zorder=3, label="機器")
    ax.scatter(BOX4[:, 0], BOX4[:, 1], s=70, marker="s", color=BLUE, zorder=4, label="箱")
    ax.scatter([HUBA[0]], [HUBA[1]], s=110, marker="*", color=ORANGE, zorder=5, label="親の盤")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
    ax.set_xlabel("x（m）"); ax.set_ylabel("y（m）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    out["main"]["layout1"] = {"radial": float(rad[0]), "box4": tot, "trunk": tr, "device_lines": dv, "mst": float(ms[0]),
                              "devices_to_hub": int((to == 0).sum()), "devices_per_box": [int((to == j).sum()) for j in range(1, 5)]}
    ax.set_title(f"置き方1：箱4つで合計{round_half_up(tot, 1):,.1f}m（放射状{round_half_up(rad[0], 1):,.1f}m）", fontsize=12)
    save(fig, "a2449_layout1_map.png", SRC)

    with open(RES / "a2449_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out["main"][k] for k in ("radial_mean", "box_mean", "mst_mean", "shrink_pct_of_means",
                                                   "gap_closed_pct_of_means", "box_over_mst_of_means")}, ensure_ascii=False))
    print("field all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
