"""2452 1つの箱につなげる数を8までにすると、500か所の機器に要る箱の数は「500÷8」で足りるのか、何個多く要るのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、一様の置き方200通り、
機器は引いた500か所全部。平面を10m×10m の区画60個に分け、機器は自分の区画の箱にだけつなぐ（線が区画をまたがない）。
区画ごとの箱の数＝切り上げ（区画の機器の数÷8）、要る箱＝その合計。「500÷8」＝切り上げて63個。
比べる式：区画をまたいでよいなら63個で足りる（作りどおり）。一様の置き方では、区画の機器の数は
「500回、1/区画の数の割合で当たる回数」の分かれ方になるので、要る箱の平均を式で出して並べる。
この場面は場面の乱数を使わない（場面の種2452は使わない）。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, q_inv, round_half_up, W, H, N_MAX,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2452）"


def zone_counts(P, z):
    nx, ny = int(W // z), int(H // z)
    ix = np.minimum((P[:, 0] // z).astype(int), nx - 1)
    iy = np.minimum((P[:, 1] // z).astype(int), ny - 1)
    return np.bincount(iy * nx + ix, minlength=nx * ny).reshape(ny, nx)


def boxes(cnt, cap):
    return int(np.ceil(cnt / cap).sum())


def formula_mean_boxes(n, nz, cap):
    """一様の置き方での要る箱の平均（式）：区画の数×Σ_k 切り上げ(k/cap)×P(区画に k か所)"""
    p = 1.0 / nz
    e = sum(math.ceil(k / cap) * math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1))
    return nz * e


def summ(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)),
            "min": float(x.min()), "max": float(x.max())}


def run(points, z, cap):
    n = points.shape[1]
    nz = int(W // z) * int(H // z)
    b, empty, partial = [], [], []
    for P in points:
        c = zone_counts(P, z)
        b.append(boxes(c, cap)); empty.append(int((c == 0).sum())); partial.append(int(((c % cap) != 0).sum()))
    b = np.array(b)
    naive = math.ceil(n / cap)
    return {"zone_m": z, "zones": nz, "cap": cap, "devices": n, "naive_boxes": naive,
            "boxes": summ(b), "extra_over_naive_mean": float(b.mean() - naive),
            "extra_pct_over_naive": float((b.mean() / naive - 1) * 100),
            "spare_ports_mean": float(b.mean() * cap - n), "empty_zones_mean": float(np.mean(empty)),
            "partial_boxes_mean": float(np.mean(partial)), "devices_per_zone": n / nz}, b


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = field
    U, C = uni[:, :N_MAX], clu[:, :N_MAX]

    main_res, bu = run(U, 10, 8)
    main_res["formula_mean_boxes"] = formula_mean_boxes(N_MAX, 60, 8)
    main_res["boxes_at_least_naive_plus_1_share"] = float(np.mean(bu > 63))
    res_c, bc = run(C, 10, 8)
    main_res["clustered"] = res_c
    c1 = zone_counts(U[0], 10)
    main_res["layout1"] = {"boxes": boxes(c1, 8), "zone_count_min": int(c1.min()), "zone_count_max": int(c1.max()),
                           "empty_zones": int((c1 == 0).sum())}
    out["main"] = main_res

    rows = []; rob = {}
    for z in (5, 10, 20):
        for cap in (4, 8, 16):
            if z != 10 and cap != 8:
                continue
            for name, pts in (("一様", U), ("塊", C)):
                if z == 10 and cap == 8:
                    res = main_res if name == "一様" else res_c
                else:
                    res = run(pts, z, cap)[0]
                fm = formula_mean_boxes(N_MAX, res["zones"], cap) if name == "一様" else None
                if not (z == 10 and cap == 8):
                    if fm is not None:
                        res["formula_mean_boxes"] = fm
                    rob[f"{name}_区画{z}m_上限{cap}"] = res
                rows.append([name, z, res["zones"], cap, res["naive_boxes"], res["boxes"]["mean"], res["boxes"]["q10"],
                             res["boxes"]["q90"], res["extra_over_naive_mean"], res["extra_pct_over_naive"],
                             "" if fm is None else f"{fm:.6f}", res["empty_zones_mean"], res["partial_boxes_mean"],
                             res["spare_ports_mean"]])
    out["robust"] = rob
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout", "zone_m", "zones", "cap", "naive_boxes", "boxes_mean", "boxes_q10", "boxes_q90",
                    "extra_over_naive", "extra_pct", "formula_boxes_mean", "empty_zones_mean", "partial_boxes_mean",
                    "spare_ports_mean"])
        for r in rows:
            w.writerow(r[:5] + [f"{r[5]:.6f}", f"{r[6]:.0f}", f"{r[7]:.0f}", f"{r[8]:.6f}", f"{r[9]:.6f}", r[10],
                                f"{r[11]:.6f}", f"{r[12]:.6f}", f"{r[13]:.6f}"])
    with open(DATA / "layouts_boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["layout", "uniform_boxes_zone10_cap8", "clustered_boxes_zone10_cap8"])
        for r in range(len(bu)):
            w.writerow([r + 1, int(bu[r]), int(bc[r])])
    with open(DATA / "layout1_zone_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["zone_x0", "zone_y0", "devices", "boxes"])
        for iy in range(c1.shape[0]):
            for ix in range(c1.shape[1]):
                w.writerow([ix * 10, iy * 10, int(c1[iy, ix]), math.ceil(c1[iy, ix] / 8)])

    # 図1：置き方ごとの要る箱
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    lo = min(bu.min(), bc.min()) - 0.5; hi = max(bu.max(), bc.max()) + 1.5
    bins = np.arange(lo, hi, 1)
    ax.hist(bu, bins=bins, color=BLUE, alpha=0.8, label="一様の置き方")
    ax.hist(bc, bins=bins, color=ORANGE, alpha=0.6, label="塊の置き方")
    ax.axvline(63, color=INK, ls="--", lw=1.1)
    ax.text(63.4, ax.get_ylim()[1] * 0.95, "500÷8 の切り上げ\n63個", fontsize=9, va="top")
    ax.set_xlim(60, hi + 1)
    ax.set_xlabel("要る箱の数（区画10m、1つの箱に8か所まで、置き方ごと）"); ax.set_ylabel("置き方の数")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(f"区画をまたがないと、一様の置き方で平均{round_half_up(main_res['boxes']['mean'], 3):.3f}個要る")
    save(fig, "a2452_boxes_hist.png", SRC)

    # 図2：区画の大きさと要る箱
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    zs = [5, 10, 20]
    uv = [main_res["boxes"]["mean"] if z == 10 else rob[f"一様_区画{z}m_上限8"]["boxes"]["mean"] for z in zs]
    cv = [res_c["boxes"]["mean"] if z == 10 else rob[f"塊_区画{z}m_上限8"]["boxes"]["mean"] for z in zs]
    x = np.arange(3); wd = 0.38
    b1 = ax.bar(x - wd / 2, uv, wd, color=BLUE, label="一様の置き方")
    b2 = ax.bar(x + wd / 2, cv, wd, color=ORANGE, label="塊の置き方")
    for bb, v in list(zip(b1, uv)) + list(zip(b2, cv)):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 3, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=9)
    ax.axhline(63, color=INK, ls="--", lw=1.1, label="500÷8 の切り上げ（63個）")
    ax.set_xticks(x); ax.set_xticklabels(["区画5m（240区画）", "区画10m（60区画）", "区画20m（15区画）"])
    ax.set_ylabel("要る箱の数（200通りの平均）"); ax.set_ylim(0, 240)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("区画が小さいほど、半端の箱が増える")
    save(fig, "a2452_by_zone_size.png", SRC)

    # 図3：置き方1の区画ごとの機器の数
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    im = ax.imshow(c1, origin="lower", extent=[0, W, 0, H], cmap="Blues", vmin=0, vmax=max(16, c1.max()))
    for iy in range(c1.shape[0]):
        for ix in range(c1.shape[1]):
            v = int(c1[iy, ix]); bx = math.ceil(v / 8)
            ax.text(ix * 10 + 5, iy * 10 + 5, f"{v}\n箱{bx}", ha="center", va="center", fontsize=8,
                    color="white" if v > 11 else INK)
    ax.set_xticks(np.arange(0, 101, 10)); ax.set_yticks(np.arange(0, 61, 10))
    ax.set_xlabel("x（m）"); ax.set_ylabel("y（m）")
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("区画の機器の数")
    ax.set_title(f"置き方1：区画ごとに切り上げると箱は{main_res['layout1']['boxes']}個（上の数＝機器、下＝箱）", fontsize=11.5)
    save(fig, "a2452_layout1_zones.png", SRC)

    with open(RES / "a2452_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({"boxes": main_res["boxes"], "extra": main_res["extra_over_naive_mean"],
                      "formula": main_res["formula_mean_boxes"], "clu": res_c["boxes"]["mean"],
                      "layout1": main_res["layout1"]}, ensure_ascii=False))
    for r in rows:
        print(r)
    print("field all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
