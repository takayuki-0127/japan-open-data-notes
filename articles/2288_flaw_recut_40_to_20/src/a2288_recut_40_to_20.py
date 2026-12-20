"""2288 欠点のある40cm角の部品を20cm角4つに切り直して使うと、使える面積の割合は何%戻るのか？（板の欠点）

共通の場（場の種2277）の板10,000枚。40cm のマス目（長さ0〜2000mm に5個、幅 y＝100〜900mm に2個）の中で、
欠点のある部品を2×2の20cm に切り直す（20cm の共通のマス目とは幅で100mm ずれるので、40cm の中で切る）。
戻る割合＝切り直した20cm のうち欠点のない面積 ÷ 欠点のある40cm の面積。
使える面積の割合＝（40cm の良品の面積＋戻った面積）÷ 40cm のマス目の面積。
確かめ：かたまりの場、50cm を25cm 4つに切り直す場合。場面の乱数は使わない（場面の種2288は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, grid, field_check, FIELD_EXPECTED, PLATES, PLATE_AREA, L_MM, W_MM,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2288）。共通の場の板10,000枚（乱数 seed 2277）"


def sub_counts(f, a_cm):
    """大きい部品（a cm）ごとの、2×2に切った小さい部品の欠点の数（plates × 部品 × 4）"""
    nx, ny, ox, oy, a = grid(a_cm)
    i = np.floor((f["x"] - ox) / a).astype(np.int64)
    j = np.floor((f["y"] - oy) / a).astype(np.int64)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    si = np.floor((f["x"] - ox - i * a) / (a / 2)).astype(np.int64)
    sj = np.floor((f["y"] - oy - j * a) / (a / 2)).astype(np.int64)
    idx = (f["plate"][ok] * (nx * ny) + (i * ny + j)[ok]) * 4 + (si * 2 + sj)[ok]
    cnt = np.bincount(idx, minlength=PLATES * nx * ny * 4)
    return cnt.reshape(PLATES, nx * ny, 4)


def formula(lam, a_cm):
    k_big = (a_cm * 10.0) ** 2 / PLATE_AREA
    mu = lam * k_big / 4
    p_big = np.exp(-lam * k_big)
    rec = (np.exp(-mu) - p_big) / (1 - p_big)
    # 欠点のある大きい部品の中で、欠点のない小さい部品が j 個（0〜3）の割合
    from math import comb
    dist = [comb(4, j) * np.exp(-j * mu) * (1 - np.exp(-mu)) ** (4 - j) / (1 - p_big) for j in range(4)]
    return float(rec), float(p_big), float(np.exp(-mu)), [float(v) for v in dist]


def measure(f, a_cm):
    sub = sub_counts(f, a_cm)
    big_bad = sub.sum(axis=2) > 0
    sub_good = (sub == 0).sum(axis=2)
    n_bad = int(big_bad.sum())
    rec = float(sub_good[big_bad].sum() / (4 * n_bad))
    good_big = float(1 - big_bad.mean())
    dist = np.bincount(sub_good[big_bad], minlength=4)[:4] / n_bad
    nx, ny, ox, oy, a = grid(a_cm)
    return {"part_cm": a_cm, "sub_cm": a_cm / 2, "parts_per_plate": nx * ny,
            "grid_area_share_of_plate_pct": 100 * nx * ny * a * a / PLATE_AREA,
            "good_big_pct": 100 * good_big, "bad_big_parts": n_bad,
            "recovered_of_bad_area_pct": 100 * rec,
            "usable_after_pct": 100 * (good_big + (1 - good_big) * rec),
            "gain_pts": 100 * (1 - good_big) * rec,
            "sub_good_pct_all": float(100 * (sub == 0).mean()),
            "dist_good_subs_in_bad_pct": [float(100 * v) for v in dist]}, sub


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    R, C = F["rand"], F["clus"]
    rows, subs = [], {}
    for nm, f in (("rand", R), ("clus", C)):
        for a_cm in (40, 50):
            r, sub = measure(f, a_cm)
            rec_f, pbig_f, psub_f, dist_f = formula(4.0, a_cm)
            r.update({"field": nm, "formula_recovered_pct": 100 * rec_f, "formula_good_big_pct": 100 * pbig_f,
                      "formula_usable_after_pct": 100 * (pbig_f + (1 - pbig_f) * rec_f), "formula_sub_good_pct": 100 * psub_f,
                      "formula_dist_pct": [100 * v for v in dist_f]})
            rows.append(r)
            subs[(nm, a_cm)] = sub
    out["main"] = rows[0]
    out["checks"] = rows[1:]
    out["note"] = {"formula": "でたらめに散らばるときの式（1枚平均4個）。戻る割合＝(exp(−μ)−exp(−4μ))÷(1−exp(−4μ))、μ＝4×小さい部品の面積÷2m²",
                   "sub_good_pct_all": "大きい部品のマス目の中の小さい部品（良品の大きい部品の中も含む）のうち、欠点のない割合"}

    # ---- 書き出し ----
    with open(RES / "a2288_main.json", "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    keys = ["field", "part_cm", "sub_cm", "good_big_pct", "recovered_of_bad_area_pct", "usable_after_pct", "gain_pts",
            "sub_good_pct_all", "formula_good_big_pct", "formula_recovered_pct", "formula_usable_after_pct", "bad_big_parts"]
    with open(RES / "recut_summary.csv", "w", encoding="utf-8") as fo:
        fo.write(",".join(keys) + ",dist_good_subs_0_pct,dist_1,dist_2,dist_3,formula_dist_0_pct,formula_dist_1,formula_dist_2,formula_dist_3\n")
        for r in rows:
            fo.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + ","
                     + ",".join(f"{v:.6f}" for v in r["dist_good_subs_in_bad_pct"]) + ","
                     + ",".join(f"{v:.6f}" for v in r["formula_dist_pct"]) + "\n")
    with open(DATA / "good_subs_in_bad_40cm.csv", "w", encoding="utf-8") as fo:
        fo.write("good_20cm_in_bad_40cm,rand_pct,clus_pct,formula_rand_pct\n")
        rr = [r for r in rows if r["part_cm"] == 40]
        for j in range(4):
            fo.write(f"{j},{rr[0]['dist_good_subs_in_bad_pct'][j]:.4f},{rr[1]['dist_good_subs_in_bad_pct'][j]:.4f},"
                     f"{rr[0]['formula_dist_pct'][j]:.4f}\n")

    r40 = {r["field"]: r for r in rows if r["part_cm"] == 40}
    # ---- 図1：使える面積の割合（切り直す前・後） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    labs = ["でたらめ", "かたまり"]
    xs = np.arange(2)
    before = [r40["rand"]["good_big_pct"], r40["clus"]["good_big_pct"]]
    after = [r40["rand"]["usable_after_pct"], r40["clus"]["usable_after_pct"]]
    ax.bar(xs - 0.18, before, width=0.36, color=GRAY, label="40cm 角の良品だけ")
    ax.bar(xs + 0.18, after, width=0.36, color=BLUE, label="欠点のある40cm を20cm 4つに切り直したあと")
    for x, v in zip(xs, before):
        ax.text(x - 0.18, v + 1, f"{v:.3f}%", ha="center", fontsize=9)
    for x, v, r in zip(xs, after, (r40["rand"], r40["clus"])):
        ax.text(x + 0.18, v + 1, f"{v:.3f}%", ha="center", fontsize=9)
        ax.text(x + 0.18, v - 8, f"欠点のある面積の\n{r['recovered_of_bad_area_pct']:.3f}%が戻る", ha="center", fontsize=8.5, color="white")
    ax.set_xticks(xs); ax.set_xticklabels(labs)
    ax.set_ylim(0, 112); ax.set_ylabel("40cm のマス目の面積に対する使える面積の割合（%）", fontsize=9.5)
    ax.set_title("欠点のある40cm 角を20cm 角4つに切り直す", fontsize=12)
    ax.legend(fontsize=9, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    save(fig, "a2288_usable_area.png", SRC + "。40cm のマス目は幅100〜900mm")

    # ---- 図2：欠点のある40cm の中の、欠点のない20cm の個数 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.3))
    js = np.arange(4)
    w = 0.27
    ax.bar(js - w, r40["rand"]["dist_good_subs_in_bad_pct"], width=w, color=BLUE, label="でたらめ（数えた値）")
    ax.bar(js, r40["rand"]["formula_dist_pct"], width=w, color=LIGHT, label="でたらめの式")
    ax.bar(js + w, r40["clus"]["dist_good_subs_in_bad_pct"], width=w, color=ORANGE, label="かたまり（数えた値）")
    for j in js:
        ax.text(j - w, r40["rand"]["dist_good_subs_in_bad_pct"][j] + 1, f"{r40['rand']['dist_good_subs_in_bad_pct'][j]:.1f}", ha="center", fontsize=8)
        ax.text(j + w, r40["clus"]["dist_good_subs_in_bad_pct"][j] + 1, f"{r40['clus']['dist_good_subs_in_bad_pct'][j]:.1f}", ha="center", fontsize=8)
    ax.set_xticks(js); ax.set_xticklabels([f"{j}個" for j in js])
    ax.set_xlabel("欠点のある40cm 角1個の中の、欠点のない20cm 角の数")
    ax.set_ylabel("欠点のある40cm 角に占める割合（%）")
    ax.set_ylim(0, max(max(r40["rand"]["dist_good_subs_in_bad_pct"]), max(r40["clus"]["dist_good_subs_in_bad_pct"])) * 1.2)
    ax.set_title("欠点のある40cm 角1個を4つに分けたとき、欠点のない20cm 角の数", fontsize=11.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, "a2288_good_subs_dist.png", SRC)

    # ---- 図3：板1枚の例（でたらめの場の2枚目） ----
    p = 1
    sub = subs[("rand", 40)][p]
    nx, ny, ox, oy, a = grid(40)
    fig, ax = plt.subplots(figsize=(9.5, 4.9))
    ax.add_patch(Rectangle((0, 0), L_MM, W_MM, fc="#f4f4f2", ec=INK, lw=1))
    for k in range(nx * ny):
        i, j = divmod(k, ny)
        x0, y0 = ox + i * a, oy + j * a
        if sub[k].sum() == 0:
            ax.add_patch(Rectangle((x0, y0), a, a, fc=LIGHT, ec=INK, lw=1.2))
        else:
            for s in range(4):
                si, sj = divmod(s, 2)
                ax.add_patch(Rectangle((x0 + si * a / 2, y0 + sj * a / 2), a / 2, a / 2,
                                       fc=GREEN if sub[k][s] == 0 else ORANGE, ec="white", lw=1.2, alpha=0.85))
            ax.add_patch(Rectangle((x0, y0), a, a, fc="none", ec=INK, lw=1.2))
    m = R["plate"] == p
    ax.plot(R["x"][m], R["y"][m], "o", color=INK, ms=5)
    ax.set_xlim(-20, L_MM + 20); ax.set_ylim(-20, W_MM + 20); ax.set_aspect("equal")
    ax.set_xlabel("長さの向き（mm）"); ax.set_ylabel("幅の向き（mm）")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Patch(fc=LIGHT, ec=INK, label="欠点のない40cm 角"), Patch(fc=GREEN, alpha=0.85, label="切り直して使える20cm 角"),
          Patch(fc=ORANGE, alpha=0.85, label="欠点のある20cm 角"), Line2D([], [], marker="o", ls="", color=INK, label="欠点（点）")]
    ax.legend(handles=hs, fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    ax.set_title(f"板1枚の例（でたらめの場の{p + 1}枚目、欠点{int(R['n'][p])}個）", fontsize=12)
    save(fig, "a2288_plate_example.png", SRC + "。上下100mm の帯は40cm のマス目の余り", y=-0.06)
    with open(DATA / "plate_example_defects.csv", "w", encoding="utf-8") as fo:
        fo.write("plate,x_mm,y_mm\n")
        for x, y in zip(R["x"][m], R["y"][m]):
            fo.write(f"{p + 1},{x:.3f},{y:.3f}\n")
    print(json.dumps(rows[0], ensure_ascii=False))
    print(json.dumps(rows[2], ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
