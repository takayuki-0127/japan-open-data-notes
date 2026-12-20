"""2456 同じ道筋の線を2本まで1つの溝にまとめて通せるとき、溝の長さの合計は線の合計より何%短いのか？（配線の長さ）

企画138の共通の場（場の種2445）：一様の置き方200通りの先頭100か所、放射状（親の盤から機器へ1本ずつ）。
線の道筋は「親の盤から横の通路（y=30）を機器の x まで進み、そこで曲がって縦に機器まで」と決める。
同じ所を通る線が k 本の区間には、溝が 切り上げ(k÷上限) 本要る。溝の長さの合計＝Σ 区間の長さ×切り上げ(k÷上限)。
縦の部分は機器ごとに x が違うので重ならない（1本＝溝1本）。この場面は場面の乱数を使わない（場面の種2456は使わない）。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, radial, field_check, FIELD_EXPECTED, q_inv,
                    HUB, W, H, N_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2456
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の会場・工場の平面 100m×60m、企画138の共通の場（場の種2445）"
HUBA = np.asarray(HUB)
CAPS = (1, 2, 3, 4)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def trunk_segments(P, first="h"):
    """幹（先に進む向きの通路）の区間：片側ずつ、親の盤から近い順に (始まり, 終わり, 通る線の本数, 向き)"""
    a = 0 if first == "h" else 1
    segs = []
    for sgn in (1, -1):
        x = np.sort((P[:, a] - HUBA[a]) * sgn); x = x[x > 0]
        if len(x) == 0:
            continue
        start = np.r_[0, x[:-1]]
        k = len(x) - np.arange(len(x))
        for s0, s1, kk in zip(start, x, k):
            segs.append((float(s0), float(s1), int(kk), sgn))
    return segs


def trench(P, cap, first="h"):
    """返り値：線の合計、溝の合計、幹の線の合計、幹の溝の合計、曲がった後の部分（線＝溝）"""
    a = 0 if first == "h" else 1
    segs = trunk_segments(P, first)
    tl = sum((s1 - s0) * k for s0, s1, k, _ in segs)
    tt = sum((s1 - s0) * math.ceil(k / cap) for s0, s1, k, _ in segs)
    other = float(np.abs(P[:, 1 - a] - HUBA[1 - a]).sum())
    return tl + other, tt + other, tl, tt, other


def run(layouts, cap, first):
    v = np.array([trench(layouts[r, :N_DEF], cap, first) for r in range(len(layouts))])
    line, tr, tl, tt, other = v.T
    pct = 100 * (1 - tr / line)
    return {"cap": cap, "first": first, "line_mean_m": float(line.mean()), "trench_mean_m": float(tr.mean()),
            "shorter_pct_of_means": float(100 * (1 - tr.mean() / line.mean())), "shorter_pct_per_layout": summ(pct),
            "trunk_line_mean_m": float(tl.mean()), "trunk_trench_mean_m": float(tt.mean()), "branch_mean_m": float(other.mean()),
            "trunk_share_of_line_pct": float(100 * tl.mean() / line.mean()),
            "no_rounding_bound_pct": float(100 * (1 - 1 / cap) * tl.mean() / line.mean()),
            "_line": line, "_tr": tr}


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    t0 = time.time()
    uni, clu, lab = make_field()
    fc = field_check((uni, clu, lab))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}}

    rad = np.array([radial(uni[r, :N_DEF]) for r in range(len(uni))])
    res = {}
    for kind, L in (("uniform", uni), ("cluster", clu)):
        for first in ("h", "v"):
            for cap in CAPS:
                res[f"{kind}_{first}_cap{cap}"] = run(L, cap, first)
    m = res["uniform_h_cap2"]
    out["main"] = strip(m)
    out["main"]["radial_mean_m"] = float(rad.mean())
    out["main"]["line_equals_radial_maxabs_m"] = float(np.max(np.abs(m["_line"] - rad)))
    out["main"]["cap1_equals_line_maxabs_m"] = float(np.max(np.abs(res["uniform_h_cap1"]["_tr"] - res["uniform_h_cap1"]["_line"])))
    out["main"]["share_layouts_shorter"] = float(np.mean(m["_tr"] < m["_line"]))
    # 式の目安：一様なら |x−50| の平均は25m、|y−30| の平均は15m（100か所で幹2,500m・曲がった後1,500m）
    out["main"]["formula"] = {"trunk_line_expect_m": 100 * 25.0, "branch_expect_m": 100 * 15.0,
                              "trunk_share_expect_pct": 100 * 2500 / 4000,
                              "no_rounding_bound_expect_pct": {str(c): 100 * (1 - 1 / c) * 2500 / 4000 for c in CAPS},
                              "vfirst_no_rounding_bound_expect_pct": {str(c): 100 * (1 - 1 / c) * 1500 / 4000 for c in CAPS}}
    out["all"] = {k: strip(v) for k, v in res.items()}

    with open(RES / "by_cap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout_kind", "first", "cap", "line_mean_m", "trench_mean_m", "shorter_pct_of_means", "shorter_pct_per_layout_mean",
                    "shorter_pct_q10", "shorter_pct_q90", "trunk_line_mean_m", "trunk_trench_mean_m", "branch_mean_m",
                    "trunk_share_of_line_pct", "no_rounding_bound_pct"])
        for k, v in res.items():
            kind = k.split("_")[0]
            w.writerow([kind, v["first"], v["cap"], f"{v['line_mean_m']:.6f}", f"{v['trench_mean_m']:.6f}",
                        f"{v['shorter_pct_of_means']:.6f}", f"{v['shorter_pct_per_layout']['mean']:.6f}",
                        f"{v['shorter_pct_per_layout']['q10']:.6f}", f"{v['shorter_pct_per_layout']['q90']:.6f}",
                        f"{v['trunk_line_mean_m']:.6f}", f"{v['trunk_trench_mean_m']:.6f}", f"{v['branch_mean_m']:.6f}",
                        f"{v['trunk_share_of_line_pct']:.6f}", f"{v['no_rounding_bound_pct']:.6f}"])
    with open(DATA / "layouts_cap2_hfirst.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout", "line_m", "trench_m", "shorter_pct"])
        for r, (a, b) in enumerate(zip(m["_line"], m["_tr"]), 1):
            w.writerow([r, f"{a:.6f}", f"{b:.6f}", f"{100 * (1 - b / a):.6f}"])

    # 図1：置き方1の道筋と溝の本数
    P = uni[0, :N_DEF]
    segs = trunk_segments(P, "h")
    l1, t1, *_ = trench(P, 2, "h")
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    for p in P:
        ax.plot([p[0], p[0]], [HUB[1], p[1]], color=LIGHT, lw=1.0, zorder=1)
    for s0, s1, k, sgn in segs:
        x0, x1 = HUB[0] + sgn * s0, HUB[0] + sgn * s1
        ax.plot([x0, x1], [HUB[1], HUB[1]], color=ORANGE, lw=0.6 + 0.22 * math.ceil(k / 2), solid_capstyle="butt", zorder=2)
    ax.scatter(P[:, 0], P[:, 1], s=10, color=INK, zorder=3)
    ax.scatter([HUB[0]], [HUB[1]], s=80, marker="s", color=INK, zorder=4)
    kl = max(s[2] for s in segs if s[3] == -1); kr = max(s[2] for s in segs if s[3] == 1)
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
    ax.set_xlabel("横 x（m）"); ax.set_ylabel("縦 y（m）")
    ax.set_title(f"置き方1：横の通路（y=30、橙。太さ＝溝の本数）を進んでから縦へ（薄い線）\n親の盤の左へ{kl}本（溝{math.ceil(kl / 2)}本）・右へ{kr}本（溝{math.ceil(kr / 2)}本）。線の合計 {l1:.1f}m、2本まで1つの溝なら溝の合計 {t1:.1f}m",
                 fontsize=11)
    save(fig, f"a{NO}_route_example.png", SRC)

    # 図2：置き方1の横の通路に沿った線の本数と溝の本数
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for sgn in (1, -1):
        ss = [s for s in segs if s[3] == sgn]
        xs = []; ks = []; ts = []
        for s0, s1, k, _ in ss:
            xs += [HUB[0] + sgn * s0, HUB[0] + sgn * s1]; ks += [k, k]; ts += [math.ceil(k / 2)] * 2
        ax.plot(xs, ks, color=GRAY, lw=1.6, label="通る線の本数" if sgn == 1 else None)
        ax.plot(xs, ts, color=ORANGE, lw=1.8, label="要る溝の本数（2本まで1つの溝）" if sgn == 1 else None)
    ax.axvline(HUB[0], color=INK, lw=0.8, ls=":")
    ax.text(HUB[0], ax.get_ylim()[1] * 0.98, " 親の盤", va="top", fontsize=9)
    ax.set_xlim(0, W); ax.set_ylim(0, None)
    ax.set_xlabel("横の通路（y=30）上の位置 x（m）"); ax.set_ylabel("本数")
    ax.set_title("置き方1：横の通路の各所を通る線の本数と、要る溝の本数", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_trunk_profile.png", SRC)

    # 図3：上限・先に進む向き・置き方ごとの短くなる割合
    fig, ax = plt.subplots(figsize=(9, 4.6))
    groups = [("uniform", "h", "一様・横が先（主）"), ("uniform", "v", "一様・縦が先"), ("cluster", "h", "塊・横が先"), ("cluster", "v", "塊・縦が先")]
    caps = (2, 3, 4); wd = 0.2; x = np.arange(len(groups))
    cols = {2: ORANGE, 3: BLUE, 4: GREEN}
    for i, cap in enumerate(caps):
        vals = [res[f"{g[0]}_{g[1]}_cap{cap}"]["shorter_pct_of_means"] for g in groups]
        ax.bar(x + (i - 1) * wd, vals, wd, color=cols[cap], label=f"1つの溝に{cap}本まで")
        for xi, v in zip(x + (i - 1) * wd, vals):
            ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylabel("溝の合計が線の合計より短い割合（%）")
    ax.set_ylim(0, 60)
    ax.set_title("1つの溝に通せる本数・道筋・置き方を変えたとき", fontsize=12)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    save(fig, f"a{NO}_shorter_by_cap.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
