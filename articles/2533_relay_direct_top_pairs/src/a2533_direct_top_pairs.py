"""2533 量の多い組だけを直接送り残りを中継に回すとき、直接にする組を上位何%にすると、便の数は何%減り、届くまでの時間の延びは何時間に収まるのか？（中継の拠点）

企画145の共通の場（場の種2529）。組を90日の1日平均（実際の荷の数）の多い順に並べ、上位 x% の組を直接、
残りを中継の拠点1か所に回す（決まった時刻の便・要るだけの台数・積みかえ4時間）。
便の数の減りは全部直接に対して、延びは届くまでの時間の中央値の差（全部直接に対して）。
場面の乱数は使わない（場の作り直しは make_field(seed=2533×100＋k)）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, pair_mean, field_check, q_inv, round_half_up, FIELD_EXPECTED, CAP,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2533
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画145の共通の場（架空の地域、乱数 seed 2529）"
MAIN_X = [0, 5, 10, 20, 30, 50, 100]
R = round_half_up


def sub(F, m):
    """荷の一部（m が真の荷）だけを持つ場（便の数を直接・中継に分けて数えるため）"""
    G = dict(F)
    for k in ("day", "pair", "o", "d", "t"):
        G[k] = F[k][m]
    return G


def mask_top(F, x):
    pm = pair_mean(F)
    npair = pm.size
    rank = np.argsort(-pm, kind="stable")
    m = np.zeros(npair, bool)
    m[rank[: int(round(npair * x / 100))]] = True
    return m


def one(F, x, base, split=False):
    m = mask_top(F, x)
    r = simulate(F, "relay", direct_mask=m)
    days = F["days"]
    med = q_inv(r["lead"], 0.5); med0 = q_inv(base["lead"], 0.5)
    out = {
        "top_pct": x, "direct_pairs": int(m.sum()), "direct_item_pct": R(100 * m[F["pair"]].mean(), 2),
        "trips_per_day": R(r["trips"] / days, 3), "trips_cut_pct": R(100 * (1 - r["trips"] / base["trips"]), 2),
        "median_h": R(med, 3), "median_ext_h": R(med - med0, 3),
        "mean_h": R(np.nanmean(r["lead"]), 3), "mean_ext_h": R(np.nanmean(r["lead"]) - np.nanmean(base["lead"]), 3),
        "load_pct": R(100 * r["load"], 2),
        "q90_h": R(q_inv(r["lead"], 0.9), 3),
    }
    if split:
        isd = m[F["pair"]]
        td = simulate(sub(F, isd), "direct")["trips"] if isd.any() else 0
        tr = simulate(sub(F, ~isd), "relay")["trips"] if (~isd).any() else 0
        out["direct_trips_per_day"] = R(td / days, 3)
        out["relay_trips_per_day"] = R(tr / days, 3)
        out["split_sum_equals_total"] = bool(td + tr == r["trips"])
    return out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    A = simulate(F, "direct")
    days = F["days"]
    out["all_direct"] = {"trips_per_day": R(A["trips"] / days, 3), "median_h": R(q_inv(A["lead"], 0.5), 3),
                         "mean_h": R(np.nanmean(A["lead"]), 3), "load_pct": R(100 * A["load"], 2)}

    # 主な表
    main_rows = [one(F, x, A, split=True) for x in MAIN_X]
    out["main"] = main_rows
    with open(RES / "main_top_pct.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys())); w.writeheader(); w.writerows(main_rows)

    # 1%刻み
    curve = [one(F, x, A) for x in range(0, 101)]
    with open(DATA / "curve_1pct.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0].keys())); w.writeheader(); w.writerows(curve)
    relay_all = curve[0]
    better = [c["top_pct"] for c in curve if c["trips_per_day"] < relay_all["trips_per_day"]]
    best = min(curve, key=lambda c: c["trips_per_day"])
    within = lambda h: min([c["top_pct"] for c in curve if c["median_ext_h"] <= h])
    out["curve"] = {
        "fewest_trips_top_pct": best["top_pct"], "fewest_trips_per_day": best["trips_per_day"],
        "fewest_trips_cut_pct": best["trips_cut_pct"], "fewest_trips_median_ext_h": best["median_ext_h"],
        "fewer_trips_than_all_relay_top_pct": better,
        "min_top_pct_median_ext_le_6h": within(6), "min_top_pct_median_ext_le_4h": within(4),
        "min_top_pct_median_ext_le_2h": within(2), "min_top_pct_median_ext_le_1h": within(1),
    }
    out["curve"]["median_ext_nonincreasing"] = all(curve[i + 1]["median_ext_h"] <= curve[i]["median_ext_h"] for i in range(100))
    worse = [c for c in curve if c["trips_cut_pct"] < 0]
    out["curve"]["more_trips_than_all_direct_top_pct"] = [c["top_pct"] for c in worse]
    w0 = min(worse, key=lambda c: c["trips_cut_pct"]) if worse else None
    out["curve"]["most_more_trips_top_pct"] = w0["top_pct"] if w0 else None
    out["curve"]["most_more_trips_pct"] = R(-w0["trips_cut_pct"], 2) if w0 else None
    out["curve"]["most_more_trips_per_day"] = w0["trips_per_day"] if w0 else None
    for h in (6, 4, 2, 1):
        x = out["curve"][f"min_top_pct_median_ext_le_{h}h"]
        out["curve"][f"cut_pct_at_ext_le_{h}h"] = curve[x]["trips_cut_pct"]
        out["curve"][f"median_ext_at_ext_le_{h}h"] = curve[x]["median_ext_h"]

    # 場の作り直し
    rob = []
    for k in range(1, 6):
        G = make_field(seed=NO * 100 + k)
        a = simulate(G, "direct")
        for x in (0, 5, 20, 50):
            r = one(G, x, a)
            rob.append({"seed": NO * 100 + k, **r})
    out["robust_reseed"] = rob
    with open(RES / "robust_reseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob[0].keys())); w.writeheader(); w.writerows(rob)
    out["robust_reseed_range"] = {}
    for x in (0, 5, 20, 50):
        rs = [r for r in rob if r["top_pct"] == x]
        out["robust_reseed_range"][str(x)] = {
            "trips_cut_pct": [min(r["trips_cut_pct"] for r in rs), max(r["trips_cut_pct"] for r in rs)],
            "median_ext_h": [min(r["median_ext_h"] for r in rs), max(r["median_ext_h"] for r in rs)]}
    out["robust_reseed_top5_fewer_than_top0"] = [
        next(r for r in rob if r["seed"] == s and r["top_pct"] == 5)["trips_per_day"]
        < next(r for r in rob if r["seed"] == s and r["top_pct"] == 0)["trips_per_day"]
        for s in range(NO * 100 + 1, NO * 100 + 6)]

    # 図1：便の減りと延び（1%刻み）
    xs = np.array([c["top_pct"] for c in curve])
    cut = np.array([c["trips_cut_pct"] for c in curve]); ext = np.array([c["median_ext_h"] for c in curve])
    fig, ax = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True)
    ax[0].plot(xs, cut, color=BLUE, lw=1.8)
    ax[0].set_ylabel("便の数の減り（%）")
    ax[0].set_ylim(-5, 75)
    ax[0].axhline(0, color=GRAY, lw=0.8)
    ax[1].step(xs, ext, where="post", color=ORANGE, lw=1.8)
    ax[1].set_ylabel("中央値の延び（時間）")
    ax[1].set_ylim(0, 9.5)
    ax[1].set_xlabel("直接にする組（1日平均の多い順の上位 %）")
    for r in main_rows:
        if r["top_pct"] in (5, 20):
            ax[0].plot(r["top_pct"], r["trips_cut_pct"], "o", color=INK, ms=5)
            ax[0].annotate(f"上位{r['top_pct']}%：{r['trips_cut_pct']:.2f}%", (r["top_pct"], r["trips_cut_pct"]),
                           xytext=(8, 6), textcoords="offset points", fontsize=9)
            ax[1].plot(r["top_pct"], r["median_ext_h"], "o", color=INK, ms=5)
            ax[1].annotate(f"上位{r['top_pct']}%：{r['median_ext_h']:.3f}時間", (r["top_pct"], r["median_ext_h"]),
                           xytext=(8, 6), textcoords="offset points", fontsize=9)
    ax[0].set_title("上位 x% の組を直接、残りを中継にしたときの便の減り（全部直接に対して）\nと届くまでの時間の中央値の延び（全部直接に対して）", fontsize=11.5)
    for a in ax:
        a.grid(alpha=0.3)
    save(fig, f"a{NO}_cut_and_ext_curve.png", SRC)

    # 図2：1日の便の数の内わけ（主な表）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    lab = [f"{r['top_pct']}%" for r in main_rows]
    dv = [r["direct_trips_per_day"] for r in main_rows]; rv = [r["relay_trips_per_day"] for r in main_rows]
    xi = np.arange(len(lab))
    ax.bar(xi, dv, color=ORANGE, label="直接の便")
    ax.bar(xi, rv, bottom=dv, color=BLUE, label="中継の便（出す所→拠点、拠点→届け先）")
    for i, r in enumerate(main_rows):
        ax.text(i, r["trips_per_day"] + 4, f"{r['trips_per_day']:.1f}", ha="center", fontsize=9)
    ax.set_xticks(xi); ax.set_xticklabels(lab)
    ax.set_xlabel("直接にする組（1日平均の多い順の上位 %）")
    ax.set_ylabel("1日の便の数")
    ax.set_ylim(0, 380)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1日の便の数の内わけ")
    save(fig, f"a{NO}_trips_split.png", SRC)

    # 図3：場の作り直し
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    cols = {0: GRAY, 5: ORANGE, 20: BLUE, 50: GREEN}
    for x in (0, 5, 20, 50):
        rs = [r for r in rob if r["top_pct"] == x]
        ax.scatter([r["median_ext_h"] for r in rs], [r["trips_cut_pct"] for r in rs], color=cols[x], s=28,
                   label=f"上位{x}%（作り直した5通り）")
        m = next(r for r in main_rows if r["top_pct"] == x)
        ax.scatter([m["median_ext_h"]], [m["trips_cut_pct"]], color=cols[x], marker="*", s=150, edgecolor=INK, lw=0.6)
    ax.set_xlabel("届くまでの時間の中央値の延び（時間）")
    ax.set_ylabel("便の数の減り（%）")
    ax.set_xlim(0, 10); ax.set_ylim(0, 75)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("場を作り直しても形は同じか（★は共通の場）")
    save(fig, f"a{NO}_reseed.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", got == FIELD_EXPECTED, "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
