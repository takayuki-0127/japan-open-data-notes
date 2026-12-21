"""2588 箱庭を2倍に広げて初めの数も2倍にすると、1,000日のうちにいなくなる割合は何%下がるのか？（箱庭の生き物）

企画149の共通の場（場の種2577）から、箱庭の広さを2、初めを食べられる側200匹・食べる側20匹にする（1匹ずつは種2588）。
草の上限・隠れる場所の数は広さに比例し、食べられる確率は「食べる側の数÷広さ」で決まる。
いなくなる割合（1,000日目までに0になった回の割合）を共通の場（種2577）と比べる。
比べる式：式の1本は、広さと初めの数を2倍にするとどの日の数もちょうど2倍（作りどおり）。
確かめ：広さ0.5（初め50・5）・4（初め400・40）、種2588で広さ1も流して同じ種で比べる、種を変える（258801〜258805）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (simulate, gone_day, field_check, q_inv, FIELD_EXPECTED, N0, P0, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2588
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画149の共通の場（架空の箱庭のゲーム、乱数 seed 2577・{NO}）"


def gone_stats(s, area):
    N, P = s["N"], s["P"]
    gN, gP = gone_day(N), gone_day(P)
    minP = P[201:].min(axis=0)          # 201〜1,000日目（初めの数に近い最初の日々を除く）
    minN = N[201:].min(axis=0)
    return {"area": area, "gone_N_pct": float(100 * (gN >= 0).mean()), "gone_P_pct": float(100 * (gP >= 0).mean()),
            "gone_both_pct": float(100 * ((gN >= 0) & (gP >= 0)).mean()),
            "gone_N_d200_pct": float(100 * ((gN >= 0) & (gN <= 200)).mean()),
            "gone_N_d500_pct": float(100 * ((gN >= 0) & (gN <= 500)).mean()),
            "gone_P_mean_day": float(gP[gP >= 0].mean()) if (gP >= 0).any() else float("nan"),
            "gone_N_mean_day": float(gN[gN >= 0].mean()) if (gN >= 0).any() else float("nan"),
            "first_gone_N_is_first_pct": float(100 * np.mean(((gN >= 0) & ((gP < 0) | (gN < gP)))[(gN >= 0) | (gP >= 0)])) if ((gN >= 0) | (gP >= 0)).any() else float("nan"),
            "min_P_median": float(q_inv(minP, 0.5)), "min_N_median": float(q_inv(minN, 0.5)),
            "min_P_per_area_median": float(q_inv(minP / area, 0.5)), "min_N_per_area_median": float(q_inv(minN / area, 0.5)),
            "mean_N_per_area": float(N[1:].mean() / area), "mean_P_per_area": float(P[1:].mean() / area)}, gN, gP, minP


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field", round(time.time() - t0, 1))

    base, gNb, gPb, minPb = gone_stats(simulate(), 1.0)                                        # 共通の場（種2577）
    dbl, gNd, gPd, minPd = gone_stats(simulate(seed=NO, area=2.0, n0=2 * N0, p0=2 * P0), 2.0)  # 広さ2（種2588）
    d1 = simulate(det=True)
    d2 = simulate(det=True, area=2.0, n0=2 * N0, p0=2 * P0)
    det = {"allclose_N": bool(np.allclose(d2["N"], 2 * d1["N"])), "allclose_P": bool(np.allclose(d2["P"], 2 * d1["P"])),
           "allclose_G": bool(np.allclose(d2["G"], 2 * d1["G"])),
           "max_abs_diff_N": float(np.abs(d2["N"] - 2 * d1["N"]).max()), "max_abs_diff_P": float(np.abs(d2["P"] - 2 * d1["P"]).max()),
           "min_P_area1": float(d1["P"][1:, 0].min()), "min_N_area1": float(d1["N"][1:, 0].min()),
           "min_P_area2": float(d2["P"][1:, 0].min()), "min_N_area2": float(d2["N"][1:, 0].min())}
    out["main"] = {"area1_seed2577": base, "area2_seed2588": dbl, "det": det,
                   "drop_N_pt": base["gone_N_pct"] - dbl["gone_N_pct"], "drop_P_pt": base["gone_P_pct"] - dbl["gone_P_pct"],
                   "drop_both_pt": base["gone_both_pct"] - dbl["gone_both_pct"]}
    print("main", round(time.time() - t0, 1))

    rows, curves = [], {}
    for area in [0.5, 1.0, 2.0, 4.0]:
        if area == 2.0:
            st, gN, gP, mp = dbl, gNd, gPd, minPd
        else:
            st, gN, gP, mp = gone_stats(simulate(seed=NO, area=area, n0=int(N0 * area), p0=int(P0 * area)), area)
        rows.append({"variant": f"広さ{area:g}（初め{int(N0 * area)}・{int(P0 * area)}）、種{NO}", **st})
        curves[area] = (gN, gP, mp)
        print("area", area, round(time.time() - t0, 1))
    rows.insert(0, {"variant": "広さ1（共通の場）、種2577", **base})
    same = rows[2]                                     # 広さ1・種2588
    out["main"]["area1_seed2588"] = {k: same[k] for k in ("gone_N_pct", "gone_P_pct", "gone_both_pct")}
    out["main"]["drop_N_pt_same_seed"] = same["gone_N_pct"] - dbl["gone_N_pct"]
    out["main"]["drop_P_pt_same_seed"] = same["gone_P_pct"] - dbl["gone_P_pct"]
    out["main"]["drop_both_pt_same_seed"] = same["gone_both_pct"] - dbl["gone_both_pct"]
    out["by_area"] = rows

    rs = []
    for k in range(1, 6):
        st = gone_stats(simulate(seed=NO * 100 + k, area=2.0, n0=2 * N0, p0=2 * P0), 2.0)[0]
        rs.append({"seed": NO * 100 + k, "gone_N_pct": st["gone_N_pct"], "gone_P_pct": st["gone_P_pct"], "gone_both_pct": st["gone_both_pct"]})
        print("seed", k, round(time.time() - t0, 1))
    out["reseed_area2"] = rs

    # ---- 書き出し ----
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as fh:
            ks = list(rws[0].keys()); fh.write(",".join(ks) + "\n")
            for x in rws:
                fh.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fh:
        json.dump(clean(out), fh, ensure_ascii=False, indent=1)
    wcsv(RES / "by_area.csv", rows)
    wcsv(RES / "reseed_area2.csv", rs)
    days = np.arange(1001)
    curve_cols = {}
    curve_cols["area1_seed2577"] = np.array([(gPb >= 0) & (gPb <= t) for t in days]).mean(1) * 100
    for a in [0.5, 1.0, 2.0, 4.0]:
        gP = curves[a][1]
        curve_cols[f"area{a:g}_seed{NO}"] = np.array([(gP >= 0) & (gP <= t) for t in days]).mean(1) * 100
    with open(DATA / "gone_P_by_day.csv", "w", encoding="utf-8") as fh:
        ks = list(curve_cols.keys())
        fh.write("day," + ",".join(f"gone_P_pct_{k}" for k in ks) + "\n")
        for t in days:
            fh.write(f"{t}," + ",".join(f"{curve_cols[k][t]:.1f}" for k in ks) + "\n")
    with open(DATA / "min_P_per_run.csv", "w", encoding="utf-8") as fh:
        fh.write("run,min_P_d201_1000_area1_seed2577,min_P_d201_1000_area2_seed2588\n")
        for r in range(len(minPb)):
            fh.write(f"{r + 1},{int(minPb[r])},{int(minPd[r])}\n")

    # ---- 図1：いなくなる割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    labels = ["食べられる側", "食べる側", "両方"]
    v1 = [base["gone_N_pct"], base["gone_P_pct"], base["gone_both_pct"]]
    v2 = [dbl["gone_N_pct"], dbl["gone_P_pct"], dbl["gone_both_pct"]]
    x = np.arange(3)
    ax.bar(x - 0.19, v1, width=0.38, color=GRAY, label="広さ1・初め100と10（共通の場、種2577）")
    ax.bar(x + 0.19, v2, width=0.38, color=BLUE, label="広さ2・初め200と20（種2588）")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - 0.19, a + 0.5, f"{a:.1f}%", ha="center", fontsize=9)
        ax.text(xi + 0.19, b + 0.5, f"{b:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("1,000日のうちにいなくなった回の割合（%）"); ax.set_ylim(0, max(v1) * 1.35)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("箱庭と初めの数を2倍にすると、いなくなる回はほとんどなくなる")
    save(fig, f"a{NO}_gone_area1_vs_2.png", SRC)

    # ---- 図2：食べる側がいなくなった回の割合（日ごとの累積） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for a, c, ls in [(0.5, ORANGE, "-"), (1.0, GRAY, "-"), (2.0, BLUE, "-"), (4.0, GREEN, "--")]:
        y = curve_cols[f"area{a:g}_seed{NO}"]
        ax.plot(days, y, color=c, lw=1.6, ls=ls, label=f"広さ{a:g}（初め{int(N0 * a)}・{int(P0 * a)}）：{y[-1]:.1f}%")
    ax.set_xlim(0, 1000); ax.set_ylim(0, 100)
    ax.set_xlabel("日"); ax.set_ylabel("食べる側がいなくなった回の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("広いほど、食べる側がいなくなる回は少ない（どれも種2588）")
    save(fig, f"a{NO}_gone_by_day.png", SRC)

    # ---- 図3：1回ごとの食べる側のいちばん少ない数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    hi = int(max(minPb.max(), minPd.max()))
    bins = np.arange(-0.5, hi + 1.5, 1)
    ax.hist(minPb, bins=bins, color=GRAY, alpha=0.75, label="広さ1（種2577）")
    ax.hist(minPd, bins=bins, color=BLUE, alpha=0.6, label="広さ2（種2588）")
    ax.set_xlabel("201〜1,000日目で食べる側がいちばん少なかった日の数（匹。0はいなくなった回）")
    ax.set_ylabel("回の数（1,000回のうち）")
    ax.set_xlim(-1, hi + 1)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("谷で食べる側が数匹まで減る回は、広さ2では少ない")
    save(fig, f"a{NO}_min_predator.png", SRC)
    print("done", round(time.time() - t0, 1))
    print(json.dumps(clean({k: out[k] for k in ("main", "by_area", "reseed_area2")}), ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
