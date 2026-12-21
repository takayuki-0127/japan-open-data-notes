"""2567 1日の要る数が平均0.2個の拠点では、予備4個と5個とで足りない日は何%と何%で、2%にぴたり合わせられない分で余分に持つ量はいくつなのか？（予備の置き分け）

企画148の共通の場（場の種2565）の決まり（週1回・届くまで5日・待つ）のまま、1拠点の1日の要る数の平均を0.2にする
（make_demand(mu=0.2)。同じ種2565で引き直すので、平均1の場とは別の乱数）。S＝0〜7 の足りない日の割合を式とシミュレーションで出す。
余分に持つ量＝要る S −（2% をはさむ2つの整数の割合を直線で結んで2% になる S）。
場を作り直す確かめだけ make_demand(mu=0.2, seed=256701〜256705) を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, FIELD_EXPECTED,
                    N_SITES, MU, TARGET, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2567
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場の決まり（乱数 seed 2565）"
LOW = 0.2


def interp(m, target):
    """target をはさむ2つの整数 S−1・S の割合を直線で結び、target になる S（小数）を出す"""
    S = need_S(m, target=target)
    hi, lo = short_rate(S - 1, m), short_rate(S, m)
    s_star = (S - 1) + (hi - target) / (hi - lo)
    kmean = float(protect().mean())
    return {"mu": m, "target_pct": 100 * target, "S_need": S, "rate_S_minus1_pct": 100 * hi, "rate_S_pct": 100 * lo,
            "S_star": s_star, "extra": S - s_star, "mean_need_protect": m * kmean,
            "extra_pct_of_mean_need": 100 * (S - s_star) / (m * kmean)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand(mu=LOW)
    rows = []
    for S in range(0, 8):
        sh = short_days(dem, S)
        rows.append({"S": S, "rate_formula_pct": 100 * short_rate(S, LOW), "rate_sim_pct": 100 * float(sh.mean()),
                     "short_count": int(sh.sum()), "denom": int(sh.size)})
    dem_mean = float(dem[:, 21:].mean())
    del dem
    dem1 = make_demand()
    rows1 = []
    for S in (15, 16, 17, 18):
        sh = short_days(dem1, S)
        rows1.append({"S": S, "rate_formula_pct": 100 * short_rate(S, MU), "rate_sim_pct": 100 * float(sh.mean())})
    del dem1

    m02 = interp(LOW, TARGET); m1 = interp(MU, TARGET)
    out["main"] = {"mu_low": LOW, "dem_mean_low": dem_mean, "protect_mean": float(protect().mean()),
                   "low": m02, "mu1": m1, "by_S_low": rows, "by_S_mu1": rows1,
                   "rate4_formula_pct": rows[4]["rate_formula_pct"], "rate5_formula_pct": rows[5]["rate_formula_pct"],
                   "rate4_sim_pct": rows[4]["rate_sim_pct"], "rate5_sim_pct": rows[5]["rate_sim_pct"],
                   "rate1_formula_pct": rows[1]["rate_formula_pct"], "rate2_formula_pct": rows[2]["rate_formula_pct"]}
    print("main", round(time.time() - t0, 1))

    var = []
    for m in (LOW, MU):
        for t in (0.01, 0.02, 0.05):
            var.append(interp(m, t))
    out["variants"] = var

    rs = []
    for kk in range(1, 6):
        d2 = make_demand(mu=LOW, seed=NO * 100 + kk)
        rs.append({"seed": NO * 100 + kk, "rate4_sim_pct": 100 * float(short_days(d2, 4).mean()),
                   "rate5_sim_pct": 100 * float(short_days(d2, 5).mean())})
        del d2
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rr):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rr[0].keys()); f.write(",".join(ks) + "\n")
            for x in rr:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "reseed.csv", rs)
    wcsv(RES / "by_S_low.csv", rows)
    wcsv(DATA / "rate_by_S_low.csv", [{"S": r["S"], "rate_formula_pct": r["rate_formula_pct"], "rate_sim_pct": r["rate_sim_pct"]}
                                      for r in rows])
    wcsv(DATA / "rate_by_S_mu1.csv", rows1)

    # ---- 図1：平均0.2 の拠点の S ごとの割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.array([r["S"] for r in rows])
    f_ = np.array([r["rate_formula_pct"] for r in rows])
    cols = [LIGHT] * len(rows); cols[4] = ORANGE; cols[5] = BLUE
    ax.bar(x, f_, color=cols, width=0.6, label="式")
    ax.plot(x, [r["rate_sim_pct"] for r in rows], "o", color=INK, ms=4, label="シミュレーション（1,000回×16拠点）")
    for xi, v in zip(x, f_):
        ax.text(xi, v * 1.15, f"{v:.2f}%", ha="center", fontsize=8.5)
    ax.axhline(2, color=GRAY, ls="--", lw=0.9)
    ax.text(7.45, 2.15, "2%", color=GRAY, fontsize=9, ha="right", va="bottom")
    ax.set_yscale("log"); ax.set_ylim(0.005, 200)
    ax.set_xticks(x); ax.set_xticklabels([f"{v}個" for v in x])
    ax.set_xlabel("1拠点の予備 S"); ax.set_ylabel("足りない日の割合（%、目盛りは対数）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("1日平均0.2個の拠点：4個で4.33%、5個で1.40%")
    save(fig, f"a{NO}_rate_by_S.png", SRC + "。1日の要る数の平均0.2")

    # ---- 図2：2%をはさむ2つの整数と直線で結んだ S ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    for ax, d, title in [(axes[0], m02, "1日平均0.2個の拠点"), (axes[1], m1, "1日平均1個の拠点")]:
        s0 = d["S_need"] - 1
        ax.plot([s0, s0 + 1], [d["rate_S_minus1_pct"], d["rate_S_pct"]], "o-", color=BLUE, ms=6)
        ax.axhline(2, color=GRAY, ls="--", lw=0.9)
        ax.axvline(d["S_star"], color=ORANGE, lw=1.2)
        ax.annotate(f"直線で2%になる\nS＝{d['S_star']:.4f}", (d["S_star"], 2), xytext=(-8, -40), textcoords="offset points",
                    fontsize=9, color=ORANGE, ha="right")
        ax.annotate("", xy=(s0 + 1, 0.5), xytext=(d["S_star"], 0.5),
                    arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
        ax.text(d["S_star"] + 0.03, 0.12, f"余分 {d['extra']:.4f}個", ha="left", fontsize=9)
        ax.annotate(f"{d['rate_S_minus1_pct']:.4f}%", (s0, d["rate_S_minus1_pct"]), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8.5)
        ax.annotate(f"{d['rate_S_pct']:.4f}%", (s0 + 1, d["rate_S_pct"]), xytext=(0, -16), textcoords="offset points",
                    ha="center", fontsize=8.5)
        ax.set_xlim(s0 - 0.3, s0 + 1.3); ax.set_ylim(0, max(d["rate_S_minus1_pct"], 3) * 1.2)
        ax.set_xticks([s0, s0 + 1]); ax.set_xticklabels([f"{s0}個", f"{s0 + 1}個"])
        ax.set_xlabel("1拠点の予備 S"); ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("足りない日の割合（式、%）")
    fig.suptitle("2%にぴたり合わせられず、整数に上げた分が余分になる", y=1.02)
    save(fig, f"a{NO}_interp.png", SRC + "。割合は式の値", y=-0.04)

    # ---- 図3：余分の量を守る日数の要る数の平均で割った割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labs = ["上限1%", "上限2%", "上限5%"]
    xx = np.arange(3); w = 0.36
    a = [v for v in var if v["mu"] == LOW]; b = [v for v in var if v["mu"] == MU]
    ax.bar(xx - w / 2, [v["extra_pct_of_mean_need"] for v in a], w, color=ORANGE, label="1日平均0.2個（守る日数の平均1.8個）")
    ax.bar(xx + w / 2, [v["extra_pct_of_mean_need"] for v in b], w, color=BLUE, label="1日平均1個（守る日数の平均9個）")
    for i in range(3):
        ax.text(xx[i] - w / 2, a[i]["extra_pct_of_mean_need"] + 0.5, f"{a[i]['extra']:.4f}個\n{a[i]['extra_pct_of_mean_need']:.2f}%",
                ha="center", fontsize=8)
        ax.text(xx[i] + w / 2, b[i]["extra_pct_of_mean_need"] + 0.5, f"{b[i]['extra']:.4f}個\n{b[i]['extra_pct_of_mean_need']:.2f}%",
                ha="center", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(labs)
    ax.set_ylim(0, max(v["extra_pct_of_mean_need"] for v in var) * 1.35)
    ax.set_ylabel("余分 ÷ 守る日数の要る数の平均（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_title("1個の刻みの重さは、要る数の少ない拠点で大きい")
    save(fig, f"a{NO}_extra_share.png", SRC + "。余分＝要る S −直線で上限になる S")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
