"""2446 機器を10か所から100か所に増やすと、放射状の線の合計はほぼ10倍なのに、木の形の線の合計は何倍になるのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、真ん中 (50,30) に親の盤。
一様の置き方200通りの先頭10か所と先頭100か所（10か所は100か所の一部）で、放射状の合計といちばん短い木の合計を
通路に沿う長さ（|dx|+|dy|）で数え、200通りの平均どうしの比（100か所÷10か所）を出す。置き方ごとの比の平均も並べる。
確かめ：10・20・50・100・200・500か所の曲線、塊の置き方、まっすぐの距離。
この場面は場面の乱数を使わない（場面の種2446は使わない）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, radial, field_check, q_inv, FIELD_EXPECTED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2446
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画138の共通の場（架空の平面100m×60m、場の種2445）"
NS = (10, 20, 50, 100, 200, 500)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def curves(P, metric="route"):
    """置き方ごと・数ごとの放射状の合計といちばん短い木の合計"""
    rad = {n: np.array([radial(P[r, :n], metric) for r in range(len(P))]) for n in NS}
    tre = {n: np.array([mst(with_hub(P[r, :n]), metric)[0] for r in range(len(P))]) for n in NS}
    return rad, tre


def compare(rad, tre, a=10, b=100):
    return {"radial_a": summ(rad[a]), "radial_b": summ(rad[b]), "tree_a": summ(tre[a]), "tree_b": summ(tre[b]),
            "radial_ratio_of_means": float(rad[b].mean() / rad[a].mean()),
            "tree_ratio_of_means": float(tre[b].mean() / tre[a].mean()),
            "radial_ratio_per_layout": summ(rad[b] / rad[a]), "tree_ratio_per_layout": summ(tre[b] / tre[a])}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = make_field()

    rad_u, tre_u = curves(uni)
    print("uniform", round(time.time() - t0, 1))
    rad_c, tre_c = curves(clu)
    print("clustered", round(time.time() - t0, 1))
    rad_s, tre_s = curves(uni, "straight")
    print("straight", round(time.time() - t0, 1))

    out["main"] = compare(rad_u, tre_u)
    out["main"]["sqrt10"] = math.sqrt(10)
    out["main"]["radial_per_device_a"] = float(rad_u[10].mean() / 10)
    out["main"]["radial_per_device_b"] = float(rad_u[100].mean() / 100)
    out["main"]["radial_formula_per_device"] = 40.0  # 一様なら |x−50| の平均25m＋|y−30| の平均15m（作りどおり）
    out["main"]["layouts_tree_ratio_below_sqrt10_pct"] = float(np.mean(tre_u[100] / tre_u[10] < math.sqrt(10)) * 100)

    rows = []
    for place, metric, rad, tre in [("uniform", "route", rad_u, tre_u), ("clustered", "route", rad_c, tre_c),
                                    ("uniform", "straight", rad_s, tre_s)]:
        for n in NS:
            rows.append({"placement": place, "metric": metric, "n": n,
                         "radial_mean": float(rad[n].mean()), "tree_mean": float(tre[n].mean()),
                         "tree_q10": float(q_inv(tre[n], 0.1)), "tree_q90": float(q_inv(tre[n], 0.9)),
                         "radial_over_n10": float(rad[n].mean() / rad[10].mean()),
                         "tree_over_n10": float(tre[n].mean() / tre[10].mean()),
                         "sqrt_n_over_10": math.sqrt(n / 10),
                         "tree_per_sqrt_n": float(tre[n].mean() / math.sqrt(n)),
                         "tree_mean_first50": float(tre[n][:50].mean())})
    out["curve"] = rows
    out["robust"] = {"clustered": compare(rad_c, tre_c), "straight": compare(rad_s, tre_s)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "curve.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "layouts_10_100.csv", "w", encoding="utf-8") as f:
        f.write("layout,radial10,radial100,radial_ratio,tree10,tree100,tree_ratio\n")
        for r in range(len(uni)):
            f.write(f"{r + 1},{rad_u[10][r]:.6f},{rad_u[100][r]:.6f},{rad_u[100][r] / rad_u[10][r]:.6f},"
                    f"{tre_u[10][r]:.6f},{tre_u[100][r]:.6f},{tre_u[100][r] / tre_u[10][r]:.6f}\n")

    # ---- 図1：数と合計の曲線（10か所を1とした倍率） ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ns = np.array(NS, float)
    ax.plot(ns, ns / 10, color=GRAY, ls="--", lw=1, label="数に比例（数÷10）")
    ax.plot(ns, np.sqrt(ns / 10), color=GRAY, ls=":", lw=1.2, label="√（数÷10）の目安")
    ax.plot(ns, [rad_u[n].mean() / rad_u[10].mean() for n in NS], "o-", color=BLUE, label="放射状の合計")
    ax.plot(ns, [tre_u[n].mean() / tre_u[10].mean() for n in NS], "o-", color=ORANGE, label="いちばん短い木の合計")
    ax.plot(ns, [tre_c[n].mean() / tre_c[10].mean() for n in NS], "s--", color=ORANGE, alpha=0.55, ms=4,
            label="いちばん短い木（塊の置き方）")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
    ax.set_yticks([1, 2, 3, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "3", "5", "10", "20", "50"])
    ax.set_xlabel("機器の数（か所、対数の目盛）"); ax.set_ylabel("10か所のときの何倍か（対数の目盛）")
    ax.set_title("機器を増やしたときの線の合計（一様の置き方200通りの平均）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_growth_curve.png", SRC + "。どれも先頭 n か所（少ない数は多い数の一部）")

    # ---- 図2：10か所→100か所の倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = ["放射状\n一様", "いちばん短い木\n一様", "放射状\n塊", "いちばん短い木\n塊"]
    m = out["main"]; c = out["robust"]["clustered"]
    v = [m["radial_ratio_of_means"], m["tree_ratio_of_means"], c["radial_ratio_of_means"], c["tree_ratio_of_means"]]
    ax.bar(range(4), v, color=[BLUE, ORANGE, BLUE, ORANGE], width=0.55, alpha=1)
    for i, vv in enumerate(v):
        ax.text(i, vv + 0.15, f"{vv:.3f}倍", ha="center", fontsize=9)
    ax.axhline(10, color=GRAY, ls="--", lw=1); ax.text(4.25, 10.15, "10倍", color=GRAY, fontsize=8.5, ha="right")
    ax.axhline(math.sqrt(10), color=GRAY, ls=":", lw=1.2); ax.text(4.25, math.sqrt(10) + 0.15, "√10＝3.162倍", color=GRAY, fontsize=8.5, ha="right")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_xlim(-0.5, 4.3); ax.set_ylim(0, 11.5); ax.set_ylabel("100か所の平均 ÷ 10か所の平均（倍）")
    ax.set_title("10か所から100か所に増やしたときの倍率")
    save(fig, f"a{NO}_ratio_10_to_100.png", SRC)

    # ---- 図3：置き方ごとの木の形の倍率 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tr = tre_u[100] / tre_u[10]
    ax.hist(tr, bins=np.arange(np.floor(tr.min() * 10) / 10, tr.max() + 0.1, 0.1), color=ORANGE, alpha=0.85)
    ax.axvline(math.sqrt(10), color=INK, ls=":", lw=1.2)
    med = float(q_inv(tr, 0.5))
    ax.axvline(med, color=BLUE, lw=1.2)
    ax.text(0.99, 0.6, f"点線：√10＝3.162\n青の線：中央値 {med:.3f}\n置き方ごとの比の平均 {tr.mean():.3f}\n平均どうしの比 {tre_u[100].mean() / tre_u[10].mean():.3f}",
            transform=ax.transAxes, ha="right", fontsize=9)
    ax.set_xlabel("いちばん短い木の合計：100か所 ÷ 10か所（倍）"); ax.set_ylabel("置き方の数")
    ax.set_title("置き方200通りごとの倍率（一様の置き方）")
    save(fig, f"a{NO}_tree_ratio_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
