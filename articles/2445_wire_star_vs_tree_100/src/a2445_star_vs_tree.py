"""2445 100か所の機器を真ん中の1か所から放射状につなぐと、近い所どうしを木の形につなぐより、線の合計は何倍長いのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、真ん中 (50,30) に親の盤。
一様の置き方200通りの先頭100か所で、放射状の合計（親の盤から1本ずつ）と、いちばん短い木（親の盤を含む）の合計を
通路に沿う長さ（|dx|+|dy|）で数え、置き方ごとの比（放射状÷木の形）を200通りで平均する。
確かめ：塊の置き方、機器30・300か所、まっすぐの距離、場の種を変える（make_field(seed=244501〜244505)）。
この場面は場面の乱数を使わない（場の作り直しの種 244501〜244505 だけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, radial, field_check, q_inv, FIELD_EXPECTED, HUB, W, H, N_DEF,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2445
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画138の共通の場（架空の平面100m×60m、場の種2445）"


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def totals(P, n, metric="route"):
    """置き方ごとの放射状の合計と、いちばん短い木の合計（先頭 n か所）"""
    rad = np.array([radial(P[r, :n], metric) for r in range(len(P))])
    tre = np.array([mst(with_hub(P[r, :n]), metric)[0] for r in range(len(P))])
    return rad, tre


def block(rad, tre):
    ratio = rad / tre
    return {"radial": summ(rad), "tree": summ(tre), "ratio": summ(ratio),
            "ratio_of_means": float(rad.mean() / tre.mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = make_field()

    rad_u, tre_u = totals(uni, N_DEF)
    rad_c, tre_c = totals(clu, N_DEF)
    out["main"] = {"uniform_100": block(rad_u, tre_u), "clustered_100": block(rad_c, tre_c),
                   "layouts_ratio_over_5": float(np.mean(rad_u / tre_u > 5) * 100),
                   # 一様なら1か所あたりの放射状の線の期待値は |x−50| の平均25m＋|y−30| の平均15m＝40m（作りどおり）
                   "radial_formula_per_device": 40.0,
                   "radial_per_device": float(rad_u.mean() / N_DEF), "tree_per_device": float(tre_u.mean() / N_DEF)}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = []

    def add(name, place, n, metric, rad, tre):
        b = block(rad, tre)
        rob.append({"variant": name, "placement": place, "n": n, "metric": metric,
                    "radial_mean": b["radial"]["mean"], "tree_mean": b["tree"]["mean"],
                    "ratio_mean": b["ratio"]["mean"], "ratio_q10": b["ratio"]["q10"], "ratio_q90": b["ratio"]["q90"],
                    "ratio_of_means": b["ratio_of_means"],
                    "radial_per_device": b["radial"]["mean"] / n, "tree_per_device": b["tree"]["mean"] / n})

    add("一様・100か所（主な比べ）", "uniform", 100, "route", rad_u, tre_u)
    add("塊・100か所", "clustered", 100, "route", rad_c, tre_c)
    for n in (30, 300):
        add(f"一様・{n}か所", "uniform", n, "route", *totals(uni, n))
        add(f"塊・{n}か所", "clustered", n, "route", *totals(clu, n))
    add("一様・100か所・まっすぐの距離", "uniform", 100, "straight", *totals(uni, N_DEF, "straight"))
    add("塊・100か所・まっすぐの距離", "clustered", 100, "straight", *totals(clu, N_DEF, "straight"))
    print("robust n/metric", round(time.time() - t0, 1))
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        u2, c2, _ = make_field(seed=sd)
        ru, tu = totals(u2, N_DEF)
        rc, tc = totals(c2, N_DEF)
        add(f"場の種{sd}・一様・100か所", "uniform", 100, "route", ru, tu)
        add(f"場の種{sd}・塊・100か所", "clustered", 100, "route", rc, tc)
        seeds.append({"seed": sd, "uni_ratio_mean": float((ru / tu).mean()), "clu_ratio_mean": float((rc / tc).mean())})
    print("robust seeds", round(time.time() - t0, 1))
    out["robust"] = rob
    out["seed_range"] = {"uni_min": min(s["uni_ratio_mean"] for s in seeds), "uni_max": max(s["uni_ratio_mean"] for s in seeds),
                         "clu_min": min(s["clu_ratio_mean"] for s in seeds), "clu_max": max(s["clu_ratio_mean"] for s in seeds)}

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "layouts_totals.csv", "w", encoding="utf-8") as f:
        f.write("layout,uni_radial,uni_tree,uni_ratio,clu_radial,clu_tree,clu_ratio\n")
        for r in range(len(rad_u)):
            f.write(f"{r + 1},{rad_u[r]:.6f},{tre_u[r]:.6f},{rad_u[r] / tre_u[r]:.6f},"
                    f"{rad_c[r]:.6f},{tre_c[r]:.6f},{rad_c[r] / tre_c[r]:.6f}\n")

    # ---- 図1：置き方1の放射状と木の形 ----
    P = with_hub(uni[0, :N_DEF])
    tot, par, el = mst(P)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, kind in zip(axes, ["radial", "tree"]):
        for i in range(1, len(P)):
            a = P[0] if kind == "radial" else P[par[i]]
            b = P[i]
            # 通路に沿う線：先に横、次に縦（長さは |dx|+|dy| で、どちらから曲がっても同じ）
            ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color=BLUE if kind == "radial" else ORANGE, lw=0.7, alpha=0.75)
        ax.scatter(P[1:, 0], P[1:, 1], s=9, color=INK, zorder=3)
        ax.scatter([HUB[0]], [HUB[1]], s=60, marker="s", color=GREEN, zorder=4)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_xlabel("横（m）"); ax.set_ylabel("縦（m）")
        if kind == "radial":
            ax.set_title(f"放射状（親の盤から1本ずつ）　合計{rad_u[0]:,.1f}m", fontsize=11)
        else:
            ax.set_title(f"いちばん短い木　合計{tre_u[0]:,.1f}m", fontsize=11)
    fig.suptitle("一様の置き方1・100か所（■は親の盤、線は縦と横の通路に沿う）", y=1.02)
    save(fig, f"a{NO}_layout1_star_vs_tree.png", SRC + "。置き方1の図")

    # ---- 図2：置き方ごとの比 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ru, rc = rad_u / tre_u, rad_c / tre_c
    bins = np.arange(np.floor(min(ru.min(), rc.min()) * 4) / 4, np.ceil(max(ru.max(), rc.max()) * 4) / 4 + 0.25, 0.25)
    ax.hist(ru, bins=bins, color=BLUE, alpha=0.8, label=f"一様の置き方（平均{ru.mean():.2f}倍）")
    ax.hist(rc, bins=bins, color=ORANGE, alpha=0.7, label=f"塊の置き方（平均{rc.mean():.2f}倍）")
    ax.set_xlabel("放射状の合計 ÷ いちばん短い木の合計（倍）"); ax.set_ylabel("置き方の数")
    ax.set_title("置き方200通りごとの比（100か所）"); ax.legend(frameon=False)
    save(fig, f"a{NO}_ratio_hist.png", SRC)

    # ---- 図3：数と測り方を変えた比 ----
    sel = [x for x in rob if not x["variant"].startswith("場の種")]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    names = ["30か所", "100か所", "300か所", "100か所\nまっすぐ"]
    def pick(place, n, metric):
        return next(x for x in sel if x["placement"] == place and x["n"] == n and x["metric"] == metric)["ratio_mean"]
    vu = [pick("uniform", 30, "route"), pick("uniform", 100, "route"), pick("uniform", 300, "route"), pick("uniform", 100, "straight")]
    vc = [pick("clustered", 30, "route"), pick("clustered", 100, "route"), pick("clustered", 300, "route"), pick("clustered", 100, "straight")]
    x = np.arange(4); wd = 0.36
    ax.bar(x - wd / 2, vu, wd, color=BLUE, label="一様の置き方")
    ax.bar(x + wd / 2, vc, wd, color=ORANGE, label="塊の置き方")
    for i in range(4):
        ax.text(i - wd / 2, vu[i] + 0.2, f"{vu[i]:.2f}", ha="center", fontsize=8.5)
        ax.text(i + wd / 2, vc[i] + 0.2, f"{vc[i]:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, max(vu + vc) * 1.15); ax.set_ylabel("放射状 ÷ いちばん短い木（200通りの平均、倍）")
    ax.set_title("機器の数・測り方を変えたときの比"); ax.legend(frameon=False, loc="upper left")
    save(fig, f"a{NO}_ratio_by_variant.png", SRC + "。「まっすぐ」以外は通路に沿う長さ")
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
