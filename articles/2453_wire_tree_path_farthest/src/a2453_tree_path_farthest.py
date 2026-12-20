"""2453 木の形でつなぐと、真ん中からいちばん遠い機器まで線をたどる長さは、まっすぐの距離の何倍になるのか？（配線の長さ）

企画138の共通の場（場の種2445）：一様の置き方200通りの先頭100か所、通路に沿う長さ（|dx|+|dy|）。
親の盤と機器をいちばん短い木でつなぎ、親の盤からのまっすぐの距離がいちばん長い機器（いちばん遠い機器）について、
木の線をたどって親の盤からその機器までの長さ÷まっすぐの距離 を置き方ごとに出し、200通りで平均する。
この場面は場面の乱数を使わない（場面の種2453は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, tree_depth, d_route, d_straight, field_check, FIELD_EXPECTED, q_inv,
                    HUB, W, H, N_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2453
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の会場・工場の平面 100m×60m、企画138の共通の場（場の種2445）"
HUBA = np.asarray(HUB)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def one_layout(pts, tree_metric="route"):
    """1つの置き方：いちばん短い木を作り、親の盤から各機器まで線をたどる長さを出す"""
    P = with_hub(pts)
    tot, par, el = mst(P, tree_metric)
    dep = tree_depth(par, el)[1:]
    st = d_straight(HUBA, pts)
    ro = d_route(HUBA, pts)
    js = int(np.argmax(st))          # まっすぐの距離でいちばん遠い機器
    jd = int(np.argmax(dep))         # 線をたどる長さがいちばん長い機器
    return {"tree_total": tot, "far_idx": js + 1, "far_depth": float(dep[js]), "far_straight": float(st[js]),
            "far_route": float(ro[js]), "far_ratio": float(dep[js] / st[js]), "far_ratio_route": float(dep[js] / ro[js]),
            "deep_idx": jd + 1, "deep_depth": float(dep[jd]), "deep_straight": float(st[jd]),
            "deep_ratio": float(dep[jd] / st[jd]), "all_ratio_mean": float(np.mean(dep / st)),
            "all_ratio_route_mean": float(np.mean(dep / ro)), "same_device": bool(js == jd),
            "_par": par, "_dep": dep}


def run(layouts, n, tree_metric="route"):
    return [one_layout(layouts[r, :n], tree_metric) for r in range(len(layouts))]


def collect(rows):
    g = lambda k: [r[k] for r in rows]
    return {"far_ratio": summ(g("far_ratio")), "far_depth_m": summ(g("far_depth")), "far_straight_m": summ(g("far_straight")),
            "far_route_m": summ(g("far_route")), "far_ratio_route": summ(g("far_ratio_route")),
            "far_ratio_of_means": float(np.mean(g("far_depth")) / np.mean(g("far_straight"))),
            "deep_ratio": summ(g("deep_ratio")), "deep_depth_m": summ(g("deep_depth")),
            "all_ratio_mean": summ(g("all_ratio_mean")), "all_ratio_route_mean": summ(g("all_ratio_route_mean")),
            "share_far_is_deepest": float(np.mean(g("same_device"))),
            "share_far_ratio_over2": float(np.mean(np.array(g("far_ratio")) > 2)),
            "tree_total_mean": float(np.mean(g("tree_total")))}


def main():
    t0 = time.time()
    uni, clu, lab = make_field()
    fc = field_check((uni, clu, lab))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}}

    base = run(uni, N_DEF)
    main_res = collect(base)
    main_res["formula_route_over_straight_far"] = "通路に沿う長さ÷まっすぐの距離は1〜√2（作りどおり）"
    out["main"] = main_res

    variants = {
        "uni_n100_route_tree": ("一様・100か所（主な比べ）", base),
        "clu_n100_route_tree": ("塊・100か所", run(clu, N_DEF)),
        "uni_n30_route_tree": ("一様・30か所", run(uni, 30)),
        "uni_n300_route_tree": ("一様・300か所", run(uni, 300)),
        "uni_n100_straight_tree": ("一様・100か所・木をまっすぐの距離で作る", run(uni, N_DEF, "straight")),
    }
    rob = {}
    for k, (label, rows) in variants.items():
        c = collect(rows)
        c["label"] = label
        rob[k] = c
    out["robust"] = rob

    # 置き方ごとの値（data）
    with open(DATA / "layouts_far_ratio.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout", "far_device", "far_straight_m", "far_route_m", "far_tree_path_m", "far_ratio",
                    "deep_device", "deep_tree_path_m", "deep_ratio", "all_ratio_mean"])
        for r, row in enumerate(base, 1):
            w.writerow([r, row["far_idx"], f"{row['far_straight']:.6f}", f"{row['far_route']:.6f}", f"{row['far_depth']:.6f}",
                        f"{row['far_ratio']:.6f}", row["deep_idx"], f"{row['deep_depth']:.6f}", f"{row['deep_ratio']:.6f}",
                        f"{row['all_ratio_mean']:.6f}"])
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "label", "far_ratio_mean", "far_ratio_q10", "far_ratio_q90", "far_depth_mean_m",
                    "far_straight_mean_m", "far_ratio_route_mean", "deep_ratio_mean", "all_ratio_mean", "share_far_ratio_over2"])
        for k, c in rob.items():
            w.writerow([k, c["label"], f"{c['far_ratio']['mean']:.6f}", f"{c['far_ratio']['q10']:.6f}", f"{c['far_ratio']['q90']:.6f}",
                        f"{c['far_depth_m']['mean']:.6f}", f"{c['far_straight_m']['mean']:.6f}", f"{c['far_ratio_route']['mean']:.6f}",
                        f"{c['deep_ratio']['mean']:.6f}", f"{c['all_ratio_mean']['mean']:.6f}", f"{c['share_far_ratio_over2']:.6f}"])

    # 図1：置き方1の木と、いちばん遠い機器までたどる道
    r0 = base[0]; pts = uni[0, :N_DEF]; P = with_hub(pts); par = r0["_par"]
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    for i in range(1, len(P)):
        a, b = P[i], P[par[i]]
        ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color=LIGHT, lw=1.0, zorder=1)
    path = [r0["far_idx"]]
    while path[-1] != 0:
        path.append(int(par[path[-1]]))
    for i in path[:-1]:
        a, b = P[i], P[par[i]]
        ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color=ORANGE, lw=2.4, zorder=3)
    ax.scatter(pts[:, 0], pts[:, 1], s=12, color=BLUE, zorder=4)
    fx, fy = P[r0["far_idx"]]
    ax.plot([HUB[0], fx], [HUB[1], fy], color=INK, lw=1.0, ls="--", zorder=2)
    ax.scatter([HUB[0]], [HUB[1]], s=90, marker="s", color=INK, zorder=5)
    ax.annotate("親の盤", (HUB[0], HUB[1]), xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.scatter([fx], [fy], s=70, facecolor="none", edgecolor=ORANGE, lw=2, zorder=5)
    ax.text(1.02, 0.98, f"橙の丸：いちばん遠い機器\n（親の盤からのまっすぐの\n距離がいちばん長い機器）\n\nまっすぐ（点線）{r0['far_straight']:.1f}m\n木をたどる（橙）{r0['far_depth']:.1f}m\n＝{r0['far_ratio']:.2f}倍",
            transform=ax.transAxes, fontsize=9, color=INK, va="top", ha="left")
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
    ax.set_xlabel("横 x（m）"); ax.set_ylabel("縦 y（m）")
    ax.set_title("置き方1：いちばん短い木（薄い線）と、いちばん遠い機器までたどる線（橙）", fontsize=11)
    save(fig, f"a{NO}_tree_path_example.png", SRC)

    # 図2：200通りの比の分かれ方
    fr = np.array([r["far_ratio"] for r in base])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(1.0, np.ceil(fr.max() * 4) / 4 + 0.25, 0.25)
    ax.hist(fr, bins=bins, color=BLUE, edgecolor="white")
    m = main_res["far_ratio"]
    ax.axvline(m["mean"], color=ORANGE, lw=2)
    ax.text(m["mean"], ax.get_ylim()[1] * 0.95, f" 平均 {m['mean']:.2f}倍", color=ORANGE, va="top", fontsize=10)
    ax.axvline(np.sqrt(2), color=GRAY, lw=1.2, ls="--")
    ax.set_xlim(0.0, bins[-1] + 0.1)
    ax.text(np.sqrt(2) - 0.03, ax.get_ylim()[1] * 0.6, "親の盤から通路に沿って\n直接引けば √2倍以下", color=GRAY, va="top", ha="right", fontsize=9)
    ax.set_xlabel("いちばん遠い機器：木をたどる長さ ÷ まっすぐの距離（倍）")
    ax.set_ylabel("置き方の数（200通り）")
    ax.set_title("いちばん遠い機器まで木の線をたどる長さは、まっすぐの距離の何倍か", fontsize=12)
    save(fig, f"a{NO}_far_ratio_hist.png", SRC)

    # 図3：置き方・数・木の作り方を変えたとき
    keys = list(rob.keys())
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(keys))[::-1]
    means = [rob[k]["far_ratio"]["mean"] for k in keys]
    lo = [rob[k]["far_ratio"]["q10"] for k in keys]; hi = [rob[k]["far_ratio"]["q90"] for k in keys]
    ax.barh(y, means, color=[ORANGE if k == "uni_n100_route_tree" else BLUE for k in keys], height=0.6)
    ax.errorbar(means, y, xerr=[np.array(means) - lo, np.array(hi) - means], fmt="none", ecolor=INK, capsize=3, lw=1)
    for yy, mv, h in zip(y, means, hi):
        ax.text(h + 0.08, yy, f"{mv:.2f}倍", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels([rob[k]["label"] for k in keys], fontsize=9)
    ax.set_xlim(0, max(hi) * 1.18)
    ax.set_xlabel("いちばん遠い機器：木をたどる長さ ÷ まっすぐの距離（平均。線は10%点〜90%点）")
    ax.set_title("置き方・機器の数・木の作り方を変えたとき", fontsize=12)
    save(fig, f"a{NO}_variants.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
