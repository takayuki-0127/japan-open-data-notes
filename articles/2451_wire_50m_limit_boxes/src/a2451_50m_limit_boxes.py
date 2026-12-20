"""2451 1本の線の長さに50mの上限があると、真ん中の1か所からつなげない機器は何か所あり、箱をいくつ置けば足りるのか？（配線の長さ）

企画138の共通の場（場の種2445）：架空の会場・工場の平面 100m×60m、親の盤 (50,30)、
一様の置き方200通りの先頭100か所、線は通路に沿う長さ（|dx|+|dy|）。
1本の線は50m まで。親の盤から50m を超える機器が「つなげない機器」。
箱は親の盤から50m 以内の、5m 刻みの格子の点（x＝0,5,…,100、y＝0,5,…,60）に置ける。
つなげない機器は、箱から50m 以内ならその箱へつなぐ。
「足りる箱の数」＝つなげない機器を全部覆う、いちばん少ない箱の数（1個・2個…と順に全部の組を試す）。
この場面は場面の乱数を使わない（場面の種2451は使わない）。
"""
import csv
import itertools
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from common import (make_field, field_check, FIELD_EXPECTED, d_route, d_straight, q_inv, round_half_up,
                    HUB, W, H, N_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2451）"
HUBA = np.asarray(HUB, float)
K_MAX = 8


def dist(metric):
    return d_route if metric == "route" else d_straight


def grid(step, cap, metric):
    xs = np.arange(0, W + 1e-9, step); ys = np.arange(0, H + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    G = np.c_[gx.ravel(), gy.ravel()]
    return G[dist(metric)(HUBA, G) <= cap + 1e-9]


def min_cover(cov):
    """cov: (箱の候補, つなげない機器) の覆うかどうか。いちばん少ない箱の数と、その組（候補の番号）。
    同じ覆い方の候補は1つにまとめ、ほかの候補に含まれる覆い方は外してから、1個・2個…と全部の組を試す
    （外したものを使う組は、含む側に替えても覆えるので、いちばん少ない数は変わらない）。"""
    F = cov.shape[1]
    if F == 0:
        return 0, ()
    if not cov.any(axis=0).all():
        return None, ()
    keep = cov.any(axis=1)
    idx = np.flatnonzero(keep); C = cov[keep]
    C_u, first = np.unique(C, axis=0, return_index=True)
    idx_u = idx[first]
    Cf = C_u.astype(np.float32); notC = (~C_u).astype(np.float32)
    dominated = np.zeros(len(C_u), bool)
    for s in range(0, len(C_u), 512):
        viol = Cf[s:s + 512] @ notC.T                 # a の覆う機器のうち b が覆わない数
        sub = viol == 0
        for i in range(sub.shape[0]):
            sub[i, s + i] = False
        dominated[s:s + 512] = sub.any(axis=1)
    C_m = C_u[~dominated]; idx_m = idx_u[~dominated]
    masks = [int("".join("1" if v else "0" for v in row), 2) for row in C_m]
    full = (1 << F) - 1
    for k in range(1, K_MAX + 1):
        for comb in itertools.combinations(range(len(masks)), k):
            u = 0
            for j in comb:
                u |= masks[j]
            if u == full:
                return k, tuple(int(idx_m[j]) for j in comb)
    return None, ()


def inside_fraction(cap, metric):
    """親の盤から上限以内の面積が平面に占める割合（式どおり）"""
    hw, hh = W / 2, H / 2
    if metric == "route":
        # 幅 2×min(max(cap−|y|,0), 50) を |y|≤30 で積分（折れ線なので、折れ目で台形の和が正確）
        ys = np.unique(np.clip([0, cap - hw, cap, hh], 0, hh))
        f = lambda y: 2 * min(max(cap - y, 0), hw)
        area = 2 * sum((ys[i + 1] - ys[i]) * (f(ys[i]) + f(ys[i + 1])) / 2 for i in range(len(ys) - 1))
    else:
        assert cap <= hw
        a = min(hh, cap)
        F = lambda y: (y * math.sqrt(cap * cap - y * y) + cap * cap * math.asin(y / cap)) / 2
        area = 2 * 2 * F(a)
    return area / (W * H)


def run(points, cap=50.0, metric="route", step=5.0, layouts=None):
    G = grid(step, cap, metric)
    f = dist(metric)
    R = len(points) if layouts is None else layouts
    far_n, need, picks = [], [], []
    for r in range(R):
        P = points[r]
        far = P[f(HUBA, P) > cap]
        far_n.append(len(far))
        cov = f(G[:, None, :], far[None]) <= cap
        k, comb = min_cover(cov)
        need.append(-1 if k is None else k); picks.append([G[j].tolist() for j in comb])
    far_n = np.array(far_n); need = np.array(need)
    frac = inside_fraction(cap, metric)
    res = {"cap_m": cap, "metric": metric, "grid_step_m": step, "layouts": R, "grid_points": int(len(G)),
           "far_mean": float(far_n.mean()), "far_q10": float(q_inv(far_n, 0.1)), "far_q50": float(q_inv(far_n, 0.5)),
           "far_q90": float(q_inv(far_n, 0.9)), "far_min": int(far_n.min()), "far_max": int(far_n.max()),
           "formula_far_pct": float((1 - frac) * 100), "formula_far_count": float((1 - frac) * points.shape[1]),
           "boxes_mean": float(need.mean()), "boxes_dist": {str(int(k)): int((need == k).sum()) for k in np.unique(need)},
           "not_coverable": int((need < 0).sum())}
    return res, far_n, need, picks, G


def main():
    t0 = time.time()
    field = make_field()
    got = field_check(field)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    uni, clu, lab = field
    n = N_DEF
    U, Cl = uni[:, :n], clu[:, :n]

    main_res, far_n, need, picks, G = run(U)
    main_res["layout1_boxes"] = picks[0]
    main_res["layout1_far"] = int(far_n[0])
    # 1組の箱の位置で、平面のつなげない所（4つの角）全部を覆えるか：0.5m 刻みの点で確かめる
    xs = np.arange(0, W + 1e-9, 0.5); ys = np.arange(0, H + 1e-9, 0.5)
    gx, gy = np.meshgrid(xs, ys); S = np.c_[gx.ravel(), gy.ravel()]
    S = S[d_route(HUBA, S) > 50.0]
    covS = d_route(G[:, None, :], S[None]) <= 50.0
    Unc = (~covS).astype(np.float32)
    pair_ok = (Unc @ Unc.T) == 0
    iu = np.triu_indices(len(G), 1)
    ok_pairs = [(G[a].tolist(), G[b].tolist()) for a, b in zip(*iu) if pair_ok[a, b]]
    main_res["whole_far_region_points_05m"] = int(len(S))
    main_res["single_box_covers_whole_region"] = int(((Unc.sum(axis=1)) == 0).sum())
    main_res["pairs_cover_whole_region"] = len(ok_pairs)
    main_res["pairs_cover_whole_region_examples"] = ok_pairs[:3]
    out["main"] = main_res

    variants = [
        ("上限50m（主な比べ）", None),
        ("上限40m", dict(points=U, cap=40.0)),
        ("上限60m", dict(points=U, cap=60.0)),
        ("塊の置き方・上限50m", dict(points=Cl, cap=50.0)),
        ("箱の格子1m 刻み・上限50m", dict(points=U, cap=50.0, step=1.0)),
        ("まっすぐの距離・上限50m", dict(points=U, cap=50.0, metric="straight")),
    ]
    rob = {}; rows = []; far_store = {"上限50m（主な比べ）": far_n}
    for name, kw in variants:
        if kw is None:
            res = main_res
        else:
            res, fn, nd, pk, _ = run(**kw)
            far_store[name] = fn
            rob[name] = res
        rows.append([name, res["cap_m"], res["metric"], res["grid_step_m"], res["layouts"], res["far_mean"], res["far_q10"],
                     res["far_q90"], res["formula_far_count"], res["boxes_mean"],
                     " ".join(f"{k}:{v}" for k, v in res["boxes_dist"].items())])
    out["robust"] = rob
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "cap_m", "metric", "grid_step_m", "layouts", "far_mean", "far_q10", "far_q90",
                    "formula_far_count", "boxes_mean", "boxes_dist"])
        for r in rows:
            w.writerow([r[0], f"{r[1]:.1f}", r[2], f"{r[3]:.1f}", r[4], f"{r[5]:.6f}", f"{r[6]:.0f}", f"{r[7]:.0f}",
                        f"{r[8]:.6f}", f"{r[9]:.6f}", r[10]])
    with open(DATA / "layouts_far_boxes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["layout", "far_devices", "boxes_needed", "boxes_xy"])
        for r in range(len(far_n)):
            w.writerow([r + 1, int(far_n[r]), int(need[r]), " ".join(f"({p[0]:g},{p[1]:g})" for p in picks[r])])

    # 図1：置き方1の地図
    P = U[0]; far_m = d_route(HUBA, P) > 50.0
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    ax.add_patch(Polygon([[0, 60], [0, 0], [100, 0], [100, 60]], closed=True, fc="white", ec="none"))
    dia = np.array([[50, 30 + 50], [50 + 50, 30], [50, 30 - 50], [0, 30]])
    ax.add_patch(Polygon(dia, closed=True, fc=LIGHT, ec=BLUE, lw=1.0, alpha=0.45, label="親の盤から50m 以内"))
    for i, b in enumerate(picks[0]):
        bx, by = b
        d2 = np.array([[bx, by + 50], [bx + 50, by], [bx, by - 50], [bx - 50, by]])
        ax.add_patch(Polygon(d2, closed=True, fc="none", ec=ORANGE, lw=1.2, ls="--",
                             label="箱から50m 以内" if i == 0 else None))
        ax.plot([HUBA[0], bx, bx], [HUBA[1], HUBA[1], by], color=ORANGE, lw=1.6)
    pk = np.array(picks[0])
    ax.scatter(P[~far_m, 0], P[~far_m, 1], s=10, color=GRAY, label="親の盤からつなげる機器", zorder=3)
    ax.scatter(P[far_m, 0], P[far_m, 1], s=18, color=INK, label=f"つなげない機器（{int(far_m.sum())}か所）", zorder=4)
    ax.scatter(pk[:, 0], pk[:, 1], s=70, marker="s", color=ORANGE, label="箱", zorder=5)
    ax.scatter([HUBA[0]], [HUBA[1]], s=120, marker="*", color=BLUE, label="親の盤", zorder=6)
    ax.add_patch(Rectangle((0, 0), W, H, fc="none", ec=INK, lw=0.8))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
    ax.set_xlabel("x（m）"); ax.set_ylabel("y（m）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_title(f"置き方1：つなげない機器は4つの角に残り、箱2つで覆える", fontsize=12)
    save(fig, "a2451_layout1_map.png", SRC)

    # 図2：つなげない機器の数
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(far_n.min() - 0.5, far_n.max() + 1.5, 1)
    ax.hist(far_n, bins=bins, color=BLUE, alpha=0.85)
    ax.axvline(main_res["formula_far_count"], color=INK, ls="--", lw=1.1)
    ax.text(main_res["formula_far_count"] - 0.4, ax.get_ylim()[1] * 0.97,
            f"面積の割合から出る目安\n100か所×30%＝{round_half_up(main_res['formula_far_count'], 0):.0f}か所", fontsize=9, va="top", ha="right")
    ax.set_xlabel("親の盤から50m を超える機器の数（置き方ごと、100か所のうち）"); ax.set_ylabel("置き方の数")
    ax.set_title(f"つなげない機器は平均{round_half_up(main_res['far_mean'], 3):.3f}か所")
    save(fig, "a2451_far_count_hist.png", SRC)

    # 図3：足りる箱の数の分かれ方
    names = [v[0] for v in variants]
    labels = ["上限50m", "上限40m", "上限60m", "塊の置き方", "箱の格子1m", "まっすぐの距離"]
    allres = [main_res] + [rob[k] for k in names[1:]]
    kmax = max(max(int(k) for k in r["boxes_dist"]) for r in allres)
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bottom = np.zeros(len(names))
    colors = [LIGHT, GRAY, BLUE, ORANGE, GREEN, INK, "#7d5ba6", "#c9a227", "#888888"]
    for k in range(0, kmax + 1):
        v = np.array([r["boxes_dist"].get(str(k), 0) for r in allres], float)
        if v.sum() == 0:
            continue
        ax.bar(labels, v, bottom=bottom, color=colors[k], label=f"{k}個")
        for i, (b0, vv) in enumerate(zip(bottom, v)):
            if vv >= 12:
                ax.text(i, b0 + vv / 2, f"{int(vv)}", ha="center", va="center", fontsize=8.5,
                        color="white" if k in (2, 3, 5) else INK)
        bottom += v
    ax.set_ylabel("置き方の数（200通りのうち）"); ax.set_ylim(0, 200)
    ax.legend(title="足りる箱", frameon=False, fontsize=8.5, title_fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("足りる箱の数は、上限と置き方で分かれる", fontsize=12)
    ax.tick_params(axis="x", labelsize=9.5)
    save(fig, "a2451_boxes_needed.png", SRC)

    with open(RES / "a2451_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: main_res[k] for k in ("far_mean", "far_q10", "far_q90", "formula_far_count", "boxes_mean",
                                                "boxes_dist", "layout1_boxes", "pairs_cover_whole_region",
                                                "single_box_covers_whole_region")}, ensure_ascii=False))
    for k, v in rob.items():
        print(k, v["far_mean"], v["formula_far_count"], v["boxes_dist"])
    print("field all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
