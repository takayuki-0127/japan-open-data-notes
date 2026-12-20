"""2454 機器を1か所足すたびにつなぎ直さず、いちばん近い1か所へつなぎ足していくと、100か所目にはつなぎ直した合計より何%長いのか？（配線の長さ）

企画138の共通の場（場の種2445）：一様の置き方200通りの先頭100か所、通路に沿う長さ（|dx|+|dy|）。
機器を番号順（引いた順）に1か所ずつ足し、そのときつながっている点（親の盤とそれまでの機器）のうち
いちばん近い1か所へつなぐ（つなぎ足し）。k か所目の合計を、先頭 k か所でつなぎ直したいちばん短い木の合計と比べる。
足す順を並べ替える確かめだけ、場面の種2454を使う（20通りの並べ替え。どの置き方にも同じ並べ替えを当てる）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, with_hub, mst, dmat, field_check, FIELD_EXPECTED, q_inv,
                    HUB, W, H, N_DEF, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2454
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の会場・工場の平面 100m×60m、企画138の共通の場（場の種2445）"
KS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def online(P, D=None):
    """番号順に足し、つながっている点のうちいちばん近い1か所へつなぐ。返り値：k か所目までの合計（k=1..n）、つなぎ先"""
    D = dmat(P) if D is None else D
    n = len(P) - 1
    add = np.empty(n); par = np.empty(n + 1, np.int64); par[0] = -1
    for i in range(1, n + 1):
        j = int(np.argmin(D[i, :i]))
        add[i - 1] = D[i, j]; par[i] = j
    return np.cumsum(add), par


def run(layouts, ks, order=None):
    """置き方ごとに、ks の各 k でつなぎ足しの合計といちばん短い木の合計を出す"""
    kmax = max(ks)
    on = np.empty((len(layouts), len(ks))); ms = np.empty_like(on)
    for r in range(len(layouts)):
        pts = layouts[r, :kmax] if order is None else layouts[r, :kmax][order]
        P = with_hub(pts); D = dmat(P)
        cum, _ = online(P, D)
        for a, k in enumerate(ks):
            on[r, a] = cum[k - 1]
            idx = np.arange(k + 1)
            ms[r, a] = mst(P[idx], D=D[np.ix_(idx, idx)])[0]
    return on, ms


def pack(on, ms, ks):
    res = {}
    for a, k in enumerate(ks):
        pct = 100 * (on[:, a] / ms[:, a] - 1)
        res[str(k)] = {"online_mean_m": float(on[:, a].mean()), "mst_mean_m": float(ms[:, a].mean()),
                       "longer_pct_of_means": float(100 * (on[:, a].mean() / ms[:, a].mean() - 1)),
                       "longer_pct_per_layout": summ(pct), "extra_m": summ(on[:, a] - ms[:, a])}
    return res


def main():
    t0 = time.time()
    uni, clu, lab = make_field()
    fc = field_check((uni, clu, lab))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED}}

    on_u, ms_u = run(uni, KS)
    by_k = pack(on_u, ms_u, KS)
    out["main"] = {"n": 100, "online_mean_m": by_k["100"]["online_mean_m"], "mst_mean_m": by_k["100"]["mst_mean_m"],
                   "longer_pct_of_means": by_k["100"]["longer_pct_of_means"],
                   "longer_pct_per_layout": by_k["100"]["longer_pct_per_layout"],
                   "extra_m": by_k["100"]["extra_m"],
                   "share_layouts_online_longer": float(np.mean(on_u[:, -1] > ms_u[:, -1] + 1e-9)),
                   "by_k_uniform": by_k}

    # 足した1か所ごとの線の長さ（置き方1。図1用）と、つなぎ足しの木
    P1 = with_hub(uni[0, :N_DEF]); cum1, par_on1 = online(P1)
    tot1, par_ms1, _ = mst(P1)

    # 確かめ
    rob = {}
    on_c, ms_c = run(clu, KS)
    rob["cluster"] = pack(on_c, ms_c, KS)
    rng = np.random.default_rng(NO)
    perm_rows = []
    for p in range(20):
        order = rng.permutation(N_DEF)
        on_p, ms_p = run(uni, (100,), order)
        pct = 100 * (on_p[:, 0] / ms_p[:, 0] - 1)
        perm_rows.append({"perm": p + 1, "first5": [int(v) + 1 for v in order[:5]], "online_mean_m": float(on_p.mean()),
                          "mst_mean_m": float(ms_p.mean()), "longer_pct_of_means": float(100 * (on_p.mean() / ms_p.mean() - 1)),
                          "longer_pct_per_layout_mean": float(pct.mean())})
    pp = np.array([r["longer_pct_of_means"] for r in perm_rows])
    rob["perm20"] = {"rows": perm_rows, "longer_pct_of_means_min": float(pp.min()), "longer_pct_of_means_max": float(pp.max()),
                     "longer_pct_of_means_mean": float(pp.mean()),
                     "mst_unchanged_maxabs_m": float(max(abs(r["mst_mean_m"] - by_k["100"]["mst_mean_m"]) for r in perm_rows))}
    ks300 = (100, 200, 300)
    on_3, ms_3 = run(uni, ks300)
    rob["to300"] = pack(on_3, ms_3, ks300)
    out["robust"] = rob

    # csv
    with open(RES / "by_k.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout_kind", "k", "online_mean_m", "mst_mean_m", "longer_pct_of_means", "longer_pct_per_layout_mean",
                    "longer_pct_q10", "longer_pct_q90"])
        for kind, d in (("uniform", by_k), ("cluster", rob["cluster"]), ("uniform_to300", rob["to300"])):
            for k, v in d.items():
                w.writerow([kind, k, f"{v['online_mean_m']:.6f}", f"{v['mst_mean_m']:.6f}", f"{v['longer_pct_of_means']:.6f}",
                            f"{v['longer_pct_per_layout']['mean']:.6f}", f"{v['longer_pct_per_layout']['q10']:.6f}",
                            f"{v['longer_pct_per_layout']['q90']:.6f}"])
    with open(RES / "perm20.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["perm", "first5_devices", "online_mean_m", "mst_mean_m", "longer_pct_of_means", "longer_pct_per_layout_mean"])
        for r in perm_rows:
            w.writerow([r["perm"], " ".join(map(str, r["first5"])), f"{r['online_mean_m']:.6f}", f"{r['mst_mean_m']:.6f}",
                        f"{r['longer_pct_of_means']:.6f}", f"{r['longer_pct_per_layout_mean']:.6f}"])
    with open(DATA / "layouts_online_vs_mst.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layout"] + [f"online_{k}_m" for k in KS] + [f"mst_{k}_m" for k in KS])
        for r in range(len(uni)):
            w.writerow([r + 1] + [f"{v:.6f}" for v in on_u[r]] + [f"{v:.6f}" for v in ms_u[r]])

    # 図1：k か所目での長さの割合（一様・塊）
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for d, col, lab_, dy in ((by_k, BLUE, "一様の置き方", -1.6), (rob["cluster"], ORANGE, "塊の置き方", 1.6)):
        x = [int(k) for k in d]; y = [d[k]["longer_pct_of_means"] for k in d]
        lo = [d[k]["longer_pct_per_layout"]["q10"] for k in d]; hi = [d[k]["longer_pct_per_layout"]["q90"] for k in d]
        ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(x, y, "o-", color=col, label=f"{lab_}（線は平均どうし、帯は置き方ごとの10%点〜90%点）")
        ax.text(x[-1] + 1.5, y[-1] + dy, f"{y[-1]:.1f}%", color=col, va="center", fontsize=10)
    ax.set_xlim(0, 110); ax.set_ylim(0, None)
    ax.set_xlabel("足した機器の数（k か所目）")
    ax.set_ylabel("つなぎ直した木より長い割合（%）")
    ax.set_title("つなぎ直さずに足していくと、k か所目には何%長いか", fontsize=12)
    ax.legend(fontsize=8.5, loc="lower right", frameon=False)
    save(fig, f"a{NO}_longer_by_k.png", SRC)

    # 図2：置き方1の2つの木
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, par, title, col in ((axes[0], par_on1, f"つなぎ足し（番号順） 合計 {cum1[-1]:.1f}m", ORANGE),
                                (axes[1], par_ms1, f"つなぎ直した木（いちばん短い木） 合計 {tot1:.1f}m", BLUE)):
        for i in range(1, len(P1)):
            a, b = P1[i], P1[par[i]]
            ax.plot([a[0], b[0], b[0]], [a[1], a[1], b[1]], color=col, lw=1.1)
        ax.scatter(P1[1:, 0], P1[1:, 1], s=9, color=INK, zorder=3)
        ax.scatter([HUB[0]], [HUB[1]], s=60, marker="s", color=INK, zorder=4)
        ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal")
        ax.set_title(title, fontsize=10.5); ax.set_xlabel("横 x（m）")
    axes[0].set_ylabel("縦 y（m）")
    fig.suptitle("置き方1（100か所）：同じ機器でもつなぎ方で線の合計が違う（■は親の盤）", fontsize=12)
    save(fig, f"a{NO}_two_trees_example.png", SRC)

    # 図3：置き方ごとの割合（100か所目）
    pct = 100 * (on_u[:, -1] / ms_u[:, -1] - 1)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.hist(pct, bins=np.arange(np.floor(pct.min() / 2.5) * 2.5, pct.max() + 2.5, 2.5), color=BLUE, edgecolor="white")
    ax.axvline(pct.mean(), color=ORANGE, lw=2)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.text(pct.mean(), ax.get_ylim()[1] * 0.98, f" 平均 {pct.mean():.1f}%", color=ORANGE, va="top")
    ax.set_xlabel("100か所目：つなぎ足しの合計がつなぎ直した木より長い割合（%）")
    ax.set_ylabel("置き方の数（200通り）")
    ax.set_title("置き方200通りでの分かれ方", fontsize=12)
    save(fig, f"a{NO}_longer_hist.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
