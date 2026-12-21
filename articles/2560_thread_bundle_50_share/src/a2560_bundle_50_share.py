"""2560 50本を束ねて1本が切れると残りが分を受け持つとき、束の切れる力は1本の平均の50倍より何%低く、受け持たないときとは何%違うのか？（糸の強さ）

企画147の共通の場（場の種2553）。10m の糸10,000本を番号の順に50本ずつ200束にする。
受け持つ＝切れていない糸で等しく分ける（小さい順 x(k)×(50−k＋1) の最大）、受け持たない＝50×いちばん弱い1本
（common.bundle_strength）。1本の平均＝10,000本の平均。
式の値として、本数をとても多くしたときの1本あたりの束の力＝max_x x×（切れる力が x 以上の糸の割合）も並べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, bundle_strength, q_inv, FIELD_EXPECTED, USE_LENGTH,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2560）。企画147の共通の場、乱数 seed 2553"
M = 50
SIZES = (1, 2, 4, 5, 8, 10, 20, 25, 40, 50)
N_PERM = 100


def bundles(x, m):
    B = x.reshape(-1, m)
    sh, ns = bundle_strength(B, True), bundle_strength(B, False)
    base = m * x.mean()
    return sh, ns, {"bundle_size": m, "n_bundles": int(B.shape[0]), "single_mean": float(x.mean()),
                    "m_times_mean": float(base), "share_mean": float(sh.mean()), "noshare_mean": float(ns.mean()),
                    "share_below_m_times_mean_pct": float((1 - sh.mean() / base) * 100),
                    "noshare_below_m_times_mean_pct": float((1 - ns.mean() / base) * 100),
                    "share_above_noshare_pct": float((sh.mean() / ns.mean() - 1) * 100),
                    "share_per_thread": float(sh.mean() / m), "noshare_per_thread": float(ns.mean() / m),
                    "share_q10": float(q_inv(sh, 0.1)), "share_q90": float(q_inv(sh, 0.9)),
                    "noshare_q10": float(q_inv(ns, 0.1)), "noshare_q90": float(q_inv(ns, 0.9)),
                    "share_min": float(sh.min()), "share_max": float(sh.max())}


def limit_per_thread(x):
    """式：本数をとても多くしたときの1本あたりの束の力＝max_x x×（切れる力が x 以上の割合）"""
    s = np.sort(x)
    k = np.arange(s.size, 0, -1) / s.size
    v = s * k
    i = int(v.argmax())
    return float(v[i]), float(s[i]), float(k[i])


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    S = F["S"]
    x10m = pieces(S, USE_LENGTH)[:, 0].copy()
    x1m = pieces(S, 100)[:, 0].copy()          # 各糸の先頭1m
    del F, S

    sh10, ns10, main_res = bundles(x10m, M)
    lim, at, frac = limit_per_thread(x10m)
    main_res.update({"formula_limit_per_thread": lim, "formula_limit_at_strength": at, "formula_limit_share_alive": frac,
                     "formula_limit_below_mean_pct": float((1 - lim / x10m.mean()) * 100),
                     "single_sd": float(x10m.std()), "single_min": float(x10m.min()),
                     "single_q01": float(q_inv(x10m, 0.01))})
    out["main"] = main_res
    sh1, ns1, r1m = bundles(x1m, M)
    lim1, at1, frac1 = limit_per_thread(x1m)
    r1m.update({"formula_limit_per_thread": lim1, "formula_limit_at_strength": at1, "formula_limit_share_alive": frac1,
                "formula_limit_below_mean_pct": float((1 - lim1 / x1m.mean()) * 100), "single_sd": float(x1m.std())})
    out["robust_1m"] = r1m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：本数を変える（10m・1m）、束の分け方を並べかえる ----
    sizes = []
    for L, x in (("10m", x10m), ("1m", x1m)):
        for m in SIZES:
            r = bundles(x, m)[2]
            sizes.append({"length": L, **{k: r[k] for k in ("bundle_size", "n_bundles", "m_times_mean", "share_mean", "noshare_mean",
                                                            "share_below_m_times_mean_pct", "noshare_below_m_times_mean_pct",
                                                            "share_above_noshare_pct", "share_per_thread", "noshare_per_thread")}})
    out["by_size"] = sizes
    rng = np.random.default_rng(2560)
    perm = []
    for i in range(N_PERM):
        p = rng.permutation(x10m.size)
        r = bundles(x10m[p], M)[2]
        perm.append({"perm": i + 1, "share_mean": r["share_mean"], "noshare_mean": r["noshare_mean"],
                     "share_below_m_times_mean_pct": r["share_below_m_times_mean_pct"],
                     "share_above_noshare_pct": r["share_above_noshare_pct"]})
    pa = lambda k: np.array([p[k] for p in perm])
    out["robust_perm"] = {"n_perm": N_PERM, **{f"{k}_{s}": float(f(pa(k))) for k in ("share_below_m_times_mean_pct", "share_above_noshare_pct", "share_mean")
                                                for s, f in (("mean", np.mean), ("min", np.min), ("max", np.max))}}
    print("perm", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2560_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_size.csv", sizes)
    wcsv(RES / "robust_perm.csv", perm)
    with open(DATA / "bundles_10m_50.csv", "w", encoding="utf-8") as f:
        f.write("bundle,share,noshare,sum_of_50,min_single\n")
        B = x10m.reshape(-1, M)
        for i in range(B.shape[0]):
            f.write(f"{i + 1},{sh10[i]:.6f},{ns10[i]:.6f},{B[i].sum():.6f},{B[i].min():.6f}\n")

    # ---- 図1：50本の束の力の比べ（10m・1m） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, r, tt in ((axes[0], main_res, "10m の糸を50本"), (axes[1], r1m, "1m の糸を50本（確かめ）")):
        v = [r["m_times_mean"], r["share_mean"], r["noshare_mean"]]
        ax.bar([0, 1, 2], v, color=[GRAY, BLUE, ORANGE], width=0.6)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, f"{vv:,.2f}", ha="center", fontsize=9)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["1本の平均\n×50", "受け持つ", "受け持たない"], fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.15); ax.set_title(tt, fontsize=12)
        ax.set_ylabel("束の切れる力（200束の平均）")
    fig.suptitle("束の力は「1本の平均×50」に届かない", y=1.02)
    save(fig, "a2560_bundle_50.png", SRC + "。番号の順に50本ずつ200束")

    # ---- 図2：本数と1本あたりの束の力 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for L, x, c in (("10m", x10m, BLUE), ("1m", x1m, GREEN)):
        rows = [r for r in sizes if r["length"] == L]
        ms = [r["bundle_size"] for r in rows]
        ax.plot(ms, [r["share_per_thread"] / x.mean() * 100 for r in rows], "o-", color=c, lw=2, label=f"{L}・受け持つ")
        ax.plot(ms, [r["noshare_per_thread"] / x.mean() * 100 for r in rows], "s--", color=c, lw=1.2, alpha=0.8, label=f"{L}・受け持たない")
    ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels([str(m) for m in SIZES])
    ax.set_ylim(0, 105)
    ax.set_xlabel("束ねる本数（目盛りは対数）"); ax.set_ylabel("束の力÷（本数×1本の平均）（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("本数が増えるほど1本あたりは下がり、1m では受け持つかどうかの差が大きい")
    save(fig, "a2560_by_size.png", SRC + "。どの本数も10,000本を番号の順に分けた")

    # ---- 図3：200束の分かれ方（10m・50本） ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    lo = np.floor(min(ns10.min(), sh10.min()) / 50) * 50
    b = np.arange(lo, np.ceil(max(ns10.max(), sh10.max()) / 10) * 10 + 10.1, 10.0)
    ax.hist(ns10, bins=b, color=ORANGE, alpha=0.75, label="受け持たない（50×いちばん弱い1本）")
    ax.hist(sh10, bins=b, color=BLUE, alpha=0.75, label="受け持つ")
    ax.axvline(main_res["m_times_mean"], color=GRAY, lw=1.5, ls="--")
    ax.set_xlim(lo, 1950)
    ax.text(main_res["m_times_mean"] - 5, ax.get_ylim()[1] * 0.9, f"1本の平均×50\n{main_res['m_times_mean']:,.2f}",
            ha="right", va="top", fontsize=9, color=INK)
    ax.set_xlabel("束の切れる力（10m の糸を50本）"); ax.set_ylabel("束の数（200束のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("200束のどれも「1本の平均×50」より低い")
    save(fig, "a2560_hist_bundles.png", SRC + "。10刻みの束の数")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
