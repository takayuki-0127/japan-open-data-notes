"""2568 要る数がそろった16拠点と、3個の拠点1つと0.2個の拠点15か所とで、まとめたときに減る予備の割合はどれだけ違うのか？（予備の置き分け）

企画148の共通の場（場の種2565）。そろった16拠点＝共通の場（平均1）。まぜた16拠点＝make_demand(mu=[3.0]+[0.2]*15)
（S01 が3個、S02〜S16 が0.2個、合計1日6個。同じ種2565で引き直すので、平均1の場とは別の乱数）。
減る割合＝1−まとめた S÷分けた合計。S は式（common.need_S）で決め、シミュレーション（360日を1,000回）で確かめる。
場を作り直す確かめだけ make_demand(mu=まぜた16拠点, seed=256801〜256805) を使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, protect, short_rate, need_S, short_days, field_check, FIELD_EXPECTED,
                    N_SITES, MU, TARGET, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2568
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
EVEN = [1.0] * 16
MIX = [3.0] + [0.2] * 15
SAME_TOTAL = [6.0 / 16] * 16
TWO_BIG = [3.0, 3.0] + [0.2] * 14


def setup(name, mus, target=TARGET):
    mus = list(mus)
    kmean = float(protect().mean())
    cache = {}
    S = []
    for m in mus:
        if m not in cache:
            cache[m] = need_S(m, target=target)
        S.append(cache[m])
    sep = int(sum(S)); tot = float(sum(mus))
    sp = need_S(tot, target=target)
    rate_sep = float(np.mean([short_rate(s, m) for s, m in zip(S, mus)]))
    return {"setup": name, "target_pct": 100 * target, "total_mu": tot, "n_big": sum(1 for m in mus if m > 1.0),
            "S_by_mu": {f"{m:g}": s for m, s in cache.items()}, "S_sep_total": sep, "S_pool": sp,
            "cut_pct": 100 * (1 - sp / sep), "ratio_sep_pool": sep / sp,
            "mean_need_total": tot * kmean, "buffer_sep": sep - tot * kmean, "buffer_pool": sp - tot * kmean,
            "rate_sep_formula_pct": 100 * rate_sep, "rate_pool_formula_pct": 100 * short_rate(sp, tot)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    ev = setup("そろった16拠点（どれも1個）", EVEN)
    mx = setup("まぜた16拠点（3個が1つ・0.2個が15）", MIX)
    st = setup("合計6でそろえた16拠点（どれも0.375個）", SAME_TOTAL)
    tb = setup("3個の拠点を2つ（3個が2つ・0.2個が14）", TWO_BIG)

    dem = make_demand(mu=MIX)
    Smix = np.array([need_S(m) for m in MIX])
    sep = short_days(dem, Smix)
    pool = short_days(dem.sum(axis=2), mx["S_pool"])
    sim_mix = {"rate_sep_sim_pct": 100 * float(sep.mean()), "rate_pool_sim_pct": 100 * float(pool.mean()),
               "rate_S01_sim_pct": 100 * float(sep[:, :, 0].mean()), "rate_small_sim_pct": 100 * float(sep[:, :, 1:].mean()),
               "rate_S01_formula_pct": 100 * short_rate(Smix[0], MIX[0]), "rate_small_formula_pct": 100 * short_rate(Smix[1], MIX[1]),
               "dem_mean_S01": float(dem[:, 21:, 0].mean()), "dem_mean_small": float(dem[:, 21:, 1:].mean())}
    del dem, sep, pool
    dem = make_demand()
    sim_even = {"rate_sep_sim_pct": 100 * float(short_days(dem, ev["S_by_mu"]["1"]).mean()),
                "rate_pool_sim_pct": 100 * float(short_days(dem.sum(axis=2), ev["S_pool"]).mean())}
    del dem
    out["main"] = {"even": ev, "mix": mx, "diff_cut_pt": mx["cut_pct"] - ev["cut_pct"], "sim_mix": sim_mix, "sim_even": sim_even,
                   "mix_S01_part": int(Smix[0]), "mix_small_part": int(Smix[1:].sum())}
    print("main", round(time.time() - t0, 1))

    var = [ev, mx, st, tb]
    for t in (0.01, 0.05):
        var.append(setup(f"そろった16拠点・上限{int(t * 100)}%", EVEN, t))
        var.append(setup(f"まぜた16拠点・上限{int(t * 100)}%", MIX, t))
    out["variants"] = var

    rs = []
    for kk in range(1, 6):
        d2 = make_demand(mu=MIX, seed=NO * 100 + kk)
        rs.append({"seed": NO * 100 + kk, "rate_sep_sim_pct": 100 * float(short_days(d2, Smix).mean()),
                   "rate_pool_sim_pct": 100 * float(short_days(d2.sum(axis=2), mx["S_pool"]).mean())})
        del d2
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rr, skip=()):
        with open(path, "w", encoding="utf-8") as f:
            ks = [k for k in rr[0].keys() if k not in skip]; f.write(",".join(ks) + "\n")
            for x in rr:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "variants.csv", var, skip=("S_by_mu",))
    wcsv(RES / "reseed.csv", rs)
    wcsv(DATA / "site_S_mix.csv", [{"site": f"S{i + 1:02d}", "mu": MIX[i], "S": int(Smix[i]),
                                    "S_even": ev["S_by_mu"]["1"]} for i in range(N_SITES)])

    # ---- 図1：置き方ごとの減る割合 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    four = [ev, mx, st, tb]
    labs = ["そろった16拠点\n（どれも1個）", "まぜた16拠点\n（3個×1・0.2個×15）", "合計6でそろえた\n（どれも0.375個）",
            "3個の拠点を2つ\n（3個×2・0.2個×14）"]
    x = np.arange(4)
    ax.bar(x, [v["cut_pct"] for v in four], color=[BLUE, ORANGE, LIGHT, LIGHT], width=0.6)
    for xi, v in zip(x, four):
        ax.text(xi, v["cut_pct"] + 0.8, f"{v['cut_pct']:.2f}%\n（{v['S_sep_total']}→{v['S_pool']}個）", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0, 45); ax.set_ylabel("まとめたときに減る予備の割合（%）")
    ax.set_title(f"まぜた16拠点は{mx['cut_pct']:.2f}%減り、合計6でそろえると{st['cut_pct']:.2f}%減る")
    save(fig, f"a{NO}_cut_by_setup.png", SRC + "。S は式で決めた値（足りない日2%以下）", y=-0.04)

    # ---- 図2：分けた合計とまとめた S の内わけ ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), sharey=True)
    for ax, v, title in [(axes[0], ev, "そろった16拠点"), (axes[1], mx, "まぜた16拠点")]:
        mean_part = v["mean_need_total"]
        ax.bar([0, 1], [mean_part, mean_part], color=LIGHT, width=0.55, label="守る日数の要る数の平均")
        ax.bar([0, 1], [v["buffer_sep"], v["buffer_pool"]], bottom=[mean_part, mean_part], color=BLUE, width=0.55,
               label="ばらつきに備える分")
        for i, (tot, bf) in enumerate([(v["S_sep_total"], v["buffer_sep"]), (v["S_pool"], v["buffer_pool"])]):
            ax.text(i, tot + 4, f"{tot}個", ha="center", fontsize=9.5)
            ax.text(i, mean_part + bf / 2, f"{bf:g}個", ha="center", va="center", fontsize=8.5, color="white")
            ax.text(i, mean_part / 2, f"{mean_part:g}個", ha="center", va="center", fontsize=8.5, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["分けて置く", "1か所にまとめる"])
        ax.set_title(f"{title}（{v['cut_pct']:.2f}%減る）", fontsize=11)
    axes[0].set_ylabel("予備の合計（個）"); axes[0].set_ylim(0, 310)
    axes[1].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("まぜた16拠点は、要る数の合計が小さく、ばらつきに備える分の割合が大きい", y=1.02)
    save(fig, f"a{NO}_parts.png", SRC + "。守る日数の平均9日×1日の要る数の合計", y=-0.03)

    # ---- 図3：上限を変える ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    tl = [1, 2, 5]
    e = [next(v for v in var if v["total_mu"] == 16.0 and v["target_pct"] == t) for t in tl]
    m = [next(v for v in var if v["setup"].startswith("まぜた") and v["target_pct"] == t) for t in tl]
    xx = np.arange(3); w = 0.36
    ax.bar(xx - w / 2, [v["cut_pct"] for v in e], w, color=BLUE, label="そろった16拠点")
    ax.bar(xx + w / 2, [v["cut_pct"] for v in m], w, color=ORANGE, label="まぜた16拠点")
    for i in range(3):
        ax.text(xx[i] - w / 2, e[i]["cut_pct"] + 0.6, f"{e[i]['cut_pct']:.2f}%", ha="center", fontsize=8.5)
        ax.text(xx[i] + w / 2, m[i]["cut_pct"] + 0.6, f"{m[i]['cut_pct']:.2f}%", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([f"上限{t}%" for t in tl])
    ax.set_ylim(0, 45); ax.set_ylabel("まとめたときに減る予備の割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("上限を変えても、まぜた16拠点のほうが多く減る")
    save(fig, f"a{NO}_cut_by_target.png", SRC + "。S は式で決めた値")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
