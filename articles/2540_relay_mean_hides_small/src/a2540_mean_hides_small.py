"""2540 届くまでの時間を全部の荷の平均で比べると直接と中継の差は何時間なのに、量の少ない組だけで比べると何時間に開くのか？（中継の拠点）

企画145の共通の場（場の種2529）：架空の地域、出す所20か所・届け先20か所（400組）、90日、荷169,484個。
直接・中継1か所とも満杯で出る便（40個そろった時に出る。90日の終わりまでにそろわない荷は出ない）で、届くまでの時間の平均を、
全部の荷・量の少ない組（247組）の荷・量の多い組の荷で比べる。平均は出た荷で数え、出なかった荷の数を書く。
確かめ：出なかった荷を90日の終わりまで待ったとして数える、60日目までにできた荷だけ、決まった時刻の便、中央値で比べる、場の作り直し（seed 254001〜254005）。
場面の乱数は使わない（場面の種2540は使っていない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, pair_mean, field_check, FIELD_EXPECTED, q_inv, SMALL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2540）。企画145の共通の場、乱数 seed 2529"


def groups(F):
    small_item = (pair_mean(F) < SMALL)[F["pair"]]
    return {"all": np.ones(F["t"].size, bool), "small": small_item, "large": ~small_item}


def cmp_mean(F, a, b, stat="mean", fill=False, extra=None):
    """直接 a と中継 b の届くまでの時間を、組の量で分けて比べる"""
    G = groups(F); res = {}
    la, lb = a["lead"].copy(), b["lead"].copy()
    if fill:   # 出なかった荷は90日の終わりまで待ったとする
        end = F["days"] * 24.0
        la[np.isnan(la)] = end - F["t"][np.isnan(la)]
        lb[np.isnan(lb)] = end - F["t"][np.isnan(lb)]
    for k, m in G.items():
        if extra is not None:
            m = m & extra
        x, y = la[m], lb[m]
        f = (lambda v: float(np.nanmean(v))) if stat == "mean" else (lambda v: float(q_inv(v, 0.5)))
        res[k] = {"items": int(m.sum()), "direct": f(x), "relay": f(y), "diff": f(x) - f(y),
                  "not_shipped_direct": int(np.isnan(x).sum()), "not_shipped_relay": int(np.isnan(y).sum())}
    res["widen_ratio"] = res["small"]["diff"] / res["all"]["diff"]
    return res


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    days = F["days"]
    C = simulate(F, "direct", "full"); Bf = simulate(F, "relay", "full")
    A = simulate(F, "direct"); B = simulate(F, "relay")
    G = groups(F)
    main_ = cmp_mean(F, C, Bf)
    main_["small_item_share"] = float(G["small"].mean())
    main_["small_pairs"] = int((pair_mean(F) < SMALL).sum())
    # 全部の平均＝少ない組の平均と多い組の平均を、出た荷の数で重みをつけた平均（直接）
    shipped_d = ~np.isnan(C["lead"])
    w_small = float((shipped_d & G["small"]).sum() / shipped_d.sum())
    main_["direct_weight_small_shipped"] = w_small
    main_["direct_weighted_check"] = w_small * main_["small"]["direct"] + (1 - w_small) * main_["large"]["direct"] - main_["all"]["direct"]
    main_["full_trips_per_day"] = {"direct": C["trips"] / days, "relay": Bf["trips"] / days}
    main_["full_load"] = {"direct": C["load"], "relay": Bf["load"]}
    out["main"] = main_
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    out["fill_end"] = cmp_mean(F, C, Bf, fill=True)
    out["first60"] = cmp_mean(F, C, Bf, extra=F["day"] < 60)
    out["median_full"] = cmp_mean(F, C, Bf, stat="median")
    fx = cmp_mean(F, A, B)          # 決まった時刻の便（中継−直接が正）
    out["fixed"] = fx
    out["fixed_median"] = cmp_mean(F, A, B, stat="median")
    print("checks", round(time.time() - t0, 1))

    rob = []
    for k in range(1, 6):
        sd = 2540 * 100 + k
        H = make_field(seed=sd)
        c, bf = simulate(H, "direct", "full"), simulate(H, "relay", "full")
        r = cmp_mean(H, c, bf)
        rob.append({"variant": f"場を作り直す（seed {sd}）", "seed": sd, "n_items": int(H["t"].size),
                    "small_pairs": int((pair_mean(H) < SMALL).sum()),
                    "all_direct": r["all"]["direct"], "all_relay": r["all"]["relay"], "all_diff": r["all"]["diff"],
                    "small_direct": r["small"]["direct"], "small_relay": r["small"]["relay"], "small_diff": r["small"]["diff"],
                    "large_diff": r["large"]["diff"], "widen_ratio": r["widen_ratio"],
                    "not_shipped_direct": r["all"]["not_shipped_direct"], "not_shipped_relay": r["all"]["not_shipped_relay"]})
        del H
    out["reseed"] = rob
    out["reseed_range"] = {k: [min(r[k] for r in rob), max(r[k] for r in rob)] for k in ("all_diff", "small_diff", "widen_ratio")}
    print("reseed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2540_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")

    vrows = []
    for nm, key in (("満杯の便・平均（主な比べ）", "main"), ("満杯の便・出なかった荷を90日の終わりまで待ったとする", "fill_end"),
                    ("満杯の便・60日目までにできた荷", "first60"), ("満杯の便・中央値", "median_full"),
                    ("決まった時刻の便・平均", "fixed"), ("決まった時刻の便・中央値", "fixed_median")):
        r = out[key]
        vrows.append({"variant": nm, **{f"{g}_{s}": r[g][s] for g in ("all", "small", "large") for s in ("direct", "relay", "diff")},
                      "not_shipped_direct": r["all"]["not_shipped_direct"], "not_shipped_relay": r["all"]["not_shipped_relay"]})
    wcsv(RES / "by_variant.csv", vrows)
    wcsv(RES / "robust.csv", rob)
    pm = pair_mean(F)
    prow = []
    for p in range(400):
        m = F["pair"] == p
        prow.append({"pair": p + 1, "items_per_day": float(pm[p]), "small": int(pm[p] < SMALL), "items": int(m.sum()),
                     "direct_full_mean": float(np.nanmean(C["lead"][m])) if (~np.isnan(C["lead"][m])).any() else float("nan"),
                     "relay_full_mean": float(np.nanmean(Bf["lead"][m])) if (~np.isnan(Bf["lead"][m])).any() else float("nan"),
                     "direct_not_shipped": int(np.isnan(C["lead"][m]).sum()), "relay_not_shipped": int(np.isnan(Bf["lead"][m]).sum())})
    wcsv(DATA / "pairs_full.csv", prow)
    out["main"]["direct_pairs_none_shipped"] = int(sum(r["direct_not_shipped"] == r["items"] for r in prow))
    out["main"]["relay_pairs_none_shipped"] = int(sum(r["relay_not_shipped"] == r["items"] for r in prow))
    with open(RES / "a2540_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：全部・少ない組・多い組の平均（満杯の便） ----
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    gl = [("all", "全部の荷"), ("small", "量の少ない組の荷"), ("large", "量の多い組の荷")]
    x = np.arange(3)
    dv = [main_[g]["direct"] for g, _ in gl]; rv = [main_[g]["relay"] for g, _ in gl]
    ax.bar(x - 0.18, dv, width=0.34, color=GRAY, label="直接（満杯で出る）")
    ax.bar(x + 0.18, rv, width=0.34, color=ORANGE, label="中継1か所（満杯で出る）")
    for i, (g, _) in enumerate(gl):
        ax.text(x[i] - 0.18, dv[i] + 3, f"{dv[i]:.1f}", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, rv[i] + 3, f"{rv[i]:.1f}", ha="center", fontsize=9)
        ax.text(x[i], max(dv[i], rv[i]) + 22, f"差 {main_[g]['diff']:.1f}時間", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{nm}\n（{main_[g]['items']:,}個）" for g, nm in gl], fontsize=9.5)
    ax.set_ylim(0, max(dv) * 1.25); ax.set_ylabel("届くまでの時間の平均（時間）")
    ax.set_title("全部の平均では差75時間、量の少ない組だけでは220時間")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2540_mean_by_group.png", SRC)

    # ---- 図2：組ごとの平均（横軸は組の1日平均） ----
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    pmv = np.array([r["items_per_day"] for r in prow]); dvv = np.array([r["direct_full_mean"] for r in prow])
    rvv = np.array([r["relay_full_mean"] for r in prow]); nsh = np.array([r["direct_not_shipped"] for r in prow])
    ok = ~np.isnan(dvv)
    ax.scatter(pmv[ok], dvv[ok], s=12, color=GRAY, alpha=0.8, label="直接（組ごとの平均）")
    ax.scatter(pmv, rvv, s=12, color=ORANGE, alpha=0.8, label="中継1か所（組ごとの平均）")
    ax.axvline(SMALL, color=INK, lw=0.8, ls="--")
    ax.text(SMALL * 1.08, 380, "量の少ない組の線（1日4個）", fontsize=8.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 4, 10, 20, 50]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "4", "10", "20", "50"])
    ax.set_yticks([10, 20, 50, 100, 200, 500, 1000]); ax.set_yticklabels(["10", "20", "50", "100", "200", "500", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("組の1日平均の荷の数（対数の目盛り）"); ax.set_ylabel("届くまでの時間の平均（時間、対数の目盛り）")
    ax.set_title("直接の満杯の便は、量の少ない組ほど長く待つ", fontsize=12)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, "a2540_by_pair.png", SRC)

    # ---- 図3：置き方を変えた確かめ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    lab = ["満杯・平均\n（主な比べ）", "満杯・出ない荷を\n終わりまで待つ", "満杯・60日目\nまでの荷", "満杯・中央値", "決まった時刻\n・平均"]
    rows = vrows[:5]
    sgn = [1, 1, 1, 1, -1]   # 決まった時刻の便は中継のほうが長い（中継−直接で示す）
    a_ = [s * r["all_diff"] for s, r in zip(sgn, rows)]; s_ = [s * r["small_diff"] for s, r in zip(sgn, rows)]
    x = np.arange(5)
    ax.bar(x - 0.18, a_, width=0.34, color=BLUE, label="全部の荷で比べた差")
    ax.bar(x + 0.18, s_, width=0.34, color=ORANGE, label="量の少ない組だけで比べた差")
    for i in range(5):
        ax.text(x[i] - 0.18, a_[i] + 3, f"{a_[i]:.1f}", ha="center", fontsize=8.5)
        ax.text(x[i] + 0.18, s_[i] + 3, f"{s_[i]:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.5)
    ax.set_ylim(0, max(s_) * 1.2); ax.set_ylabel("差（時間）")
    ax.set_title("差の開き方は置き方しだい（決まった時刻の便は中継−直接）", fontsize=12)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "a2540_variants.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
