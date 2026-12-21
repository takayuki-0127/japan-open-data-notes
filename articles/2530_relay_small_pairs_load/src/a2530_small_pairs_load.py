"""2530 組ごとに直接送ると、1日の量が便の上限の1割に満たない組は何%あり、1便に積む割合の平均は何%なのか？（中継の拠点）

企画145の共通の場（場の種2529）。直接・決まった時刻の便（出す所を毎日18時）・要るだけの台数。
「1日の量」＝組ごとの90日の1日平均（実際に出た荷の数）。「量の少ない組」＝それが上限40個の1割（4個）に満たない組。
「1便に積む割合の平均」＝積んだ荷の合計÷（便の数×40）。
確かめ：見込みの lam で数える、量の少ない組と多い組に分けた積む割合、場を作り直す（seed 253001〜253005）、lam の中央値を2・5個に変える。
この場面は場面の乱数を使わない（場を作り直す確かめだけ make_field(seed=2530×100+k)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, field_check, pair_mean, q_inv, round_half_up, FIELD_EXPECTED, CAP, SMALL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2530）。企画145の共通の場、乱数 seed 2529"


def pair_trips(F):
    """組ごとの便の数と積んだ荷（直接・決まった時刻・要るだけの台数：日ごとに ceil(荷の数÷40) 台）"""
    return np.ceil(F["n"] / CAP).sum(0), F["n"].sum(0)


def measure(F):
    a = simulate(F, "direct")
    pm = pair_mean(F); small = pm < SMALL
    tr, it = pair_trips(F)
    d = F["days"]
    ls = it[small].sum() / (tr[small].sum() * CAP); ll = it[~small].sum() / (tr[~small].sum() * CAP)
    return {"pairs": int(pm.size), "small_pairs": int(small.sum()), "small_pairs_pct": 100 * small.mean(),
            "small_pairs_by_lam_pct": 100 * float((F["lam"] < SMALL).mean()),
            "direct_load_pct": 100 * a["load"], "direct_trips_per_day": a["trips"] / d,
            "load_per_trip_median": float(q_inv(a["n_loads"], 0.5)),
            "small_load_pct": 100 * ls, "large_load_pct": 100 * ll,
            "small_trips_per_day": tr[small].sum() / d, "large_trips_per_day": tr[~small].sum() / d,
            "small_items_share_pct": 100 * it[small].sum() / it.sum(), "small_trips_share_pct": 100 * tr[small].sum() / tr.sum(),
            "trips_check_equal": bool(tr.sum() == a["trips"]),
            "pair_mean_median": float(np.median(pm)), "pair_mean_mean": float(pm.mean())}, a, pm, small, tr, it


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    m, A, pm, small, tr, it = measure(F)
    # 便ごとの積んだ数の分かれ方
    nl = A["n_loads"]
    m["trips_with_1_item_pct"] = 100 * float((nl == 1).mean())
    m["trips_le_4_items_pct"] = 100 * float((nl <= 4).mean())
    m["trips_full_40_pct"] = 100 * float((nl == CAP).mean())
    m["pairs_load_below_10pct"] = int(((it / (tr * CAP)) < 0.1).sum())
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    rob = []
    for name, G in [("共通の場（主な値）", None)] + [(f"場を作り直す seed {2530 * 100 + k}", make_field(seed=2530 * 100 + k)) for k in range(1, 6)] + \
                   [("1日の量の見込みの中央値 2個", make_field(lam_median=2)), ("1日の量の見込みの中央値 5個", make_field(lam_median=5))]:
        r = m if G is None else measure(G)[0]
        rob.append({"variant": name, **{k: r[k] for k in ("small_pairs", "small_pairs_pct", "small_pairs_by_lam_pct", "direct_load_pct",
                                                           "small_load_pct", "large_load_pct", "small_items_share_pct", "small_trips_share_pct",
                                                           "direct_trips_per_day")}})
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    with open(RES / "a2530_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = list(rob[0].keys())
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    with open(DATA / "pairs.csv", "w", encoding="utf-8") as f:
        f.write("pair,orig,dest,lam,mean_per_day,small,items_90d,trips_90d,load\n")
        for p in range(pm.size):
            f.write(f"{p},{p // 20},{p % 20},{F['lam'][p]:.6f},{pm[p]:.6f},{int(small[p])},{int(it[p])},{int(tr[p])},{it[p] / (tr[p] * CAP):.6f}\n")
    with open(DATA / "loads_hist.csv", "w", encoding="utf-8") as f:
        f.write("items_on_trip,trips_90d\n")
        cnt = np.bincount(nl.astype(int), minlength=CAP + 1)
        for k in range(1, CAP + 1):
            f.write(f"{k},{int(cnt[k])}\n")

    # ---- 図1：組ごとの1日の量 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    bins = np.logspace(np.log10(max(pm.min(), 0.05)), np.log10(pm.max() * 1.01), 30)
    ax.hist(pm[small], bins=bins, color=ORANGE, label=f"1割（4個）に満たない組 {m['small_pairs']}組")
    ax.hist(pm[~small], bins=bins, color=BLUE, label=f"4個以上の組 {400 - m['small_pairs']}組")
    ax.axvline(SMALL, color=INK, ls="--", lw=1.1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.text(SMALL * 1.06, ax.get_ylim()[1] * 0.97, "上限40個の1割＝4個", fontsize=9, va="top")
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("組ごとの1日の量（90日の平均、個。目盛りは対数）"); ax.set_ylabel("組の数")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title(f"400組のうち {round_half_up(m['small_pairs_pct'], 2):.2f}% が1日4個に満たない", fontsize=12)
    save(fig, "a2530_pair_mean_hist.png", SRC)

    # ---- 図2：組ごとの積む割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ld = 100 * it / (tr * CAP)
    ax.scatter(pm[small], ld[small], s=12, color=ORANGE, label="1日4個に満たない組")
    ax.scatter(pm[~small], ld[~small], s=12, color=BLUE, label="4個以上の組")
    ax.axhline(m["direct_load_pct"], color=INK, ls="--", lw=1.1)
    ax.text(0.12, m["direct_load_pct"] + 2.5, f"全部の便で {round_half_up(m['direct_load_pct'], 2):.2f}%", fontsize=9)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("組ごとの1日の量（90日の平均、個。目盛りは対数）"); ax.set_ylabel("その組の便に積む割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("毎日18時に出すと、量の少ない組の便はほとんど空で走る", fontsize=12)
    save(fig, "a2530_pair_load.png", SRC + "。積む割合＝積んだ荷の合計÷（便の数×40）")

    # ---- 図3：荷の割合と便の割合 ----
    fig, ax = plt.subplots(figsize=(8, 3.6))
    vals = [(m["small_items_share_pct"], 100 - m["small_items_share_pct"]), (m["small_trips_share_pct"], 100 - m["small_trips_share_pct"])]
    for i, (a, b) in enumerate(vals):
        ax.barh(i, a, color=ORANGE, height=0.5); ax.barh(i, b, left=a, color=BLUE, height=0.5)
        ax.text(a / 2, i, f"{round_half_up(a, 2):.2f}%", ha="center", va="center", color="white", fontsize=10)
        ax.text(a + b / 2, i, f"{round_half_up(b, 2):.2f}%", ha="center", va="center", color="white", fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["荷（90日）", "便（90日）"])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("割合（%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=ORANGE, label="1日4個に満たない組"), Patch(color=BLUE, label="4個以上の組")],
              frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("量の少ない組は、荷は4分の1足らずなのに便は半分あまり", fontsize=12, pad=26)
    save(fig, "a2530_items_vs_trips.png", SRC + "。直接・毎日18時の便・要るだけの台数", y=-0.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
