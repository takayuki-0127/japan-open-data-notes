"""2537 届け先ごとに荷を1日ためてから出す決まりを入れると、1便に積む割合は何ポイント上がり、届くまでの時間は何時間延びるのか？（中継の拠点）

企画145の共通の場（場の種2529）：架空の地域、出す所20か所・届け先20か所（400組）、90日、荷169,484個。
直接（決まった時刻の便、要るだけの台数）で、組ごとの便を毎日18時（every=1）と、2日に1回の18時（every=2＝1日ためてから出す）で比べる。
確かめ：2日ためる（every=3）、量の少ない組・多い組に分ける、中継1か所の便と比べる、場の作り直し（seed 253701〜253705）。
場面の乱数は使わない（場面の種2537は使っていない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, pair_mean, field_check, FIELD_EXPECTED, q_inv, SMALL, CAP,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2537）。企画145の共通の場、乱数 seed 2529"


def subset(F, m):
    """荷の一部（m が真の荷）だけを残した場（組・座標・日数はそのまま）"""
    return {k: (v[m] if isinstance(v, np.ndarray) and v.shape == F["t"].shape else v) for k, v in F.items()}


def summ(F, r):
    lead = r["lead"]
    return {"trips_per_day": r["trips"] / F["days"], "load": r["load"], "median": float(q_inv(lead, 0.5)),
            "mean": float(np.nanmean(lead)), "q90": float(q_inv(lead, 0.9)), "max": float(np.nanmax(lead)),
            "not_shipped": int(np.isnan(lead).sum()), "median_items_per_trip": float(q_inv(r["n_loads"], 0.5))}


def compare(F, base, alt):
    return {"load_gain_pt": 100 * (alt["load"] - base["load"]), "median_gain_h": alt["median"] - base["median"],
            "mean_gain_h": alt["mean"] - base["mean"], "trips_ratio": alt["trips_per_day"] / base["trips_per_day"]}


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    days = F["days"]
    pm = pair_mean(F); small_pair = pm < SMALL; small_item = small_pair[F["pair"]]

    A = simulate(F, "direct")
    H = simulate(F, "direct", every=2)
    H3 = simulate(F, "direct", every=3)
    B = simulate(F, "relay")
    sA, sH, sH3, sB = (summ(F, r) for r in (A, H, H3, B))

    # ためる日（偶数日＝1日目・3日目…にできた荷は翌日の18時の便を待つ）とためない日に分ける
    held = (F["day"] % 2 == 0)
    split = {}
    for nm, m in (("held_days", held), ("same_day", ~held)):
        x, y = A["lead"][m], H["lead"][m]
        split[nm] = {"items": int(m.sum()), "share": float(m.mean()), "median_before": float(q_inv(x, 0.5)),
                     "median_after": float(q_inv(y, 0.5)), "mean_before": float(np.nanmean(x)),
                     "mean_after": float(np.nanmean(y))}
    # 中央値の位置：ためた荷の届くまでの時間の最小
    split["held_days"]["min_after"] = float(np.nanmin(H["lead"][held]))
    split["same_day"]["max_after"] = float(np.nanmax(H["lead"][~held]))

    out["main"] = {"direct_daily": sA, "direct_hold1": sH, **compare(F, sA, sH), "split_by_day": split,
                   "n_items": int(F["t"].size), "days": days}
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ1：2日ためる・中継と比べる ----
    out["hold2"] = {**sH3, **compare(F, sA, sH3)}
    out["relay"] = {**sB, **compare(F, sA, sB)}

    # ---- 確かめ2：量の少ない組・多い組 ----
    grp = {}
    for nm, m in (("small", small_item), ("large", ~small_item)):
        G = subset(F, m)
        a, h = summ(G, simulate(G, "direct")), summ(G, simulate(G, "direct", every=2))
        grp[nm] = {"pairs": int((small_pair if nm == "small" else ~small_pair).sum()), "items": int(m.sum()),
                   "daily": a, "hold1": h, **compare(G, a, h)}
    out["by_group"] = grp
    print("group", round(time.time() - t0, 1))

    # ---- 確かめ3：場の作り直し ----
    rob = []
    for k in range(1, 6):
        sd = 2537 * 100 + k
        G = make_field(seed=sd)
        a, h = summ(G, simulate(G, "direct")), summ(G, simulate(G, "direct", every=2))
        rob.append({"variant": f"場を作り直す（seed {sd}）", "seed": sd, "n_items": int(G["t"].size),
                    "held_share": float((G["day"] % 2 == 0).mean()),
                    "load_before": a["load"], "load_after": h["load"], **compare(G, a, h),
                    "median_before": a["median"], "median_after": h["median"],
                    "mean_before": a["mean"], "mean_after": h["mean"]})
        del G
    out["reseed"] = rob
    out["reseed_range"] = {k: [min(r[k] for r in rob), max(r[k] for r in rob)]
                           for k in ("load_gain_pt", "median_gain_h", "mean_gain_h")}
    print("reseed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2537_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rws[0].keys()); f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")

    rules = [("直接・毎日18時", sA), ("直接・1日ためる（2日に1回）", sH), ("直接・2日ためる（3日に1回）", sH3), ("中継1か所（積みかえ4時間）", sB)]
    wcsv(RES / "by_rule.csv", [{"rule": nm, **{k: float(v) if not isinstance(v, int) else v for k, v in s.items()}} for nm, s in rules])
    wcsv(RES / "robust.csv", rob)
    # 届くまでの時間の分布（1時間刻み）
    edges = np.arange(0, 61, 1.0)
    ha = np.histogram(A["lead"], edges)[0]; hh = np.histogram(H["lead"], edges)[0]
    hh_held = np.histogram(H["lead"][held], edges)[0]
    wcsv(DATA / "lead_hist.csv", [{"from_h": float(edges[i]), "to_h": float(edges[i + 1]), "daily": int(ha[i]),
                                   "hold1": int(hh[i]), "hold1_held_days": int(hh_held[i])} for i in range(edges.size - 1)])

    # ---- 図1：積む割合と届くまでの時間の中央値・平均 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    labs = ["直接\n毎日", "直接\n1日ためる", "直接\n2日ためる", "中継\n1か所"]
    cols = [GRAY, BLUE, LIGHT, ORANGE]
    x = np.arange(4)
    v = [100 * s["load"] for _, s in rules]
    axes[0].bar(x, v, color=cols, width=0.6)
    for i in range(4):
        axes[0].text(x[i], v[i] + 1.5, f"{v[i]:.2f}%", ha="center", fontsize=9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labs, fontsize=9)
    axes[0].set_ylim(0, 100); axes[0].set_ylabel("1便に積む割合（%）"); axes[0].set_title("1便に積む割合")
    med = [s["median"] for _, s in rules]; mean = [s["mean"] for _, s in rules]
    axes[1].bar(x - 0.18, med, width=0.34, color=cols, label="中央値")
    axes[1].bar(x + 0.18, mean, width=0.34, color=cols, alpha=0.45, hatch="//", edgecolor=INK, lw=0, label="平均")
    for i in range(4):
        axes[1].text(x[i] - 0.18, med[i] + 0.6, f"{med[i]:.1f}", ha="center", fontsize=8)
        axes[1].text(x[i] + 0.18, mean[i] + 0.6, f"{mean[i]:.1f}", ha="center", fontsize=8, color=GRAY)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labs, fontsize=9)
    axes[1].set_ylim(0, max(med + mean) * 1.18); axes[1].set_ylabel("届くまでの時間（時間）")
    axes[1].set_title("届くまでの時間（左：中央値、右：平均）")
    fig.suptitle("ためてから出すと積む割合は上がるが、届くまでの時間も延びる", fontsize=12)
    fig.tight_layout()
    save(fig, "a2537_load_and_lead.png", SRC)

    # ---- 図2：届くまでの時間の分布（毎日と1日ためる） ----
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    c = (edges[:-1] + edges[1:]) / 2
    ax.bar(c, ha / 1000, width=1.0, color=GRAY, alpha=0.6, label="直接・毎日18時")
    ax.bar(c, (hh - hh_held) / 1000, width=1.0, color=BLUE, alpha=0.75, label="1日ためる：ためない日にできた荷")
    ax.bar(c, hh_held / 1000, width=1.0, bottom=(hh - hh_held) / 1000, color=ORANGE, alpha=0.75, label="1日ためる：ためる日にできた荷")
    ax.axvline(sA["median"], color=INK, lw=1, ls=":")
    ax.axvline(sH["median"], color=ORANGE, lw=1.2, ls="--")
    ax.axvline(sH["mean"], color=BLUE, lw=1.2, ls="--")
    ymax = max(ha.max(), hh.max()) / 1000
    ax.text(sA["median"] + 0.4, ymax * 0.98, f"毎日の中央値 {sA['median']:.1f}", fontsize=8.5, va="top")
    ax.text(sH["mean"] - 0.4, ymax * 0.62, f"1日ためるの平均 {sH['mean']:.1f}", fontsize=8.5, va="top", ha="right", color=BLUE)
    ax.text(sH["median"] + 0.4, ymax * 0.62, f"1日ためるの中央値 {sH['median']:.1f}", fontsize=8.5, va="top", color=ORANGE)
    ax.set_xlim(0, 45); ax.set_ylim(0, ymax * 1.05)
    ax.set_xlabel("届くまでの時間（時間、1時間刻み）"); ax.set_ylabel("荷の数（千個）")
    ax.set_title("1日ためると、荷は「延びない山」と「24時間延びる山」に分かれる")
    ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    save(fig, "a2537_lead_hist.png", SRC)

    # ---- 図3：量の少ない組・多い組と場の作り直し ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    gl = ["全部の組", "量の少ない組", "量の多い組"]
    bef = [100 * sA["load"], 100 * grp["small"]["daily"]["load"], 100 * grp["large"]["daily"]["load"]]
    aft = [100 * sH["load"], 100 * grp["small"]["hold1"]["load"], 100 * grp["large"]["hold1"]["load"]]
    x = np.arange(3)
    axes[0].bar(x - 0.18, bef, width=0.34, color=GRAY, label="毎日18時")
    axes[0].bar(x + 0.18, aft, width=0.34, color=BLUE, label="1日ためる")
    for i in range(3):
        axes[0].text(x[i] - 0.18, bef[i] + 0.8, f"{bef[i]:.1f}", ha="center", fontsize=8.5)
        axes[0].text(x[i] + 0.18, aft[i] + 0.8, f"{aft[i]:.1f}", ha="center", fontsize=8.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(gl, fontsize=9)
    axes[0].set_ylim(0, max(aft) * 1.2); axes[0].set_ylabel("1便に積む割合（%）")
    axes[0].set_title("組の量で分けた積む割合"); axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    lab = ["共通の場"] + [f"作り直し{k}" for k in range(1, 6)]
    lg = [100 * (sH["load"] - sA["load"])] + [r["load_gain_pt"] for r in rob]
    mg = [sH["median"] - sA["median"]] + [r["median_gain_h"] for r in rob]
    ag = [sH["mean"] - sA["mean"]] + [r["mean_gain_h"] for r in rob]
    y = np.arange(6)
    axes[1].barh(y - 0.27, lg, height=0.26, color=BLUE, label="積む割合の上げ（ポイント）")
    axes[1].barh(y, mg, height=0.26, color=ORANGE, label="中央値の延び（時間）")
    axes[1].barh(y + 0.27, ag, height=0.26, color=LIGHT, label="平均の延び（時間）")
    axes[1].set_yticks(y); axes[1].set_yticklabels(lab, fontsize=9); axes[1].invert_yaxis()
    axes[1].set_xlim(0, 40); axes[1].set_xlabel("ポイント・時間")
    axes[1].set_title("場を作り直すと、中央値の延びだけが大きく動く")
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "a2537_groups_reseed.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
