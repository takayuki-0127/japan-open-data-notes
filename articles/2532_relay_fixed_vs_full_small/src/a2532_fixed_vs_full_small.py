"""2532 便を決まった時刻に出すのと満杯を待って出すのとで、量の少ない組の荷が届くまでの時間の中央値と最長は、それぞれ何時間違うのか？（中継の拠点）

企画145の共通の場（場の種2529）。直接で、決まった時刻の便（出す所を毎日18時、要るだけの台数）と、
満杯で出る便（組ごとに来た順に40個そろった時刻に出る。90日の終わり＝2160時までにそろわない荷は出ない）を比べる。
量の少ない組（90日の1日平均が4個に満たない247組）の荷だけで、届くまでの時間の中央値と最長を数える。満杯で出なかった荷は数から除き、その数を書く。
確かめ：量の多い組でも比べる、出なかった荷を「90日の終わりまで待った」として数える、中継の便でも比べる、組ごとの目安 40÷λ 日。
この場面は場面の乱数を使わない（共通の場に便の出し方を当てるだけ）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, field_check, pair_mean, q_inv, round_half_up, FIELD_EXPECTED, CAP, SMALL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2532）。企画145の共通の場、乱数 seed 2529"


def stats(x):
    x = np.asarray(x, float); s = x[~np.isnan(x)]
    return {"items": int(x.size), "not_sent": int(np.isnan(x).sum()), "median_h": float(q_inv(s, 0.5)),
            "max_h": float(s.max()), "mean_h": float(s.mean()), "q90_h": float(q_inv(s, 0.9))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    T_END = F["days"] * 24.0
    pm = pair_mean(F); small_pair = pm < SMALL; small = small_pair[F["pair"]]
    A = simulate(F, "direct"); C = simulate(F, "direct", "full")
    fs, cs = stats(A["lead"][small]), stats(C["lead"][small])
    m = {"small_pairs": int(small_pair.sum()), "small_items": int(small.sum()),
         "fixed_small": fs, "full_small": cs,
         "diff_median_h": cs["median_h"] - fs["median_h"], "diff_max_h": cs["max_h"] - fs["max_h"],
         "full_not_sent_small_pct": 100 * cs["not_sent"] / cs["items"],
         "fixed_trips_per_day": A["trips"] / F["days"], "full_trips_per_day": C["trips"] / F["days"],
         "fixed_load_pct": 100 * A["load"], "full_load_pct": 100 * C["load"],
         "full_not_sent_all": int(np.isnan(C["lead"]).sum())}
    # 90日で1便も出ない組（90日の荷が40個に満たない組）
    tot = F["n"].sum(0)
    m["pairs_under_40_items_90d"] = int((tot < CAP).sum())
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = {}
    rob["large_fixed"] = stats(A["lead"][~small]); rob["large_full"] = stats(C["lead"][~small])
    rob["large_diff_median_h"] = rob["large_full"]["median_h"] - rob["large_fixed"]["median_h"]
    rob["large_diff_max_h"] = rob["large_full"]["max_h"] - rob["large_fixed"]["max_h"]
    # 出なかった荷を90日の終わりまで待ったとして数える（下限の見方）
    cl = C["lead"].copy(); miss = np.isnan(cl); cl[miss] = T_END - F["t"][miss]
    rob["full_small_unsent_as_end"] = stats(cl[small])
    rob["diff_median_unsent_as_end_h"] = rob["full_small_unsent_as_end"]["median_h"] - fs["median_h"]
    # 中継の便でも比べる（量の少ない組の荷）
    B = simulate(F, "relay"); Bf = simulate(F, "relay", "full")
    rob["relay_fixed_small"] = stats(B["lead"][small]); rob["relay_full_small"] = stats(Bf["lead"][small])
    rob["relay_diff_median_h"] = rob["relay_full_small"]["median_h"] - rob["relay_fixed_small"]["median_h"]
    rob["relay_diff_max_h"] = rob["relay_full_small"]["max_h"] - rob["relay_fixed_small"]["max_h"]
    rob["relay_full_trips_per_day"] = Bf["trips"] / F["days"]
    # 組ごとの目安：40÷λ 日に1便（λ＝90日の1日平均）。満杯の便での組ごとの中央値と比べる
    rows = []
    for p in np.flatnonzero(small_pair):
        x = C["lead"][F["pair"] == p]
        sent = x[~np.isnan(x)]
        rows.append({"pair": int(p), "mean_per_day": float(pm[p]), "items_90d": int(tot[p]),
                     "guide_fill_h": float(CAP / pm[p] * 24), "full_median_h": float(q_inv(sent, 0.5)) if sent.size else float("nan"),
                     "full_not_sent": int(np.isnan(x).sum()),
                     "fixed_median_h": float(q_inv(A["lead"][F["pair"] == p], 0.5))})
    ok = [r for r in rows if not np.isnan(r["full_median_h"])]
    ratio = np.array([r["full_median_h"] / r["guide_fill_h"] for r in ok])
    rob["guide_pairs_with_sent"] = len(ok)
    rob["guide_ratio_median_over_fill_q10_q50_q90"] = [float(q_inv(ratio, 0.1)), float(q_inv(ratio, 0.5)), float(q_inv(ratio, 0.9))]
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    with open(RES / "a2532_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "compare.csv", "w", encoding="utf-8") as f:
        f.write("variant,items,not_sent,median_h,max_h,mean_h,q90_h\n")
        for nm, s in [("直接・決まった時刻・量の少ない組", fs), ("直接・満杯・量の少ない組", cs),
                      ("直接・満杯・量の少ない組（出なかった荷を90日の終わりまでで数える）", rob["full_small_unsent_as_end"]),
                      ("直接・決まった時刻・量の多い組", rob["large_fixed"]), ("直接・満杯・量の多い組", rob["large_full"]),
                      ("中継・決まった時刻・量の少ない組", rob["relay_fixed_small"]), ("中継・満杯・量の少ない組", rob["relay_full_small"])]:
            f.write(f"{nm},{s['items']},{s['not_sent']},{s['median_h']:.6f},{s['max_h']:.6f},{s['mean_h']:.6f},{s['q90_h']:.6f}\n")
    with open(DATA / "small_pairs.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")

    # ---- 図1：中央値と最長 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    lab = ["決まった時刻\n（毎日18時）", "満杯を待つ\n（40個そろったら）"]
    for ax, v, tt in [(axes[0], [fs["median_h"], cs["median_h"]], "中央値"), (axes[1], [fs["max_h"], cs["max_h"]], "最長")]:
        ax.bar([0, 1], v, color=[BLUE, ORANGE], width=0.55)
        for i, vv in enumerate(v):
            ax.text(i, vv + max(v) * 0.02, f"{round_half_up(vv, 3):,.3f}時間", ha="center", fontsize=9.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels(lab, fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.18); ax.set_ylabel("届くまでの時間（時間）"); ax.set_title(tt, fontsize=12)
    fig.suptitle(f"量の少ない組の荷（直接）：中央値 +{round_half_up(m['diff_median_h'], 3):,.3f}時間、最長 +{round_half_up(m['diff_max_h'], 3):,.3f}時間", y=1.02)
    save(fig, "a2532_median_max.png", SRC + f"。満杯では{cs['items']:,}個中{cs['not_sent']:,}個が90日の終わりまでに出ず、数から除いた")

    # ---- 図2：届くまでの時間の分かれ方（量の少ない組） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xa = np.sort(A["lead"][small]); xc = C["lead"][small]; xc = np.sort(xc[~np.isnan(xc)])
    n = small.sum()
    ax.step(xa, np.arange(1, xa.size + 1) / n * 100, where="post", color=BLUE, label="決まった時刻（毎日18時）")
    ax.step(xc, np.arange(1, xc.size + 1) / n * 100, where="post", color=ORANGE, label="満杯を待つ")
    ax.axhline(100 * (1 - cs["not_sent"] / n), color=GRAY, ls=":", lw=1)
    ax.text(0.12, 100 * (1 - cs["not_sent"] / n) + 2, f"満杯では残り{round_half_up(m['full_not_sent_small_pct'], 2):.2f}% が90日で出ない", fontsize=8.5, color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.1, 3000); ax.set_ylim(0, 105)
    ax.set_xticks([0.1, 1, 3, 10, 24, 72, 240, 720, 2160]); ax.set_xticklabels(["0.1", "1", "3", "10", "24", "72", "240", "720", "2160"]); ax.minorticks_off()
    ax.set_xlabel("届くまでの時間（時間。目盛りは対数）"); ax.set_ylabel("届いた荷の割合（%、累積）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("量の少ない組では、満杯を待つと何日も届かない荷が多い", fontsize=12)
    save(fig, "a2532_lead_cdf.png", SRC + f"。量の少ない組（{m['small_pairs']}組）の荷{m['small_items']:,}個。分母は出なかった荷を含む")

    # ---- 図3：組ごとの中央値と目安 40÷λ 日 ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    xm = np.array([r["mean_per_day"] for r in ok]); ym = np.array([r["full_median_h"] for r in ok])
    ax.scatter(xm, ym, s=12, color=ORANGE, label="満杯を待つ：組ごとの中央値（出た荷）")
    xx = np.linspace(xm.min(), SMALL, 100)
    ax.plot(xx, CAP / xx * 24, color=INK, ls="--", lw=1.1, label="目安：40÷（1日の量）日")
    ax.plot(xx, CAP / xx * 24 / 2, color=GRAY, ls=":", lw=1.1, label="目安の半分")
    ax.set_yscale("log"); ax.set_xlim(0, SMALL * 1.02)
    ax.set_yticks([100, 200, 500, 1000, 2000]); ax.set_yticklabels(["100", "200", "500", "1000", "2000"]); ax.minorticks_off()
    ax.set_xlabel("組ごとの1日の量（90日の平均、個）"); ax.set_ylabel("届くまでの時間の中央値（時間。対数）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("満杯を待つ時間は、量の少ない組ほど長い", fontsize=12)
    save(fig, "a2532_pair_median_vs_guide.png", SRC + f"。量の少ない組のうち、90日で1便以上出た{len(ok)}組")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
