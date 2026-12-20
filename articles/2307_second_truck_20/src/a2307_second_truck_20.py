"""2307 トラックを17:00と20:00の2便にして、20:00便の締めを18:00にすると、当日に出せる割合は何ポイント上がるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。2便の置き方は simulate(od, cutoff=1080, truck=1200, cap_day=staff_minutes(extra=((1020, 1200, 10),)))。
17:00〜20:00 は10人。当日＝どちらかの便で出た注文。17:00便＝14:00より前に来て17:00までに詰め終わった注文、
20:00便＝それ以外の当日に出た注文（done_min から数え分ける）。主な量は当日の割合（全部）。
場面の乱数は使わない（場に置き方を当てるだけ）。場の種を変える確かめは default_rng(2307).integers(10_000, 100_000, size=10)。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (hhmm, draw_field, make_orders, simulate, daily, summary, morning_pile, staff_minutes, field_check, FIELD_EXPECTED,
                    round_half_up, WARM_DAYS, FIELD_DAYS, DAYS, MIN_DAY, CUTOFF, TRUCK, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2307
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
EVE_PEOPLE, CUT2, TRUCK2 = 10, 1080, 1200


def two_truck(od, eve=EVE_PEOPLE, cut2=CUT2, truck2=TRUCK2):
    return simulate(od, cutoff=cut2, truck=truck2, cap_day=staff_minutes(extra=((TRUCK, truck2, eve),)))


def measure(od, res):
    cnt = od["day"] >= WARM_DAYS
    cnt &= od["day"] < FIELD_DAYS
    n = int(cnt.sum())
    tod_min = od["tod_s"] / 60
    same = res["same"] & cnt
    dm = res["done_min"] % MIN_DAY
    early = same & (tod_min < CUTOFF) & (dm < TRUCK)        # 17:00便
    late = same & ~early                                    # 20:00便
    pre14 = cnt & (tod_min < CUTOFF)
    mid = cnt & (tod_min >= CUTOFF) & (tod_min < CUT2)
    s = summary(od, res)
    p9, c9 = morning_pile(od, res)
    hours = np.floor(tod_min[cnt]).astype(np.int64) // 60
    by_hour_same = np.bincount(hours, weights=res["same"][cnt], minlength=24) / np.bincount(hours, minlength=24)
    return {"rate_all_pct": 100 * s["rate_all"], "rate_pre_pct": 100 * s["rate_pre"],
            "share_truck17_pct": 100 * early.sum() / n, "share_truck20_pct": 100 * late.sum() / n,
            "share_pre14_truck20_pct": 100 * (late & pre14).sum() / n,
            "rate_pre14_truck17_pct": 100 * early.sum() / pre14.sum(),
            "rate_pre14_pct": 100 * (same & pre14).sum() / pre14.sum(),
            "share_14_18_pct": 100 * mid.sum() / n,
            "rate_14_18_pct": 100 * (same & mid).sum() / mid.sum() if mid.sum() else float("nan"),
            "contrib_14_18_pt": 100 * (same & mid).sum() / n, "contrib_pre14_pt": 100 * (same & pre14).sum() / n,
            "days_left": s["days_left"], "pile9_mean": float(p9.mean()), "clear_mean_min": float(np.nanmean(c9)), "clear_mean_hhmm": hhmm(np.nanmean(c9)),
            "days_not_cleared": int(np.isnan(c9).sum()), "by_hour_same": by_hour_same}


def strip(m):
    return {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    fld = draw_field(); od = make_orders(fld)
    B = measure(od, simulate(od))
    T = measure(od, two_truck(od))

    # 確かめ：夕方の人数、2便目の締め
    checks = []
    for eve in (5, 10, 20):
        m = T if eve == EVE_PEOPLE else measure(od, two_truck(od, eve=eve))
        checks.append({"setting": f"夕方{eve}人・2便目の締め18:00", "eve_people": eve, "cut2": "18:00", **strip(m)})
    for c2 in (1020, 1140):
        m = measure(od, two_truck(od, cut2=c2))
        checks.append({"setting": f"夕方10人・2便目の締め{c2 // 60}:00", "eve_people": 10, "cut2": f"{c2 // 60}:00", **strip(m)})

    seeds = [int(s) for s in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    seed_rows = []
    for s in seeds:
        f_s = draw_field(s); o_s = make_orders(f_s)
        a = summary(o_s, simulate(o_s)); b = summary(o_s, two_truck(o_s))
        seed_rows.append({"seed": s, "rate_all_base": 100 * a["rate_all"], "rate_all_two": 100 * b["rate_all"],
                          "gain_all_pt": 100 * (b["rate_all"] - a["rate_all"]), "rate_pre_two": 100 * b["rate_pre"]})
        del f_s, o_s
    rng_of = lambda k: [min(r[k] for r in seed_rows), max(r[k] for r in seed_rows)]

    main_out = {"base": strip(B), "two_trucks": strip(T),
                "gain_all_pt": T["rate_all_pct"] - B["rate_all_pct"],
                "gain_from_14_18_pt": T["contrib_14_18_pt"] - B["contrib_14_18_pt"],
                "gain_from_pre14_pt": T["contrib_pre14_pt"] - B["contrib_pre14_pt"],
                "hand_person_min_per_day_two": int(staff_minutes(extra=((TRUCK, TRUCK2, EVE_PEOPLE),)).sum() // 60),
                "hand_person_min_per_day_base": int(staff_minutes().sum() // 60)}
    out = {"field_check": fc, "main": main_out, "checks": checks,
           "seeds": {"seeds": seeds, "rows": seed_rows, "range": {k: rng_of(k) for k in seed_rows[0] if k != "seed"}}}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["setting", "eve_people", "cut2", "rate_all_pct", "rate_pre_pct", "share_truck17_pct", "share_truck20_pct",
            "rate_pre14_pct", "share_14_18_pct", "rate_14_18_pct", "days_left", "pile9_mean", "clear_mean_min"]
    with open(RES / "checks.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in checks:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    with open(RES / "seeds.csv", "w", encoding="utf-8") as f:
        ks = list(seed_rows[0]); f.write(",".join(ks) + "\n")
        for r in seed_rows:
            f.write(",".join(str(r[k]) if k == "seed" else f"{r[k]:.6f}" for k in ks) + "\n")
    with open(DATA / "by_hour_same.csv", "w", encoding="utf-8") as f:
        f.write("hour,same_pct_base,same_pct_two_trucks\n")
        for h in range(24):
            f.write(f"{h},{100 * B['by_hour_same'][h]:.6f},{100 * T['by_hour_same'][h]:.6f}\n")

    # 図1：当日の割合（全部）の内わけ
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    x = [0, 1]
    ax.bar(x, [B["share_truck17_pct"], T["share_truck17_pct"]], 0.55, color=BLUE, label="17:00便で出た")
    ax.bar(x, [0, T["share_truck20_pct"]], 0.55, bottom=[0, T["share_truck17_pct"]], color=ORANGE, label="20:00便で出た")
    for xi, tot in zip(x, [B["rate_all_pct"], T["rate_all_pct"]]):
        ax.text(xi, tot + 0.8, f"{round_half_up(tot, 3):.3f}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["17:00便だけ\n（締め14:00）", "17:00便＋20:00便\n（2便目の締め18:00）"])
    ax.set_ylim(0, 70); ax.set_ylabel("当日の割合・全部（%）")
    ax.set_title("2便にすると、当日の割合（全部）は約10ポイント上がる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_two_trucks.png", SRC + "。20人（12:00〜13:00は16人）、2便では17:00〜20:00に10人")

    # 図2：来た時刻ごとの当日に出た割合
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    hrs = np.arange(24) + 0.5
    ax.step(np.arange(25), np.r_[100 * B["by_hour_same"], 100 * B["by_hour_same"][-1]], where="post", color=GRAY, lw=2.2,
            label="17:00便だけ", zorder=3)
    ax.step(np.arange(25), np.r_[100 * T["by_hour_same"], 100 * T["by_hour_same"][-1]], where="post", color=ORANGE, lw=1.6, ls="--",
            label="2便（2便目の締め18:00）", zorder=4)
    ax.axvline(14, color=BLUE, lw=0.8, ls=":"); ax.axvline(18, color=ORANGE, lw=0.8, ls=":")
    ax.text(14.1, 50, "締め14:00", color=BLUE, fontsize=8.5); ax.text(18.1, 50, "締め18:00", color=ORANGE, fontsize=8.5)
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3)); ax.set_ylim(0, 105)
    ax.set_xlabel("来た時刻（時）"); ax.set_ylabel("当日に出た割合（%）")
    ax.set_title("来た時刻ごとの当日に出た割合（90日）")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    save(fig, f"a{NO}_by_hour.png", SRC)

    # 図3：確かめ
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    labs = ["17:00便だけ"] + [r["setting"].replace("・", "\n") for r in checks]
    vals = [B["rate_all_pct"]] + [r["rate_all_pct"] for r in checks]
    cols = [GRAY] + [ORANGE if r["setting"] == "夕方10人・2便目の締め18:00" else LIGHT for r in checks]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.6)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.8, f"{round_half_up(v, 3):.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(0, 70); ax.set_ylabel("当日の割合・全部（%）")
    ax.set_title("夕方の人数と2便目の締めを変えた確かめ")
    save(fig, f"a{NO}_checks.png", SRC + "。オレンジが主な比べ（夕方10人・2便目の締め18:00）")

    print(json.dumps({"field_all_equal": fc["all_equal"], "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
