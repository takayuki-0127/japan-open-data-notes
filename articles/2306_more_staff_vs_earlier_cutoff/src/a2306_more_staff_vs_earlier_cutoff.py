"""2306 作業の人を20人から24人に増やすのと、締め時刻を1時間早めるのとで、当日に出せる割合はどちらがどれだけ上がるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。既定（20人・締め14:00）と、24人（staff_minutes(people=24)）、締め13:00 を同じ場で比べる。
主な量は当日の割合（締めまで）。当日の割合（全部）、積み残した日、9時の山と8時の山、片づく時刻も並べる。
場面の乱数は使わない（場に置き方を当てるだけ）。場の種を変える確かめは default_rng(2306).integers(10_000, 100_000, size=10)。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_field, make_orders, simulate, daily, summary, morning_pile, staff_minutes, field_check, FIELD_EXPECTED,
                    round_half_up, hhmm, WARM_DAYS, DAYS, MIN_DAY, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2306
SRC = f"作成者が置いた架空のデータ（記事{NO}）"


def measure(od, res):
    s = summary(od, res)
    dl = daily(od, res)
    p8, _ = morning_pile(od, res, at=480)
    p9, c9 = morning_pile(od, res, at=540)
    # 1日の仕事の量：前の日の締めから今日の締めまでに来た注文の時間（人・分）。締めのあとの注文は翌日の扱いなので翌日に数える
    pre = res["pre"]
    work_day = od["day"] + (~pre).astype(np.int64)
    w = np.bincount(work_day, weights=od["proc_s"], minlength=200) / 60
    work = w[WARM_DAYS:WARM_DAYS + DAYS]
    return {"rate_pre_pct": 100 * s["rate_pre"], "rate_all_pct": 100 * s["rate_all"],
            "pre_share_pct": 100 * dl["n_pre"].sum() / dl["n_all"].sum(), "n_pre_mean": float(dl["n_pre"].mean()),
            "days_left": s["days_left"], "left_total": s["left_total"], "days_pre_lt70": s["days_pre_lt70"],
            "pile8_mean": float(p8.mean()), "pile9_mean": float(p9.mean()), "clear_mean_min": float(np.nanmean(c9)), "clear_mean_hhmm": hhmm(np.nanmean(c9)),
            "days_not_cleared": int(np.isnan(c9).sum()), "work_person_min_mean": float(work.mean()),
            "daily_rate_pre": dl["rate_pre"], "daily_left": dl["left"], "pile9": p9}


def strip(m):
    return {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    fld = draw_field(); od = make_orders(fld)
    cap24 = staff_minutes(people=24)
    settings = {"base": dict(), "staff24": dict(cap_day=cap24), "cut13": dict(cutoff=780)}
    M = {k: measure(od, simulate(od, **kw)) for k, kw in settings.items()}

    # 確かめ：21〜24人、締め12:00・13:00
    grid = []
    for p in (20, 21, 22, 23, 24):
        m = M["base"] if p == 20 else (M["staff24"] if p == 24 else measure(od, simulate(od, cap_day=staff_minutes(people=p))))
        grid.append({"setting": f"{p}人・締め14:00", "people": p, "cutoff": "14:00", **strip(m)})
    for c, cm in ((12, 720), (13, 780)):
        m = M["cut13"] if c == 13 else measure(od, simulate(od, cutoff=cm))
        grid.append({"setting": f"20人・締め{c}:00", "people": 20, "cutoff": f"{c}:00", **strip(m)})

    # 場の種10個
    seeds = [int(s) for s in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    seed_rows = []
    for s in seeds:
        f_s = draw_field(s); o_s = make_orders(f_s)
        r = {}
        for k, kw in settings.items():
            sm = summary(o_s, simulate(o_s, **kw))
            r[k] = (100 * sm["rate_pre"], 100 * sm["rate_all"])
        seed_rows.append({"seed": s, "rate_pre_base": r["base"][0], "rate_pre_staff24": r["staff24"][0],
                          "rate_pre_cut13": r["cut13"][0], "rate_all_base": r["base"][1],
                          "rate_all_staff24": r["staff24"][1], "rate_all_cut13": r["cut13"][1],
                          "d_pre_staff24": r["staff24"][0] - r["base"][0], "d_pre_cut13": r["cut13"][0] - r["base"][0],
                          "d_all_staff24": r["staff24"][1] - r["base"][1], "d_all_cut13": r["cut13"][1] - r["base"][1]})
        del f_s, o_s

    def rng_of(key):
        v = [r[key] for r in seed_rows]
        return [min(v), max(v)]

    b = M["base"]
    main_out = {k: strip(v) for k, v in M.items()}
    main_out["diff_vs_base"] = {k: {"rate_pre_pt": M[k]["rate_pre_pct"] - b["rate_pre_pct"],
                                    "rate_all_pt": M[k]["rate_all_pct"] - b["rate_all_pct"],
                                    "pile9": M[k]["pile9_mean"] - b["pile9_mean"]} for k in ("staff24", "cut13")}
    main_out["hand_person_min_per_day"] = {"20": int(staff_minutes().sum() // 60), "24": int(cap24.sum() // 60)}
    main_out["cut13_days_rate_lower_than_base"] = int((M["cut13"]["daily_rate_pre"] < b["daily_rate_pre"] - 1e-12).sum())
    main_out["cut13_days_rate_higher_than_base"] = int((M["cut13"]["daily_rate_pre"] > b["daily_rate_pre"] + 1e-12).sum())
    main_out["staff24_days_rate_below_1"] = int((M["staff24"]["daily_rate_pre"] < 1).sum())
    out = {"field_check": fc, "main": main_out, "grid": grid,
           "seeds": {"seeds": seeds, "rows": seed_rows, "range": {k: rng_of(k) for k in seed_rows[0] if k != "seed"}}}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["setting", "people", "cutoff", "rate_pre_pct", "rate_all_pct", "pre_share_pct", "n_pre_mean", "days_left",
            "left_total", "days_pre_lt70", "pile8_mean", "pile9_mean", "clear_mean_min", "days_not_cleared",
            "work_person_min_mean"]
    with open(RES / "grid.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in grid:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    with open(RES / "seeds.csv", "w", encoding="utf-8") as f:
        ks = list(seed_rows[0])
        f.write(",".join(ks) + "\n")
        for r in seed_rows:
            f.write(",".join(str(r[k]) if k == "seed" else f"{r[k]:.6f}" for k in ks) + "\n")
    with open(DATA / "daily.csv", "w", encoding="utf-8") as f:
        f.write("day,weekday,rate_pre_base,rate_pre_staff24,rate_pre_cut13,pile9_base,pile9_staff24,pile9_cut13\n")
        for i in range(DAYS):
            f.write(f"{i + 1},{'月火水木金土日'[i % 7]},{b['daily_rate_pre'][i]:.6f},{M['staff24']['daily_rate_pre'][i]:.6f},"
                    f"{M['cut13']['daily_rate_pre'][i]:.6f},{b['pile9'][i]},{M['staff24']['pile9'][i]},{M['cut13']['pile9'][i]}\n")

    # 図1：3つの置き方の2つの割合
    names = ["既定\n20人・締め14:00", "人を増やす\n24人・締め14:00", "締めを早める\n20人・締め13:00"]
    ks = ["base", "staff24", "cut13"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, key, ttl, lo in ((axes[0], "rate_pre_pct", "当日の割合（締めまで）", 90), (axes[1], "rate_all_pct", "当日の割合（全部）", 0)):
        vals = [M[k][key] for k in ks]
        bars = ax.bar(range(3), vals, color=[GRAY, BLUE, ORANGE], width=0.6)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + (0.15 if lo else 1.0), f"{round_half_up(v, 3):.3f}%",
                    ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylim(lo, 101 if lo else 60)
        ax.set_title(ttl, fontsize=11.5); ax.set_ylabel("%")
    fig.suptitle("人を24人にすると上がり、締めを1時間早めると下がった", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_two_rates.png", SRC + "。90日の合計どうしの比。17:00便・来た順。左の縦軸は90%から")

    # 図2：9時の山（日ごと）
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    days = np.arange(1, DAYS + 1)
    ax.plot(days, b["pile9"], color=GRAY, lw=1.3, label=f"既定（平均{round_half_up(b['pile9_mean'], 1):,.1f}件）")
    ax.plot(days, M["cut13"]["pile9"], color=ORANGE, lw=1.4,
            label=f"締め13:00（平均{round_half_up(M['cut13']['pile9_mean'], 1):,.1f}件）")
    ax.plot(days, M["staff24"]["pile9"], color=BLUE, lw=1.4,
            label=f"24人（平均{round_half_up(M['staff24']['pile9_mean'], 1):,.1f}件）")
    ax.set_xlim(0.5, DAYS + 0.5); ax.set_ylim(0, None)
    ax.set_xlabel("数える日（1日目＝月曜）"); ax.set_ylabel("9時の山（件）")
    ax.set_title("締めを早めると、朝9時に残っている注文が増える")
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
    ax.set_ylim(0, max(M["cut13"]["pile9"].max(), b["pile9"].max()) * 1.18)
    save(fig, f"a{NO}_pile9_daily.png", SRC + "。9時の山＝その日の9:00より前に来て、9:00までに詰め終わっていない注文")

    # 図3：人数と締めを動かした確かめ
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
    ppl = [r for r in grid if r["cutoff"] == "14:00"]
    cut = [r for r in grid if r["people"] == 20 and r["cutoff"] in ("12:00", "13:00")] + [grid[0]]
    axes[0].plot([r["people"] for r in ppl], [r["rate_pre_pct"] for r in ppl], "o-", color=BLUE)
    for r in ppl:
        axes[0].annotate(f"{round_half_up(r['rate_pre_pct'], 3):.3f}", (r["people"], r["rate_pre_pct"]),
                         textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5)
    axes[0].set_xticks([20, 21, 22, 23, 24]); axes[0].set_xlabel("人数（締め14:00）")
    axes[0].set_ylabel("当日の割合・締めまで（%）"); axes[0].set_title("人数を1人ずつ", fontsize=11.5)
    cx = [12, 13, 14]
    axes[1].plot(cx, [r["rate_pre_pct"] for r in cut], "o-", color=ORANGE)
    for x_, r in zip(cx, cut):
        axes[1].annotate(f"{round_half_up(r['rate_pre_pct'], 3):.3f}", (x_, r["rate_pre_pct"]),
                         textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5)
    axes[1].set_xticks(cx); axes[1].set_xticklabels(["12:00", "13:00", "14:00"]); axes[1].set_xlabel("締め時刻（20人）")
    axes[1].set_title("締めを1時間ずつ", fontsize=11.5)
    axes[0].set_ylim(88, 101)
    fig.tight_layout()
    save(fig, f"a{NO}_checks.png", SRC + "。縦軸は88%から")

    print(json.dumps({"field_all_equal": fc["all_equal"], "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
