"""2270 館内の人数の上限を350人にして入口を止めると、券を持った人の待ちは平均何分、最長何分になるのか？（時間指定の入場）

企画123の共通の場（場の種2265）を使い、build_day(..., inside_cap=350) で入口を止める。
入口は、館内が350人の間は止め、いちばん早く出る人が出た時刻に1人通す（common.py の gate）。
待ち時間（entry−ready）の全員の平均（分）、60日で最長（分）、日ごとの最長の平均を、上限なしと比べる。
この場面は場面の乱数を使わない（場面の種2270は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, count_inside, queue_len, field_check, q_inv, FIELD_EXPECTED, GRID, SEC_GRID,
                    N_SLOT, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2270）。企画123の共通の場（架空の展示館、乱数 seed 2265）"
CAPS = [None, 330, 350, 370, 400]


def run(field, cap):
    waits, day_max, pk, mq, by_slot, w_slot_n, over = [], [], [], [], np.zeros(N_SLOT), np.zeros(N_SLOT), 0
    curve_in = np.zeros(len(GRID)); day1 = None
    for d, (u, za, zp, zr) in enumerate(field, start=1):
        p = build_day(u, za, zp, zr, inside_cap=cap)
        w = (p["entry"] - p["ready"]) / 60
        ins = count_inside(p["entry"], p["exit"])
        q = queue_len(p["ready"], p["entry"], SEC_GRID)
        waits.append(w); day_max.append(w.max()); pk.append(ins.max()); mq.append(q.max())
        by_slot += np.bincount(p["slot"], weights=w, minlength=N_SLOT); w_slot_n += np.bincount(p["slot"], minlength=N_SLOT)
        curve_in += ins
        if d == 1:
            day1 = (ins.copy(), q.copy())
    allw = np.concatenate(waits)
    return {"cap": "なし" if cap is None else cap, "mean_wait_min": float(allw.mean()), "max_wait_min": float(allw.max()),
            "mean_daily_max_wait_min": float(np.mean(day_max)), "q50_wait_min": float(q_inv(allw, 0.5)),
            "q90_wait_min": float(q_inv(allw, 0.9)), "q99_wait_min": float(q_inv(allw, 0.99)),
            "share_wait_over_10min_pct": float(100 * np.mean(allw > 10)),
            "share_wait_over_15min_pct": float(100 * np.mean(allw > 15)),
            "mean_peak_inside": float(np.mean(pk)), "max_peak_inside": int(np.max(pk)), "mean_max_queue": float(np.mean(mq)),
            "mean_wait_by_slot_min": [float(v) for v in by_slot / w_slot_n]}, allw, curve_in / 60, day1


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    field = list(iter_field())
    res, allw, curves, day1s = {}, {}, {}, {}
    for c in CAPS:
        r, w, cv, d1 = run(field, c)
        key = "none" if c is None else str(c)
        res[key], allw[key], curves[key], day1s[key] = r, w, cv, d1
        print(key, round(time.time() - t0, 1))
    out["main"] = {"cap350": res["350"], "no_cap": res["none"],
                   "diff_mean_wait_min": res["350"]["mean_wait_min"] - res["none"]["mean_wait_min"],
                   "diff_max_wait_min": res["350"]["max_wait_min"] - res["none"]["max_wait_min"],
                   "ratio_mean_wait": res["350"]["mean_wait_min"] / res["none"]["mean_wait_min"],
                   "step_mean_wait_370_to_350_min": res["350"]["mean_wait_min"] - res["370"]["mean_wait_min"],
                   "step_mean_wait_350_to_330_min": res["330"]["mean_wait_min"] - res["350"]["mean_wait_min"]}
    out["by_cap"] = [res[k] for k in ("none", "330", "350", "370", "400")]

    with open(RES / "a2270_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    keys = ["cap", "mean_wait_min", "max_wait_min", "mean_daily_max_wait_min", "q50_wait_min", "q90_wait_min",
            "q99_wait_min", "share_wait_over_10min_pct", "share_wait_over_15min_pct", "mean_peak_inside", "max_peak_inside",
            "mean_max_queue"]
    with open(RES / "by_cap.csv", "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in out["by_cap"]:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n")
    with open(RES / "wait_by_slot.csv", "w", encoding="utf-8") as f:
        f.write("slot,start,no_cap_mean_wait_min,cap350_mean_wait_min\n")
        for k in range(N_SLOT):
            f.write(f"{k},{9 + k // 2}:{30 * (k % 2):02d},{res['none']['mean_wait_by_slot_min'][k]:.6f},"
                    f"{res['350']['mean_wait_by_slot_min'][k]:.6f}\n")
    bins = np.arange(0, 46, 1.0)
    with open(DATA / "wait_hist.csv", "w", encoding="utf-8") as f:
        f.write("wait_min_from,wait_min_to,no_cap_n,cap350_n\n")
        h0 = np.histogram(allw["none"], bins)[0]; h1 = np.histogram(allw["350"], bins)[0]
        for i in range(len(bins) - 1):
            f.write(f"{bins[i]:g},{bins[i + 1]:g},{h0[i]},{h1[i]}\n")
    with open(DATA / "mean_inside_by_minute.csv", "w", encoding="utf-8") as f:
        f.write("t_s,clock,no_cap,cap350\n")
        for i, t in enumerate(GRID):
            f.write(f"{t},{9 + t // 3600}:{(t % 3600) // 60:02d},{curves['none'][i]:.4f},{curves['350'][i]:.4f}\n")

    # 図1：待ち時間の分布
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    h0 = np.histogram(allw["none"], bins)[0] / len(allw["none"]) * 100
    h1 = np.histogram(allw["350"], bins)[0] / len(allw["350"]) * 100
    ax.bar(bins[:-1] + 0.5, h0, width=0.95, color=LIGHT, label=f"上限なし（平均{res['none']['mean_wait_min']:.2f}分）")
    ax.step(bins[:-1], h1, where="post", color=ORANGE, lw=1.6, label=f"上限350人（平均{res['350']['mean_wait_min']:.2f}分）")
    ax.set_xlim(0, 30); ax.set_ylim(0, None)
    ax.set_xlabel("入口の待ち時間（分、1分ごとの区切り）"); ax.set_ylabel("来た人に占める割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("上限350人で止めると、待ちの長い人が増える")
    save(fig, "a2270_wait_hist.png", SRC + "。60日の来た人全員")

    # 図2：上限ごとの平均と最長
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    labs = ["上限なし", "400人", "370人", "350人", "330人"]
    order = ["none", "400", "370", "350", "330"]
    x = np.arange(5)
    mw = [res[k]["mean_wait_min"] for k in order]; dm = [res[k]["mean_daily_max_wait_min"] for k in order]
    xm = [res[k]["max_wait_min"] for k in order]
    ax.plot(x, xm, "o-", color=ORANGE, label="60日で最長")
    ax.plot(x, dm, "s-", color=GREEN, label="日ごとの最長の平均")
    ax.plot(x, mw, "o-", color=BLUE, label="全員の平均")
    for xi, a, b in zip(x, mw, xm):
        ax.text(xi, a + 1.5, f"{a:.2f}", ha="center", fontsize=8.5, color=BLUE)
        ax.text(xi - 0.12, b + 1.8, f"{b:.2f}", ha="center", fontsize=8.5, color=ORANGE)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(0, max(xm) * 1.15)
    ax.set_xlabel("館内の人数の上限"); ax.set_ylabel("入口の待ち時間（分）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("上限を山（平均400.55人）より下げるほど、待ちが伸びる")
    save(fig, "a2270_wait_by_cap.png", SRC)

    # 図3：1日目の館内の人数と入口の待ち
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 5.6), sharex=True)
    hrs = 9 + GRID / 3600
    ax = axes[0]
    ax.plot(hrs, day1s["none"][0], color=LIGHT, lw=1.3, label="上限なし")
    ax.plot(hrs, day1s["350"][0], color=ORANGE, lw=1.3, label="上限350人")
    ax.axhline(350, color=GRAY, ls="--", lw=1)
    ax.set_ylabel("館内の人数"); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2)
    ax.set_title("1日目：上限で入口を止めると、待ちが枠の後ろへ長く残る")
    ax = axes[1]
    sh = 9 + SEC_GRID / 3600
    ax.plot(sh, day1s["none"][1], color=LIGHT, lw=0.8, label="上限なし")
    ax.plot(sh, day1s["350"][1], color=ORANGE, lw=0.8, label="上限350人")
    ax.set_ylabel("入口の待ち（人）"); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_xlim(9, 17.5); ax.set_xticks(range(9, 18)); ax.set_xticklabels([f"{h}:00" for h in range(9, 18)], fontsize=9)
    save(fig, "a2270_day1_inside_queue.png", SRC + "。1日目だけ。館内は1分ごと、入口の待ちは1秒ごとに数えた")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
