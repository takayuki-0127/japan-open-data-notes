"""2272 枠を30分150人から60分300人にすると、館内の人数の山と入口の待ちはどう変わるのか？（時間指定の入場）

企画123の共通の場（場の種2265）を使い、caps=[300]*8, slot_s=3600（9:00〜16:00 の8枠）にして、
共通の場（30分150人の16枠）と比べる。来る時刻のずれの形と端（−900〜1,799秒）は共通の場のまま。
1日の券は同じ2,400枚で、券 j に同じ乱数の行を当てる。
数える量：館内の人数の山、入口の待ちの最大（どちらも60日の平均）、待ち時間の平均・最長。
確かめ：60分枠でずれの振れを15分・30分にする（端は −900〜3,599秒＝枠の終わりの1秒前にした）、
20分100人の枠（24枠、最後の枠は16:40。ずれの端は −900〜1,199秒＝枠の終わりの1秒前にした）。
この場面は場面の乱数を使わない（場面の種2272は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, count_inside, queue_len, offset_s, field_check, FIELD_EXPECTED, GRID, SEC_GRID,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2272）。企画123の共通の場（架空の展示館、乱数 seed 2265）"
MID = (GRID >= 5400) & (GRID <= 27000)      # 10:30〜16:30

VARIANTS = [  # (キー, 名前, 枠の数, 上限, 枠の長さ秒, ずれの振れ分, ずれの上の端)
    ("s30", "30分150人（共通の場）", 16, 150, 1800, None, None),
    ("s60", "60分300人", 8, 300, 3600, None, None),
    ("s60_sd15", "60分300人・ずれの振れ15分", 8, 300, 3600, 15.0, 3599),
    ("s60_sd30", "60分300人・ずれの振れ30分", 8, 300, 3600, 30.0, 3599),
    ("s20", "20分100人（24枠）", 24, 100, 1200, 5.0, 1199),
]


def run(field, n_slot, cap, slot_s, sd=None, hi=None):
    pk, pkt, mq, waits, day_max, come, plateau = [], [], [], [], [], [], []
    curve = np.zeros(len(GRID)); qcurve = np.zeros(len(SEC_GRID)); day1 = None
    for d, (u, za, zp, zr) in enumerate(field, start=1):
        off = None if sd is None else offset_s(za, -2.0, sd, -900, hi)
        p = build_day(u, za, zp, zr, caps=[cap] * n_slot, slot_s=slot_s, off=off)
        ins = count_inside(p["entry"], p["exit"])
        q = queue_len(p["ready"], p["entry"], SEC_GRID)
        w = (p["entry"] - p["ready"]) / 60
        pk.append(ins.max()); pkt.append(int(GRID[np.argmax(ins)])); mq.append(q.max())
        waits.append(w); day_max.append(w.max()); come.append(len(p["j"])); plateau.append(ins[MID].mean())
        curve += ins; qcurve += q
        if d == 1:
            day1 = (ins.copy(), q.copy())
    allw = np.concatenate(waits)
    return {"n_slot": n_slot, "cap": cap, "slot_min": slot_s // 60, "offset_sd_min": 5.0 if sd is None else sd,
            "offset_hi_s": 1799 if hi is None else hi,
            "mean_peak": float(np.mean(pk)), "peak_min": int(np.min(pk)), "peak_max": int(np.max(pk)),
            "mean_max_queue": float(np.mean(mq)), "mean_wait_min": float(allw.mean()), "max_wait_min": float(allw.max()),
            "mean_daily_max_wait_min": float(np.mean(day_max)), "mean_come": float(np.mean(come)),
            "mean_inside_1030_1630": float(np.mean(plateau))}, curve / 60, qcurve / 60, day1


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    field = list(iter_field())
    res, curves, qcurves, day1s = {}, {}, {}, {}
    for key, name, n, cap, sl, sd, hi in VARIANTS:
        r, c, qc, d1 = run(field, n, cap, sl, sd, hi)
        res[key] = {"variant": name, **r}; curves[key] = c; qcurves[key] = qc; day1s[key] = d1
        print(key, round(time.time() - t0, 1))
    a, b = res["s30"], res["s60"]
    out["main"] = {"slot30": a, "slot60": b,
                   "diff_peak": b["mean_peak"] - a["mean_peak"], "diff_max_queue": b["mean_max_queue"] - a["mean_max_queue"],
                   "ratio_max_queue": b["mean_max_queue"] / a["mean_max_queue"],
                   "diff_mean_wait_min": b["mean_wait_min"] - a["mean_wait_min"],
                   "diff_max_wait_min": b["max_wait_min"] - a["max_wait_min"],
                   "diff_plateau": b["mean_inside_1030_1630"] - a["mean_inside_1030_1630"]}
    out["robust"] = [res[k] for k, *_ in VARIANTS]

    with open(RES / "a2272_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    rows = out["robust"]
    with open(RES / "by_variant.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "mean_inside_queue_by_minute.csv", "w", encoding="utf-8") as f:
        f.write("t_s,clock,inside_slot30,inside_slot60,queue_slot30,queue_slot60\n")
        for i, t in enumerate(GRID):
            f.write(f"{t},{9 + t // 3600}:{(t % 3600) // 60:02d},{curves['s30'][i]:.4f},{curves['s60'][i]:.4f},"
                    f"{qcurves['s30'][t]:.4f},{qcurves['s60'][t]:.4f}\n")

    hrs = 9 + GRID / 3600
    ticks = (range(9, 18), [f"{h}:00" for h in range(9, 18)])
    # 図1：館内の人数
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.plot(hrs, curves["s30"], color=BLUE, lw=1.4, label="30分150人")
    ax.plot(hrs, curves["s60"], color=ORANGE, lw=1.4, label="60分300人")
    for k, col, yt in (("s60", ORANGE, 505), ("s30", BLUE, 480)):
        ax.hlines(res[k]["mean_peak"], 9, 17.5, color=col, ls=":", lw=1)
        ax.text(9.05, yt, f"点線：日ごとの山の平均 {res[k]['mean_peak']:.2f}人（{res[k]['variant'][:7]}）", color=col, fontsize=8.5)
    ax.set_xlim(9, 17.5); ax.set_ylim(0, 530); ax.set_xticks(ticks[0]); ax.set_xticklabels(ticks[1], fontsize=9)
    ax.set_ylabel("館内の人数（60日の平均）"); ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2)
    ax.set_title("60分枠では、館内の人数の波が大きくなる")
    save(fig, "a2272_inside_curve.png", SRC + "。点線は日ごとの山（1分ごとの最大）を60日で平均した値")

    # 図2：入口の待ち（1日目、1秒ごと）
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    sh = 9 + SEC_GRID / 3600
    ax.plot(sh, day1s["s60"][1], color=ORANGE, lw=0.8, label="60分300人")
    ax.plot(sh, day1s["s30"][1], color=BLUE, lw=0.8, label="30分150人")
    ax.set_xlim(9, 17.5); ax.set_ylim(0, None); ax.set_xticks(ticks[0]); ax.set_xticklabels(ticks[1], fontsize=9)
    ax.set_ylabel("入口の待ち（人）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("1日目：60分枠では、枠の始まりの待ちがほぼ2倍に積み上がる")
    save(fig, "a2272_day1_queue.png", SRC + "。1日目だけ。入口の待ちは1秒ごとに数えた")

    # 図3：枠の長さで比べる
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0))
    keys = ["s20", "s30", "s60"]; labs = ["20分\n100人", "30分\n150人", "60分\n300人"]; cols = [LIGHT, BLUE, ORANGE]
    for ax, fld, tt, fmt in [(axes[0], "mean_peak", "館内の人数の山（人）", "{:.1f}"),
                             (axes[1], "mean_max_queue", "入口の待ちの最大（人）", "{:.1f}"),
                             (axes[2], "mean_wait_min", "待ち時間の平均（分）", "{:.2f}")]:
        v = [res[k][fld] for k in keys]
        ax.bar(range(3), v, color=cols, width=0.6)
        for i, vv in enumerate(v):
            ax.text(i, vv * 1.02, fmt.format(vv), ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(labs, fontsize=9); ax.set_ylim(0, max(v) * 1.18)
        ax.set_title(tt, fontsize=11)
    fig.suptitle("枠の長さを変えて比べる（60日の平均。1日の券はどれも2,400枚）", y=1.02)
    save(fig, "a2272_by_slot_length.png", SRC + "。20分枠のずれの上の端は枠の終わりの1秒前（1,199秒）にした")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
