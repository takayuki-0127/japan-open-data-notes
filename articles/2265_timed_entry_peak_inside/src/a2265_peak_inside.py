"""2265 30分ごとの枠に150人ずつ入れ、見て回る時間が平均75分のとき、館内にいる人数はいちばん多いときで何人になり、
それは枠の上限150人の何倍なのか？（時間指定の入場）

企画123の共通の場（場の種2265）をそのまま使う。60日それぞれで、9:00〜17:30 の1分ごと（511点）の館内の人数の
最大（山）を数え、60日で平均して150で割る。比べる式：入る速さ×平均の時間＝150×0.92÷30分×75分＝345人。
この場面は場面の乱数を使わない（場面の種2265は場の種と同じ番号だが、場の乱数のほかに引くものはない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, count_inside, queue_len, offset_s, field_check, q_inv, round_half_up,
                    FIELD_EXPECTED, GRID, SEC_GRID, CAP, NOSHOW_P, SLOT_S, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2265）。架空の展示館、企画123の共通の場（場の種2265）"
MID = (GRID >= 5400) & (GRID <= 27000)     # 10:30〜16:30
FORMULA = CAP * (1 - NOSHOW_P) / 30 * 75   # 345人


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)), "q50": float(q_inv(x, 0.5)),
            "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def run(field, gate_s=5, off_sd_min=None, grid=GRID):
    """60日の日ごとの山・山の時刻・10:30〜16:30 の平均・館内の人数の曲線"""
    pk, pt, plateau, curves = [], [], [], []
    mid = (grid >= 5400) & (grid <= 27000)
    for u, za, zp, zr in field:
        off = None if off_sd_min is None else offset_s(za, sd_min=off_sd_min)
        p = build_day(u, za, zp, zr, off=off, gate_s=gate_s)
        ins = count_inside(p["entry"], p["exit"], grid)
        i = int(np.argmax(ins))
        pk.append(int(ins[i])); pt.append(int(grid[i])); plateau.append(float(ins[mid].mean())); curves.append(ins)
    return np.array(pk), np.array(pt), np.array(plateau), np.array(curves)


def hm(s):
    s = int(s)
    return f"{9 + s // 3600}:{(s % 3600) // 60:02d}"


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED,
                           "n_items": len(FIELD_EXPECTED)}}
    field = list(iter_field())

    pk, pt, plateau, curves = run(field)
    in_slot = pt % SLOT_S
    mean_curve = curves.mean(axis=0)
    mpk = float(pk.mean())
    out["main"] = {
        "peak_inside": summ(pk), "peak_over_cap": mpk / CAP, "cap": CAP,
        "formula_inside": FORMULA, "formula_text": "150×0.92÷30分×75分",
        "peak_minus_formula": mpk - FORMULA, "plateau_1030_1630": summ(plateau),
        "plateau_over_cap": float(plateau.mean()) / CAP,
        "peak_over_plateau": mpk / float(plateau.mean()),
        "peak_time_s": summ(pt), "peak_time_earliest_hm": hm(pt.min()), "peak_time_latest_hm": hm(pt.max()),
        "peak_time_by_hour": {f"{h}時台": int(((pt >= (h - 9) * 3600) & (pt < (h - 8) * 3600)).sum()) for h in range(9, 18)},
        "peak_seconds_after_slot_start": summ(in_slot),
        "peak_within_10min_of_slot_start_days": int((in_slot < 600).sum()),
        "mean_curve_max": float(mean_curve.max()), "mean_curve_max_time_hm": hm(GRID[int(np.argmax(mean_curve))]),
        "days": len(pk),
    }
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    rob = [{"variant": "共通の場（入口5秒に1人、ずれの振れ5分、1分ごとに数える）", "peak_mean": mpk,
            "peak_q10": float(q_inv(pk, 0.1)), "peak_q90": float(q_inv(pk, 0.9)), "peak_over_cap": mpk / CAP,
            "plateau_mean": float(plateau.mean())}]
    for name, kw in [("入口を3秒に1人", dict(gate_s=3)), ("入口を10秒に1人", dict(gate_s=10)),
                     ("来る時刻のずれの振れを10分", dict(off_sd_min=10.0)),
                     ("数える刻みを10秒", dict(grid=np.arange(0, 30601, 10)))]:
        a, _, c, _ = run(field, **kw)
        rob.append({"variant": name, "peak_mean": float(a.mean()), "peak_q10": float(q_inv(a, 0.1)),
                    "peak_q90": float(q_inv(a, 0.9)), "peak_over_cap": float(a.mean()) / CAP, "plateau_mean": float(c.mean())})
        print(name, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2265_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "daily_peak.csv", "w", encoding="utf-8") as f:
        f.write("day,peak_inside,peak_time_s,peak_time,plateau_1030_1630\n")
        for d in range(len(pk)):
            f.write(f"{d + 1},{pk[d]},{pt[d]},{hm(pt[d])},{plateau[d]:.6f}\n")
    with open(DATA / "inside_by_minute_mean.csv", "w", encoding="utf-8") as f:
        f.write("t_s,time,inside_mean_60days,inside_day1\n")
        for i, t in enumerate(GRID):
            f.write(f"{t},{hm(t)},{mean_curve[i]:.6f},{curves[0][i]}\n")

    # ---- 図1：1日目と60日平均の館内の人数 ----
    fig, ax = plt.subplots(figsize=(9, 4.4))
    h = GRID / 3600 + 9
    ax.plot(h, curves[0], color=LIGHT, lw=1.0, label="1日目")
    ax.plot(h, mean_curve, color=BLUE, lw=1.8, label="60日の平均")
    ax.axhline(FORMULA, color=INK, ls="--", lw=1, label=f"式：150×0.92÷30分×75分＝{FORMULA:.0f}人")
    ax.axhline(mpk, color=ORANGE, ls=":", lw=1.5, label=f"日ごとの山の平均 {mpk:.2f}人")
    ax.axhline(CAP, color=GRAY, ls="-", lw=0.8, label="枠の上限 150人")
    ax.set_xlim(9, 17.5); ax.set_ylim(0, 470); ax.set_xticks(range(9, 18))
    ax.set_xticklabels([f"{x}:00" for x in range(9, 18)])
    ax.set_xlabel("時刻"); ax.set_ylabel("館内の人数（1分ごと）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    ax.set_title("館内の人数は昼に平らになり、山は枠の上限の2.7倍ほど")
    save(fig, "a2265_inside_by_minute.png", SRC)

    # ---- 図2：日ごとの山と、山の時刻（枠の始まりからの分） ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    bins = np.arange(pk.min() - 0.5, pk.max() + 1.5, 2)
    ax.hist(pk, bins=bins, color=BLUE)
    ax.axvline(mpk, color=ORANGE, lw=1.5, label=f"平均 {mpk:.2f}人")
    ax.set_xlabel("その日の館内の人数の山（人）"); ax.set_ylabel("日数（60日のうち）")
    ax.legend(frameon=False, fontsize=9); ax.set_title("日ごとの山", fontsize=12)
    ax = axes[1]
    ax.hist(in_slot / 60, bins=np.arange(0, 31, 1), color=GREEN)
    ax.set_xlim(0, 30); ax.set_xlabel("山の時刻：枠の始まりから何分後か"); ax.set_ylabel("日数（60日のうち）")
    ax.set_title("山の出る所", fontsize=12)
    fig.suptitle("山はどの日も、枠の始まりから10〜12分後に出る", y=1.02)
    save(fig, "a2265_daily_peak.png", SRC)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = ["共通の場", "入口\n3秒に1人", "入口\n10秒に1人", "ずれの振れ\n10分", "数える刻み\n10秒"]
    v = [r["peak_mean"] for r in rob]
    ax.bar(range(5), v, color=[BLUE] + [LIGHT] * 4, width=0.6)
    for i, vv in enumerate(v):
        ax.text(i, vv + 6, f"{vv:.2f}人\n（{vv / CAP:.3f}倍）", ha="center", fontsize=8.5)
    ax.axhline(FORMULA, color=INK, ls="--", lw=1, label="式 345人")
    ax.set_xticks(range(5)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylim(0, max(v) * 1.2); ax.set_ylabel("館内の人数の山（60日の平均）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("置き方を変えても、山は式の345人より上")
    save(fig, "a2265_robust.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
