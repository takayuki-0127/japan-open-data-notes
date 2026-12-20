"""2271 枠の上限を150人から120人に下げると、館内の人数の山は何人下がり、1日の入場は何人減るのか？（時間指定の入場）

企画123の共通の場（場の種2265）を使い、caps=[120]*16 にして、共通の場（150人）と比べる。
券 j に同じ乱数の行を当てるので、枠の上限を変えると、枠ごとに当たる行はずれる（枠ごとの人は入れかわる）。
数える量：館内の人数の山（60日の平均）の差、1日の来た人の差の平均、10:30〜16:30 の館内の人数の平均。
この場面は場面の乱数を使わない（場面の種2271は使わない）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, count_inside, field_check, q_inv, FIELD_EXPECTED, GRID, NOSHOW_P,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2271）。企画123の共通の場（架空の展示館、乱数 seed 2265）"
MID = (GRID >= 5400) & (GRID <= 27000)      # 10:30〜16:30


def run(field, cap, gate_s=5):
    pk, come, plateau, curve = [], [], [], np.zeros(len(GRID))
    for u, za, zp, zr in field:
        p = build_day(u, za, zp, zr, caps=[cap] * 16, gate_s=gate_s)
        ins = count_inside(p["entry"], p["exit"])
        pk.append(ins.max()); come.append(len(p["j"])); plateau.append(ins[MID].mean()); curve += ins
    pk = np.array(pk)
    return {"cap": cap, "gate_s": gate_s, "mean_peak": float(pk.mean()), "peak_q10": float(q_inv(pk, 0.1)),
            "peak_q90": float(q_inv(pk, 0.9)), "peak_min": int(pk.min()), "peak_max": int(pk.max()),
            "mean_come": float(np.mean(come)), "mean_inside_1030_1630": float(np.mean(plateau)),
            "formula_plateau": cap * (1 - NOSHOW_P) * 2.5}, pk, np.array(come), curve / 60


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    field = list(iter_field())
    res, pks, comes, curves = {}, {}, {}, {}
    for cap in (150, 140, 130, 120, 100):
        res[cap], pks[cap], comes[cap], curves[cap] = run(field, cap)
        print(cap, round(time.time() - t0, 1))
    b, c = res[150], res[120]
    out["main"] = {"cap150": b, "cap120": c,
                   "peak_drop": b["mean_peak"] - c["mean_peak"], "peak_drop_pct": 100 * (1 - c["mean_peak"] / b["mean_peak"]),
                   "peak_drop_if_20pct": 0.2 * b["mean_peak"],
                   "daily_peak_drop_min": int((pks[150] - pks[120]).min()), "daily_peak_drop_max": int((pks[150] - pks[120]).max()),
                   "come_drop": b["mean_come"] - c["mean_come"], "formula_come_drop": 30 * 16 * (1 - NOSHOW_P),
                   "plateau_drop": b["mean_inside_1030_1630"] - c["mean_inside_1030_1630"],
                   "peak_minus_plateau_150": b["mean_peak"] - b["mean_inside_1030_1630"],
                   "peak_minus_plateau_120": c["mean_peak"] - c["mean_inside_1030_1630"]}
    m = out["main"]
    m["peak_drop_short_of_20pct"] = m["peak_drop_if_20pct"] - m["peak_drop"]
    m["peak_minus_plateau_shrink"] = m["peak_minus_plateau_150"] - m["peak_minus_plateau_120"]
    m["peak_minus_plateau_shrink_if_20pct"] = 0.2 * m["peak_minus_plateau_150"]
    rows = []
    for cap in (150, 140, 130, 120, 100):
        r = res[cap]
        rows.append({"variant": f"上限{cap}人", "cap": cap, "gate_s": 5, "mean_peak": r["mean_peak"],
                     "peak_drop": b["mean_peak"] - r["mean_peak"], "peak_drop_if_proportional": b["mean_peak"] * (1 - cap / 150),
                     "mean_come": r["mean_come"], "come_drop": b["mean_come"] - r["mean_come"],
                     "mean_inside_1030_1630": r["mean_inside_1030_1630"], "formula_plateau": r["formula_plateau"]})
    g150 = run(field, 150, gate_s=3)[0]; g120 = run(field, 120, gate_s=3)[0]
    print("gate3", round(time.time() - t0, 1))
    for cap, r in ((150, g150), (120, g120)):
        rows.append({"variant": f"上限{cap}人・入口3秒に1人", "cap": cap, "gate_s": 3, "mean_peak": r["mean_peak"],
                     "peak_drop": g150["mean_peak"] - r["mean_peak"], "peak_drop_if_proportional": g150["mean_peak"] * (1 - cap / 150),
                     "mean_come": r["mean_come"], "come_drop": g150["mean_come"] - r["mean_come"],
                     "mean_inside_1030_1630": r["mean_inside_1030_1630"], "formula_plateau": r["formula_plateau"]})
    out["robust"] = rows

    with open(RES / "a2271_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "daily_peak_come.csv", "w", encoding="utf-8") as f:
        f.write("day,peak_cap150,peak_cap120,come_cap150,come_cap120\n")
        for d in range(60):
            f.write(f"{d + 1},{pks[150][d]},{pks[120][d]},{comes[150][d]},{comes[120][d]}\n")
    with open(DATA / "mean_inside_by_minute.csv", "w", encoding="utf-8") as f:
        f.write("t_s,clock,cap150,cap120\n")
        for i, t in enumerate(GRID):
            f.write(f"{t},{9 + t // 3600}:{(t % 3600) // 60:02d},{curves[150][i]:.4f},{curves[120][i]:.4f}\n")

    # 図1：60日の平均の館内の人数
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    hrs = 9 + GRID / 3600
    ax.plot(hrs, curves[150], color=BLUE, lw=1.4, label="上限150人")
    ax.plot(hrs, curves[120], color=ORANGE, lw=1.4, label="上限120人")
    for cap, col in ((150, BLUE), (120, ORANGE)):
        ax.hlines(res[cap]["mean_peak"], 9, 17.5, color=col, ls=":", lw=1)
        ax.text(17.45, res[cap]["mean_peak"] + 6, f"日ごとの山の平均 {res[cap]['mean_peak']:.2f}人", color=col, fontsize=8.5, ha="right",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_xlim(9, 17.5); ax.set_ylim(0, 450)
    ax.set_xticks(range(9, 18)); ax.set_xticklabels([f"{h}:00" for h in range(9, 18)], fontsize=9)
    ax.set_ylabel("館内の人数（60日の平均）"); ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2)
    ax.set_title("上限を2割下げると、館内の人数の曲線はほぼ2割下がる")
    save(fig, "a2271_inside_curve.png", SRC + "。点線は日ごとの山（1分ごとの最大）を60日で平均した値")

    # 図2：上限と山の下がり方
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    caps = [150, 140, 130, 120, 100]
    dr = [b["mean_peak"] - res[k]["mean_peak"] for k in caps]
    pr = [b["mean_peak"] * (1 - k / 150) for k in caps]
    x = np.arange(len(caps))
    ax.bar(x, dr, color=[LIGHT, LIGHT, LIGHT, ORANGE, LIGHT], width=0.55, label="数えた山の下がり（60日の平均どうし）")
    ax.plot(x, pr, "o", color=INK, ms=5, label="上限と同じ割合で下がると見た値")
    for xi, v in zip(x, dr):
        if v > 0:
            ax.text(xi, v / 2, f"{v:.2f}", ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}人" for k in caps]); ax.set_ylim(0, max(pr) * 1.18)
    ax.set_xlabel("枠の上限"); ax.set_ylabel("館内の人数の山の下がり（人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("山の下がりは、上限と同じ割合で見た値より少し小さい")
    save(fig, "a2271_peak_drop_by_cap.png", SRC + "。上限150人との差")

    # 図3：日ごとの山
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    bins = np.arange(300, 431, 3)
    ax.hist(pks[150], bins=bins, color=BLUE, alpha=0.85, label="上限150人")
    ax.hist(pks[120], bins=bins, color=ORANGE, alpha=0.85, label="上限120人")
    ax.set_xlabel("その日の館内の人数の山（人）"); ax.set_ylabel("日数（60日のうち）")
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("60日とも、上限120人の山は150人の山より低い")
    save(fig, "a2271_daily_peak_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
