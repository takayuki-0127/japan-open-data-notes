"""1530 待ちの目標を「平均3分以内」にするか「9割の客が5分以内」にするかで、時間帯ごとに要る人数はどれだけ違うのか？（架空のデータ）

架空の施設の受付（9時〜21時の12の時間帯）。時間帯ごとの1時間あたりの客の数、1人の客を受ける時間を作成者が置き、
乱数で400日分の客を作る。朝の時間帯から順に、目標を満たすいちばん少ない人数を決める（前の時間帯から残った列も入れる）。
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from shiftsim import make_days, run_day, slot_of, greedy

SEED = 1530
SRC = "出典：架空の施設の受付（作成者が置いた客の来方・受ける時間からの乱数、seed 1530）"
RATES = np.array([30, 45, 60, 80, 95, 70, 55, 60, 75, 90, 65, 40], dtype=float)
LABEL = [f"{9 + h}時" for h in range(12)]
N_DAYS, SVC_MEAN, SVC_SD = 400, 4.0, 3.0


def ok_mean(x):
    return lambda w: w.mean() <= x


def ok_line(line, share):
    return lambda w: (w <= line).mean() >= share


def per_slot(w, sl, H=12):
    return {"mean_wait": [round(float(np.mean(w[sl == h])), 3) for h in range(H)],
            "within5_pct": [round(float((w[sl == h] <= 5).mean() * 100), 2) for h in range(H)],
            "over10_pct": [round(float((w[sl == h] > 10).mean() * 100), 2) for h in range(H)]}


def main():
    rng = np.random.default_rng(SEED)
    a, s, o = make_days(rng, RATES, N_DAYS, SVC_MEAN, SVC_SD)
    sl = slot_of(o)
    pA = greedy(a, s, o, ok_mean(3.0))
    pB = greedy(a, s, o, ok_line(5.0, 0.9))
    wA, _ = run_day(a, s, o, pA)
    wB, _ = run_day(a, s, o, pB)
    mA, mB = per_slot(wA, sl), per_slot(wB, sl)
    load = RATES * SVC_MEAN / 60
    tab = pd.DataFrame({"slot": LABEL, "customers_per_hour": RATES, "work_in_persons": np.round(load, 3),
                        "staff_mean3": pA, "staff_p90_5": pB, "diff_B_minus_A": pB - pA,
                        "A_mean_wait": mA["mean_wait"], "A_within5_pct": mA["within5_pct"], "A_over10_pct": mA["over10_pct"],
                        "B_mean_wait": mB["mean_wait"], "B_within5_pct": mB["within5_pct"], "B_over10_pct": mB["over10_pct"]})
    tab.to_csv(RES / "by_slot.csv", index=False)

    # 1日目の客（data）
    d0 = slice(o[0, 0], o[0, -1])
    pd.DataFrame({"slot": sl[d0] + 9, "arrive_min": np.round(a[d0], 3), "service_min": np.round(s[d0], 3),
                  "wait_A": np.round(wA[d0], 3), "wait_B": np.round(wB[d0], 3)}).to_csv(DATA / "customers_day1.csv", index=False)

    # 目標の数字を変える（基本の置き方のまま）
    trows = []
    for x in [2.0, 3.0, 4.0]:
        p = greedy(a, s, o, ok_mean(x))
        trows.append({"target": f"平均{x:.0f}分以内", "staff_hours": int(p.sum()), "peak_staff": int(p.max()), "plan": " ".join(map(str, p))})
    for line, sh in [(3.0, 0.9), (5.0, 0.9), (8.0, 0.9), (5.0, 0.95), (5.0, 0.8)]:
        p = greedy(a, s, o, ok_line(line, sh))
        trows.append({"target": f"{sh*100:.0f}%の客が{line:.0f}分以内", "staff_hours": int(p.sum()), "peak_staff": int(p.max()), "plan": " ".join(map(str, p))})
    targets = pd.DataFrame(trows)
    targets.to_csv(RES / "targets.csv", index=False)

    # 確かめ：受ける時間の平均×ばらつき（仕事の量は同じになるよう客の数をそろえる）
    rrows = []
    for k, m in enumerate([2.0, 4.0, 6.0]):
        for j, cv in enumerate([0.5, 0.75, 1.0]):
            r2 = np.random.default_rng(SEED * 10 + k * 3 + j)
            a2, s2, o2 = make_days(r2, RATES * SVC_MEAN / m, 200, m, m * cv)
            qa = greedy(a2, s2, o2, ok_mean(3.0)); qb = greedy(a2, s2, o2, ok_line(5.0, 0.9))
            rrows.append({"service_mean_min": m, "service_sd_min": m * cv, "staff_hours_mean3": int(qa.sum()),
                          "staff_hours_p90_5": int(qb.sum()), "diff_B_minus_A": int(qb.sum() - qa.sum()),
                          "slots_B_more": int((qb > qa).sum()), "slots_A_more": int((qa > qb).sum()),
                          "plan_mean3": " ".join(map(str, qa)), "plan_p90_5": " ".join(map(str, qb))})
    robust = pd.DataFrame(rrows)
    robust.to_csv(RES / "robust.csv", index=False)

    out = {"setup": {"slots": "9時〜21時の1時間ずつ12", "customers_per_hour": RATES.tolist(), "service_mean_min": SVC_MEAN,
                     "service_sd_min": SVC_SD, "days": N_DAYS, "customers": int(len(a))},
           "base": {"staff_hours_mean3": int(pA.sum()), "staff_hours_p90_5": int(pB.sum()),
                    "slots_B_more": int((pB > pA).sum()), "slots_A_more": int((pA > pB).sum()), "slots_same": int((pA == pB).sum()),
                    "A_all_mean_wait": round(float(wA.mean()), 3), "A_all_within5_pct": round(float((wA <= 5).mean() * 100), 2),
                    "B_all_mean_wait": round(float(wB.mean()), 3), "B_all_within5_pct": round(float((wB <= 5).mean() * 100), 2),
                    "A_slots_within5_below90": int((np.array(mA["within5_pct"]) < 90).sum()),
                    "A_min_within5_pct": float(min(mA["within5_pct"])), "B_max_mean_wait": float(max(mB["mean_wait"])),
                    "A_max_mean_wait": float(max(mA["mean_wait"]))},
           "targets": targets.to_dict("records"),
           "robust_summary": {"diff_min": int(robust.diff_B_minus_A.min()), "diff_max": int(robust.diff_B_minus_A.max()),
                              "cases_B_more_hours": int((robust.diff_B_minus_A > 0).sum()),
                              "cases_A_more_hours": int((robust.diff_B_minus_A < 0).sum()),
                              "cases_same_hours": int((robust.diff_B_minus_A == 0).sum())}}
    json.dump(out, open(RES / "a1530_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：時間帯ごとの人数
    x = np.arange(12)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x - 0.2, pA, 0.4, color=BLUE, label=f"平均3分以内（1日{pA.sum()}人・時間）")
    ax.bar(x + 0.2, pB, 0.4, color=ORANGE, label=f"9割の客が5分以内（1日{pB.sum()}人・時間）")
    ax.set_xticks(x, LABEL, fontsize=9); ax.set_ylabel("置く人数（人）"); ax.set_ylim(0, max(pB.max(), pA.max()) + 2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("時間帯ごとに要る人数：2つの目標で違ったのは12のうち%dの時間帯" % int((pA != pB).sum()))
    save(fig, "a1530_plan.png", SRC)

    # 図2：5分以内に受けてもらえた客の割合
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x - 0.2, mA["within5_pct"], 0.4, color=BLUE, label="「平均3分以内」で決めた人数")
    ax.bar(x + 0.2, mB["within5_pct"], 0.4, color=ORANGE, label="「9割の客が5分以内」で決めた人数")
    ax.axhline(90, color=INK, lw=1, ls="--", label="9割")
    ax.set_xticks(x, LABEL, fontsize=9); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("5分以内に受けてもらえた客（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3)
    ax.set_title("「平均3分以内」の人数では、9割に届かない時間帯が出た")
    save(fig, "a1530_within5.png", SRC)

    # 図3：確かめの9通り
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    lab = [f"{r.service_mean_min:.0f}分・{r.service_sd_min:g}分" for r in robust.itertuples()]
    col = [ORANGE if v > 0 else (BLUE if v < 0 else GRAY) for v in robust.diff_B_minus_A]
    ax.bar(np.arange(len(robust)), robust.diff_B_minus_A, color=col)
    for i, v in enumerate(robust.diff_B_minus_A):
        ax.text(i, v + (0.3 if v >= 0 else -0.3), f"{v:+d}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(np.arange(len(robust)), lab, fontsize=8, rotation=30)
    ax.set_xlabel("1人の客を受ける時間（平均・標準偏差）。仕事の量は同じにそろえた")
    ax.set_ylabel("1日の人・時間の差\n（9割の客が5分以内 − 平均3分以内）", fontsize=10)
    lo, hi = robust.diff_B_minus_A.min(), robust.diff_B_minus_A.max()
    ax.set_ylim(min(lo, 0), max(hi, 0) + 2)
    ax.set_title(f"9通りすべてで「9割の客が5分以内」のほうが{lo}〜{hi}人・時間多く要った")
    save(fig, "a1530_robust.png", SRC, y=-0.1)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(tab.to_string()); print(robust.to_string()); print(targets.to_string())


if __name__ == "__main__":
    main()
