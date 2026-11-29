"""1553 印の表を、入れる数の見込み1,000個で作ったのに2,000個入ると、誤って「ある」と出る割合は何倍になるか（ハッシュ表）
架空のプログラムの中の「あるかないかを確かめる印の表」。すべて作成者が置いた前提からのシミュレーション。seed 1553
"""
import json, time
from math import exp, log
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT, INK

T0 = time.time()
SEED = 1553
REPS = 1000
ROB_REPS = 200
N_TEST = 10_000
PLAN = 1000
SRC = "出典：架空のプログラムの中の印の表（作成者が置いた印の付け方からのシミュレーション、seed 1553）"
rng = np.random.default_rng(SEED)

BASE_CHECK = [250, 500, 750, 1000, 1100, 1200, 1300, 1400, 1500, 1750, 2000, 2500, 3000]


def formula(n, m, k):
    return (1 - exp(-k * n / m)) ** k


def formula_set_share(n, m, k):
    return 1 - exp(-k * n / m)


def simulate(m, k, checks, reps):
    """1回ごとに：入れる鍵の印の場所（鍵ごとに k 個、乱数で引いた場所と見なす）と、入れていない鍵10,000個の場所を引き、
    入れた数が checks に達するたびに、入れていない鍵のうち k 個の印がすべて付いている（誤って「ある」）割合を数える"""
    nmax = max(checks)
    fp = np.zeros((reps, len(checks))); share = np.zeros((reps, len(checks)))
    for r in range(reps):
        ins = rng.integers(0, m, size=(nmax, k))
        test = rng.integers(0, m, size=(N_TEST, k))
        bits = np.zeros(m, dtype=bool)
        done = 0
        for j, c in enumerate(checks):
            bits[ins[done:c].ravel()] = True
            done = c
            fp[r, j] = bits[test].all(axis=1).mean()
            share[r, j] = bits.mean()
    return fp, share


# ---- 基本：印の枠1万、関数3つ、見込み1,000個
fp, share = simulate(10_000, 3, BASE_CHECK, REPS)
base_rows = []
i1000 = BASE_CHECK.index(1000)
for j, c in enumerate(BASE_CHECK):
    base_rows.append(dict(n_inserted=c, times_plan=round(c / PLAN, 2), false_yes_mean=round(fp[:, j].mean(), 6),
                          false_yes_p10=round(float(np.quantile(fp[:, j], 0.1)), 6), false_yes_p90=round(float(np.quantile(fp[:, j], 0.9)), 6),
                          formula_false_yes=round(formula(c, 10_000, 3), 6),
                          ratio_to_plan=round(fp[:, j].mean() / fp[:, i1000].mean(), 3),
                          formula_ratio_to_plan=round(formula(c, 10_000, 3) / formula(PLAN, 10_000, 3), 3),
                          marked_share=round(share[:, j].mean(), 4), formula_marked_share=round(formula_set_share(c, 10_000, 3), 4)))
base = pd.DataFrame(base_rows)
base.to_csv(RES / "base_by_inserted.csv", index=False)
# 1回ごとの2,000個÷1,000個の比
per_rep_ratio = fp[:, BASE_CHECK.index(2000)] / fp[:, i1000]

# 式で「見込みのときの2倍」になる入れた数
target = 2 * formula(PLAN, 10_000, 3)
n_double_formula = -log(1 - target ** (1 / 3)) * 10_000 / 3

# ---- 確かめ：1個あたりの印の枠（5・10・20枠）×関数の数（3つ、見込みでいちばん誤りが少なくなる数）
# 関数の数を、見込みの数でいちばん誤りが少なくなる数（1個あたりの枠×0.693を丸めた数）にした場合も足す（5枠では3つで同じ）
ROB = [(5_000, 3), (10_000, 3), (20_000, 3), (10_000, round(10 * log(2))), (20_000, round(20 * log(2)))]
rob_rows = []
for m, k in ROB:
    f2, s2 = simulate(m, k, [1000, 1500, 2000], ROB_REPS)
    rob_rows.append(dict(marks=m, marks_per_planned_key=m // PLAN, functions=k,
                         false_yes_1000=round(f2[:, 0].mean(), 6), false_yes_1500=round(f2[:, 1].mean(), 6), false_yes_2000=round(f2[:, 2].mean(), 6),
                         ratio_1500=round(f2[:, 1].mean() / f2[:, 0].mean(), 3), ratio_2000=round(f2[:, 2].mean() / f2[:, 0].mean(), 3),
                         formula_1000=round(formula(1000, m, k), 6), formula_2000=round(formula(2000, m, k), 6),
                         formula_ratio_2000=round(formula(2000, m, k) / formula(1000, m, k), 3),
                         marked_share_1000=round(s2[:, 0].mean(), 4), marked_share_2000=round(s2[:, 2].mean(), 4)))
rob = pd.DataFrame(rob_rows)
rob.to_csv(RES / "robust_marks_functions.csv", index=False)

# ---- データ：基本の1回ごとの誤って「ある」の割合（1,000個・2,000個）
pd.DataFrame({"rep": np.arange(1, REPS + 1), "false_yes_at_1000": fp[:, i1000], "false_yes_at_2000": fp[:, BASE_CHECK.index(2000)],
              "marked_share_at_1000": share[:, i1000], "marked_share_at_2000": share[:, BASE_CHECK.index(2000)]}).to_csv(
    DATA / "base_per_rep.csv", index=False)


def b(n, col):
    return float(base[base.n_inserted == n][col].iloc[0])


main = {"seed": SEED, "reps": REPS, "robust_reps": ROB_REPS, "n_test_keys": N_TEST, "marks": 10_000, "functions": 3, "planned_keys": PLAN,
        "false_yes_at_1000": b(1000, "false_yes_mean"), "false_yes_at_2000": b(2000, "false_yes_mean"),
        "false_yes_at_1000_p10_p90": [b(1000, "false_yes_p10"), b(1000, "false_yes_p90")],
        "false_yes_at_2000_p10_p90": [b(2000, "false_yes_p10"), b(2000, "false_yes_p90")],
        "ratio_2000_to_1000": b(2000, "ratio_to_plan"), "formula_ratio_2000_to_1000": b(2000, "formula_ratio_to_plan"),
        "formula_false_yes_at_1000": b(1000, "formula_false_yes"), "formula_false_yes_at_2000": b(2000, "formula_false_yes"),
        "per_rep_ratio_p10_p90": [round(float(np.quantile(per_rep_ratio, 0.1)), 3), round(float(np.quantile(per_rep_ratio, 0.9)), 3)],
        "per_rep_ratio_min": round(float(per_rep_ratio.min()), 3),
        "marked_share_at_1000": b(1000, "marked_share"), "marked_share_at_2000": b(2000, "marked_share"),
        "marked_share_ratio": round(b(2000, "marked_share") / b(1000, "marked_share"), 3),
        "marked_share_ratio_cubed": round((b(2000, "marked_share") / b(1000, "marked_share")) ** 3, 3),
        "n_double_formula": round(n_double_formula, 1), "n_double_formula_times_plan": round(n_double_formula / PLAN, 3),
        "ratio_at_1300": b(1300, "ratio_to_plan"), "ratio_at_1400": b(1400, "ratio_to_plan"),
        "ratio_at_3000": b(3000, "ratio_to_plan"),
        "robust_ratio_2000_range": [float(rob.ratio_2000.min()), float(rob.ratio_2000.max())]}
with open(RES / "a1553_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：入れた数と誤って「ある」の割合
fig, ax = plt.subplots(figsize=(8, 4.3))
ns = np.linspace(0, 3000, 301)
ax.plot(ns, [formula(n, 10_000, 3) * 100 for n in ns], color=GRAY, lw=1.5, label="式の値")
ax.fill_between(base.n_inserted, base.false_yes_p10 * 100, base.false_yes_p90 * 100, color=LIGHT, alpha=0.6, label="1回ごとの10〜90%の範囲")
ax.plot(base.n_inserted, base.false_yes_mean * 100, "o", color=BLUE, ms=5, label="数えた値（1,000回の平均）")
lin = [b(1000, "false_yes_mean") * 100 * n / 1000 for n in ns]
ax.plot(ns, lin, "--", color=ORANGE, lw=1.3, label="入れた数に比例すると見た線")
for n in [1000, 2000]:
    v = b(n, "false_yes_mean") * 100
    ax.annotate(f"{n:,}個：{v:.4f}%", (n, v), xytext=(n - 700, v + 2.2), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
ax.axvline(1000, color=GRAY, lw=0.6, ls=":")
ax.set_xlim(0, 3000); ax.set_ylim(0, max(base.false_yes_p90) * 100 * 1.1)
ax.set_xlabel("入れた鍵の数（見込みは1,000個）"); ax.set_ylabel("誤って「ある」と出た割合（%）")
ax.set_title("見込みの2倍入れると、誤って「ある」は2倍ではすまない")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1553_false_yes.png", SRC)

# ---- 図2：2,000個÷1,000個の比（確かめの5通り。関数3つと、見込みでいちばん誤りが少ない数とで縦の目盛りを分ける）
fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [3, 2]})
for ax, sub, ttl in [(axs[0], rob[rob.functions == 3], "関数の数3"), (axs[1], rob[rob.functions != 3], "関数の数を見込みで最少の誤りにした")]:
    xb = np.arange(len(sub))
    cols = [BLUE if (r.marks == 10_000 and r.functions == 3) else LIGHT for r in sub.itertuples()]
    ax.bar(xb, sub.ratio_2000, 0.6, color=cols)
    for xi, v, fv in zip(xb, sub.ratio_2000, sub.formula_ratio_2000):
        ax.text(xi, v, f"{v:.3f}倍\n（式{fv:.3f}倍）", ha="center", va="bottom", fontsize=8)
    ax.axhline(2, color=ORANGE, lw=1.2, ls="--")
    ax.text(len(sub) - 0.55, 2, "2倍", color=ORANGE, va="bottom", ha="right", fontsize=9)
    ax.set_xticks(xb, [f"1個あたり{r.marks_per_planned_key}枠\n関数の数{r.functions}" for r in sub.itertuples()], fontsize=8.5)
    ax.set_ylim(0, sub.ratio_2000.max() * 1.25)
    ax.set_title(ttl, fontsize=10.5)
axs[0].set_ylabel("2,000個のとき÷1,000個のとき（倍）")
fig.suptitle("見込み1,000個の印の表に2,000個入れたときの誤りの増え方（各200回）", fontsize=12.5, y=1.02)
fig.tight_layout()
save(fig, "a1553_ratio_robust.png", SRC, y=-0.02)

# ---- 図3：印の付いた枠の割合
fig, ax = plt.subplots(figsize=(7.6, 4))
ax.plot(ns, [formula_set_share(n, 10_000, 3) * 100 for n in ns], color=GRAY, lw=1.5, label="式の値")
ax.plot(base.n_inserted, base.marked_share * 100, "o", color=BLUE, ms=5, label="数えた値（1,000回の平均）")
for n in [1000, 2000]:
    v = b(n, "marked_share") * 100
    ax.annotate(f"{n:,}個：{v:.2f}%", (n, v), xytext=(n + 150, v - 9), fontsize=9, arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
ax.set_xlim(0, 3000); ax.set_ylim(0, 100)
ax.set_xlabel("入れた鍵の数（見込みは1,000個）"); ax.set_ylabel("印の付いた枠の割合（%）")
ax.set_title("印の付いた枠は2倍まで増えないが、3つとも当たる見込みは3乗で効く")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a1553_marked_share.png", SRC)

print(base.to_string()); print(rob.to_string()); print(json.dumps(main, ensure_ascii=False))
print("sec", round(time.time() - T0, 1))
