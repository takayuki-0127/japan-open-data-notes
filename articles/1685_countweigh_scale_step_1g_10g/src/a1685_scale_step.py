"""1685 全体のはかりの目盛りが1gか10gかで、個数は何個刻みでしか分からなくなり、見本も同じはかりで量るとずれはどれだけ広がるか（重さで数える個数）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, read, count_from, metrics, save,
                    DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SD_A, U_SAMPLE)

NO = 1685
REPS = 10_000
SRC = "出典：架空の工場の部品A（作成者が置いた共通の場 種1677、場面の乱数 種1685・各10,000回）"
t0 = time.time()

field = make_field()
check = field_check(field)
assert check == FIELD_EXPECTED, check
lots = field["lots_a"]

# 4通り：（全体の目盛り, 見本の目盛り）。同じ乱数の品を4通りで読む
CONDS = [("A", 1.0, U_SAMPLE, "全体1g・見本0.01g（既定）"),
         ("B", 10.0, U_SAMPLE, "全体10g・見本0.01g"),
         ("C", 1.0, 1.0, "全体1g・見本も1g"),
         ("D", 10.0, 10.0, "全体10g・見本も10g")]


def r4(x):
    return float(np.round(x, 4))


def simulate(n=5000, m=10):
    """既定の流れ：ロット → n個の重さ → 見本m個（重ならない）。条件ごとに同じ種で作り直す"""
    rng = np.random.default_rng(NO)
    mu = np.empty(REPS); tot = np.empty(REPS); smp = np.empty(REPS)
    for i in range(REPS):
        k = int(rng.integers(0, 20))
        w = rng.normal(lots[k], SD_A, n)
        idx = rng.choice(n, m, replace=False)
        mu[i], tot[i], smp[i] = lots[k], w.sum(), w[idx].sum()
    return mu, tot, smp


def evaluate(mu, tot, smp, n, m, tag):
    rows, devs = [], {}
    for key, ut, us, lab in CONDS:
        sr = read(smp, us)
        c = count_from(read(tot, ut), 0.0, sr, m)
        c_exact = count_from(tot, 0.0, sr, m)          # 同じ見本の読みで、全体を丸めずに割った個数
        dev = c - n
        rnd = c - c_exact                                # 全体の目盛りだけで動いた分
        step = ut / (sr / m)                             # 全体の目盛り1つ分が何個にあたるか
        mt = metrics(dev, n)
        rows.append({"set": tag, "cond": key, "label": lab, "n": n, "m": m, "total_unit_g": ut, "sample_unit_g": us,
                     **{k: r4(v) for k, v in mt.items()},
                     "sd_over_n_pct": r4(mt["sd"] / n * 100), "abs_q90_over_n_pct": r4(mt["abs_q90"] / n * 100),
                     "step_pieces_mean": r4(np.nanmean(np.where(np.isfinite(step), step, np.nan))),
                     "step_pieces_min": r4(np.nanmin(np.where(np.isfinite(step), step, np.nan))),
                     "step_pieces_max": r4(np.nanmax(np.where(np.isfinite(step), step, np.nan))),
                     "round_part_sd": r4(rnd.std(ddof=1)), "round_part_abs_max": int(np.abs(rnd).max()),
                     "sample_read_distinct": int(np.unique(sr).size),
                     "sample_read_share_most_common": r4(pd.Series(sr).value_counts(normalize=True).iloc[0]),
                     "sample_read_most_common_g": r4(pd.Series(sr).value_counts().index[0])})
        devs[key] = (dev, rnd, sr)
    return rows, devs


mu, tot, smp = simulate()
main_rows, devs = evaluate(mu, tot, smp, 5000, 10, "main")
main = pd.DataFrame(main_rows)
main.to_csv(RES / "conditions.csv", index=False)

# data：1回ごとの値（主な5,000個・見本10個）
d = pd.DataFrame({"rep": np.arange(1, REPS + 1), "lot_mu": mu.round(6), "true_sum_g": tot.round(6), "sample_true_g": smp.round(6)})
for key, *_ in CONDS:
    d[f"dev_{key}"] = devs[key][0]
d.to_csv(DATA / "trials_main.csv", index=False)

# 目盛りだけで動いた分の分布（A・B）
rr = []
for key in ["A", "B"]:
    v, ct = np.unique(devs[key][1], return_counts=True)
    rr += [{"cond": key, "round_part": int(a), "reps": int(b)} for a, b in zip(v, ct)]
pd.DataFrame(rr).to_csv(RES / "round_part_dist.csv", index=False)

# 見本も粗いはかりで量ったときの、見本の読みの分布（C・D）
sv = []
for key in ["C", "D"]:
    v, ct = np.unique(devs[key][2], return_counts=True)
    sv += [{"cond": key, "sample_read_g": float(a), "reps": int(b)} for a, b in zip(v, ct)]
pd.DataFrame(sv).to_csv(RES / "sample_read_dist.csv", index=False)

# ロットごとのずれの平均（見本も粗いはかりのとき、見本の読みがほぼ一定になり、ロットの重さの違いがそのまま残るか）
lr = []
for j in range(20):
    msk = mu == lots[j]
    lr.append({"lot": j + 1, "mu_g": round(float(lots[j]), 6), "reps": int(msk.sum()),
               "formula_dev_if_unit_2g": r4(5000 * (lots[j] / 2.0 - 1)),
               **{f"mean_dev_{k}": r4(devs[k][0][msk].mean()) for k, *_ in CONDS}})
lot_tab = pd.DataFrame(lr)
lot_tab.to_csv(RES / "by_lot.csv", index=False)

# ---- 確かめ：数える量 500個・50,000個、見本50個 ----
rob = []
for n, m in [(500, 10), (50000, 10), (5000, 50)]:
    r, _ = evaluate(*simulate(n, m), n, m, f"n{n}_m{m}")
    rob += r
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robustness.csv", index=False)

mi = main.set_index("cond")
out = {"no": NO, "field_check": check, "field_check_ok": True,
       "settings": {"n": 5000, "m": 10, "sd_individual": SD_A, "reps": REPS, "field_seed": 1677, "scene_seed": NO,
                    "conditions": [{"cond": k, "total_unit_g": a, "sample_unit_g": b, "label": l} for k, a, b, l in CONDS]},
       "main": {k: mi.loc[k].drop(["set"]).to_dict() for k in mi.index},
       "sd_ratio_B_over_A": r4(mi.loc["B", "sd"] / mi.loc["A", "sd"]),
       "sd_ratio_C_over_A": r4(mi.loc["C", "sd"] / mi.loc["A", "sd"]),
       "sd_ratio_D_over_A": r4(mi.loc["D", "sd"] / mi.loc["A", "sd"]),
       "by_lot_D_mean_dev_range": [r4(lot_tab["mean_dev_D"].min()), r4(lot_tab["mean_dev_D"].max())],
       "by_lot_A_mean_dev_range": [r4(lot_tab["mean_dev_A"].min()), r4(lot_tab["mean_dev_A"].max())],
       "by_lot_formula_unit2g_range": [r4(lot_tab["formula_dev_if_unit_2g"].min()), r4(lot_tab["formula_dev_if_unit_2g"].max())],
       "lots_a_sd_ddof1_g": round(float(lots.std(ddof=1)), 6),
       "robustness": rob.to_dict(orient="records")}

# ---- 図 ----
labs = [f"{l}" for _, _, _, l in CONDS]
fig, ax = plt.subplots(figsize=(7.8, 4.2))
q90 = mi["abs_q90"].values
sdv = mi["sd"].values
xx = np.arange(4)
ax.bar(xx - 0.2, sdv, 0.4, color=BLUE, label="ずれの標準偏差")
ax.bar(xx + 0.2, q90, 0.4, color=ORANGE, label="|ずれ| の90%点")
for i in range(4):
    ax.text(i - 0.2, sdv[i] + 2, f"{sdv[i]:.4g}", ha="center", fontsize=8)
    ax.text(i + 0.2, q90[i] + 2, f"{q90[i]:.4g}", ha="center", fontsize=8)
ax.set_xticks(xx, [l.replace("・", "\n") for l in labs], fontsize=9)
ax.set_ylim(0, max(q90.max(), sdv.max()) * 1.15)
ax.set_ylabel("個")
ax.set_title("5,000個を数えたときのずれ（目盛りの4通り、10,000回）")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1685_four_conditions.png", SRC)

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
for ax, key, ttl in [(axes[0], "A", "全体1g（目盛り1つ≒0.5個）"), (axes[1], "B", "全体10g（目盛り1つ≒5個）")]:
    v, ct = np.unique(devs[key][1], return_counts=True)
    ax.bar(v, ct / REPS * 100, width=0.8, color=BLUE if key == "A" else ORANGE)
    ax.set_xticks(v)
    ax.set_ylim(0, ct.max() / REPS * 100 * 1.15)
    ax.set_xlabel("全体の目盛りだけで動いた個数（個）")
    ax.set_title(ttl, fontsize=11)
axes[0].set_ylabel("回の割合（%）")
fig.suptitle("同じ見本の読みで、全体を丸めずに割った個数とのちがい（見本0.01g）", fontsize=12, y=1.04)
save(fig, "a1685_round_part.png", SRC)

fig, ax = plt.subplots(figsize=(8.0, 4.2))
sets = [("n500_m10", "500個・見本10個"), ("main", "5,000個・見本10個"), ("n50000_m10", "50,000個・見本10個"), ("n5000_m50", "5,000個・見本50個")]
allr = pd.concat([main, rob])
w = 0.2
cols = [BLUE, LIGHT, ORANGE, GREEN]
for j, (key, *_r) in enumerate(CONDS):
    vals = [float(allr[(allr["set"] == s) & (allr["cond"] == key)]["abs_q90_over_n_pct"].iloc[0]) for s, _ in sets]
    ax.bar(np.arange(4) + (j - 1.5) * w, vals, w, color=cols[j], label=CONDS[j][3])
    for i, v in enumerate(vals):
        ax.text(i + (j - 1.5) * w, v + 0.04, f"{v:.4g}", ha="center", fontsize=6)
ax.set_xticks(np.arange(4), [l for _, l in sets], fontsize=9)
ax.set_ylim(0, allr["abs_q90_over_n_pct"].max() * 1.4)
ax.set_ylabel("|ずれ| の90%点 ÷ 数える量（%）")
ax.set_title("確かめ：数える量と見本の個数を変える")
ax.legend(fontsize=7.5, frameon=False, loc="upper left", ncol=2)
save(fig, "a1685_check.png", SRC)

with open(RES / "a1685_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
cols_p = ["set", "cond", "mean", "sd", "abs_median", "abs_q90", "share_over_1pct", "step_pieces_mean", "round_part_sd",
          "round_part_abs_max", "sample_read_distinct", "sample_read_share_most_common", "sample_read_most_common_g", "abs_q90_over_n_pct"]
print(main[cols_p].to_string())
print(rob[cols_p].to_string())
print(lot_tab.to_string())
print(f"{time.time() - t0:.1f}s")
