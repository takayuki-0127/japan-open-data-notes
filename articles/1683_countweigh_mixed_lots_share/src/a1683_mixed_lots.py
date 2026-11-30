"""1683 2つのロットがまざった箱を、箱の札のロットの見本で数えると、まざる割合ごとに個数はどれだけずれるか（重さで数える個数）"""
import json, time, itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, read, count_from, metrics, save,
                    DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SD_A, U_TOTAL, U_SAMPLE)

NO = 1683
REPS = 10_000
N = 5000
SRC = "出典：架空の工場の部品A（作成者が置いた共通の場 種1677、場面の乱数 種1683・各10,000回）"
t0 = time.time()

field = make_field()
check = field_check(field)
assert check == FIELD_EXPECTED, check
lots = field["lots_a"]
iL, iH = int(lots.argmin()), int(lots.argmax())   # いちばん軽いロット（札のロット）・いちばん重いロット


def r4(x):
    return float(np.round(x, 4))


def run(mu_l, mu_h, pct, m=10, sample_from="label", keep=False):
    """重いほうの割合 pct%。1回ごとに：軽いほうの重さ → 重いほうの重さ → 見本m個（この順に引く）"""
    rng = np.random.default_rng(NO)  # 条件ごとに同じ種で作り直す
    n_h = int(np.floor(N * pct / 100 + 0.5))
    n_l = N - n_h
    dev = np.empty(REPS, dtype=np.int64)
    rows = []
    for i in range(REPS):
        wl = rng.normal(mu_l, SD_A, n_l)
        wh = rng.normal(mu_h, SD_A, n_h)
        if sample_from == "label":          # 札のロットから、数える品とは別に新しく m 個
            s = rng.normal(mu_l, SD_A, m)
        else:                               # 確かめ：まざった箱の中から m 個（重ならない）
            w = np.concatenate([wl, wh])
            s = w[rng.choice(N, m, replace=False)]
        tot = wl.sum() + wh.sum()
        tr, sr = float(read(tot, U_TOTAL)), float(read(s.sum(), U_SAMPLE))
        c = int(count_from(tr, 0.0, sr, m))
        dev[i] = c - N
        if keep:
            rows.append({"rep": i + 1, "true_sum_g": tot, "total_read_g": tr, "sample_read_g": sr, "count": c, "dev": c - N})
    return dev, n_h, rows


PCTS = list(range(0, 101, 10))
mu_l, mu_h = float(lots[iL]), float(lots[iH])
ratio = mu_h / mu_l

main_rows = []
for p in PCTS:
    d, n_h, rows = run(mu_l, mu_h, p, keep=(p == 50))
    if p == 50:
        pd.DataFrame(rows).round(6).to_csv(DATA / "trials_q50.csv", index=False)
    mt = metrics(d, N)
    main_rows.append({"heavy_pct": p, "heavy_count": n_h, "formula_bias": r4(n_h * (ratio - 1)),
                      **{k: r4(v) for k, v in mt.items()}})
main = pd.DataFrame(main_rows)
sd0 = float(main.loc[main["heavy_pct"] == 0, "sd"].iloc[0])
main["abs_mean_over_sd_q0"] = (main["mean"].abs() / sd0).round(4)
main["mean_minus_formula"] = (main["mean"] - main["formula_bias"]).round(4)
main.to_csv(RES / "by_share.csv", index=False)

# 見本の誤差（q=0 の標準偏差）を偏りが超えるのは何%から
first_bias_over_sd = int(main.loc[main["mean"].abs() > sd0, "heavy_pct"].min())
first_share_over_half = int(main.loc[main["share_over_1pct"] > 0.5, "heavy_pct"].min())

# ---- 確かめ ----
rob = []
# (1) 見本を、まざった箱の中から取る
for p in PCTS:
    d, n_h, _ = run(mu_l, mu_h, p, sample_from="box")
    rob.append({"kind": "sample_from_box", "lot_light": iL + 1, "lot_heavy": iH + 1, "m": 10, "heavy_pct": p,
                **{k: r4(v) for k, v in metrics(d, N).items()}})
# (2) 見本を50個にする（札のロットから）
for p in PCTS:
    d, n_h, _ = run(mu_l, mu_h, p, m=50)
    rob.append({"kind": "m50", "lot_light": iL + 1, "lot_heavy": iH + 1, "m": 50, "heavy_pct": p,
                **{k: r4(v) for k, v in metrics(d, N).items()}})
# (3) ロットの差が中くらいの組（190組の差の中央値にいちばん近い組。軽いほうを札にする）
pairs = sorted(itertools.combinations(range(20), 2))
diffs = np.array([abs(lots[a] - lots[b]) for a, b in pairs])
med = float(np.median(diffs))
a, b = pairs[int(np.argmin(np.abs(diffs - med)))]
jl, jh = (a, b) if lots[a] < lots[b] else (b, a)
for p in PCTS:
    d, n_h, _ = run(float(lots[jl]), float(lots[jh]), p)
    rob.append({"kind": "median_pair", "lot_light": jl + 1, "lot_heavy": jh + 1, "m": 10, "heavy_pct": p,
                **{k: r4(v) for k, v in metrics(d, N).items()}})
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robustness.csv", index=False)

pd.DataFrame({"lot": np.arange(1, 21), "mean_g": lots.round(6)}).to_csv(DATA / "field_lots_a.csv", index=False)

med_pair = {"lot_light": jl + 1, "lot_heavy": jh + 1, "mu_light": round(float(lots[jl]), 6), "mu_heavy": round(float(lots[jh]), 6),
            "diff_g": round(float(lots[jh] - lots[jl]), 6), "median_diff_190_pairs_g": round(med, 6),
            "ratio_minus1_pct": r4((lots[jh] / lots[jl] - 1) * 100)}
rm = rob[rob["kind"] == "median_pair"]
rm50 = rob[rob["kind"] == "m50"]
sd0_m50 = float(rm50.loc[rm50["heavy_pct"] == 0, "sd"].iloc[0])
sd0_med = float(rm.loc[rm["heavy_pct"] == 0, "sd"].iloc[0])
out = {"no": NO, "field_check": check, "field_check_ok": True,
       "settings": {"n": N, "m": 10, "sd_individual": SD_A, "reps": REPS, "field_seed": 1677, "scene_seed": NO,
                    "total_unit_g": U_TOTAL, "sample_unit_g": U_SAMPLE,
                    "lot_light_1based": iL + 1, "mu_light_g": round(mu_l, 6),
                    "lot_heavy_1based": iH + 1, "mu_heavy_g": round(mu_h, 6),
                    "ratio_heavy_over_light": round(ratio, 6), "ratio_minus1_pct": r4((ratio - 1) * 100)},
       "sd_at_q0": sd0, "first_pct_abs_mean_over_sd_q0": first_bias_over_sd,
       "first_pct_share_over_1pct_above_half": first_share_over_half,
       "q100": main_rows[-1], "q50": main_rows[5], "q10": main_rows[1], "q0": main_rows[0],
       "mean_minus_formula_range": [float(main["mean_minus_formula"].min()), float(main["mean_minus_formula"].max())],
       "median_pair": med_pair,
       "median_pair_first_pct_abs_mean_over_sd_q0": int(rm.loc[rm["mean"].abs() > sd0_med, "heavy_pct"].min()) if (rm["mean"].abs() > sd0_med).any() else None,
       "m50_sd_at_q0": sd0_m50,
       "m50_first_pct_abs_mean_over_sd_q0": int(rm50.loc[rm50["mean"].abs() > sd0_m50, "heavy_pct"].min()),
       "sample_from_box_abs_mean_max": r4(rob.loc[rob["kind"] == "sample_from_box", "mean"].abs().max()),
       "sample_from_box_sd_range": [r4(rob.loc[rob["kind"] == "sample_from_box", "sd"].min()),
                                    r4(rob.loc[rob["kind"] == "sample_from_box", "sd"].max())]}

# ---- 図 ----
x = main["heavy_pct"].values
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.fill_between(x, -sd0, sd0, color=LIGHT, alpha=0.5, lw=0, label=f"見本の誤差の幅（まざらないときの標準偏差 ±{sd0:.4g}個）")
ax.plot(x, main["formula_bias"], color=ORANGE, lw=1.4, ls="--", label="式：重いほうの個数×（重さの比−1）")
ax.plot(x, main["mean"], "o", color=BLUE, ms=5, label="ずれの平均（10,000回）")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(x)
ax.set_xlabel("重いロット（ロット5）のまざる割合（%）")
ax.set_ylabel("出した個数 − 本当の個数（個）")
ax.set_title("札のロット（ロット4）の見本で数えたときのずれの平均")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1683_bias_by_share.png", SRC)

fig, ax = plt.subplots(figsize=(7.4, 4.0))
v = main["share_over_1pct"].values * 100
ax.bar([f"{p}%" for p in x], v, color=[ORANGE if p in (0, 100) else BLUE for p in x])
for i, t in enumerate(v):
    ax.text(i, t + 1.5, f"{t:.4g}%", ha="center", fontsize=8)
ax.set_ylim(0, 110)
ax.set_xlabel("重いロットのまざる割合")
ax.set_ylabel("|ずれ| が50個（1%）を超えた回（%）")
ax.set_title("まざる割合ごとの、ずれが1%を超えた回の割合")
save(fig, "a1683_over1pct.png", SRC)

fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(x, main["mean"], "-o", color=BLUE, ms=4, label="札のロットの見本10個（主な結果）")
rb = rob[rob["kind"] == "sample_from_box"]
ax.plot(x, rb["mean"], "-s", color=GREEN, ms=4, label="まざった箱の中から見本10個（確かめ）")
ax.plot(x, rm["mean"], "-^", color=ORANGE, ms=4,
        label=f"差が中くらいのロットの組（ロット{jl + 1}とロット{jh + 1}、確かめ）")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xticks(x)
ax.set_xlabel("重いほうのロットのまざる割合（%）")
ax.set_ylabel("ずれの平均（個）")
ax.set_title("確かめ：見本の取り方とロットの組を変えたときのずれの平均")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
save(fig, "a1683_check.png", SRC)

with open(RES / "a1683_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(main[["heavy_pct", "heavy_count", "formula_bias", "mean", "sd", "abs_median", "abs_q90", "share_over_1pct", "abs_mean_over_sd_q0"]].to_string())
print(rob[["kind", "heavy_pct", "mean", "sd", "abs_q90", "share_over_1pct"]].to_string())
print(json.dumps({k: out[k] for k in out if k not in ("q100", "q50", "q10", "q0")}, ensure_ascii=False, indent=1))
print(f"{time.time() - t0:.1f}s")
