"""1678 見本を5・10・20・50・100個に変えると、5,000個の個数のずれはどれだけ減り、1%を超える回が1割を切るのは何個からか（重さで数える個数）"""
import json, time
from math import erf, sqrt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, trial_default, metrics, save,
                    DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, SD_A)

NO = 1678
REPS = 10_000
N = 5000
SRC = "出典：架空の工場の部品A（作成者が置いた共通の場 種1677、場面の乱数 種1678・各10,000回）"
t0 = time.time()
field = make_field()
check = field_check(field)
assert check == FIELD_EXPECTED, check
lots = field["lots_a"]
mu_bar = float(lots.mean())
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))


def r4(x):
    return float(np.round(x, 4))


def run(m, sd=SD_A, keep=False):
    rng = np.random.default_rng(NO)  # 条件ごとに同じ種で作り直す
    rows = [trial_default(rng, lots, N, m, sd) for _ in range(REPS)]
    return np.array([r["dev"] for r in rows]), (rows if keep else None)


def approx_share(m, sd):
    r = sd / (mu_bar * sqrt(m))
    return Phi((1 / 1.01 - 1) / r) + (1 - Phi((1 / 0.99 - 1) / r))


MAIN_M = [5, 10, 20, 50, 100]
FINE_M = [20, 25, 30, 35, 40, 45, 50]
recs, devs = [], {}
for sd in [SD_A, 0.03, 0.09]:
    ms = sorted(set(MAIN_M + FINE_M)) if sd == SD_A else MAIN_M
    for m in ms:
        d, rows = run(m, sd, keep=(sd == SD_A and m == 10))
        if sd == SD_A:
            devs[m] = d
        if rows is not None:
            pd.DataFrame(rows).assign(rep=np.arange(1, REPS + 1)).round(6).to_csv(DATA / "trials_m10.csv", index=False)
        mt = metrics(d, N)
        recs.append({"sd_individual": sd, "m": m, "in_main_grid": m in MAIN_M, **{k: r4(v) for k, v in mt.items()},
                     "sd_approx": r4(N * sd / (mu_bar * sqrt(m))), "share_over_1pct_approx": r4(approx_share(m, sd))})
res = pd.DataFrame(recs)
res.to_csv(RES / "by_m.csv", index=False)
pd.DataFrame({f"m{m}": devs[m] for m in MAIN_M}).to_csv(DATA / "dev_main_grid.csv", index_label="rep")


def first_below(sub):
    s = sub.sort_values("m")
    ok = s[s["share_over_1pct"] < 0.10]
    return int(ok["m"].iloc[0]) if len(ok) else None


base = res[res["sd_individual"] == SD_A]
thr = {"main_grid": first_below(base[base["in_main_grid"]]),
       "fine_grid_20_50": first_below(base),
       "sd0.03_main_grid": first_below(res[res["sd_individual"] == 0.03]),
       "sd0.09_main_grid": first_below(res[res["sd_individual"] == 0.09])}
b = base.set_index("m")
ratio = {f"sd_m{m}_over_m10": r4(b.loc[m, "sd"] / b.loc[10, "sd"]) for m in MAIN_M}
ratio_sqrt = {f"sqrt10_over_m{m}": r4(sqrt(10 / m)) for m in MAIN_M}
out = {"no": NO, "field_check": check, "field_check_ok": True,
       "settings": {"n": N, "m_main": MAIN_M, "m_fine": FINE_M, "sd_individual": SD_A, "reps": REPS,
                    "field_seed": 1677, "scene_seed": NO, "sd_ddof": 1, "threshold_rule": "share_over_1pct < 0.10"},
       "main_grid": base[base["in_main_grid"]].drop(columns="in_main_grid").to_dict(orient="records"),
       "threshold_m": thr,
       "approx_gap": {"max_abs_sd_gap": r4((res["sd"] - res["sd_approx"]).abs().max()),
                      "max_abs_share_gap_pt": r4(((res["share_over_1pct"] - res["share_over_1pct_approx"]).abs() * 100).max()),
                      "mean_range_sd006": [r4(base["mean"].min()), r4(base["mean"].max())]}, "sd_ratio_to_m10": ratio, "sqrt_ratio": ratio_sqrt}
with open(RES / "a1678_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---- 図 ----
mg = base[base["in_main_grid"]]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
lab = [f"{m}個" for m in mg["m"]]
ax.bar(lab, mg["share_over_1pct"] * 100, color=[ORANGE if v < 0.10 else BLUE for v in mg["share_over_1pct"]])
for i, v in enumerate(mg["share_over_1pct"]):
    ax.text(i, v * 100 + 0.8, f"{v * 100:.4g}%", ha="center", fontsize=9)
ax.axhline(10, color=GRAY, ls="--", lw=1)
ax.text(4.45, 10.8, "1割", color=GRAY, fontsize=9, ha="right")
ax.set_ylim(0, mg["share_over_1pct"].max() * 100 * 1.15)
ax.set_xlabel("見本の個数 m（数える量は5,000個）")
ax.set_ylabel("|ずれ| が50個（1%）を超えた回（%）")
ax.set_title("見本の個数と、ずれが50個を超えた回の割合")
save(fig, "a1678_share_over.png", SRC)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.bar(lab, mg["sd"], color=LIGHT, label="ずれの標準偏差（10,000回）")
ax.plot(lab, mg["sd_approx"], "o-", color=ORANGE, label="式の目安 5,000×0.06÷(μ×√m)")
for i, v in enumerate(mg["sd"]):
    ax.text(i, v * 0.5, f"{round(float(v), 4)}個", ha="center", fontsize=9, color=INK)
ax.set_ylim(0, mg["sd"].max() * 1.18)
ax.set_xlabel("見本の個数 m")
ax.set_ylabel("ずれの標準偏差（個）")
ax.set_title("ずれの標準偏差は、見本の個数の平方根に反比例して減る（式の目安どおり）")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1678_sd.png", SRC)

fg = base.sort_values("m")
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for sd, col, mk in [(0.03, GRAY, "s"), (SD_A, BLUE, "o"), (0.09, ORANGE, "^")]:
    s = res[res["sd_individual"] == sd].sort_values("m")
    ax.plot(s["m"], s["share_over_1pct"] * 100, marker=mk, color=col, label=f"個体差 {sd}g" + ("（共通の場）" if sd == SD_A else ""))
ax.axhline(10, color=GRAY, ls="--", lw=1)
ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 30, 50, 100]); ax.set_xticklabels(["5", "10", "20", "30", "50", "100"])
ax.set_ylim(0, None)
ax.set_xlabel("見本の個数 m（対数の目盛り）")
ax.set_ylabel("|ずれ| が50個を超えた回（%）")
ax.set_title("確かめ：個体差を変えたときの、50個を超えた回の割合")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1678_by_sd.png", SRC)

print(res[["sd_individual", "m", "mean", "sd", "sd_approx", "abs_median", "abs_q90", "share_over_1pct", "share_over_1pct_approx"]].to_string())
print(thr, ratio)
print(f"{time.time() - t0:.1f}s")
