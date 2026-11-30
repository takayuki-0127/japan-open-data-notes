"""1677 見本10個の重さで5,000個を数えると、個数は何個ずれ、どちら向きにどれだけ散らばるか（重さで数える個数）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, trial_default, metrics, save,
                    DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, SD_A)

NO = 1677
REPS = 10_000
SRC = "出典：架空の工場の部品A（作成者が置いた共通の場 種1677、場面の乱数 種1677・各10,000回）"
t0 = time.time()

field = make_field()
check = field_check(field)
assert check == FIELD_EXPECTED, check
lots = field["lots_a"]


def run(n=5000, m=10, sd=SD_A, keep=False):
    rng = np.random.default_rng(NO)  # 条件ごとに同じ種で作り直す
    rows = [trial_default(rng, lots, n, m, sd) for _ in range(REPS)]
    dev = np.array([r["dev"] for r in rows])
    return dev, (rows if keep else None)


def r4(x):
    return float(np.round(x, 4))


# ---- 主な条件 ----
dev, rows = run(keep=True)
main = {k: r4(v) for k, v in metrics(dev, 5000).items()}
df = pd.DataFrame(rows)
df["unit_est"] = df["sample_read"] / 10
df["unit_err_pct"] = (df["unit_est"] / df["mu"] - 1) * 100
df.insert(0, "rep", np.arange(1, REPS + 1))
df.round(6).to_csv(DATA / "trials_main.csv", index=False)

# 1個の重さの見積もりのずれと個数のずれ（向き）
light = df["unit_est"] < df["mu"]
direction = {
    "share_unit_light": r4(light.mean()),
    "share_count_over_when_light": r4((df.loc[light, "dev"] > 0).mean()),
    "share_count_under_when_heavy": r4((df.loc[~light, "dev"] < 0).mean()),
    "unit_err_pct_sd": r4(df["unit_err_pct"].std(ddof=1)),
    "unit_err_pct_q05": r4(np.quantile(df["unit_err_pct"], 0.05)),
    "unit_err_pct_q95": r4(np.quantile(df["unit_err_pct"], 0.95)),
}

# 式からの目安：見本の平均の相対誤差 r=0.06/(μ√10)、個数のずれ ≈ n(1/(1+r z)−1)
mu_bar = float(lots.mean())
r = SD_A / (mu_bar * np.sqrt(10))
z = {"q01": -2.326348, "q05": -1.644854, "q95": 1.644854, "q99": 2.326348}
formula = {"rel_sd_unit_pct": r4(r * 100), "sd_dev_approx": r4(5000 * r),
           **{f"dev_{k}": r4(5000 * (1 / (1 - v * r) - 1)) for k, v in z.items()}}
# 1%を超える割合の目安（見本の平均が μ/(1±0.01) の外に出る確率）
from math import erf, sqrt
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
p_over = Phi((1 / 1.01 - 1) / r) + (1 - Phi((1 / 0.99 - 1) / r))
formula["share_over_1pct_approx"] = r4(p_over)
formula["share_plus_over_1pct_approx"] = r4(Phi((1 / 1.01 - 1) / r))
formula["share_minus_over_1pct_approx"] = r4(1 - Phi((1 / 0.99 - 1) / r))

# ---- 頑健性：数える量 n、個体差 ----
rob = []
for n in [500, 1000, 5000, 10000, 50000]:
    d, _ = run(n=n)
    mt = metrics(d, n)
    rob.append({"kind": "n", "n": n, "m": 10, "sd_individual": SD_A, **{k: r4(v) for k, v in mt.items()},
                "sd_over_n_pct": r4(mt["sd"] / n * 100), "abs_q90_over_n_pct": r4(mt["abs_q90"] / n * 100)})
for sd in [0.03, 0.09]:
    d, _ = run(sd=sd)
    mt = metrics(d, 5000)
    rob.append({"kind": "sd_individual", "n": 5000, "m": 10, "sd_individual": sd, **{k: r4(v) for k, v in mt.items()},
                "sd_over_n_pct": r4(mt["sd"] / 5000 * 100), "abs_q90_over_n_pct": r4(mt["abs_q90"] / 5000 * 100)})
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robustness.csv", index=False)

# 分布の表
bins = np.arange(-200, 201, 10)
hist, _ = np.histogram(dev, bins=bins)
pd.DataFrame({"dev_from": bins[:-1], "dev_to": bins[1:], "reps": hist,
              "below_min": [(dev < -200).sum()] + [0] * (len(hist) - 1),
              "above_max": [(dev >= 200).sum()] + [0] * (len(hist) - 1)}).to_csv(RES / "dev_hist.csv", index=False)

out = {"no": NO, "field_check": check, "field_check_ok": True,
       "settings": {"n": 5000, "m": 10, "sd_individual": SD_A, "reps": REPS, "field_seed": 1677, "scene_seed": NO,
                    "total_unit_g": 1.0, "sample_unit_g": 0.01, "sd_ddof": 1},
       "main": main, "direction": direction, "formula_approx": formula,
       "robustness": rob.to_dict(orient="records")}

# ---- 図 ----
fig, ax = plt.subplots(figsize=(7.6, 4.2))
ax.bar(bins[:-1] + 5, hist, width=9, color=BLUE)
for x in (-50, 50):
    ax.axvline(x, color=ORANGE, lw=1.2, ls="--")
ax.text(52, hist.max() * 0.95, "+50個（1%）", color=ORANGE, fontsize=9)
ax.text(-53, hist.max() * 0.95, "−50個", color=ORANGE, fontsize=9, ha="right")
ax.set_xlabel("出した個数 − 本当の個数（個）")
ax.set_ylabel("回数（10,000回のうち）")
ax.set_ylim(0, hist.max() * 1.08)
ax.set_title(f"見本10個で5,000個を数えたときのずれ（標準偏差{main['sd']}個）")
save(fig, "a1677_dist.png", SRC)

fig, ax = plt.subplots(figsize=(7.0, 4.4))
sub = df.iloc[:2000]
ax.scatter(sub["unit_err_pct"], sub["dev"], s=5, color=BLUE, alpha=0.5, lw=0)
xx = np.linspace(df["unit_err_pct"].min(), df["unit_err_pct"].max(), 200)
ax.plot(xx, 5000 * (1 / (1 + xx / 100) - 1), color=ORANGE, lw=1.4, label="5,000×(1÷(1＋ずれ)−1)")
ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
ax.set_xlabel("見本から決めた1個の重さのずれ（%、ロットの本当の平均とくらべて）")
ax.set_ylabel("個数のずれ（個）")
ax.set_title("1個の重さが軽く出た回ほど、個数は多く出る（最初の2,000回）")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1677_unit_vs_dev.png", SRC)

rn = rob[rob["kind"] == "n"]
fig, ax = plt.subplots(figsize=(7.0, 4.0))
lab = [f"{v:,}個" for v in rn["n"]]
ax.bar(lab, rn["abs_q90_over_n_pct"], color=[ORANGE if v == 5000 else LIGHT for v in rn["n"]])
for i, v in enumerate(rn["abs_q90_over_n_pct"]):
    ax.text(i, v + 0.03, f"{v:.4g}%", ha="center", fontsize=9)
ax.set_ylim(0, rn["abs_q90_over_n_pct"].max() * 1.2)
ax.set_xlabel("数える量 n（見本はどれも10個）")
ax.set_ylabel("|ずれ| の90%点 ÷ n（%）")
ax.set_title("確かめ：数える量を変えたときの |ずれ| の90%点（n に対する割合）")
save(fig, "a1677_by_n.png", SRC)

with open(RES / "a1677_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(json.dumps({"main": main, "direction": direction, "formula": formula}, ensure_ascii=False, indent=1))
print(rob[["kind", "n", "sd_individual", "mean", "sd", "abs_median", "abs_q90", "share_over_1pct", "sd_over_n_pct", "abs_q90_over_n_pct"]].to_string())
print(f"{time.time() - t0:.1f}s")
