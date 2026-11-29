"""A1381 札に書いた作業の時間の見込みが外れると、短い順に並べた良さは、
見込みの外れの大きさに応じてどれだけ残るのか？

架空のB工房（1か所で1件ずつ、途中で止めない）。朝にたまった仕事の札をすべて並べてから始める。
札には作業の時間の見込みが書いてあり、本当の時間は見込みから外れる。seed 1381
"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1381
SRC = "出典：架空のB工房の仕事の札（作成者が置いた本当の作業の時間と見込みの外れからの乱数、seed 1381）"
MEAN_P = 30.0
SIGMAS = [0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
rng = np.random.default_rng(SEED)


def true_times(reps, n, cv):
    s2 = math.log(1 + cv ** 2)
    return rng.lognormal(math.log(MEAN_P) - s2 / 2, math.sqrt(s2), (reps, n))


def mean_finish(p, order):
    q = np.take_along_axis(p, order, axis=1)
    return np.cumsum(q, axis=1).mean(axis=1)


def ranks(x):
    return np.argsort(np.argsort(x, axis=1), axis=1).astype(float)


def rank_corr(a, b):
    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean(axis=1, keepdims=True); rb -= rb.mean(axis=1, keepdims=True)
    return ((ra * rb).sum(axis=1) / np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1)))


def evaluate(p, est, z_arrival=None):
    n = p.shape[1]
    idx = np.tile(np.arange(n), (p.shape[0], 1))
    c_arrival = mean_finish(p, idx)                    # 来た順（札の番号の順。時間とは関係なく並んでいる）
    c_true = mean_finish(p, np.argsort(p, axis=1))  # 本当の時間の短い順
    c_est = mean_finish(p, np.argsort(est, axis=1, kind="stable"))
    gain_true = c_arrival - c_true
    return {
        "mean_finish_arrival": c_arrival.mean(), "mean_finish_true_short": c_true.mean(), "mean_finish_est_short": c_est.mean(),
        "kept_pct": 100 * (c_arrival - c_est).mean() / gain_true.mean(),
        "p_est_worse_than_arrival": 100 * np.mean(c_est > c_arrival),
        "rank_corr": rank_corr(p, est).mean(),
        "last_finish_same": bool(np.allclose(np.sort(p, axis=1).sum(axis=1), p.sum(axis=1))),
    }


# ---- 基本：30件・本当の時間のばらつき1.0（標準偏差÷平均）・見込みの外れ9通り・各2万日
N, CV, REPS = 30, 1.0, 20000
p = true_times(REPS, N, CV)
z = rng.standard_normal((REPS, N))
rows = []
for s in SIGMAS:
    est = p * np.exp(s * z)
    r = evaluate(p, est)
    # 外れの大きさの目安：見込みが本当の時間の半分〜2倍の外に出る割合
    out2 = 100 * np.mean(np.abs(s * z) > math.log(2))
    rows.append({"log_error_sd": s, "p_outside_half_to_double": round(out2, 3),
                 **{k: (round(float(v), 3) if not isinstance(v, bool) else v) for k, v in r.items()}})
by_sigma = pd.DataFrame(rows)
by_sigma.to_csv(RES / "by_error.csv", index=False)

# 式との照らし合わせ：来た順の平均の終わる時刻の期待値は、合計×(n＋1)÷(2n)（式どおり）
formula_arrival = float((p.sum(axis=1) * (N + 1) / (2 * N)).mean())

# ---- 見込みの外れ方の別の形（外れの大きさ0.5で比べる）
s = 0.5
variants = []
# ① 外れはでたらめ（基本）
variants.append(("外れはでたらめ（基本）", p * np.exp(s * z)))
# ② 見込みが真ん中に寄る（長い仕事は短めに、短い仕事は長めに。順番は変わらない）
variants.append(("見込みが真ん中に寄る（外れなし）", MEAN_P ** 0.5 * p ** 0.5))
# ③ 真ん中に寄る＋でたらめの外れ
variants.append(("真ん中に寄る＋でたらめの外れ", MEAN_P ** 0.5 * p ** 0.5 * np.exp(s * z)))
# ④ 見込みを短・中・長の3段階で書く（外れなし）
def three(est):
    q1, q2 = np.quantile(est, [1 / 3, 2 / 3], axis=1, keepdims=True)
    return (est > q1).astype(float) + (est > q2)
variants.append(("短・中・長の3段階で書く（外れなし）", three(p)))
# ⑤ 3段階＋でたらめの外れ
variants.append(("3段階＋でたらめの外れ", three(p * np.exp(s * z))))
# ⑥ 長い仕事ほど大きく外れる（外れの大きさが本当の時間とともに増える）
lp = np.log(p / MEAN_P)
variants.append(("長い仕事ほど大きく外れる", p * np.exp(s * np.clip(1 + lp, 0.2, None) * z)))
vrows = []
for name, est in variants:
    r = evaluate(p, est)
    vrows.append({"variant": name, **{k: (round(float(v), 3) if not isinstance(v, bool) else v) for k, v in r.items()}})
by_variant = pd.DataFrame(vrows)
by_variant.to_csv(RES / "by_variant.csv", index=False)

# ---- 確かめ：件数3通り × 本当の時間のばらつき3通り × 外れ9通り（各4,000日）
grows = []
for n in [10, 30, 100]:
    for cv in [0.5, 1.0, 2.0]:
        pg = true_times(4000, n, cv)
        zg = rng.standard_normal(pg.shape)
        for s in SIGMAS:
            r = evaluate(pg, pg * np.exp(s * zg))
            grows.append({"jobs": n, "true_time_cv": cv, "log_error_sd": s,
                          "true_log_sd": round(math.sqrt(math.log(1 + cv ** 2)), 3),
                          **{k: (round(float(v), 3) if not isinstance(v, bool) else v) for k, v in r.items()}})
grid = pd.DataFrame(grows)
grid.to_csv(RES / "grid.csv", index=False)

# data：基本の最初の200日の札（本当の時間と、外れ0.5のときの見込み）
recs = []
for d in range(200):
    for i in range(N):
        recs.append((d + 1, i + 1, round(p[d, i], 3), round(float(p[d, i] * math.exp(0.5 * z[d, i])), 3)))
pd.DataFrame(recs, columns=["day", "card", "true_min", "estimate_min_err0.5"]).to_csv(DATA / "cards_200days.csv", index=False)

g_half = grid[grid.log_error_sd == 0.5]
g_one = grid[grid.log_error_sd == 1.0]
main = {
    "seed": SEED,
    "base": {"jobs": N, "true_time_cv": CV, "true_mean_min": MEAN_P, "days": REPS,
             "true_log_sd": round(math.sqrt(math.log(1 + CV ** 2)), 3)},
    "formula_check_arrival": {"formula": round(formula_arrival, 3), "simulated": round(float(by_sigma.mean_finish_arrival.iloc[0]), 3)},
    "by_error": by_sigma.to_dict("records"),
    "by_variant": by_variant.to_dict("records"),
    "grid_summary": {
        "n_settings": int(len(grid)),
        "kept_pct_at_err0.5_range": [float(g_half.kept_pct.min()), float(g_half.kept_pct.max())],
        "kept_pct_at_err1.0_range": [float(g_one.kept_pct.min()), float(g_one.kept_pct.max())],
        "kept_pct_at_err0.5_by_cv": g_half.groupby("true_time_cv").kept_pct.agg(["min", "max"]).reset_index().to_dict("records"),
        "kept_pct_at_err1.0_by_cv": g_one.groupby("true_time_cv").kept_pct.agg(["min", "max"]).reset_index().to_dict("records"),
        "min_kept_pct_err_le_3": float(grid.kept_pct.min()),
        "last_finish_same_all": bool(grid.last_finish_same.all()),
    },
}
(RES / "a1381_main.json").write_text(json.dumps(main, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# ---- 図1：外れの大きさと残る良さ（基本）
fig, ax = plt.subplots(figsize=(7.4, 4.2))
ax.bar([str(s) for s in by_sigma.log_error_sd], by_sigma.kept_pct, color=BLUE)
for i, v in enumerate(by_sigma.kept_pct):
    ax.text(i, v + 1, f"{v:.3f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, 112)
ax.set_xlabel("見込みの外れの大きさ（本当の時間との比の対数の標準偏差）")
ax.set_ylabel("短い順に並べた良さが残る割合（%）")
ax.set_title("見込みの外れが大きいほど、短い順の良さは減る（30件・2万日）")
save(fig, "a1381_kept_by_error.png", SRC, y=-0.05)

# ---- 図2：外れ方の形ごと（外れの大きさ0.5）
fig, ax = plt.subplots(figsize=(7.6, 4.0))
vb = by_variant.iloc[::-1]
ax.barh(vb.variant, vb.kept_pct, color=[GREEN if "外れなし" in v else BLUE for v in vb.variant])
for i, v in enumerate(vb.kept_pct):
    ax.text(v + 1, i, f"{v:.3f}%", va="center", fontsize=9)
ax.set_xlim(0, 112)
ax.set_xlabel("短い順に並べた良さが残る割合（%）")
ax.set_title("見込みの外れ方の形ごとの、残る良さ（外れの大きさ0.5、30件）")
save(fig, "a1381_variants.png", SRC, y=-0.05)

# ---- 図3：確かめ（件数・本当の時間のばらつき）
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
colors = {10: GREEN, 30: BLUE, 100: ORANGE}
for ax, cv in zip(axes, [0.5, 1.0, 2.0]):
    for n in [10, 30, 100]:
        s_ = grid[(grid.true_time_cv == cv) & (grid.jobs == n)]
        ax.plot(s_.log_error_sd, s_.kept_pct, marker="o", color=colors[n], label=f"{n}件")
    ax.set_title(f"本当の時間のばらつき{cv}", fontsize=11)
    ax.set_xlabel("見込みの外れの大きさ")
    ax.set_ylim(0, 105)
axes[0].set_ylabel("良さが残る割合（%）")
axes[0].legend(fontsize=8)
fig.suptitle("置き方を変えた81通り（各4,000日）。ばらつきは本当の時間の標準偏差÷平均", y=1.03, fontsize=11)
save(fig, "a1381_grid.png", SRC, y=-0.07)

print(by_sigma.to_string()); print(by_variant.to_string())
print(json.dumps(main["grid_summary"], ensure_ascii=False, indent=1, default=float)); print(main["formula_check_arrival"])
print("sec", round(time.time() - T0, 1))
