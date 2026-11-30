"""1679 見本を箱の上の層から取ると、軽い品が上に集まっていたとき、個数はどちら向きにどれだけ偏るか（重さで数える個数）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (make_field, field_check, FIELD_EXPECTED, read, count_from, metrics, save,
                    DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, SD_A, U_TOTAL, U_SAMPLE)

NO = 1679
REPS = 10_000
N = 5000
SRC = "出典：架空の工場の部品A（作成者が置いた共通の場 種1677、場面の乱数 種1679・各10,000回）"
t0 = time.time()
field = make_field()
check = field_check(field)
assert check == FIELD_EXPECTED, check
lots = field["lots_a"]


def r4(x):
    return float(np.round(x, 4))


def trial(rng, s, top, m):
    """s=None は並ばない（既定の流れ：n 個の中からでたらめに見本）。それ以外は上の top 個から見本"""
    k = int(rng.integers(0, 20))
    mu = lots[k]
    w = rng.normal(mu, SD_A, N)
    if s is None:
        idx = rng.choice(N, m, replace=False)
    else:
        noise = s * rng.standard_normal(N)            # s=0 でも雑音の n 個を引く（引く順をそろえる）
        key = (w - mu) / SD_A + noise
        part = np.argpartition(key, top - 1)[:top]    # 上の top 個（key の小さい＝軽い側）
        order = part[np.argsort(key[part], kind="stable")]  # その中を小さい順に上から（全体を並べたときと同じ並び）
        idx = order[rng.choice(top, m, replace=False)]
    total_r = float(read(w.sum(), U_TOTAL))
    samp_r = float(read(w[idx].sum(), U_SAMPLE))
    c = int(count_from(total_r, 0.0, samp_r, m))
    return c - N, (w[idx].mean() / mu - 1) * 100


def run(s, top=500, m=10, keep=False):
    rng = np.random.default_rng(NO)  # 条件ごとに同じ種で作り直す
    out = [trial(rng, s, top, m) for _ in range(REPS)]
    dev = np.array([o[0] for o in out]); ue = np.array([o[1] for o in out])
    return dev, ue


conds = [("random", None, 500, 10), ("s0", 0.0, 500, 10), ("s0.5", 0.5, 500, 10), ("s1", 1.0, 500, 10), ("s2", 2.0, 500, 10),
         ("s1_top250", 1.0, 250, 10), ("s1_top1000", 1.0, 1000, 10), ("s1_top2500", 1.0, 2500, 10),
         ("s1_m50", 1.0, 500, 50), ("random_m50", None, 500, 50)]
recs, store = [], {}
for name, s, top, m in conds:
    dev, ue = run(s, top, m)
    store[name] = dev
    mt = metrics(dev, N)
    recs.append({"cond": name, "s": ("" if s is None else s), "sorted": s is not None, "top": (top if s is not None else N),
                 "m": m, **{k: r4(v) for k, v in mt.items()},
                 "mean_pct_of_n": r4(mt["mean"] / N * 100), "sample_mean_err_pct": r4(ue.mean()),
                 "share_dev_positive": r4((dev > 0).mean())})
res = pd.DataFrame(recs)
res.to_csv(RES / "by_condition.csv", index=False)
pd.DataFrame({k: store[k] for k in ["random", "s0", "s0.5", "s1", "s2"]}).to_csv(DATA / "dev_main.csv", index_label="rep")

# 式からの目安：上の1割の key の平均 −φ(z)/0.1（z=−1.2816）を、重さとの相関 1/√(1+s²) で縮める
from math import exp, pi, sqrt
zq = -1.2815516
tail = -exp(-zq * zq / 2) / sqrt(2 * pi) / 0.10
approx = {}
for s in [0, 0.5, 1, 2]:
    rel = tail * SD_A / 2.0 / sqrt(1 + s * s)  # 見本の平均の相対のずれ（μ≈2.00g）
    approx[f"s{s:g}"] = {"sample_mean_err_pct": r4(rel * 100), "dev_mean": r4(N * (1 / (1 + rel) - 1))}
out = {"no": NO, "field_check": check, "field_check_ok": True,
       "settings": {"n": N, "m": 10, "top_layer": 500, "s_values": [0, 0.5, 1, 2], "s_default": 1, "reps": REPS,
                    "field_seed": 1677, "scene_seed": NO, "sd_ddof": 1, "sort": "key ascending (light on top), stable"},
       "conditions": res.to_dict(orient="records"), "formula_approx_top10pct": approx,
       "lower10pct_mean_std_normal": r4(tail),
       "corr_key_weight": {f"s{s:g}": r4(1 / sqrt(1 + s * s)) for s in [0, 0.5, 1, 2]},
       "max_abs_gap_mean_vs_approx": r4(max(abs(float(res.loc[res["cond"] == k, "mean"].iloc[0]) - approx[k]["dev_mean"]) for k in approx)),
       "bias_s2_over_random_sd": r4(float(res.loc[res["cond"] == "s2", "mean"].iloc[0]) / float(res.loc[res["cond"] == "random", "sd"].iloc[0]))}
with open(RES / "a1679_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# ---- 図 ----
main = res[res["cond"].isin(["random", "s2", "s1", "s0.5", "s0"])].set_index("cond").loc[["random", "s2", "s1", "s0.5", "s0"]]
lab = ["並ばない\n（でたらめ）", "雑音 s=2", "s=1\n（既定）", "s=0.5", "s=0\n（重さの順）"]
fig, ax = plt.subplots(figsize=(7.4, 4.3))
cols = [GRAY, LIGHT, BLUE, BLUE, ORANGE]
ax.bar(lab, main["mean"], color=cols)
for i, v in enumerate(main["mean"]):
    ax.text(i, v + 5, f"{round(float(v), 4):+}個", ha="center", fontsize=9)
ax.set_ylim(0, main["mean"].max() * 1.15)
ax.set_ylabel("ずれの平均（個、5,000個に対して）")
ax.set_title("上の層（500個）から見本10個を取ったときの、ずれの平均")
save(fig, "a1679_bias_by_s.png", SRC)

fig, ax = plt.subplots(figsize=(7.4, 4.3))
bins = np.arange(-200, 501, 10)
for k, col, lb in [("random", GRAY, "並ばない（でたらめ）"), ("s1", BLUE, "上の層・s=1（既定）"), ("s0", ORANGE, "上の層・s=0")]:
    ax.hist(store[k], bins=bins, histtype="step", lw=1.6, color=col, label=lb)
for x in (-50, 50):
    ax.axvline(x, color=GRAY, lw=0.8, ls=":")
ax.set_xlabel("出した個数 − 本当の個数（個）")
ax.set_ylabel("回数（10,000回のうち）")
ax.set_title("ずれの散らばり：上の層から取ると山ごと右へ動く")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1679_dist.png", SRC)

rb = res[res["cond"].isin(["s1_top250", "s1", "s1_top1000", "s1_top2500", "random"])].set_index("cond").loc[["s1_top250", "s1", "s1_top1000", "s1_top2500", "random"]]
lab2 = ["上の250個\n（5%）", "上の500個\n（1割、既定）", "上の1,000個\n（2割）", "上の2,500個\n（半分）", "全体から\nでたらめ"]
fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.bar(lab2, rb["mean"], color=[BLUE, ORANGE, BLUE, BLUE, GRAY])
for i, v in enumerate(rb["mean"]):
    ax.text(i, max(v, 0) + 5, f"{round(float(v), 4):+}個", ha="center", fontsize=9)
ax.set_ylim(0, rb["mean"].max() * 1.15)
ax.set_ylabel("ずれの平均（個）")
ax.set_title("確かめ：見本を取る層の厚さを変える（雑音 s=1）")
save(fig, "a1679_by_top.png", SRC)

print(res[["cond", "s", "top", "m", "mean", "sd", "abs_median", "abs_q90", "share_over_1pct", "share_plus_over_1pct", "mean_pct_of_n", "sample_mean_err_pct", "share_dev_positive"]].to_string())
print(approx)
print(f"{time.time() - t0:.1f}s")
