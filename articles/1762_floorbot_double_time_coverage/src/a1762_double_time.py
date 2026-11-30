"""1762 回す時間を15分から2倍ずつにすると、掃けた割合は2倍に近づくのか（自動の床掃除）"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (Field, Stream, Bot, field_check, q_inv, r1, r2, r3, save, DATA, FIG, RES,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, STEPS_PER_MIN, W, H)

T0 = time.time()
SEED = 1762
RUNS = 200
TIMES = [15, 30, 60, 120, 240]
SRC = "出典：作成者が置いた架空の事務所の床と、床を掃く機械の動き方（乱数 seed 1762、200回）"


def run_set(field, start=None, spread=math.pi / 2, seed=SEED):
    """200回。1回ごとに240分回し、1分ごとの掃けた割合と、15・30・60・120分の時点で掃いたマスを数える"""
    st = Stream(seed)
    covs = np.zeros((RUNS, TIMES[-1] + 1))
    hits = {t: np.zeros((W, H), np.int32) for t in TIMES}
    stuck = 0
    for i in range(RUNS):
        b = Bot(field, st, start=start, spread=spread)
        prev = 0
        parts = []
        for t in TIMES:
            rec = b.move((t - prev) * STEPS_PER_MIN)
            parts.append(rec if prev == 0 else rec[1:])
            hits[t] += (b.swept > 0)
            prev = t
        covs[i] = np.concatenate(parts) / field.n_sweep * 100
        stuck += b.stuck
    return covs, hits, stuck


def edge_mask(field):
    """きわ：掃けるマスのうち、床の外・棚・脚から、縦横の差の大きいほうで数えた距離が2以内のマス"""
    near = np.zeros((W + 4, H + 4), bool)
    pad = np.ones((W + 4, H + 4), bool)
    pad[2:-2, 2:-2] = field.blocked
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            near[2:-2, 2:-2] |= pad[2 + dx:W + 2 + dx, 2 + dy:H + 2 + dy]
    return near[2:-2, 2:-2] & field.sweep


def hits_share(hits, t, mask):
    """その所のマスが t 分までに掃けた割合（200回とマスで平均）"""
    if t not in hits:
        return float("nan")
    return float(hits[t][mask].sum() / (RUNS * mask.sum()))


def summarize(field, covs, hits):
    m = field.sweep
    c = {t: covs[:, t].mean() for t in TIMES}
    out = []
    for t in TIMES:
        k = t / 15
        row = {"minutes": t, "cov_mean": c[t], "cov_q50": q_inv(covs[:, t], .5), "cov_q10": q_inv(covs[:, t], .1),
               "pred_linear_from15": min(100.0, c[15] * k),
               "pred_formula_from15": 100 * (1 - (1 - c[15] / 100) ** k),
               "left_actual": 100 - c[t], "left_formula_from15": 100 * (1 - c[15] / 100) ** k}
        row["left_ratio_actual_to_formula"] = row["left_actual"] / row["left_formula_from15"]
        row["formula15_minus_actual_pt"] = row["pred_formula_from15"] - c[t]
        e = edge_mask(field)
        for g, gm in (("edge", e), ("inner", m & ~e)):
            row[f"cov_{g}"] = 100 * hits_share(hits, t, gm)
        row["edge_cells"] = int(e.sum())
        row["edge_share_of_sweepable"] = 100 * e.sum() / m.sum()
        row["edge_share_of_left"] = 100 * (1 - hits_share(hits, t, e)) * e.sum() / ((1 - hits_share(hits, t, m)) * m.sum())
        if t > 15:
            prev = c[t // 2]
            row.update({"ratio_to_half_time": c[t] / prev, "pred_double_linear": min(100.0, 2 * prev),
                        "pred_double_formula": 100 * (1 - (1 - prev / 100) ** 2)})
            row["double_linear_minus_actual_pt"] = row["pred_double_linear"] - c[t]
            row["double_formula_minus_actual_pt"] = row["pred_double_formula"] - c[t]
        out.append(row)
    return pd.DataFrame(out)


base = Field()
chk = field_check(base)
covs, hits, stuck = run_set(base)
tab = summarize(base, covs, hits)
tab.to_csv(RES / "by_time.csv", index=False, float_format="%.6f")

# 場所の偏り：掃けるマスごとの「その時間までに掃けた回の割合」
m = base.sweep
xs, ys = np.nonzero(m)
cell = pd.DataFrame({"x": xs, "y": ys, **{f"share_swept_by_{t}min": hits[t][xs, ys] / RUNS for t in TIMES[:-1]}})
cell.to_csv(DATA / "cell_share_swept.csv", index=False, float_format="%.4f")
p60 = cell["share_swept_by_60min"].to_numpy()
cell_stats = {"p60_mean": p60.mean(), "p60_q10": q_inv(p60, .1), "p60_q50": q_inv(p60, .5), "p60_q90": q_inv(p60, .9),
              "p60_share_cells_below_50pct": float((p60 < .5).mean()), "p60_share_cells_ge_90pct": float((p60 >= .9).mean())}

pd.DataFrame({"run": np.arange(1, RUNS + 1), **{f"cov_{t}min_pct": covs[:, t] for t in TIMES}}
             ).to_csv(DATA / "runs_main.csv", index=False, float_format="%.6f")
pd.DataFrame({"minute": np.arange(TIMES[-1] + 1), "cov_mean_pct": covs.mean(axis=0)}
             ).to_csv(RES / "coverage_by_minute.csv", index=False, float_format="%.6f")

# ---------------- 確かめ：置き方を変える（どれも種1762で作り直した200回） ----------------
empty = Field(shelves=False, desks=False)
variants = [("場の床（既定）", base, None, math.pi / 2),
            ("棚も机もない床", empty, None, math.pi / 2),
            ("出発を床の真ん中（100,45）に", base, (100, 45), math.pi / 2),
            ("跳ね返りの振れ ±45度", base, None, math.pi / 4)]
rob = []
for name, fld, start, sp in variants:
    if name.startswith("場の床"):
        t2, stk = tab, stuck
    else:
        cv, ht, stk = run_set(fld, start=start, spread=sp)
        t2 = summarize(fld, cv, ht)
    for _, r in t2.iterrows():
        rob.append({"setting": name, "stuck_steps": stk, **r.to_dict()})
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robustness.csv", index=False, float_format="%.6f")

center_ok = bool(base.reach[100, 45])
T = tab.set_index("minutes")
rounded = {"cov_mean_pct": {t: r2(T.loc[t, "cov_mean"]) for t in TIMES},
           "cov_q10_pct": {t: r2(T.loc[t, "cov_q10"]) for t in TIMES},
           "cov_q50_pct": {t: r2(T.loc[t, "cov_q50"]) for t in TIMES},
           "ratio_to_half_time": {t: r3(T.loc[t, "ratio_to_half_time"]) for t in TIMES[1:]},
           "pred_double_formula_pct": {t: r2(T.loc[t, "pred_double_formula"]) for t in TIMES[1:]},
           "pred_formula_from15_pct": {t: r2(T.loc[t, "pred_formula_from15"]) for t in TIMES},
           "left_pct": {t: r2(T.loc[t, "left_actual"]) for t in TIMES},
           "double_linear_minus_actual_pt": {t: r2(T.loc[t, "double_linear_minus_actual_pt"]) for t in TIMES[1:]},
           "double_formula_minus_actual_pt": {t: r2(T.loc[t, "double_formula_minus_actual_pt"]) for t in TIMES[1:]},
           "formula15_minus_actual_pt": {t: r2(T.loc[t, "formula15_minus_actual_pt"]) for t in TIMES},
           "left_formula_pct": {t: r2(T.loc[t, "left_formula_from15"]) for t in TIMES},
           "left_ratio": {t: r2(T.loc[t, "left_ratio_actual_to_formula"]) for t in TIMES},
           "cov_edge_pct": {t: r2(T.loc[t, "cov_edge"]) for t in TIMES},
           "cov_inner_pct": {t: r2(T.loc[t, "cov_inner"]) for t in TIMES},
           "edge_share_of_sweepable_pct": r2(T.loc[15, "edge_share_of_sweepable"]),
           "edge_share_of_left_pct": {t: r2(T.loc[t, "edge_share_of_left"]) for t in TIMES},
           "cell": {k: r2(v * 100) for k, v in cell_stats.items()},
           "robust": {n: {int(r["minutes"]): {"cov": r2(r["cov_mean"]), "formula15": r2(r["pred_formula_from15"]),
                                              "ratio": (r3(r["ratio_to_half_time"]) if r["minutes"] > 15 else None),
                                              "left_ratio": r2(r["left_ratio_actual_to_formula"]),
                                              "left": r2(r["left_actual"]), "left_formula15": r2(r["left_formula_from15"]),
                                              "cov_edge": r2(r["cov_edge"]), "cov_inner": r2(r["cov_inner"]),
                                              "edge_share_of_sweepable": r2(r["edge_share_of_sweepable"]),
                                              "edge_share_of_left": r2(r["edge_share_of_left"])}
                          for _, r in rob[rob.setting == n].iterrows()} for n in rob.setting.unique()}}
out = {"field_seed": 1761, "scene_seed": SEED, "runs": RUNS, "times_min": TIMES, "field_check": chk,
       "field_check_match": chk["shelf_left_x"] == [1, 114, 158] and chk["sweepable_cells"] == 19638
       and chk["unreachable_cells"] == 14 and chk["reachable_centers"] == 18719 and chk["max_steps_from_dock"] == 193,
       "stuck_steps": stuck, "start_center_reachable": center_ok,
       "by_time": tab.to_dict(orient="records"), "cell_share_stats": cell_stats,
       "rounded": json.loads(json.dumps(rounded))}
with open(RES / "a1762_main.json", "w", encoding="utf-8") as fp:
    json.dump(out, fp, ensure_ascii=False, indent=1)

# ---------------- 図 ----------------
fig, ax = plt.subplots(figsize=(8.4, 4.4))
x = np.arange(len(TIMES))
act = T["cov_mean"].to_numpy()
lin = np.r_[np.nan, T["pred_double_linear"].to_numpy()[1:]]
frm = np.r_[np.nan, T["pred_double_formula"].to_numpy()[1:]]
ax.bar(x - .27, lin, .26, color=LIGHT, label="半分の時間の値の2倍（100%で頭打ち）")
ax.bar(x, frm, .26, color=ORANGE, label="半分の時間の値から、場所によらないとした式")
ax.bar(x + .27, act, .26, color=BLUE, label="実際（200回の平均）")
for i in range(len(TIMES)):
    ax.text(x[i] + .27, act[i] + 1.2, f"{r2(act[i]):.2f}", ha="center", fontsize=8.5)
    if i:
        ax.text(x[i], frm[i] + 1.2, f"{r2(frm[i]):.2f}", ha="center", fontsize=8.5, color=ORANGE)
ax.set_xticks(x); ax.set_xticklabels([f"{t}分" for t in TIMES])
ax.set_ylim(0, 118); ax.set_ylabel("掃けた割合（%）")
ax.set_title("時間を2倍にしたときの見込みと実際（場の床）")
ax.legend(frameon=False, fontsize=8.8, loc="upper left", ncol=1)
save(fig, "a1762_doubling.png", SRC)

fig, ax = plt.subplots(figsize=(8.4, 4.4))
mins = np.arange(TIMES[-1] + 1)
c15 = T.loc[15, "cov_mean"] / 100
ax.plot(mins[1:], 100 * (1 - c15) ** (mins[1:] / 15), color=ORANGE, lw=1.8, ls="--",
        label="15分の値から、場所によらないとした式")
ax.plot(mins[1:], 100 - covs.mean(axis=0)[1:], color=BLUE, lw=2.2, label="実際（200回の平均）")
for t in (120, 240):
    a, f_ = T.loc[t, "left_actual"], T.loc[t, "left_formula_from15"]
    ax.annotate(f"{t}分：実際{r2(a):.2f}%・式{r2(f_):.2f}%（{r2(a / f_):.2f}倍）", (t, a), (t - 115 if t == 240 else t - 100, a * (4.5 if t == 240 else 0.18)),
                arrowprops=dict(arrowstyle="->", color=INK, lw=.8), fontsize=9.5)
ax.set_yscale("log"); ax.set_ylim(0.1, 100)
ax.set_yticks([0.1, 0.3, 1, 3, 10, 30, 100]); ax.set_yticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
ax.set_xlim(0, 240); ax.set_xticks([0, 15, 30, 60, 120, 180, 240])
ax.set_xlabel("回した時間（分）"); ax.set_ylabel("掃けずに残った割合（%、目盛りは対数）")
ax.set_title("残りで見ると、時間が長いほど式より多く残る（場の床）")
ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "a1762_formula_gap.png", SRC)

fig, ax = plt.subplots(figsize=(8.6, 4.6))
img = np.full((H, W), np.nan)
img[ys, xs] = p60 * 100
im = ax.imshow(img, origin="lower", cmap="Blues", vmin=0, vmax=100, extent=(0, 20, 0, 10), interpolation="nearest")
blk = np.where(base.blocked.T, 1.0, np.nan)
from matplotlib.colors import ListedColormap
ax.imshow(blk, origin="lower", cmap=ListedColormap([GRAY]), extent=(0, 20, 0, 10), interpolation="nearest")
ax.plot(0.55, 0.55, marker="s", color=ORANGE, ms=6)
ax.text(0.8, 0.3, "充電台", fontsize=9, color=ORANGE)
cb = fig.colorbar(im, ax=ax, shrink=.85); cb.set_label("60分までに掃けた回の割合（%）")
ax.set_xlabel("x（m）"); ax.set_ylabel("y（m）")
ax.set_title("マスごとの、60分までに掃けた回の割合（200回。灰色は棚と脚）")
save(fig, "a1762_cell_map.png", SRC)

print(json.dumps(rounded, ensure_ascii=False))
print("stuck", stuck, "center", center_ok, "sec", round(time.time() - T0, 1))
