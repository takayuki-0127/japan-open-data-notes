"""1761 掃けるマスを掃く幅と速さで割った「36.4分」の見込みと、9割・99%に届いた分（自動の床掃除）"""
import json, math, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (Field, Stream, run_random, field_check, q_inv, r1, r2, r3, save, DATA, FIG, RES,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, STEPS_PER_MIN, W, H)

T0 = time.time()
SEED = 1761                     # 場面の種（場の種も1761だが、生成器は作り直す）
RUNS = 200
MAX_MIN = 480
SRC = "出典：作成者が置いた架空の事務所の床と、床を掃く機械の動き方（乱数 seed 1761、200回）"


def estimate_min(n_sweep):
    """掃けるマス÷（1刻みに新しく掃く3マス）÷（1秒3刻み）÷60"""
    return n_sweep / 3 / 3 / 60


def first_min(cov, level):
    """1分ごとに見て、初めて level% 以上になった分（届かなければ nan）"""
    hit = np.nonzero(cov >= level)[0]
    return float(hit[0]) if len(hit) else float("nan")


def run_set(field, spread=math.pi / 2, seed=SEED, runs=RUNS, max_min=MAX_MIN):
    st = Stream(seed)
    covs, stuck = [], 0
    for _ in range(runs):
        _, rec, s = run_random(field, st, max_min * STEPS_PER_MIN, spread=spread)
        covs.append(rec / field.n_sweep * 100)
        stuck += s
    return np.array(covs), stuck


def summarize(covs, n_sweep):
    est = estimate_min(n_sweep)
    m90 = np.array([first_min(c, 90) for c in covs])
    m99 = np.array([first_min(c, 99) for c in covs])
    ok99 = ~np.isnan(m99)
    out = {"sweepable_cells": n_sweep, "estimate_min": est,
           "cov60_mean": covs[:, 60].mean(), "cov60_q50": q_inv(covs[:, 60], .5), "cov60_q10": q_inv(covs[:, 60], .1),
           "min90_mean": float(np.nanmean(m90)), "min90_q10": q_inv(m90, .1), "min90_q50": q_inv(m90, .5),
           "min90_q90": q_inv(m90, .9), "min90_max": float(np.nanmax(m90)), "min90_min": float(np.nanmin(m90)),
           "min90_ratio": float(np.nanmean(m90)) / est,
           "runs_not_reach99": int((~ok99).sum())}
    if ok99.all():
        out.update({"min99_mean": float(m99.mean()), "min99_q10": q_inv(m99, .1), "min99_q50": q_inv(m99, .5),
                    "min99_q90": q_inv(m99, .9), "min99_max": float(m99.max()), "min99_min": float(m99.min()),
                    "min99_ratio": float(m99.mean()) / est})
    else:   # 480分で届かない回があるときは、届かない回を「480分より長い」として50%点・90%点だけを出す
        m = np.where(ok99, m99, np.inf)
        out.update({"min99_mean": None, "min99_q50": q_inv(m, .5), "min99_q90": q_inv(m, .9), "min99_ratio": None,
                    "min99_q50_ratio": q_inv(m, .5) / est})
    est_step = math.ceil(est * STEPS_PER_MIN)
    out["cov_at_37min_mean"] = covs[:, 37].mean()
    return out, m90, m99


# ---------------- 場 ----------------
base = Field()
chk = field_check(base)
covs, stuck = run_set(base)
main, m90, m99 = summarize(covs, base.n_sweep)
main["stuck_steps"] = stuck
main["min90_to_99_mean"] = main["min99_mean"] - main["min90_mean"]

# 共通の場の確かめの値（場面1の種で200回）
check = {"cov_mean_by_min": {m: covs[:, m].mean() for m in (15, 30, 60, 120, 240, 480)},
         "min90_mean": main["min90_mean"], "min99_mean": main["min99_mean"]}
expected = {"shelf_left_x": [1, 114, 158], "blocked_cells": 348, "floor_cells": 19652, "reachable_centers": 18719,
            "sweepable_cells": 19638, "unreachable_cells": 14, "max_steps_from_dock": 193,
            "cov_pct_rounded": {15: 29.83, 30: 50.14, 60: 74.50, 120: 92.92, 240: 99.05, 480: 99.91},
            "min90_mean_rounded": 103.5, "min99_mean_rounded": 236.6}
match = (all(chk[k] == expected[k] for k in ["shelf_left_x", "blocked_cells", "floor_cells", "reachable_centers",
                                               "sweepable_cells", "unreachable_cells", "max_steps_from_dock"])
         and all(r2(check["cov_mean_by_min"][m]) == v for m, v in expected["cov_pct_rounded"].items())
         and r1(main["min90_mean"]) == expected["min90_mean_rounded"]
         and r1(main["min99_mean"]) == expected["min99_mean_rounded"])

# 1分ごとに新しく掃いたマス（200回の平均）と、見込みの1分540マス
mean_cov = covs.mean(axis=0)
new_cells = np.diff(covs / 100 * base.n_sweep, axis=1).mean(axis=0)     # 分 m−1→m の新しいマス
new_share = {m: new_cells[m - 1] / 540 * 100 for m in (1, 10, 30, 60, 120, 240, 480)}
left_at = {m: 100 - mean_cov[m] for m in (36, 37, 60, 120, 240)}

# ---------------- 確かめ：置き方を変える（どれも種1761で作り直した200回） ----------------
empty = Field(shelves=False, desks=False)
variants = [("場の床（既定）", base, math.pi / 2, covs),
            ("棚も机もない床", empty, math.pi / 2, None),
            ("跳ね返りの振れ ±45度", base, math.pi / 4, None),
            ("跳ね返りの振れ ±180度", base, math.pi, None)]
rows = []
for name, fld, sp, cv in variants:
    if cv is None:
        cv, stk = run_set(fld, spread=sp)
    else:
        stk = stuck
    s, _, _ = summarize(cv, fld.n_sweep)
    s.update({"setting": name, "spread_deg": sp / math.pi * 180, "stuck_steps": stk})
    rows.append(s)
rob = pd.DataFrame(rows)[["setting", "spread_deg", "sweepable_cells", "estimate_min", "cov60_mean", "cov_at_37min_mean",
                          "min90_mean", "min90_q50", "min90_q90", "min90_ratio", "runs_not_reach99", "min99_mean",
                          "min99_q50", "min99_q90", "min99_ratio", "stuck_steps"]]
rob.to_csv(RES / "robustness.csv", index=False, float_format="%.6f")

# ---------------- 書き出し ----------------
pd.DataFrame({"run": np.arange(1, RUNS + 1), "cov60_pct": covs[:, 60], "min_to_90pct": m90, "min_to_99pct": m99}
             ).to_csv(DATA / "runs_main.csv", index=False, float_format="%.6f")
qs = np.array([[q_inv(covs[:, m], q) for q in (.1, .5, .9)] for m in range(MAX_MIN + 1)])
pd.DataFrame({"minute": np.arange(MAX_MIN + 1), "cov_mean_pct": mean_cov, "cov_q10_pct": qs[:, 0],
              "cov_q50_pct": qs[:, 1], "cov_q90_pct": qs[:, 2],
              "new_cells_mean": np.r_[np.nan, new_cells]}).to_csv(RES / "coverage_by_minute.csv", index=False,
                                                                  float_format="%.6f")
kind = base.kind.copy().astype(int)
cells = pd.DataFrame({"x": np.repeat(np.arange(W), H), "y": np.tile(np.arange(H), W),
                      "kind": np.where(kind.ravel() == 1, "shelf", np.where(kind.ravel() == 2, "leg", "floor")),
                      "sweepable": base.sweep.ravel().astype(int), "center_reachable": base.reach.ravel().astype(int),
                      "steps_from_dock": base.steps.ravel()})
cells.to_csv(DATA / "floor_cells.csv", index=False)

rounded = {"estimate_min": r1(main["estimate_min"]), "cov60_mean_pct": r2(main["cov60_mean"]),
           "cov60_q50_pct": r2(main["cov60_q50"]), "cov60_q10_pct": r2(main["cov60_q10"]),
           "cov37_mean_pct": r2(main["cov_at_37min_mean"]),
           "min90_mean": r1(main["min90_mean"]), "min99_mean": r1(main["min99_mean"]),
           "min90_ratio": r2(main["min90_ratio"]), "min99_ratio": r2(main["min99_ratio"]),
           "new_share_pct": {m: r2(v) for m, v in new_share.items()},
           "left_pct": {m: r2(v) for m, v in left_at.items()},
           "min90_to_99_mean": r1(main["min90_to_99_mean"]),
           "robust": {r["setting"]: {"estimate_min": r1(r["estimate_min"]), "min90_mean": r1(r["min90_mean"]),
                                     "min99_mean": (r1(r["min99_mean"]) if r["min99_mean"] else None),
                                     "cov60_mean": r2(r["cov60_mean"]), "sweepable_cells": r["sweepable_cells"],
                                     "stuck_steps": r["stuck_steps"]} for r in rows},
           "robust_min90_ratio": {r["setting"]: r2(r["min90_ratio"]) for r in rows},
           "robust_min99_ratio": {r["setting"]: (r2(r["min99_ratio"]) if r["min99_ratio"] else None) for r in rows}}
out = {"field_seed": 1761, "scene_seed": SEED, "runs": RUNS, "max_min": MAX_MIN, "field_check": chk,
       "field_check_runs": {"cov_mean_by_min": {str(k): v for k, v in check["cov_mean_by_min"].items()},
                            "min90_mean": main["min90_mean"], "min99_mean": main["min99_mean"]},
       "field_check_expected": {k: (v if k != "cov_pct_rounded" else {str(a): b for a, b in v.items()})
                                for k, v in expected.items()},
       "field_check_match": bool(match), "main": main,
       "new_cells_per_min_vs_540_pct": {str(k): v for k, v in new_share.items()},
       "left_pct_at_min": {str(k): v for k, v in left_at.items()},
       "rounded": json.loads(json.dumps(rounded))}
with open(RES / "a1761_main.json", "w", encoding="utf-8") as fp:
    json.dump(out, fp, ensure_ascii=False, indent=1)

# ---------------- 図 ----------------
est = main["estimate_min"]
mins = np.arange(MAX_MIN + 1)
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.fill_between(mins, qs[:, 0], qs[:, 2], color=LIGHT, alpha=.6, lw=0, label="200回の10%点〜90%点")
ax.plot(mins, mean_cov, color=BLUE, lw=2, label="200回の平均")
ax.plot([0, est], [0, 100], color=ORANGE, lw=1.8, ls="--", label=f"見込み（1分に540マスずつ、{r1(est)}分で100%）")
for lv in (90, 99):
    ax.axhline(lv, color=GRAY, lw=.8, ls=":")
ax.annotate(f"9割：平均{r1(main['min90_mean'])}分", (main["min90_mean"], 90), (main["min90_mean"] + 25, 78),
            arrowprops=dict(arrowstyle="->", color=INK, lw=.8), fontsize=9.5)
ax.annotate(f"99%：平均{r1(main['min99_mean'])}分", (main["min99_mean"], 99), (main["min99_mean"] + 30, 86),
            arrowprops=dict(arrowstyle="->", color=INK, lw=.8), fontsize=9.5)
ax.set_xlim(0, MAX_MIN); ax.set_ylim(0, 102)
ax.set_xticks([0, 36.4, 60, 120, 180, 240, 300, 360, 420, 480]); ax.set_xticklabels(["0", "36.4", "60", "120", "180", "240", "300", "360", "420", "480"])
ax.set_xlabel("回した時間（分）"); ax.set_ylabel("掃けた割合（%）")
ax.set_title("見込みの直線と、実際に掃けた割合（場の床、200回）")
ax.legend(loc="lower right", fontsize=9, frameon=False)
save(fig, "a1761_curve.png", SRC)

fig, ax = plt.subplots(figsize=(8, 4.2))
bins = np.arange(40, 380, 10)
ax.hist(m90, bins=bins, color=BLUE, alpha=.85, label="9割に届いた分")
ax.hist(m99, bins=bins, color=ORANGE, alpha=.75, label="99%に届いた分")
ax.axvline(est, color=INK, lw=1.2, ls="--")
ax.text(est + 3, ax.get_ylim()[1] * .92, f"見込み {r1(est)}分", fontsize=9.5)
ax.set_xlim(0, 380)
ax.set_xlabel("届いた分（1分ごとに見て初めて届いた分）"); ax.set_ylabel("回の数（200回のうち）")
ax.set_title("9割・99%に届いた分の分布（場の床、200回）")
ax.legend(frameon=False, fontsize=9.5)
save(fig, "a1761_reach_minutes.png", SRC)

fig, ax = plt.subplots(figsize=(8, 4.2))
labels = rob["setting"].tolist()
y = np.arange(len(labels))
v90 = rob["min90_ratio"].to_numpy()
v99 = np.array([v if v == v and v is not None else np.nan for v in rob["min99_ratio"].astype(float)])
ax.barh(y - .2, v90, .38, color=BLUE, label="9割（平均の分÷見込み）")
ax.barh(y + .2, v99, .38, color=ORANGE, label="99%（平均の分÷見込み）")
for i in range(len(labels)):
    ax.text(v90[i] + .08, y[i] - .2, f"{r2(v90[i]):.2f}倍", va="center", fontsize=9)
    if not np.isnan(v99[i]):
        ax.text(v99[i] + .08, y[i] + .2, f"{r2(v99[i]):.2f}倍", va="center", fontsize=9)
ax.axvline(1, color=INK, lw=.8, ls="--")
ax.set_yticks(y); ax.set_yticklabels(labels); ax.invert_yaxis()
ax.set_xlim(0, max(np.nanmax(v99), np.nanmax(v90)) * 1.45)
ax.set_xlabel("見込み（掃けるマス÷1分540マス）の何倍か")
ax.set_title("置き方を変えても、9割・99%は見込みの何倍もかかる（各200回）")
ax.legend(frameon=False, fontsize=9, loc="lower right")
save(fig, "a1761_robustness.png", SRC)

print(json.dumps(rounded, ensure_ascii=False))
print("field_check_match", match, "stuck", stuck, "sec", round(time.time() - T0, 1))
