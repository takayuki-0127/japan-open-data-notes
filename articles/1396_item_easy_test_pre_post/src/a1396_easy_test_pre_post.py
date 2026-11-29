"""A1396 ほぼ全員が正解する易しい問題の多いテストで研修の前と後を比べると、前後の伸びはどれだけ小さく見えるのか

架空の会社の研修の前と後の確認テスト（20問）。同じ人が前と後に同じ難しさの問題に答える。
本当の力は前が平均0・標準偏差1、後は全員が同じだけ（基本0.5）上がると作成者が置いた。
20問のうち「易しい問題」（難しさ−2.5前後）の割合を0〜90%に変え、残りはふつうの難しさ（0前後）にした。
"""
import json, time
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1396
SOURCE = "出典：架空の研修の前後の確認テスト（作成者が置いた力・伸び・難しさからの乱数、seed 1396）"
T0 = time.time()
ND = NormalDist()


def items(rng, k, easy_share, easy_b=-2.5, a_lo=0.8, a_hi=2.0):
    n_easy = int(round(k * easy_share))
    b = np.concatenate([rng.normal(easy_b, 0.3, n_easy), rng.normal(0, 0.7, k - n_easy)])
    a = rng.uniform(a_lo, a_hi, k)
    return a, b


def prob(theta, a, b):
    return 1 / (1 + np.exp(-a[None, :] * (theta[:, None] - b[None, :])))


def expected_gain(a, b, g):
    """本当の力が平均0・標準偏差1の人で、点の期待値の伸び（式：数値の積分）"""
    z = np.linspace(-6, 6, 2401)
    w = np.exp(-z ** 2 / 2); w /= w.sum()
    return float((w * (prob(z + g, a, b).sum(1) - prob(z, a, b).sum(1))).sum())


def one(rng, n, k, easy_share, g, easy_b=-2.5, a_lo=0.8, a_hi=2.0):
    a, b = items(rng, k, easy_share, easy_b, a_lo, a_hi)
    th = rng.normal(0, 1, n)
    pre = (rng.random((n, k)) < prob(th, a, b)).sum(1)
    post = (rng.random((n, k)) < prob(th + g, a, b)).sum(1)
    return th, pre, post, a, b


def run(rng, n, k, easy_share, g, reps, easy_b=-2.5, a_lo=0.8, a_hi=2.0, groups=False):
    out = {"pre_pct": [], "post_pct": [], "gain_pt": [], "gain_sd": [], "full_pre": [], "full_post": [],
           "gain_formula": []}
    grp = []
    for _ in range(reps):
        th, pre, post, a, b = one(rng, n, k, easy_share, g, easy_b, a_lo, a_hi)
        out["pre_pct"].append(pre.mean() / k * 100)
        out["post_pct"].append(post.mean() / k * 100)
        out["gain_pt"].append(post.mean() - pre.mean())
        sd = pre.std(ddof=1)
        out["gain_sd"].append((post.mean() - pre.mean()) / sd if sd > 0 else np.nan)
        out["full_pre"].append((pre == k).mean() * 100)
        out["full_post"].append((post == k).mean() * 100)
        if groups:
            # 本当の前の力で5つに分ける（下から2割ずつ）
            q = np.searchsorted(np.quantile(th, [0.2, 0.4, 0.6, 0.8]), th, side="right")
            grp.append([(post[q == i] - pre[q == i]).mean() for i in range(5)])
            out["gain_formula"].append(expected_gain(a, b, g))
    res = {k_: float(np.nanmean(v)) for k_, v in out.items() if len(v)}
    if groups:
        res["group_gain"] = np.mean(np.array(grp), 0).tolist()
    return res


def r4(x):
    return float(np.round(x, 4))


rng = np.random.default_rng(SEED)
N, K, G, REPS = 100, 20, 0.5, 2000
SHARES = [0, 0.25, 0.5, 0.75, 0.9]

# ---------- 例の1回（易しい問題75%） ----------
th, pre, post, a, b = one(rng, N, K, 0.75, G)
pd.DataFrame({"person": np.arange(1, N + 1), "true_pre": np.round(th, 4), "true_post": np.round(th + G, 4),
              "score_pre": pre, "score_post": post}).to_csv(DATA / "example_easy75_100people.csv", index=False)

# ---------- 易しい問題の割合ごと ----------
rows = []
for s in SHARES:
    r = run(rng, N, K, s, G, REPS, groups=True)
    row = {"easy_share_pct": int(s * 100), "pre_pct_correct": r4(r["pre_pct"]), "post_pct_correct": r4(r["post_pct"]),
           "gain_points": r4(r["gain_pt"]), "gain_points_formula": r4(r["gain_formula"]),
           "gain_pct_points": r4(r["gain_pt"] / K * 100),
           "gain_div_pre_sd": r4(r["gain_sd"]),
           "full_score_pre_pct": r4(r["full_pre"]), "full_score_post_pct": r4(r["full_post"])}
    for i, v in enumerate(r["group_gain"]):
        row[f"gain_group{i+1}"] = r4(v)
    rows.append(row)
by_share = pd.DataFrame(rows)
base = by_share.iloc[0]
by_share["gain_vs_share0"] = (by_share.gain_points / base.gain_points).round(4)
by_share["gain_sd_vs_share0"] = (by_share.gain_div_pre_sd / base.gain_div_pre_sd).round(4)
by_share.to_csv(RES / "by_easy_share.csv", index=False)

# 力の5つの組ごと（長い形）
grp = []
for _, r in by_share.iterrows():
    for i in range(5):
        grp.append({"easy_share_pct": int(r.easy_share_pct), "group": i + 1, "gain_points": r[f"gain_group{i+1}"]})
grp = pd.DataFrame(grp)
grp.to_csv(RES / "by_group.csv", index=False)

# ---------- 確かめ：伸び × 問題数 × 傾き × 易しい問題の難しさ ----------
grid = []
A_RANGES = {"low": (0.4, 1.0), "mid": (0.8, 2.0), "high": (1.5, 3.0)}
for g in [0.25, 0.5, 1.0]:
    for k in [10, 20, 40]:
        for an, (lo, hi) in A_RANGES.items():
            for eb in [-2.0, -2.5, -3.0]:
                r0 = run(rng, N, k, 0.0, g, 300, eb, lo, hi)
                r75 = run(rng, N, k, 0.75, g, 300, eb, lo, hi)
                grid.append({"true_gain": g, "n_items": k, "slope_range": an, "easy_difficulty": eb,
                             "pre_pct_easy75": r4(r75["pre_pct"]),
                             "gain_points_share0": r4(r0["gain_pt"]), "gain_points_easy75": r4(r75["gain_pt"]),
                             "ratio_points": r4(r75["gain_pt"] / r0["gain_pt"]),
                             "gain_sd_share0": r4(r0["gain_sd"]), "gain_sd_easy75": r4(r75["gain_sd"]),
                             "ratio_sd": r4(r75["gain_sd"] / r0["gain_sd"]),
                             "full_post_easy75": r4(r75["full_post"])})
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)

# ---------- 図1：易しい問題の割合ごとの伸び ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
x = np.arange(len(SHARES)); w = 0.38
b1 = ax.bar(x - w / 2, by_share.gain_points, w, color=BLUE, label="点の伸び（20問中の点）")
b2 = ax.bar(x + w / 2, by_share.gain_points_formula, w, color=GRAY, label="式で出した点の伸び（期待値）")
for bars in (b1, b2):
    for bb in bars:
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.04, f"{bb.get_height():.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([f"易しい問題\n{int(s*100)}%" for s in SHARES])
ax.set_ylim(0, by_share.gain_points.max() * 1.25)
ax.set_ylabel("前から後への点の伸び（平均）")
ax.set_title("本当の力の伸びは同じでも、易しい問題が多いほど点の伸びは小さく出た")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1396_by_easy_share.png", SOURCE + "　100人・20問・本当の伸び0.5・各2,000回")

# ---------- 図2：力の組ごと ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
cols = {0: BLUE, 50: GREEN, 75: ORANGE, 90: INK}
for s in [0, 50, 75, 90]:
    g_ = grp[grp.easy_share_pct == s]
    ax.plot(g_.group, g_.gain_points, "o-", color=cols[s], label=f"易しい問題{s}%")
    last = g_.iloc[-1]
    ax.annotate(f"{last.gain_points:.2f}", (last.group, last.gain_points), textcoords="offset points", xytext=(8, -3), fontsize=8, color=cols[s])
ax.set_xticks(range(1, 6)); ax.set_xticklabels(["いちばん下\nの2割", "2", "真ん中\nの2割", "4", "いちばん上\nの2割"])
ax.set_ylim(0, None)
ax.set_xlabel("前の本当の力で5つに分けた組"); ax.set_ylabel("点の伸び（平均）")
ax.set_title("易しい問題が多いと、力の上の組ほど伸びが見えなかった")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1396_by_group.png", SOURCE + "　どの人も本当の伸びは0.5。各2,000回", y=-0.04)

# ---------- 図3：確かめ81通り ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
mk = {0.25: "v", 0.5: "o", 1.0: "^"}
for g in [0.25, 0.5, 1.0]:
    gg = grid[grid.true_gain == g]
    ax.scatter(gg.pre_pct_easy75, gg.ratio_sd, marker=mk[g], s=26, alpha=0.8,
               color={0.25: GREEN, 0.5: BLUE, 1.0: ORANGE}[g], label=f"本当の伸び{g}")
ax.set_ylim(0, 1.1)
ax.axhline(1, color=GRAY, lw=0.8, ls="--")
ax.set_xlabel("易しい問題75%のテストの、前の正答率（%）")
ax.set_ylabel("伸び÷前の点のばらつき の比（75%÷0%）", fontsize=10)
ax.set_title("伸びをばらつきで割っても、81通りすべてで比は1より小さかった")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1396_grid.png", SOURCE + "　問題数・傾き・易しい問題の難しさ・本当の伸びを変えた81通り、各300回")

# ---------- まとめ ----------
gs = grid
main = {
    "setting": {"people": N, "items": K, "true_gain": G, "reps": REPS, "easy_difficulty": -2.5,
                "easy_difficulty_sd": 0.3, "normal_difficulty_sd": 0.7, "slope_range": [0.8, 2.0]},
    "by_easy_share": by_share.to_dict(orient="records"),
    "formula_max_abs_diff_points": r4((by_share.gain_points - by_share.gain_points_formula).abs().max()),
    "example_easy75": {"pre_mean": r4(pre.mean()), "post_mean": r4(post.mean()),
                       "full_pre": int((pre == K).sum()), "full_post": int((post == K).sum())},
    "grid_summary": {
        "cases": int(len(gs)),
        "ratio_points_min": r4(gs.ratio_points.min()), "ratio_points_max": r4(gs.ratio_points.max()),
        "ratio_sd_min": r4(gs.ratio_sd.min()), "ratio_sd_max": r4(gs.ratio_sd.max()),
        "all_ratio_sd_lt1": bool((gs.ratio_sd < 1).all()),
        "all_ratio_points_lt1": bool((gs.ratio_points < 1).all()),
        "pre_pct_easy75_min": r4(gs.pre_pct_easy75.min()), "pre_pct_easy75_max": r4(gs.pre_pct_easy75.max()),
        "ratio_sd_by_easy_difficulty": {str(e): [r4(gs[gs.easy_difficulty == e].ratio_sd.min()),
                                                  r4(gs[gs.easy_difficulty == e].ratio_sd.max())]
                                        for e in [-2.0, -2.5, -3.0]},
        "ratio_points_by_slope": {an: [r4(gs[gs.slope_range == an].ratio_points.min()),
                                       r4(gs[gs.slope_range == an].ratio_points.max())] for an in ["low", "mid", "high"]},
        "ratio_sd_by_slope": {an: [r4(gs[gs.slope_range == an].ratio_sd.min()),
                                   r4(gs[gs.slope_range == an].ratio_sd.max())] for an in ["low", "mid", "high"]},
        "full_post_easy75_min": r4(gs.full_post_easy75.min()), "full_post_easy75_max": r4(gs.full_post_easy75.max()),
        "ratio_sd_by_true_gain": {str(g): [r4(gs[gs.true_gain == g].ratio_sd.min()),
                                           r4(gs[gs.true_gain == g].ratio_sd.max())] for g in [0.25, 0.5, 1.0]},
    },
}
with open(RES / "a1396_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
pd.set_option("display.width", 250)
print(by_share.to_string())
print(json.dumps(main["grid_summary"], ensure_ascii=False, indent=1))
print(main["example_easy75"], "sec", round(time.time() - T0, 1))
