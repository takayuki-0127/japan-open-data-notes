"""A1395 1問ごとの見分ける力を、その問題自身も含めた合計の点と比べて出すと、問題の少ないテストではどれだけ高く出るのか

架空の会社の「業務知識の確認問題」。答える人の本当の力と問題ごとの難しさ・傾きを作成者が置き、乱数で正誤を作る。
見分ける力＝問題の正誤（1/0）と合計の点の相関。
  含む：その問題自身も入れた合計の点と比べる
  除く：その問題を除いた残りの合計の点と比べる
  本当：作成者が置いた本当の力と比べる
k問のうち1問は「力と関係のない問題」（だれでも60%で正解）にした。
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1395
SOURCE = "出典：架空の業務知識の確認問題（作成者が置いた力・難しさからの乱数、seed 1395）"
T0 = time.time()


def make_items(rng, k, a_lo, a_hi):
    a = rng.uniform(a_lo, a_hi, k)
    b = rng.normal(0, 1, k)
    a[0] = 0.0  # 力と関係のない問題
    return a, b


def answer(rng, theta, a, b, null_p=0.6):
    p = 1 / (1 + np.exp(-a[None, :] * (theta[:, None] - b[None, :])))
    p[:, 0] = null_p
    return (rng.random(p.shape) < p).astype(float)


def corr_cols(X, y):
    """X の各列と y（列ごとに違ってよい: X と同じ形）の相関"""
    Xc = X - X.mean(0)
    yc = y - y.mean(0)
    num = (Xc * yc).sum(0)
    den = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def one_test(rng, n, k, a_lo, a_hi):
    theta = rng.normal(0, 1, n)
    a, b = make_items(rng, k, a_lo, a_hi)
    X = answer(rng, theta, a, b)
    tot = X.sum(1)
    r_in = corr_cols(X, np.repeat(tot[:, None], k, 1))
    r_out = corr_cols(X, tot[:, None] - X)
    r_true = corr_cols(X, np.repeat(theta[:, None], k, 1))
    var_ratio = X[:, 0].var() / tot.var() if tot.var() > 0 else np.nan
    return r_in, r_out, r_true, var_ratio, X, theta, a, b


def run(rng, n, k, reps, a_lo=0.8, a_hi=2.0):
    rin, rout, rtrue, vr = [], [], [], []
    for _ in range(reps):
        r_in, r_out, r_true, var_ratio, *_ = one_test(rng, n, k, a_lo, a_hi)
        rin.append(r_in); rout.append(r_out); rtrue.append(r_true); vr.append(var_ratio)
    return np.array(rin), np.array(rout), np.array(rtrue), np.array(vr)


def summarize(rin, rout, rtrue, vr):
    reg = slice(1, None)
    d = {
        "reg_r_in": np.nanmean(rin[:, reg]),
        "reg_r_out": np.nanmean(rout[:, reg]),
        "reg_r_true": np.nanmean(rtrue[:, reg]),
    }
    d["reg_in_minus_out"] = d["reg_r_in"] - d["reg_r_out"]
    d["reg_in_div_out"] = d["reg_r_in"] / d["reg_r_out"]
    d["reg_in_minus_true"] = d["reg_r_in"] - d["reg_r_true"]
    d["reg_out_minus_true"] = d["reg_r_out"] - d["reg_r_true"]
    d["null_r_in"] = np.nanmean(rin[:, 0])
    d["null_r_out"] = np.nanmean(rout[:, 0])
    d["null_formula"] = np.nanmean(np.sqrt(vr))
    d["null_p_in_ge_02"] = np.nanmean(rin[:, 0] >= 0.2) * 100
    d["null_p_out_ge_02"] = np.nanmean(rout[:, 0] >= 0.2) * 100
    # 力と関係のない問題が「見分ける力がいちばん低い問題」に見えた割合
    d["null_lowest_in"] = np.nanmean(np.nanargmin(np.where(np.isnan(rin), np.inf, rin), 1) == 0) * 100
    d["null_lowest_out"] = np.nanmean(np.nanargmin(np.where(np.isnan(rout), np.inf, rout), 1) == 0) * 100
    return d


def r4(x):
    return float(np.round(x, 4))


rng = np.random.default_rng(SEED)
N, REPS = 200, 2000
KS = [5, 10, 20, 40, 80]

# ---------- 例の1回（10問・200人） ----------
r_in, r_out, r_true, vr, X, theta, a, b = one_test(rng, N, 10, 0.8, 2.0)
ex = pd.DataFrame(X.astype(int), columns=[f"q{j+1:02d}" for j in range(10)])
ex.insert(0, "person", np.arange(1, N + 1))
ex["total"] = X.sum(1).astype(int)
ex.to_csv(DATA / "example_10q_200people.csv", index=False)
ex_items = pd.DataFrame({"item": [f"q{j+1:02d}" for j in range(10)],
                         "slope": np.round(a, 4), "difficulty": np.round(b, 4),
                         "p_correct": np.round(X.mean(0), 4),
                         "r_with_self": np.round(r_in, 4), "r_without_self": np.round(r_out, 4),
                         "r_with_true": np.round(r_true, 4)})
ex_items["is_unrelated"] = [1] + [0] * 9
ex_items.to_csv(RES / "example_items.csv", index=False)

# ---------- 問題の数ごと ----------
rows = []
for k in KS:
    s = summarize(*run(rng, N, k, REPS))
    rows.append({"n_items": k, **{kk: r4(v) for kk, v in s.items()}})
by_k = pd.DataFrame(rows)
by_k.to_csv(RES / "by_items.csv", index=False)

# ---------- 確かめ：問題の数×人数×傾きの幅 ----------
grid = []
A_RANGES = {"low": (0.4, 1.0), "mid": (0.8, 2.0), "high": (1.5, 3.0)}
for k in [5, 10, 20, 40]:
    for n in [50, 200, 1000]:
        for an, (lo, hi) in A_RANGES.items():
            s = summarize(*run(rng, n, k, 400, lo, hi))
            grid.append({"n_items": k, "n_people": n, "slope_range": an,
                         **{kk: r4(v) for kk, v in s.items()}})
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)

# ---------- 図1：問題の数ごとの見分ける力 ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.plot(by_k.n_items, by_k.reg_r_in, "o-", color=ORANGE, label="含む（その問題も入れた合計と比べる）")
ax.plot(by_k.n_items, by_k.reg_r_out, "o-", color=BLUE, label="除く（残りの合計と比べる）")
ax.plot(by_k.n_items, by_k.reg_r_true, "o--", color=GRAY, label="本当の力と比べる")
for _, r in by_k.iterrows():
    ax.annotate(f"{r.reg_r_in:.3f}", (r.n_items, r.reg_r_in), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=ORANGE)
    ax.annotate(f"{r.reg_r_out:.3f}", (r.n_items, r.reg_r_out), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color=BLUE)
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
ax.set_ylim(0, 0.8)
ax.set_xlabel("テストの問題の数"); ax.set_ylabel("見分ける力（相関）の平均")
ax.set_title("問題が少ないほど、「含む」の値は「除く」より高く出た")
ax.legend(fontsize=8.5, loc="lower right", frameon=False)
save(fig, "a1395_by_items.png", SOURCE + "　200人・各2,000回。力と関係のない1問を除いた問題の平均")

# ---------- 図2：力と関係のない問題 ----------
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(KS)); w = 0.38
b1 = ax.bar(x - w / 2, by_k.null_r_in, w, color=ORANGE, label="含む")
b2 = ax.bar(x + w / 2, by_k.null_r_out, w, color=BLUE, label="除く")
for bars in (b1, b2):
    for bb in bars:
        h = bb.get_height()
        ax.text(bb.get_x() + bb.get_width() / 2, max(h, 0) + 0.008, f"{h + 0.0:.3f}".replace("-0.000", "0.000"), ha="center", fontsize=8)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x); ax.set_xticklabels([f"{k}問" for k in KS])
ax.set_ylim(-0.05, 0.5)
ax.set_ylabel("見分ける力（相関）の平均")
ax.set_title("力と関係のない問題でも、「含む」では見分ける力があるように出た")
ax.legend(frameon=False)
save(fig, "a1395_unrelated_item.png", SOURCE + "　だれでも60%で正解する1問。200人・各2,000回")

# ---------- 図3：確かめ36通り ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
lab = {"low": "傾き小（0.4〜1.0）", "mid": "傾き中（0.8〜2.0）", "high": "傾き大（1.5〜3.0）"}
cols = {"low": ORANGE, "mid": BLUE, "high": GREEN}
ls = {50: ":", 200: "-", 1000: "--"}
for an in ["low", "mid", "high"]:
    for n in [50, 200, 1000]:
        g = grid[(grid.slope_range == an) & (grid.n_people == n)]
        ax.plot(g.n_items, g.reg_in_minus_out, marker="o", ms=4, color=cols[an], ls=ls[n], lw=1.1,
                label=f"{lab[an]}・{n}人")
ax.set_xscale("log"); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticks([5, 10, 20, 40]); ax.set_xticklabels(["5", "10", "20", "40"])
ax.set_ylim(0, max(0.45, grid.reg_in_minus_out.max() * 1.1))
ax.set_xlabel("テストの問題の数"); ax.set_ylabel("含む − 除く（見分ける力の差）")
ax.set_title("36通りのどれでも、問題が少ないほど差が大きかった（人数でほぼ動かない）")
ax.legend(fontsize=7, ncol=3, frameon=False, loc="upper right")
save(fig, "a1395_grid.png", SOURCE + "　各400回")

# ---------- まとめ ----------
g = grid
main = {
    "setting": {"people": N, "reps": REPS, "slope_range": [0.8, 2.0], "difficulty_sd": 1.0,
                "unrelated_item_p": 0.6, "unrelated_items": 1},
    "by_items": by_k.to_dict(orient="records"),
    "example_10q": {"r_with_self_mean_regular": r4(np.nanmean(r_in[1:])),
                    "r_without_self_mean_regular": r4(np.nanmean(r_out[1:])),
                    "unrelated_r_with_self": r4(r_in[0]), "unrelated_r_without_self": r4(r_out[0])},
    "grid_summary": {
        "cases": int(len(g)),
        "in_minus_out_min": r4(g.reg_in_minus_out.min()), "in_minus_out_max": r4(g.reg_in_minus_out.max()),
        "in_minus_out_5items_min": r4(g[g.n_items == 5].reg_in_minus_out.min()),
        "in_minus_out_5items_max": r4(g[g.n_items == 5].reg_in_minus_out.max()),
        "in_minus_out_40items_min": r4(g[g.n_items == 40].reg_in_minus_out.min()),
        "in_minus_out_40items_max": r4(g[g.n_items == 40].reg_in_minus_out.max()),
        "in_minus_true_5items_min": r4(g[g.n_items == 5].reg_in_minus_true.min()),
        "in_minus_true_5items_max": r4(g[g.n_items == 5].reg_in_minus_true.max()),
        "out_minus_true_5items_min": r4(g[g.n_items == 5].reg_out_minus_true.min()),
        "out_minus_true_5items_max": r4(g[g.n_items == 5].reg_out_minus_true.max()),
        "in_minus_true_40items_min": r4(g[g.n_items == 40].reg_in_minus_true.min()),
        "in_minus_true_40items_max": r4(g[g.n_items == 40].reg_in_minus_true.max()),
        "out_minus_true_40items_min": r4(g[g.n_items == 40].reg_out_minus_true.min()),
        "out_minus_true_40items_max": r4(g[g.n_items == 40].reg_out_minus_true.max()),
        "unrelated_r_in_5items_min": r4(g[g.n_items == 5].null_r_in.min()),
        "unrelated_r_in_5items_max": r4(g[g.n_items == 5].null_r_in.max()),
        "unrelated_r_in_40items_min": r4(g[g.n_items == 40].null_r_in.min()),
        "unrelated_r_in_40items_max": r4(g[g.n_items == 40].null_r_in.max()),
        "unrelated_r_out_abs_max": r4(g.null_r_out.abs().max()),
        "all_cases_in_gt_out": bool((g.reg_in_minus_out > 0).all()),
        "diff_decreases_with_items_all": bool(all(
            np.all(np.diff(gg.sort_values("n_items").reg_in_minus_out.values) < 0)
            for _, gg in g.groupby(["n_people", "slope_range"]))),
    },
}
main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1395_main.json", "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
print(by_k.to_string())
print(json.dumps(main["grid_summary"], ensure_ascii=False, indent=1))
print(main["example_10q"], "sec", main["run_sec"])
