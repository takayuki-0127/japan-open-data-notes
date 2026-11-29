"""A1397 正答率がとても高い問題やとても低い問題は、見分ける力の値が小さく出るのか、その上限はどこにあるのか

架空の社内のクイズ大会（300人・60問）。答える人の本当の力と問題ごとの難しさを作成者が置き、乱数で正誤を作る。
60問は難しさだけを−3.5〜3.5に等間隔で変え、力の効き方（傾き）は全部同じ1.5にした。
見分ける力は2つで出す（どちらもその問題を除いた残りの合計の点で比べる）。
  差：残りの点の上位3分の1の正答率 − 下位3分の1の正答率
  相関：問題の正誤（1/0）と残りの合計の点の相関
上限（式）：
  差の上限 = min(1, 3p, 3(1−p))（上の組と下の組がちょうど3分の1ずつのとき）
  相関の上限 = 山の形の密度(z)/√(p(1−p))、z は下からの割合が 1−p になる点
    （力が山の形（正規分布）に散らばり、「ある力より上は全員正解・下は全員誤り」の問題のときの値）
"""
import json, time
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN

SEED = 1397
SOURCE = "出典：架空の社内のクイズ大会（作成者が置いた力・難しさからの乱数、seed 1397）"
T0 = time.time()
ND = NormalDist()


def d_bound(p):
    return np.minimum(1, np.minimum(3 * p, 3 * (1 - p)))


def r_bound(p):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    z = np.array([ND.inv_cdf(1 - x) for x in np.atleast_1d(p)])
    return np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi) / np.sqrt(p * (1 - p))


def one(rng, n, k, a):
    th = rng.normal(0, 1, n)
    b = np.linspace(-3.5, 3.5, k)
    P = 1 / (1 + np.exp(-a * (th[:, None] - b[None, :])))
    X = (rng.random((n, k)) < P).astype(float)
    tot = X.sum(1)
    rest = tot[:, None] - X                      # その問題を除いた残りの点
    p = X.mean(0)
    # 上位・下位3分の1（同じ点はでたらめに並べる）
    tie = rng.random((n, k))
    order = np.lexsort((tie, rest), axis=0)      # 残りの点の小さい順
    g = n // 3
    low = np.take_along_axis(X, order[:g], 0).mean(0)
    high = np.take_along_axis(X, order[-g:], 0).mean(0)
    D = high - low
    Xc = X - p; Rc = rest - rest.mean(0); Tc = th - th.mean()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Xc * Rc).sum(0) / np.sqrt((Xc ** 2).sum(0) * (Rc ** 2).sum(0))
        rt = (Xc * Tc[:, None]).sum(0) / np.sqrt((Xc ** 2).sum(0) * (Tc ** 2).sum())
    return p, D, r, rt, b, X, th


def run(rng, n, k, a, reps):
    rows = []
    for rep in range(reps):
        p, D, r, rt, b, *_ = one(rng, n, k, a)
        rows.append(pd.DataFrame({"rep": rep, "item": np.arange(k), "difficulty": b, "p": p, "D": D, "r": r, "r_true": rt}))
    return pd.concat(rows, ignore_index=True)


EDGES = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
LABELS = ["0〜5%", "5〜10%", "10〜20%", "20〜30%", "30〜40%", "40〜50%", "50〜60%", "60〜70%", "70〜80%",
          "80〜90%", "90〜95%", "95〜100%"]


def by_bin(df):
    df = df.copy()
    df["bin"] = pd.cut(df.p, EDGES, right=False, labels=LABELS)
    df["D_bound"] = d_bound(df.p.values)
    df["r_bound"] = r_bound(df.p.values)
    df["r_div_bound"] = df.r / df.r_bound
    df["D_lt_02"] = df.D < 0.2
    df["r_lt_02"] = df.r < 0.2
    g = df.groupby("bin", observed=True).agg(
        n_items=("p", "size"), mean_p=("p", "mean"), D=("D", "mean"), D_bound=("D_bound", "mean"),
        r=("r", "mean"), r_bound=("r_bound", "mean"), r_true=("r_true", "mean"),
        r_div_bound=("r_div_bound", "mean"), share_D_lt_02=("D_lt_02", "mean"), share_r_lt_02=("r_lt_02", "mean"))
    g["share_D_lt_02"] *= 100; g["share_r_lt_02"] *= 100
    return df, g.reset_index()


def r4(x):
    return float(np.round(x, 4))


rng = np.random.default_rng(SEED)
N, K, A, REPS = 300, 60, 1.5, 300

# ---------- 例の1回 ----------
p, D, r, rt, b, X, th = one(rng, N, K, A)
pd.DataFrame({"item": np.arange(1, K + 1), "difficulty": np.round(b, 4), "p_correct": np.round(p, 4),
              "upper_minus_lower": np.round(D, 4), "r_with_rest": np.round(r, 4)}).to_csv(DATA / "example_60items.csv", index=False)

# ---------- 基本 ----------
df = run(rng, N, K, A, REPS)
df = df.dropna(subset=["r"])
df, bins = by_bin(df)
for c in bins.columns[2:]:
    bins[c] = bins[c].astype(float).round(4)
bins.to_csv(RES / "by_p_bin.csv", index=False)
exceed_D = int((df.D > df.D_bound + 1e-12).sum())
exceed_r = int((df.r > df.r_bound).sum())

mid = df[(df.p >= 0.4) & (df.p < 0.6)]
hi = df[(df.p >= 0.9) & (df.p < 0.95)]
vhi = df[df.p >= 0.95]
lo = df[(df.p >= 0.05) & (df.p < 0.1)]

# 上限の式の表（決まった正答率）
ptab = pd.DataFrame({"p": [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]})
ptab["D_bound"] = d_bound(ptab.p.values).round(4)
ptab["r_bound"] = r_bound(ptab.p.values).round(4)
ptab.to_csv(RES / "bound_formula.csv", index=False)

# ---------- 確かめ：傾き × 人数 × 問題数 ----------
grid = []
for a in [0.7, 1.5, 3.0]:
    for n in [60, 300, 1200]:
        for k in [20, 60]:
            d = run(rng, n, k, a, 100).dropna(subset=["r"])
            d["D_bound"] = d_bound(d.p.values); d["r_bound"] = r_bound(d.p.values)
            m = d[(d.p >= 0.4) & (d.p < 0.6)]
            e = d[(d.p >= 0.9) | (d.p < 0.1)]
            grid.append({"slope": a, "n_people": n, "n_items": k,
                         "r_mid": r4(m.r.mean()), "r_edge": r4(e.r.mean()), "r_edge_div_mid": r4(e.r.mean() / m.r.mean()),
                         "D_mid": r4(m.D.mean()), "D_edge": r4(e.D.mean()), "D_edge_div_mid": r4(e.D.mean() / m.D.mean()),
                         "r_true_edge_div_mid": r4(e.r_true.mean() / m.r_true.mean()),
                         "share_r_over_bound": r4((d.r > d.r_bound).mean() * 100),
                         "share_D_over_bound": r4((d.D > d.D_bound + 1e-12).mean() * 100)})
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)

# ---------- 図1：相関と上限 ----------
pp = np.linspace(0.005, 0.995, 400)
sub = df.sample(n=6000, random_state=SEED)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.scatter(sub.p * 100, sub.r, s=4, color=BLUE, alpha=0.25, lw=0, label="1問ごとの相関（6,000問を抜き出し）")
ax.plot(pp * 100, r_bound(pp), color=ORANGE, lw=2, label="上限の式")
ax.plot(bins.mean_p * 100, bins.r, "o-", color=INK, ms=4, lw=1.2, label="正答率の区切りごとの平均")
ax.set_xlim(0, 100); ax.set_ylim(0, 0.9)
ax.set_xlabel("問題の正答率（%）"); ax.set_ylabel("見分ける力（残りの点との相関）")
ax.set_title("力の効き方が同じ問題でも、正答率が端に寄るほど相関は小さかった")
ax.legend(fontsize=8.5, frameon=False, loc="lower center")
save(fig, "a1397_r_vs_p.png", SOURCE + "　300人・60問・傾きはどの問題も1.5・300回")

# ---------- 図2：上位−下位の差と上限 ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.scatter(sub.p * 100, sub.D, s=4, color=GREEN, alpha=0.25, lw=0, label="1問ごとの差（6,000問を抜き出し）")
ax.plot(pp * 100, d_bound(pp), color=ORANGE, lw=2, label="上限の式 min(1, 3p, 3(1−p))")
ax.plot(bins.mean_p * 100, bins.D, "o-", color=INK, ms=4, lw=1.2, label="正答率の区切りごとの平均")
ax.set_xlim(0, 100); ax.set_ylim(0, 1.05)
ax.set_xlabel("問題の正答率（%）"); ax.set_ylabel("上位3分の1 − 下位3分の1 の正答率の差")
ax.set_title("上位と下位の差は、正答率が端の問題では上限の線のすぐ下に並んだ")
ax.legend(fontsize=8.5, frameon=False, loc="lower center")
save(fig, "a1397_D_vs_p.png", SOURCE + "　300人・60問・傾きはどの問題も1.5・300回")

# ---------- 図3：0.2未満と出た割合 ----------
fig, ax = plt.subplots(figsize=(7.6, 4.2))
x = np.arange(len(bins)); w = 0.4
b1 = ax.bar(x - w / 2, bins.share_r_lt_02, w, color=BLUE, label="相関0.2未満")
b2 = ax.bar(x + w / 2, bins.share_D_lt_02, w, color=GREEN, label="差0.2未満")
for bars in (b1, b2):
    for bb in bars:
        ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1, f"{bb.get_height():.0f}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(bins.bin, rotation=45, fontsize=8)
ax.set_ylim(0, 110)
ax.set_xlabel("問題の正答率"); ax.set_ylabel("0.2未満と出た問題の割合（%）")
ax.set_title("同じ線（0.2）で区切ると、0.2未満と出たのは正答率が端の問題だった")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1397_below_line.png", SOURCE + "　0.2は作成者が置いた目安の線。傾きはどの問題も1.5", y=-0.13)

# ---------- まとめ ----------
main = {
    "setting": {"people": N, "items": K, "slope_all_items": A, "difficulty_range": [-3.5, 3.5], "reps": REPS},
    "items_used": int(len(df)),
    "items_dropped_no_variance": int(REPS * K - len(df)),
    "mid_40_60": {"r": r4(mid.r.mean()), "D": r4(mid.D.mean()), "r_true": r4(mid.r_true.mean()),
                  "r_bound": r4(mid.r_bound.mean()), "D_bound": r4(mid.D_bound.mean())},
    "high_90_95": {"r": r4(hi.r.mean()), "D": r4(hi.D.mean()), "r_true": r4(hi.r_true.mean()),
                   "r_bound": r4(hi.r_bound.mean()), "D_bound": r4(hi.D_bound.mean())},
    "very_high_95_100": {"r": r4(vhi.r.mean()), "D": r4(vhi.D.mean()), "r_true": r4(vhi.r_true.mean()),
                         "r_bound": r4(vhi.r_bound.mean()), "D_bound": r4(vhi.D_bound.mean())},
    "low_5_10": {"r": r4(lo.r.mean()), "D": r4(lo.D.mean()), "r_true": r4(lo.r_true.mean()),
                 "r_bound": r4(lo.r_bound.mean()), "D_bound": r4(lo.D_bound.mean())},
    "ratio_high_90_95_to_mid": {"r": r4(hi.r.mean() / mid.r.mean()), "D": r4(hi.D.mean() / mid.D.mean()),
                                "r_true": r4(hi.r_true.mean() / mid.r_true.mean()),
                                "r_div_bound_high": r4(hi.r_div_bound.mean()), "r_div_bound_mid": r4(mid.r_div_bound.mean())},
    "exceed_bound_count": {"D": exceed_D, "r": exceed_r},
    "by_p_bin": bins.astype({"bin": str}).to_dict(orient="records"),
    "bound_formula": ptab.to_dict(orient="records"),
    "grid_summary": {
        "cases": int(len(grid)),
        "r_edge_div_mid_min": r4(grid.r_edge_div_mid.min()), "r_edge_div_mid_max": r4(grid.r_edge_div_mid.max()),
        "D_edge_div_mid_min": r4(grid.D_edge_div_mid.min()), "D_edge_div_mid_max": r4(grid.D_edge_div_mid.max()),
        "r_true_edge_div_mid_min": r4(grid.r_true_edge_div_mid.min()), "r_true_edge_div_mid_max": r4(grid.r_true_edge_div_mid.max()),
        "share_r_over_bound_max": r4(grid.share_r_over_bound.max()),
        "by_slope": {str(a): {"r_edge_div_mid": [r4(grid[grid.slope == a].r_edge_div_mid.min()), r4(grid[grid.slope == a].r_edge_div_mid.max())],
                              "D_edge_div_mid": [r4(grid[grid.slope == a].D_edge_div_mid.min()), r4(grid[grid.slope == a].D_edge_div_mid.max())],
                              "share_r_over_bound_max": r4(grid[grid.slope == a].share_r_over_bound.max())}
                     for a in [0.7, 1.5, 3.0]},
        "share_D_over_bound_max": r4(grid.share_D_over_bound.max()),
    },
}
with open(RES / "a1397_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)
pd.set_option("display.width", 250)
print(bins.to_string())
print(ptab.to_string())
print(json.dumps({k: main[k] for k in ["items_used", "items_dropped_no_variance", "mid_40_60", "high_90_95", "very_high_95_100", "low_5_10", "ratio_high_90_95_to_mid", "exceed_bound_count", "grid_summary"]}, ensure_ascii=False, indent=1))
print(grid.to_string())
print("sec", round(time.time() - T0, 1))
