"""A1636 2人が同じ区画を測った値の一致を、相関で見るか、差の平均と幅で見るかで、結論はどう変わるのか。
企画70の共通の場（区画群A：架空の展示会の区画40個、3m×3m〜6m×4m。巻き尺は1mm単位・誤差の標準偏差2mm。
歩幅は本当0.70m・1歩ごとの振れ0.04m、思い込みの歩幅0.75m）。seed 1636"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1636
N_BLOCK = 40
W_SIZES = np.arange(3.0, 6.01, 0.5)    # 横（3〜6m、0.5m刻み）
D_SIZES = np.arange(3.0, 4.01, 0.5)    # 縦（3〜4m、0.5m刻み）
BUILD_SD = 0.01       # 区画を作るときの、図面の寸法からのずれ（場面だけで置く）m
TAPE_SD = 0.002
STEP_TRUE, STEP_SD, STEP_BELIEF = 0.70, 0.04, 0.75
LINE = 0.10           # 例の線：面積の差が ±0.1㎡ 以内（作成者が置いた線）
N_REP = 2000
N_ROB = 500
SRC = "出典：架空の展示会の区画群A（作成者が置いた本当の寸法・巻き尺と歩幅の誤差からの乱数、seed 1636）"


def blocks(rng, n=N_BLOCK, w_sizes=W_SIZES, d_sizes=D_SIZES, build_sd=BUILD_SD):
    w = rng.choice(w_sizes, n) + rng.normal(0, build_sd, n)
    d = rng.choice(d_sizes, n) + rng.normal(0, build_sd, n)
    return w, d


def tape(rng, L, sd=TAPE_SD):
    return np.round((L + rng.normal(0, sd, L.shape)) * 1000) / 1000


def pace(rng, L, belief):
    """1歩ずつ歩いて数え、最後の1歩に足りない分は半歩単位で見積もる。長さ＝数えた歩数×思っている歩幅"""
    out = np.empty(L.shape)
    for i, l in enumerate(L.ravel()):
        pos, n = 0.0, 0
        while True:
            s = rng.normal(STEP_TRUE, STEP_SD)
            if pos + s > l:
                frac = np.round((l - pos) / s * 2) / 2
                out.ravel()[i] = (n + frac) * belief
                break
            pos += s; n += 1
    return out


def stats(a, b, line=LINE):
    d = b - a
    sd = d.std(ddof=1)
    return dict(r=np.corrcoef(a, b)[0, 1], diff_mean=d.mean(), diff_sd=sd,
                lo=d.mean() - 1.96 * sd, hi=d.mean() + 1.96 * sd, within_line_pct=(np.abs(d) <= line).mean() * 100,
                slope_diff=np.polyfit((a + b) / 2, d, 1)[0])


def one_day(rng, w_sizes=W_SIZES, d_sizes=D_SIZES, build_sd=BUILD_SD):
    w, d = blocks(rng, w_sizes=w_sizes, d_sizes=d_sizes, build_sd=build_sd)
    true = w * d
    LL = np.stack([w, d], 1)
    A = tape(rng, LL).prod(1)                     # 1人目：巻き尺
    B = tape(rng, LL).prod(1)                     # 2人目：巻き尺
    P = pace(rng, LL, STEP_BELIEF).prod(1)       # 2人目：歩幅（思い込み0.75m）
    Pc = P * (STEP_TRUE / STEP_BELIEF) ** 2      # 同じ歩数で、本当の歩幅0.70mを使った場合
    return w, d, true, A, B, P, Pc


PAIRS = [("tape_tape", "巻き尺と巻き尺", "B"), ("tape_pace", "巻き尺と歩幅（思い込み0.75m）", "P"),
         ("tape_pace_true", "巻き尺と歩幅（本当の0.70mで計算）", "Pc")]


def run(rng, n_rep, **kw):
    rows = []
    for rep in range(n_rep):
        w, d, true, A, B, P, Pc = one_day(rng, **kw)
        other = dict(B=B, P=P, Pc=Pc)
        for key, name, col in PAIRS:
            s = stats(A, other[col]); s.update(rep=rep, pair=key, true_sd=true.std(ddof=1))
            rows.append(s)
    return pd.DataFrame(rows)


def summ(df):
    g = df.groupby("pair")
    out = g.agg(r_median=("r", "median"), r_p05=("r", lambda x: x.quantile(0.05)), r_p95=("r", lambda x: x.quantile(0.95)),
                diff_mean=("diff_mean", "mean"), diff_sd=("diff_sd", "mean"), lo=("lo", "mean"), hi=("hi", "mean"),
                within_line_pct=("within_line_pct", "mean"), slope_diff=("slope_diff", "mean"),
                true_sd=("true_sd", "mean"),
                r_over_099_pct=("r", lambda x: (x > 0.99).mean() * 100),
                r_over_095_pct=("r", lambda x: (x > 0.95).mean() * 100)).reset_index()
    out["half_width"] = (out["hi"] - out["lo"]) / 2
    out = out.round(4)
    rr = g["r"].agg([("r_median", "median"), ("r_p05", lambda x: x.quantile(0.05)), ("r_p95", lambda x: x.quantile(0.95))]).round(6).reset_index()
    out = out.drop(columns=["r_median", "r_p05", "r_p95"]).merge(rr, on="pair")
    return out


rng = np.random.default_rng(SEED)

# 1) 共通の場の区画群A（3m×3m〜6m×4m）
base_raw = run(rng, N_REP)
base = summ(base_raw); base.insert(0, "range", "3m×3m〜6m×4m（共通の場）")
# 2) 区画の大きさをそろえた場合（全部 3m×3m。場面だけで変える）
narrow_raw = run(rng, N_REP, w_sizes=np.array([3.0]), d_sizes=np.array([3.0]))
narrow = summ(narrow_raw); narrow.insert(0, "range", "全部3m×3m")
cases = pd.concat([base, narrow], ignore_index=True)
cases.to_csv(RES / "cases.csv", index=False)
pd.concat([base_raw.assign(range="wide"), narrow_raw.assign(range="narrow")]).round(5).to_csv(RES / "repeat_raw.csv", index=False)

# 3) 確かめ：区画の大きさの幅 × 作るときのずれ（巻き尺と巻き尺、巻き尺と歩幅）
RANGES = [("全部3m×3m", [3.0], [3.0]), ("3m×3m〜4m×4m", np.arange(3, 4.01, 0.5), np.arange(3, 4.01, 0.5)),
          ("3m×3m〜6m×4m（共通の場）", W_SIZES, D_SIZES), ("3m×3m〜12m×8m", np.arange(3, 12.01, 0.5), np.arange(3, 8.01, 0.5))]
rob = []
for rname, ws, ds in RANGES:
    for bsd in [0.005, 0.01, 0.02]:
        s = summ(run(rng, N_ROB, w_sizes=np.array(ws), d_sizes=np.array(ds), build_sd=bsd))
        for _, r in s.iterrows():
            if r["pair"] == "tape_pace_true":
                continue
            rob.append(dict(range=rname, build_sd_cm=bsd * 100, pair=r["pair"], r_median=r["r_median"],
                            diff_mean=r["diff_mean"], half_width=r["half_width"],
                            within_line_pct=r["within_line_pct"], true_sd=r["true_sd"]))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

# データ：共通の場の1日目
rng_d = np.random.default_rng(SEED + 1)
w, d, true, A, B, P, Pc = one_day(rng_d)
day = pd.DataFrame(dict(block=np.arange(1, N_BLOCK + 1), true_w_m=w.round(4), true_d_m=d.round(4), true_m2=true.round(4),
                        tape1_m2=A.round(4), tape2_m2=B.round(4), pace_m2=P.round(4), pace_true_step_m2=Pc.round(4)))
day.to_csv(DATA / "blocks_day1.csv", index=False)
day_stats = {k: {kk: round(float(vv), 6 if kk == 'r' else 4) for kk, vv in stats(A, dict(B=B, P=P, Pc=Pc)[c]).items()} for k, _, c in PAIRS}

bi = base.set_index("pair"); ni = narrow.set_index("pair")
main = dict(
    base={k: {c: float(bi.loc[k, c]) for c in bi.columns if c != "range"} for k, _, _ in PAIRS},
    narrow={k: {c: float(ni.loc[k, c]) for c in ni.columns if c != "range"} for k, _, _ in PAIRS},
    day1=day_stats,
    pace_area_factor_formula=round((STEP_BELIEF / STEP_TRUE) ** 2, 4),
    robust_tape_r_range=[float(rob[rob.pair == "tape_tape"].r_median.min()), float(rob[rob.pair == "tape_tape"].r_median.max())],
    robust_pace_r_range=[float(rob[rob.pair == "tape_pace"].r_median.min()), float(rob[rob.pair == "tape_pace"].r_median.max())],
    n_rep=N_REP, n_rob=N_ROB, seed=SEED, line_m2=LINE,
)
json.dump(main, open(RES / "a1636_main.json", "w"), ensure_ascii=False, indent=1)

# 図1：1日目の40区画。左：2人の値の散らばり、右：差と平均
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
ax = axes[0]
mx = max(A.max(), P.max()) * 1.05
ax.plot([0, mx], [0, mx], color=GRAY, lw=1, ls="--", label="同じ値の線")
ax.scatter(A, B, s=18, color=BLUE, label=f"巻き尺と巻き尺（相関 {day_stats['tape_tape']['r']:.6f}）")
ax.scatter(A, P, s=18, color=ORANGE, label=f"巻き尺と歩幅（相関 {day_stats['tape_pace']['r']:.6f}）")
ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.set_xlabel("1人目（巻き尺）の面積（㎡）"); ax.set_ylabel("2人目の面積（㎡）")
ax.set_title("相関はどちらも1に近い", fontsize=11)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax = axes[1]
for key, col, c in [("tape_tape", BLUE, B), ("tape_pace", ORANGE, P)]:
    s = day_stats[key]
    ax.scatter((A + c) / 2, c - A, s=18, color=col)
    ax.axhline(s["diff_mean"], color=col, lw=1.2)
    ax.axhline(s["lo"], color=col, lw=0.8, ls=":"); ax.axhline(s["hi"], color=col, lw=0.8, ls=":")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel("2人の面積の平均（㎡）"); ax.set_ylabel("2人目−1人目（㎡）")
ax.set_title(f"差の平均：巻き尺 {day_stats['tape_tape']['diff_mean']:+.4f}㎡、歩幅 {day_stats['tape_pace']['diff_mean']:+.4f}㎡", fontsize=11)
fig.suptitle("区画群Aの40区画（1日目）：相関は同じように高いが、差の平均と幅は大きく違う", fontsize=13)
save(fig, "a1636_day1.png", SRC)

# 図2：区画の大きさをそろえたときの相関と幅（2,000回）
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
lab = ["巻き尺と巻き尺", "巻き尺と歩幅\n（思い込み0.75m）", "巻き尺と歩幅\n（本当の0.70m）"]
x = np.arange(3)
for ax, col_name, ttl in [(axes[0], "r_median", "相関（2,000回の中央値）"), (axes[1], "half", "差のおよそ95%が入る幅の半分（㎡）")]:
    for j, (dfc, color, nm) in enumerate([(base, BLUE, "3m×3m〜6m×4m"), (narrow, ORANGE, "全部3m×3m")]):
        dd = dfc.set_index("pair").loc[[k for k, _, _ in PAIRS]]
        v = dd["r_median"].values if col_name == "r_median" else dd["half_width"].values
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.38, color=color, label=nm)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.38, vi, f"{vi:.6f}" if col_name == "r_median" else f"{vi:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_title(ttl, fontsize=11)
axes[0].set_ylim(0, 1.1); axes[0].legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.14), ncol=2)
fig.suptitle("区画の大きさをそろえると相関は大きく下がるが、差の幅は区画が小さくなった分だけ狭くなる", fontsize=12.5)
save(fig, "a1636_range.png", SRC, y=-0.1)

# 図3：確かめ（巻き尺と巻き尺）
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
rt = rob[rob.pair == "tape_tape"]
cols = {0.5: LIGHT, 1.0: BLUE, 2.0: INK}
rn = [r for r, _, _ in RANGES]
for j, bsd in enumerate([0.5, 1.0, 2.0]):
    sub = rt[rt.build_sd_cm == bsd].set_index("range").loc[rn]
    axes[0].bar(np.arange(4) + (j - 1) * 0.27, sub["r_median"], width=0.27, color=cols[bsd], label=f"作るときのずれ {bsd:g}cm")
    axes[1].bar(np.arange(4) + (j - 1) * 0.27, sub["half_width"], width=0.27, color=cols[bsd])
for ax in axes:
    ax.set_xticks(np.arange(4)); ax.set_xticklabels([r.replace("〜", "〜\n") for r in rn], fontsize=8)
axes[0].set_ylim(0, 1.05); axes[0].set_title("巻き尺どうしの相関（中央値）", fontsize=11)
axes[1].set_title("差のおよそ95%が入る幅の半分（㎡）", fontsize=11)
axes[0].legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
fig.suptitle("確かめ：区画の大きさの幅 × 作るときのずれ（巻き尺と巻き尺、各500回）", fontsize=13)
save(fig, "a1636_robust.png", SRC, y=-0.17)

print(cases.to_string()); print(rob.to_string()); print(json.dumps(day_stats, ensure_ascii=False))
print("sec", round(time.time() - T0, 1))
