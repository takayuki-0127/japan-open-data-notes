"""A1619 平均の点の差の8割だけをハンデにする決まりにすると、腕の差が20点・60点の組で、
上手な人の勝つ割合はどれだけ5割から離れるのか。
企画69の共通の場（架空の大会、参加者50人、番号1〜50だけ）。seed 1619"""
import time, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1619
N = 50
MU_LO, MU_HI = 100, 180
SD_LO, SD_HI = 10.0, 30.0
N_REC = 20
FRAC = 0.8                 # 差の何割をハンデにするか
GAPS = [20, 60]            # 問いの腕の差
N_REP = 200
ROB_FRAC = [0.6, 0.7, 0.8, 0.9, 1.0]
ROB_SD = [10.0, 20.0, 30.0]
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と、1回の点の分布からの計算・乱数、seed 1619）"


def norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def pmf_sym(mu, sd):
    lo, hi = int(math.floor(mu - 8 * sd)), int(math.ceil(mu + 8 * sd))
    k = np.arange(lo, hi + 1)
    p = norm_cdf((k + 0.5 - mu) / sd) - norm_cdf((k - 0.5 - mu) / sd)
    return lo, p / p.sum()


def diff_table(muH, sdH, muL, sdL):
    """D = 上手な人の点 − もう1人の点 の1点ごとの確率と累積"""
    lo_h, p_h = pmf_sym(muH, sdH); lo_l, p_l = pmf_sym(muL, sdL)
    p = np.convolve(p_h, p_l[::-1])
    lo = lo_h - (lo_l + len(p_l) - 1)
    return lo, p, np.cumsum(p)


def upper_win(tab, h):
    """もう1人に h を足したとき、上手な人の勝つ割合（D > h で勝ち、D = h は半分）"""
    lo, p, c = tab
    h = np.round(np.asarray(h, float), 6)
    hi_ = np.round(h).astype(int)
    is_int = np.abs(h - hi_) < 1e-6
    fl = np.where(is_int, hi_, np.floor(h).astype(int))
    idx = fl - lo
    F = np.where(idx < 0, 0.0, np.where(idx >= len(c), 1.0, c[np.clip(idx, 0, len(c) - 1)]))
    P = np.where(is_int & (idx >= 0) & (idx < len(p)), p[np.clip(idx, 0, len(p) - 1)], 0.0)
    return 1 - F + 0.5 * P


def win_at_gap(d, sdH, sdL, frac=FRAC):
    """腕の差 d の組に、差の frac 割をハンデにしたときの上手な人の勝つ割合（本当の値）"""
    tab = diff_table(140 + d / 2 if d % 2 == 0 else 140 + (d + 1) // 2, sdH,
                     140 - d // 2, sdL)
    return float(upper_win(tab, frac * d))


def formula(d, sdH, sdL, frac=FRAC):
    """整数に丸める前の式：残る差 (1−frac)×d を、2人のばらつきを合わせた幅で割る"""
    return float(norm_cdf((1 - frac) * d / math.sqrt(sdH ** 2 + sdL ** 2)))


# 1) 2人とも1回ごとのばらつき20点の組（中心の例）
center = []
for d in GAPS:
    w = round(100 * win_at_gap(d, 20.0, 20.0), 4)
    center.append(dict(gap=d, sd_upper=20.0, sd_lower=20.0, handicap=round(FRAC * d, 4),
                       remaining_gap=round((1 - FRAC) * d, 4),
                       upper_win_pct=w, dev_from_50_pt=round(w - 50, 4),
                       formula_pct=round(100 * formula(d, 20.0, 20.0), 4)))

# 2) 50人の顔ぶれ（共通の場）
rng = np.random.default_rng(SEED)
mu = rng.integers(MU_LO, MU_HI + 1, N)
sd = np.round(rng.uniform(SD_LO, SD_HI, N), 1)

# 2a) 50人の中の2人のばらつきの組み合わせ（1,225通り）に、差20点・60点を当てた場合
ii, jj = np.triu_indices(N, 1)
combo = []
for i, j in zip(ii, jj):
    row = dict(a=i + 1, b=j + 1, sd_a=sd[i], sd_b=sd[j])
    for d in GAPS:
        # 上手な側をどちらにしても、残る差とばらつきの合わせ方は同じ（左右対称）
        row[f"upper_win_pct_gap{d}"] = round(100 * win_at_gap(d, sd[i], sd[j]), 4)
    combo.append(row)
combo = pd.DataFrame(combo)
combo.to_csv(RES / "sd_combos_gap20_60.csv", index=False)

# 2b) 50人の実際の組（腕の差はいろいろ）：本当の平均の差の8割と、20回の記録の平均の差の8割
upper = np.where(mu[ii] >= mu[jj], ii, jj); lower = np.where(mu[ii] >= mu[jj], jj, ii)
gap = mu[upper] - mu[lower]
use = gap > 0
tabs = [diff_table(mu[u], sd[u], mu[l], sd[l]) for u, l in zip(upper, lower)]
w_true = np.array([float(upper_win(t, FRAC * g)) for t, g in zip(tabs, gap)])
w_full = np.array([float(upper_win(t, 1.0 * g)) for t, g in zip(tabs, gap)])
recm = np.zeros((N, N_REP))
first_rec = None
for r in range(N_REP):
    rec = np.round(mu[:, None] + sd[:, None] * rng.normal(0, 1, (N, N_REC)))
    recm[:, r] = np.round(rec.mean(1), 4)
    if r == 0:
        first_rec = rec.astype(int)
w_rec = np.zeros((len(ii), N_REP))
for q, (u, l) in enumerate(zip(upper, lower)):
    h = FRAC * (recm[u] - recm[l])          # 記録で下になった人に足す（負なら上手な人の側に足す）
    w_rec[q] = upper_win(tabs[q], h)
w_rec_m = w_rec.mean(1)

pairs = pd.DataFrame(dict(upper=upper + 1, lower=lower + 1, gap=gap, sd_upper=sd[upper], sd_lower=sd[lower],
                          upper_win_pct_true80=np.round(100 * w_true, 4),
                          upper_win_pct_true100=np.round(100 * w_full, 4),
                          upper_win_pct_rec80_mean=np.round(100 * w_rec_m, 4),
                          formula80_pct=np.round([100 * formula(g, a, b) for g, a, b in zip(gap, sd[upper], sd[lower])], 4)))
pairs.to_csv(RES / "pairs.csv", index=False)
pu = pairs[use]

bands = [(1, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 81)]
by_gap = []
for a, b in bands:
    m = (pu.gap >= a) & (pu.gap < b)
    by_gap.append(dict(gap_from=a, gap_to=b - 1, pairs=int(m.sum()),
                       upper_win_true80_pct=round(float(pu[m].upper_win_pct_true80.mean()), 4),
                       upper_win_true80_min_pct=round(float(pu[m].upper_win_pct_true80.min()), 4),
                       upper_win_true80_max_pct=round(float(pu[m].upper_win_pct_true80.max()), 4),
                       upper_win_rec80_pct=round(float(pu[m].upper_win_pct_rec80_mean.mean()), 4)))
by_gap = pd.DataFrame(by_gap)
by_gap.to_csv(RES / "by_gap.csv", index=False)

pl = pd.DataFrame(dict(id=np.arange(1, N + 1), mean_set=mu, sd_set=sd, rec_mean20_first=first_rec.mean(1)))
pl.to_csv(DATA / "players.csv", index=False)
r0 = pd.DataFrame(first_rec, columns=[f"r{k+1:02d}" for k in range(N_REC)]); r0.insert(0, "id", np.arange(1, N + 1))
r0.to_csv(DATA / "records_first.csv", index=False)

# 3) 確かめ：何割をハンデにするか × ばらつき（2人とも同じ）× 差20点・60点
rob = []
for fr in ROB_FRAC:
    for s in ROB_SD:
        row = dict(frac=fr, sd_both=s)
        for d in GAPS:
            row[f"upper_win_pct_gap{d}"] = round(100 * win_at_gap(d, s, s, fr), 4)
            row[f"formula_pct_gap{d}"] = round(100 * formula(d, s, s, fr), 4)
        rob.append(row)
# ばらつきの違う2人（10点と30点）
for fr in ROB_FRAC:
    row = dict(frac=fr, sd_both=np.nan, sd_upper=10.0, sd_lower=30.0)
    for d in GAPS:
        row[f"upper_win_pct_gap{d}"] = round(100 * win_at_gap(d, 10.0, 30.0, fr), 4)
        row[f"formula_pct_gap{d}"] = round(100 * formula(d, 10.0, 30.0, fr), 4)
    rob.append(row)
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

g20 = combo.upper_win_pct_gap20; g60 = combo.upper_win_pct_gap60
ex20 = pu[pu.gap == 20]; ex60 = pu[pu.gap == 60]
r8 = rob[(rob.frac == 0.8) & rob.sd_both.notna()]
main = dict(
    p_below0_max_pct=round(float(100 * norm_cdf((-0.5 - mu) / sd).max()), 6),
    setting=dict(n=N, frac=FRAC, n_rec=N_REC, reps=N_REP, pairs=int(len(ii)), pairs_gap_pos=int(use.sum())),
    center_sd20=center,
    sd_combos=dict(gap20_mean_pct=round(float(g20.mean()), 4), gap20_min_pct=round(float(g20.min()), 4),
                   gap20_max_pct=round(float(g20.max()), 4),
                   gap60_mean_pct=round(float(g60.mean()), 4), gap60_min_pct=round(float(g60.min()), 4),
                   gap60_max_pct=round(float(g60.max()), 4), n=int(len(combo))),
    field_exact_gap=dict(gap20_pairs=int(len(ex20)), gap20_true80_mean_pct=round(float(ex20.upper_win_pct_true80.mean()), 4),
                         gap20_rec80_mean_pct=round(float(ex20.upper_win_pct_rec80_mean.mean()), 4),
                         gap60_pairs=int(len(ex60)), gap60_true80_mean_pct=round(float(ex60.upper_win_pct_true80.mean()), 4),
                         gap60_rec80_mean_pct=round(float(ex60.upper_win_pct_rec80_mean.mean()), 4)),
    field_all=dict(true80_mean_pct=round(float(pu.upper_win_pct_true80.mean()), 4),
                   true80_max_pct=round(float(pu.upper_win_pct_true80.max()), 4),
                   true100_max_abs_dev=round(float((pu.upper_win_pct_true100 - 50).abs().max()), 6),
                   rec80_mean_pct=round(float(pu.upper_win_pct_rec80_mean.mean()), 4),
                   rec_minus_true_mean=round(float((pu.upper_win_pct_rec80_mean - pu.upper_win_pct_true80).mean()), 4),
                   formula_max_abs_diff=round(float((pu.upper_win_pct_true80 - pu.formula80_pct).abs().max()), 4),
                   over60_share_pct=round(float((pu.upper_win_pct_true80 > 60).mean() * 100), 4)),
    robust=dict(frac08_gap20_range=[float(r8.upper_win_pct_gap20.min()), float(r8.upper_win_pct_gap20.max())],
                frac08_gap60_range=[float(r8.upper_win_pct_gap60.min()), float(r8.upper_win_pct_gap60.max())]),
)
with open(RES / "a1619_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# 図1：腕の差と上手な人の勝つ割合（8割のハンデ）
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ds = np.arange(0, 81, 5)        # 差の8割が整数になる5点ごと
for s, col in zip(ROB_SD, [ORANGE, BLUE, INK]):
    ys = [100 * win_at_gap(int(d), s, s) for d in ds]
    ax.plot(ds, ys, color=col, lw=1.6, marker=".", label=f"2人ともばらつき {s:.0f}点")
for d in GAPS:
    for s, col in zip(ROB_SD, [ORANGE, BLUE, INK]):
        v = float(r8[r8.sd_both == s][f"upper_win_pct_gap{d}"].iloc[0])
        ax.scatter([d], [v], color=col, s=22, zorder=3)
        ax.text(d + 1.2, v, f"{v:.2f}%", fontsize=8.5, color=col, va="center")
ax.axhline(50, color=GRAY, lw=0.8)
for d in GAPS:
    ax.axvline(d, color=GRAY, lw=0.6, ls=":")
ax.set_xlabel("2人の本当の平均の点の差（点、5点ごと）")
ax.set_ylabel("上手な人の勝つ割合（%、本当の値）")
ax.set_title("差の8割をハンデにすると、差が大きい組ほど上手な人が勝つ")
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "a1619_gap_curve.png", SRC)

# 図2：50人の中のばらつきの組み合わせ1,225通りでの、差20点・60点の勝つ割合
fig, ax = plt.subplots(figsize=(7.2, 4.2))
bins_ = np.arange(50, 90.5, 1)
ax.hist(g20, bins=bins_, color=LIGHT, edgecolor="white", label=f"差20点（{g20.min():.2f}〜{g20.max():.2f}%）")
ax.hist(g60, bins=bins_, color=ORANGE, alpha=0.8, edgecolor="white", label=f"差60点（{g60.min():.2f}〜{g60.max():.2f}%）")
ax.axvline(50, color=GRAY, lw=0.8)
ax.set_xlabel("上手な人の勝つ割合（%、本当の値）")
ax.set_ylabel("ばらつきの組み合わせの数")
ax.set_title("同じ差でも、2人のばらつき次第で勝つ割合が動く（50人の中の1,225通り）")
ax.legend(frameon=False, loc="upper right", fontsize=9)
save(fig, "a1619_sd_combos.png", SRC)

# 図3：確かめ（差の何割をハンデにするか）
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
for ax, d in zip(axes, GAPS):
    for s, col in zip(ROB_SD, [ORANGE, BLUE, INK]):
        t = rob[rob.sd_both == s]
        ax.plot(t.frac, t[f"upper_win_pct_gap{d}"], marker="o", color=col, label=f"2人ともばらつき {s:.0f}点")
    t = rob[rob.sd_both.isna()]
    ax.plot(t.frac, t[f"upper_win_pct_gap{d}"], marker="s", ls="--", color=GREEN, label="ばらつき 10点と30点")
    for s, col in zip(ROB_SD, [ORANGE, BLUE, INK]):
        v = float(rob[(rob.sd_both == s) & (rob.frac == 0.8)][f"upper_win_pct_gap{d}"].iloc[0])
        ax.text(0.81, v + (-0.8 if s == 30.0 else 0.4), f"{v:.2f}", fontsize=8, color=col, va="top" if s == 30.0 else "bottom")
    ax.axhline(50, color=GRAY, lw=0.8)
    ax.set_xticks(ROB_FRAC); ax.set_xticklabels([f"{int(f*100)}%" for f in ROB_FRAC])
    ax.set_xlabel("平均の点の差のうち、ハンデにする割合")
    ax.set_title(f"腕の差 {d}点の組")
axes[0].set_ylabel("上手な人の勝つ割合（%、本当の値）")
axes[1].legend(frameon=False, loc="upper right", fontsize=8.5)
fig.suptitle("ハンデにする割合とばらつきを変えた確かめ", y=1.02)
save(fig, "a1619_robust.png", SRC)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(by_gap.to_string()); print(rob.to_string())
print("sec", round(time.time() - T0, 1))
