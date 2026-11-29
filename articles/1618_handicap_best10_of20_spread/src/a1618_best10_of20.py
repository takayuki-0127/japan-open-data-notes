"""A1618 直近20回のうちよい10回の平均でハンデを決めると、ばらつきの大きい人ほど平均が高く出てハンデが小さくなり、
1対1の勝つ割合は何%まで下がるのか。
企画69の共通の場（架空の大会、参加者50人、番号1〜50だけ）。seed 1618"""
import time, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1618
N = 50
MU_LO, MU_HI = 100, 180
SD_LO, SD_HI = 10.0, 30.0
N_REC = 20                 # 記録の回数（共通の場）
K_BEST = 10                # よい回の数
N_REP = 200                # 記録を作り直す回数
ROB_K = [5, 10, 15, 20]
ROB_SD = [(10.0, 30.0), (15.0, 25.0)]
ROB_REP = 100
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と、1回の点の分布からの計算・乱数、seed 1618）"


def norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def pmf_sym(mu, sd):
    lo, hi = int(math.floor(mu - 8 * sd)), int(math.ceil(mu + 8 * sd))
    k = np.arange(lo, hi + 1)
    p = norm_cdf((k + 0.5 - mu) / sd) - norm_cdf((k - 0.5 - mu) / sd)
    return lo, p / p.sum()


def top_mean_const(n, k):
    """左右対称の山の形（平均0・ばらつき1）から n 回とったとき、よい k 回の平均の見込み（式）"""
    x = np.linspace(-9, 9, 180001)
    F = norm_cdf(x)
    phi = np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
    tot = 0.0
    for r in range(n - k + 1, n + 1):
        c = math.exp(math.lgamma(n + 1) - math.lgamma(r) - math.lgamma(n - r + 1))
        f = c * F ** (r - 1) * (1 - F) ** (n - r) * phi
        tot += np.trapezoid(x * f, x)
    return tot / k


def make_field(rng, sd_lo=SD_LO, sd_hi=SD_HI):
    mu = rng.integers(MU_LO, MU_HI + 1, N)
    sd = np.round(rng.uniform(sd_lo, sd_hi, N), 1)
    return mu, sd


def pair_tables(mu, sd):
    """組 (i, j) ごとに、D = i の点 − j の点 の累積の表"""
    pm = [pmf_sym(mu[i], sd[i]) for i in range(N)]
    ii, jj = np.triu_indices(N, 1)
    tabs = []
    for i, j in zip(ii, jj):
        lo_i, p_i = pm[i]; lo_j, p_j = pm[j]
        pd_ = np.convolve(p_i, p_j[::-1])
        lo_d = lo_i - (lo_j + len(p_j) - 1)
        tabs.append((lo_d, pd_, np.cumsum(pd_)))
    return ii, jj, tabs


def win_i(tab, g):
    """i にハンデ g（負なら j に −g）を足したときの i の勝つ割合。同点は半分の勝ち"""
    lo_d, p, c = tab
    t = -np.asarray(g, float)            # i が勝つのは D > t
    ti = np.round(t).astype(int)
    is_int = np.abs(t - ti) < 1e-6
    fl = np.where(is_int, ti, np.floor(t).astype(int))
    idx = fl - lo_d
    F = np.where(idx < 0, 0.0, np.where(idx >= len(c), 1.0, c[np.clip(idx, 0, len(c) - 1)]))
    P = np.where(is_int & (idx >= 0) & (idx < len(p)), p[np.clip(idx, 0, len(p) - 1)], 0.0)
    return 1 - F + 0.5 * P


def records(rng, mu, sd, n_rec=N_REC):
    return np.round(mu[:, None] + sd[:, None] * rng.normal(0, 1, (len(mu), n_rec)))


def run(rng, mu, sd, ii, jj, tabs, n_rep, k_best, n_rec=N_REC, keep_first=False):
    """記録を n_rep 回作り直し、20回の平均（基本）とよい k 回の平均で決めたハンデでの勝つ割合"""
    mA = np.zeros((N, n_rep)); mB = np.zeros((N, n_rep))
    first = None
    for r in range(n_rep):
        rec = records(rng, mu, sd, n_rec)
        mA[:, r] = np.round(rec.mean(1), 4)
        mB[:, r] = np.round(np.sort(rec, 1)[:, ::-1][:, :k_best].mean(1), 4)
        if r == 0 and keep_first:
            first = (rec, mA[:, 0].copy(), mB[:, 0].copy())
    infl = mB - mu[:, None]; inflA = mA - mu[:, None]
    gA = mA[jj] - mA[ii]; gB = mB[jj] - mB[ii]
    wA = np.zeros((len(ii), n_rep)); wB = np.zeros((len(ii), n_rep))
    for q in range(len(ii)):
        wA[q] = win_i(tabs[q], gA[q]); wB[q] = win_i(tabs[q], gB[q])
    return wA, wB, infl, inflA, first


C10 = top_mean_const(N_REC, K_BEST)

rng = np.random.default_rng(SEED)
mu, sd = make_field(rng)
ii, jj, tabs = pair_tables(mu, sd)
wA, wB, infl, inflA, first = run(rng, mu, sd, ii, jj, tabs, N_REP, K_BEST, keep_first=True)

# ばらつきの大きい方から見た勝つ割合（同じばらつきの組は除く）
wide_is_i = sd[ii] > sd[jj]
same_sd = sd[ii] == sd[jj]
def wide_view(w):
    return np.where(wide_is_i[:, None], w, 1 - w)
WA = wide_view(wA)[~same_sd]; WB = wide_view(wB)[~same_sd]
gap = np.abs(sd[ii] - sd[jj])[~same_sd]
sdw = np.maximum(sd[ii], sd[jj])[~same_sd]; sdn = np.minimum(sd[ii], sd[jj])[~same_sd]
pA = WA.mean(1) * 100; pB = WB.mean(1) * 100      # 組ごとの、記録を作り直した平均
formula_B = norm_cdf(-C10 * gap / np.sqrt(sdw ** 2 + sdn ** 2)) * 100   # 式の見込み（記録の振れと整数を除く）

pairs = pd.DataFrame(dict(wide=np.where(wide_is_i, ii + 1, jj + 1)[~same_sd],
                          narrow=np.where(wide_is_i, jj + 1, ii + 1)[~same_sd],
                          wide_sd=sdw, narrow_sd=sdn, sd_gap=np.round(gap, 1),
                          mean_gap=np.abs(mu[ii] - mu[jj])[~same_sd],
                          wide_win_pct_mean20=np.round(pA, 4), wide_win_pct_best10=np.round(pB, 4),
                          wide_win_pct_best10_formula=np.round(formula_B, 4),
                          best10_off5_share_pct=np.round((np.abs(WB - 0.5) > 0.05).mean(1) * 100, 4),
                          mean20_off5_share_pct=np.round((np.abs(WA - 0.5) > 0.05).mean(1) * 100, 4)))
pairs.to_csv(RES / "pairs.csv", index=False)

bins = [(0, 5), (5, 10), (10, 15), (15, 20.01)]
by_gap = []
for a, b in bins:
    m = (gap > a - 1e-9) & (gap < b) if a > 0 else (gap < b)
    by_gap.append(dict(sd_gap_from=a, sd_gap_to=min(b, 20), pairs=int(m.sum()),
                       wide_win_mean20_pct=round(float(pA[m].mean()), 4),
                       wide_win_best10_pct=round(float(pB[m].mean()), 4),
                       wide_win_best10_formula_pct=round(float(formula_B[m].mean()), 4)))
by_gap = pd.DataFrame(by_gap)
by_gap.to_csv(RES / "by_sd_gap.csv", index=False)

# 人ごと：よい10回の平均の上ずれ
per = pd.DataFrame(dict(id=np.arange(1, N + 1), mean_set=mu, sd_set=sd,
                        rec_mean20_first=first[1], best10_mean_first=first[2],
                        best10_minus_true_avg=np.round(infl.mean(1), 4),
                        best10_minus_true_formula=np.round(C10 * sd, 4),
                        mean20_minus_true_avg=np.round(inflA.mean(1), 4)))
per.to_csv(DATA / "players.csv", index=False)
rec0 = pd.DataFrame(first[0].astype(int), columns=[f"r{k+1:02d}" for k in range(N_REC)])
rec0.insert(0, "id", np.arange(1, N + 1))
rec0.to_csv(DATA / "records_first.csv", index=False)
slope = float(np.polyfit(sd, infl.mean(1), 1)[0])

# 確かめ：よい k 回 × ばらつきの幅
rob = []
for (slo, shi) in ROB_SD:
    r2 = np.random.default_rng([SEED, int(slo), int(shi)])
    mu2, sd2 = make_field(r2, slo, shi)
    i2, j2, t2 = pair_tables(mu2, sd2)
    wi2 = sd2[i2] > sd2[j2]; ok = sd2[i2] != sd2[j2]
    for k in ROB_K:
        r3 = np.random.default_rng([SEED, int(slo), int(shi), k])
        a2, b2, inf2, _, _ = run(r3, mu2, sd2, i2, j2, t2, ROB_REP, k)
        W = np.where(wi2[:, None], b2, 1 - b2)[ok]
        WAa = np.where(wi2[:, None], a2, 1 - a2)[ok]
        pbk = W.mean(1) * 100
        g2 = np.abs(sd2[i2] - sd2[j2])[ok]
        rob.append(dict(sd_lo=slo, sd_hi=shi, k_best=k, n_rec=N_REC, reps=ROB_REP,
                        const=round(top_mean_const(N_REC, k), 4) + 0.0,
                        wide_win_mean_pct=round(float(pbk.mean()), 4),
                        wide_win_min_pct=round(float(pbk.min()), 4),
                        wide_win_mean20_pct=round(float(WAa.mean() * 100), 4),
                        off5_share_pct=round(float((np.abs(W - 0.5) > 0.05).mean() * 100), 4),
                        sd_gap_max=round(float(g2.max()), 1)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

imin = int(np.argmin(pB))
main = dict(
    p_below0_max_pct=round(float(100 * norm_cdf((-0.5 - mu) / sd).max()), 6),
    setting=dict(n=N, n_rec=N_REC, k_best=K_BEST, reps=N_REP, pairs_all=int(len(ii)), pairs_used=int((~same_sd).sum()),
                 pairs_same_sd=int(same_sd.sum())),
    inflation=dict(const_formula=round(C10, 4), slope_on_sd=round(slope, 4),
                   best10_minus_true_at_sd_min=round(float(C10 * sd.min()), 4),
                   best10_minus_true_at_sd_max=round(float(C10 * sd.max()), 4),
                   sd_min=float(sd.min()), sd_max=float(sd.max()),
                   max_abs_formula_diff=round(float(np.abs(infl.mean(1) - C10 * sd).max()), 4),
                   mean20_minus_true_abs_mean=round(float(np.abs(inflA.mean(1)).mean()), 4)),
    mean20=dict(wide_win_mean_pct=round(float(pA.mean()), 4), wide_win_min_pct=round(float(pA.min()), 4),
                wide_win_max_pct=round(float(pA.max()), 4),
                off5_share_pct=round(float((np.abs(WA - 0.5) > 0.05).mean() * 100), 4)),
    best10=dict(wide_win_mean_pct=round(float(pB.mean()), 4), wide_win_min_pct=round(float(pB.min()), 4),
                wide_win_max_pct=round(float(pB.max()), 4),
                min_pair_wide_sd=float(sdw[imin]), min_pair_narrow_sd=float(sdn[imin]),
                min_pair_formula_pct=round(float(formula_B[imin]), 4),
                below45_share_pct=round(float((pB < 45).mean() * 100), 4),
                below40_share_pct=round(float((pB < 40).mean() * 100), 4),
                off5_share_pct=round(float((np.abs(WB - 0.5) > 0.05).mean() * 100), 4),
                formula_max_abs_diff=round(float(np.abs(pB - formula_B).max()), 4)),
    robust=dict(wide_win_mean_range_pct=[float(rob.wide_win_mean_pct.min()), float(rob.wide_win_mean_pct.max())],
                wide_win_min_range_pct=[float(rob.wide_win_min_pct.min()), float(rob.wide_win_min_pct.max())]),
)
with open(RES / "a1618_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# 図1：よい10回の平均の上ずれと、ばらつき
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter(sd, infl.mean(1), s=18, color=ORANGE, label=f"よい10回の平均 − 本当の平均（{N_REP}回の平均）")
ax.scatter(sd, inflA.mean(1), s=18, color=BLUE, label="20回の平均 − 本当の平均")
xs = np.linspace(SD_LO, SD_HI, 50)
ax.plot(xs, C10 * xs, color=INK, lw=1, ls="--", label=f"式：{C10:.4f} × ばらつき")
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_ylim(-2, None)
ax.set_xlabel("1回ごとの点のばらつき（標準偏差、点）")
ax.set_ylabel("記録から出した平均 − 本当の平均（点）")
ax.set_title("よい10回の平均は、ばらつきの大きい人ほど高く出る（式どおり）")
ax.legend(frameon=False, loc="upper left", fontsize=9)
save(fig, "a1618_inflation.png", SRC)

# 図2：ばらつきの大きい方の勝つ割合と、ばらつきの差
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter(gap, pA, s=8, color=BLUE, alpha=0.5, label="20回の平均でハンデ（基本）")
ax.scatter(gap, pB, s=8, color=ORANGE, alpha=0.5, label="よい10回の平均でハンデ")
ax.axhline(50, color=GRAY, lw=0.8)
ax.annotate(f"いちばん低い組 {pB[imin]:.2f}%\n（ばらつき {sdw[imin]:.1f}点 対 {sdn[imin]:.1f}点）",
            xy=(gap[imin], pB[imin]), xytext=(gap[imin] - 9, pB[imin] + 1), fontsize=9, color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
ax.set_xlabel("2人のばらつきの差（点）")
ax.set_ylabel("ばらつきの大きい人の勝つ割合（%、本当の値）")
ax.set_title(f"よい10回でハンデを決めると、ばらつきの大きい人が負けやすい（{N_REP}回の平均）")
ax.legend(frameon=False, loc="lower left", fontsize=9)
save(fig, "a1618_win_vs_gap.png", SRC)

# 図3：確かめ
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for (slo, shi), col in zip(ROB_SD, [ORANGE, BLUE]):
    s = rob[(rob.sd_lo == slo) & (rob.sd_hi == shi)]
    lab = f"ばらつき {slo:.0f}〜{shi:.0f}点" + ("（共通の場）" if slo == SD_LO else "")
    ax.plot(s.k_best, s.wide_win_mean_pct, marker="o", color=col, label=lab + "：組の平均")
    ax.plot(s.k_best, s.wide_win_min_pct, marker="s", ls="--", color=col, label=lab + "：いちばん低い組")
    dx, ha = (-0.4, "right") if col == ORANGE else (0.4, "left")
    for xx, yy in zip(s.k_best, s.wide_win_min_pct):
        ax.text(xx + dx, yy - (1.8 if col == ORANGE else -0.6) * (xx == 20), f"{yy:.2f}", fontsize=8, color=col, va="center", ha=ha)
    for xx, yy in zip(s.k_best, s.wide_win_mean_pct):
        ax.text(xx + dx, yy - (1.8 if col == ORANGE else -0.8) * (xx == 20), f"{yy:.2f}", fontsize=8, color=col, va="center", ha=ha)
ax.axhline(50, color=GRAY, lw=0.8)
ax.set_xlim(3, 22.5)
ax.set_xticks(ROB_K); ax.set_xticklabels([f"よい{k}回" + ("\n（20回全部）" if k == 20 else "") for k in ROB_K])
ax.set_xlabel("20回のうち、ハンデに使うよい回の数")
ax.set_ylabel("ばらつきの大きい人の勝つ割合（%）")
ax.set_title(f"よい回の数とばらつきの幅を変えた確かめ（各{ROB_REP}回）")
ax.legend(frameon=False, loc="lower right", fontsize=8)
save(fig, "a1618_robust.png", SRC, y=-0.06)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(by_gap.to_string()); print(rob.to_string())
print("sec", round(time.time() - T0, 1))
