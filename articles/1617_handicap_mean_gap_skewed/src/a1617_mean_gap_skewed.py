"""A1617 本当の平均の点の差をそのままハンデにすると、1対1の勝つ割合は5割にそろうのか。
1回の点の分布が右に長い（たまに大きく取る）人は、どれだけ勝ちにくくなるのか。
企画69の共通の場（架空の大会、参加者50人、番号1〜50だけ）。seed 1617"""
import time, json, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1617
N = 50
MU_LO, MU_HI = 100, 180          # 1回の点の平均（整数）
SD_LO, SD_HI = 10.0, 30.0        # 1回ごとの点のばらつき（標準偏差）
N_SKEW = 10                      # 右に長い分布の人の数（基本）
SKEW = 1.0                       # 右に長い分布のゆがみの度合い（基本）
GAMES = 10                       # 1シーズンで1組が対戦する回数（乱数の確かめ）
N_SEASON = 100
ROB_SKEW = [0.5, 1.0, 1.5, 2.0]
ROB_NSKEW = [5, 10, 25]
ROB_DRAW = 20
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と、1回の点の分布からの計算・乱数、seed 1617）"


def norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def pmf_sym(mu, sd):
    """左右対称の山の形の点を整数に四捨五入したときの1点ごとの確率"""
    lo, hi = int(math.floor(mu - 8 * sd)), int(math.ceil(mu + 8 * sd))
    k = np.arange(lo, hi + 1)
    p = norm_cdf((k + 0.5 - mu) / sd) - norm_cdf((k - 0.5 - mu) / sd)
    return lo, p / p.sum()


_SHAPE_CACHE = {}


def shape_cdf(a):
    """右に長い形（形の値 a、ゆがみ 2/√a）の累積の表。細かい刻みで密度を足し上げる"""
    if a in _SHAPE_CACHE:
        return _SHAPE_CACHE[a]
    top = a + 60 * math.sqrt(a)
    g = np.linspace(0, top, 600001)
    lg = (a - 1) * np.log(np.maximum(g, 1e-300)) - g - math.lgamma(a)
    dens = np.exp(lg)
    dens[0] = 0.0 if a > 1 else (1.0 if a == 1 else dens[1])
    c = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2 * np.diff(g))])
    c = c / c[-1]
    _SHAPE_CACHE[a] = (g, c)
    return g, c


def pmf_skew(mu, sd, skew):
    """平均 mu・標準偏差 sd・ゆがみ skew の右に長い形の点を整数に四捨五入したときの確率。
    四捨五入で平均が少し動く分は、形を少しずらして平均を mu にそろえる"""
    shift = 0.0
    for _ in range(3):
        lo, p = _pmf_skew_raw(mu + shift, sd, skew)
        m = float(((lo + np.arange(len(p))) * p).sum())
        shift += mu - m
    return lo, p


def _pmf_skew_raw(mu, sd, skew):
    a = 4.0 / skew ** 2
    g, c = shape_cdf(a)
    lo = int(math.floor(mu - sd * math.sqrt(a))) - 1
    hi = int(math.ceil(mu + 40 * sd))
    k = np.arange(lo, hi + 1)
    gu = a + (k + 0.5 - mu) * math.sqrt(a) / sd
    gl = a + (k - 0.5 - mu) * math.sqrt(a) / sd
    p = np.interp(gu, g, c, left=0, right=1) - np.interp(gl, g, c, left=0, right=1)
    p = np.maximum(p, 0)
    keep = np.nonzero(p > 1e-15)[0]
    p = p[keep[0]:keep[-1] + 1]
    return lo + keep[0], p / p.sum()


def pmf_stats(lo, p, mu=None, sd=None, skew=None):
    """1点ごとの確率からの平均・標準偏差と、置いた形（四捨五入の前）の真ん中の値"""
    k = lo + np.arange(len(p))
    m = float((k * p).sum())
    s = float(math.sqrt(((k - m) ** 2 * p).sum()))
    if skew is None:
        med = float(mu)
    else:
        a = 4.0 / skew ** 2
        g, c = shape_cdf(a)
        gmed = float(np.interp(0.5, c, g))
        med = float(mu + sd * (gmed - a) / math.sqrt(a))
    return m, s, med


def win_prob(lowL, pL, lowH, pH, h):
    """P(L の点 + h > H の点) + 0.5 × P(同点)。同点は半分の勝ちと数える"""
    xL = lowL + np.arange(len(pL))
    cH = np.cumsum(pH)

    def F(m):  # P(H ≤ m)
        i = m - lowH
        out = np.where(i < 0, 0.0, cH[np.clip(i, 0, len(cH) - 1)])
        return np.where(i >= len(cH), 1.0, out)

    def P(m):
        i = m - lowH
        ok = (i >= 0) & (i < len(pH))
        return np.where(ok, pH[np.clip(i, 0, len(pH) - 1)], 0.0)

    if abs(h - round(h)) < 1e-9:
        t = xL + int(round(h))
        return float((pL * (F(t - 1) + 0.5 * P(t))).sum())
    t = np.floor(xL + h).astype(int)
    return float((pL * F(t)).sum())


def make_field(rng, n_skew=N_SKEW, skew=SKEW):
    mu = rng.integers(MU_LO, MU_HI + 1, N)
    sd = np.round(rng.uniform(SD_LO, SD_HI, N), 1)
    sk = np.zeros(N, bool)
    sk[rng.choice(N, n_skew, replace=False)] = True
    pm = []
    for i in range(N):
        pm.append(pmf_skew(mu[i], sd[i], skew) if sk[i] else pmf_sym(mu[i], sd[i]))
    st = [pmf_stats(*pm[i], mu[i], sd[i], skew if sk[i] else None) for i in range(N)]
    return mu, sd, sk, pm, st


def all_pairs(mu, sd, sk, pm, st, only_skew=False):
    """全部の組で、本当の平均の差をハンデにしたときの勝つ割合"""
    rows = []
    for i in range(N):
        for j in range(i + 1, N):
            if only_skew and not (sk[i] or sk[j]):
                continue
            if mu[i] >= mu[j]:
                H, L = i, j
            else:
                H, L = j, i
            h = float(mu[H] - mu[L])          # 本当の平均の差（置いた平均は整数）
            pLwin = win_prob(pm[L][0], pm[L][1], pm[H][0], pm[H][1], h)
            rows.append((H, L, h, pLwin))
    return rows


rng = np.random.default_rng(SEED)
mu, sd, sk, pm, st = make_field(rng)
rows = all_pairs(mu, sd, sk, pm, st)

pairs = []
for H, L, h, pL in rows:
    kind = ("対称どうし" if not sk[H] and not sk[L] else
            "右に長いどうし" if sk[H] and sk[L] else "右に長い人と対称の人")
    # 右に長い人から見た勝つ割合（1人だけ右に長い組）
    if sk[H] and not sk[L]:
        p_skew, sd_ratio = 1 - pL, sd[H] / sd[L]
    elif sk[L] and not sk[H]:
        p_skew, sd_ratio = pL, sd[L] / sd[H]
    else:
        p_skew, sd_ratio = np.nan, np.nan
    pairs.append(dict(upper=H + 1, lower=L + 1, kind=kind, handicap=round(h, 4),
                      upper_mean=mu[H], lower_mean=mu[L], upper_sd=sd[H], lower_sd=sd[L],
                      upper_skewed=int(sk[H]), lower_skewed=int(sk[L]),
                      upper_win_pct=round(100 * (1 - pL), 4), lower_win_pct=round(100 * pL, 4),
                      skewed_win_pct=round(100 * p_skew, 4) if p_skew == p_skew else np.nan,
                      skewed_sd_ratio=round(sd_ratio, 4) if sd_ratio == sd_ratio else np.nan))
pairs = pd.DataFrame(pairs)
pairs.to_csv(RES / "pairs.csv", index=False)

sym = pairs[pairs.kind == "対称どうし"]
mix = pairs[pairs.kind == "右に長い人と対称の人"]
ss = pairs[pairs.kind == "右に長いどうし"]
# 右に長いどうしの組：ばらつきの大きい方から見た勝つ割合
ss_w = np.where(ss.upper_sd >= ss.lower_sd, ss.upper_win_pct, ss.lower_win_pct)
sym_dev = float((sym.upper_win_pct - 50).abs().max())

# 人ごと：49人と1回ずつ当たったときの勝つ割合の平均（本当の値）
per = []
for i in range(N):
    ps = []
    for r in pairs.itertuples():
        if r.upper == i + 1:
            ps.append(r.upper_win_pct)
        elif r.lower == i + 1:
            ps.append(r.lower_win_pct)
    m_, s_, med_ = st[i]
    per.append(dict(id=i + 1, mean_set=int(mu[i]), sd_set=sd[i], skewed=int(sk[i]),
                    mean_pmf=round(m_, 4), sd_pmf=round(s_, 4), median=round(med_, 4), mean_minus_median=round(m_ - med_, 4),
                    win_pct_vs49=round(float(np.mean(ps)), 4)))
per = pd.DataFrame(per)
per.to_csv(DATA / "players.csv", index=False)

# 乱数の確かめ：1組10回ずつのシーズンを100回
rngs = np.random.default_rng(SEED + 1)
a = 4.0 / SKEW ** 2
ii, jj = np.triu_indices(N, 1)
wins = np.zeros(N); games = np.zeros(N)
season_first = None
hmat = np.zeros((N, N))
for r in rows:
    H, L, h, _ = r
    hmat[L, H] = h; hmat[H, L] = -h
for s in range(N_SEASON):
    G = len(ii) * GAMES
    def draw(idx):
        out = np.empty(len(idx))
        z = rngs.normal(0, 1, len(idx))
        gs = (rngs.gamma(a, 1.0, len(idx)) - a) / math.sqrt(a)
        out = np.where(sk[idx], mu[idx] + sd[idx] * gs, mu[idx] + sd[idx] * z)
        return np.round(out)
    I = np.repeat(ii, GAMES); J = np.repeat(jj, GAMES)
    xi, xj = draw(I), draw(J)
    hi_ = hmat[I, J]                      # i に足すハンデ（i が下なら正、上なら負）
    di = xi + hi_ - xj
    wi = np.where(di > 0, 1.0, np.where(di == 0, 0.5, 0.0))
    np.add.at(wins, I, wi); np.add.at(wins, J, 1 - wi)
    np.add.at(games, I, 1); np.add.at(games, J, 1)
    if s == 0:
        season_first = pd.DataFrame(dict(game=np.arange(G) + 1, a=I + 1, b=J + 1, a_score=xi.astype(int),
                                         b_score=xj.astype(int), a_handicap=np.round(hi_, 4),
                                         a_win=wi))
season_first.to_csv(DATA / "season_first.csv", index=False)
sim_win = wins / games * 100
per_sim = per.assign(win_pct_sim=np.round(sim_win, 4))

# 確かめ：ゆがみの度合い×右に長い人の数（各20通りの50人）
rob = []
for skew in ROB_SKEW:
    for nsk in ROB_NSKEW:
        mixp, ssp, permean, minp, mm = [], [], [], [], []
        for d in range(ROB_DRAW):
            r2 = np.random.default_rng([SEED, int(skew * 10), nsk, d])
            mu2, sd2, sk2, pm2, st2 = make_field(r2, nsk, skew)
            rr = all_pairs(mu2, sd2, sk2, pm2, st2, only_skew=True)
            vals = {i: [] for i in range(N)}
            for H, L, h, pL in rr:
                if sk2[H] != sk2[L]:
                    mixp.append(100 * (pL if sk2[L] else 1 - pL))
                else:
                    ssp.append(100 * ((1 - pL) if sd2[H] >= sd2[L] else pL))
                vals[H].append(100 * (1 - pL)); vals[L].append(100 * pL)
            for i in range(N):
                if sk2[i]:
                    # 対称の人どうしは5割（式どおり）なので、右に長い人の49人との平均を出す
                    permean.append(np.mean(vals[i]))
                    mm.append(st2[i][0] - st2[i][2])
        rob.append(dict(skew_level=skew, n_skewed=nsk, draws=ROB_DRAW,
                        mix_win_mean_pct=round(float(np.mean(mixp)), 4),
                        mix_win_min_pct=round(float(np.min(mixp)), 4),
                        mix_win_max_pct=round(float(np.max(mixp)), 4),
                        skewed_person_vs49_mean_pct=round(float(np.mean(permean)), 4),
                        skewed_person_vs49_min_pct=round(float(np.min(permean)), 4),
                        skew_skew_wider_win_mean_pct=round(float(np.mean(ssp)), 4) if ssp else np.nan,
                        mean_minus_median_mean=round(float(np.mean(mm)), 4)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

skp = per[per.skewed == 1]
syp = per[per.skewed == 0]
imin = mix.skewed_win_pct.idxmin()
main = dict(
    setting=dict(median_below_mean_per_sd=round(float((4.0 / SKEW ** 2 - np.interp(0.5, shape_cdf(4.0 / SKEW ** 2)[1], shape_cdf(4.0 / SKEW ** 2)[0])) / math.sqrt(4.0 / SKEW ** 2)), 4),
                 n=N, n_skewed=N_SKEW, skew=SKEW, mean_range=[MU_LO, MU_HI], sd_range=[SD_LO, SD_HI],
                 pairs=int(len(pairs)), games_per_pair_sim=GAMES, seasons_sim=N_SEASON),
    p_below0_max_pct=round(float(max(100 * x[1][: max(0, -x[0])].sum() for x in pm)), 6),
    pair_counts=dict(sym_sym=int(len(sym)), skew_sym=int(len(mix)), skew_skew=int(len(ss))),
    sym_sym=dict(max_abs_dev_from_50_pct=sym_dev),
    skew_sym=dict(skewed_win_mean_pct=round(float(mix.skewed_win_pct.mean()), 4),
                  skewed_win_min_pct=round(float(mix.skewed_win_pct.min()), 4),
                  skewed_win_max_pct=round(float(mix.skewed_win_pct.max()), 4),
                  min_pair_skewed_sd=float(mix.loc[imin, "upper_sd"] if mix.loc[imin, "upper_skewed"] else mix.loc[imin, "lower_sd"]),
                  min_pair_other_sd=float(mix.loc[imin, "lower_sd"] if mix.loc[imin, "upper_skewed"] else mix.loc[imin, "upper_sd"]),
                  share_below_50_pct=round(float((mix.skewed_win_pct < 50).mean() * 100), 4),
                  ratio_ge_1p5_mean_pct=round(float(mix[mix.skewed_sd_ratio >= 1.5].skewed_win_pct.mean()), 4),
                  ratio_ge_1p5_n=int((mix.skewed_sd_ratio >= 1.5).sum()),
                  ratio_le_0p67_mean_pct=round(float(mix[mix.skewed_sd_ratio <= 1 / 1.5].skewed_win_pct.mean()), 4),
                  ratio_le_0p67_n=int((mix.skewed_sd_ratio <= 1 / 1.5).sum())),
    skew_skew=dict(wider_win_mean_pct=round(float(ss_w.mean()), 4),
                   wider_win_min_pct=round(float(ss_w.min()), 4),
                   wider_win_max_pct=round(float(ss_w.max()), 4)),
    per_person=dict(skewed_vs49_mean_pct=round(float(skp.win_pct_vs49.mean()), 4),
                    skewed_vs49_min_pct=round(float(skp.win_pct_vs49.min()), 4),
                    skewed_vs49_max_pct=round(float(skp.win_pct_vs49.max()), 4),
                    sym_vs49_mean_pct=round(float(syp.win_pct_vs49.mean()), 4),
                    sym_vs49_min_pct=round(float(syp.win_pct_vs49.min()), 4),
                    sym_vs49_max_pct=round(float(syp.win_pct_vs49.max()), 4),
                    skewed_mean_minus_median_mean=round(float(skp.mean_minus_median.mean()), 4),
                    skewed_mean_minus_median_min=round(float(skp.mean_minus_median.min()), 4),
                    skewed_mean_minus_median_max=round(float(skp.mean_minus_median.max()), 4),
                    skewed_sd_min=float(skp.sd_set.min()), skewed_sd_max=float(skp.sd_set.max())),
    sim_check=dict(skewed_vs49_mean_pct=round(float(per_sim[per_sim.skewed == 1].win_pct_sim.mean()), 4),
                   sym_vs49_mean_pct=round(float(per_sim[per_sim.skewed == 0].win_pct_sim.mean()), 4),
                   max_abs_diff_person_pct=round(float((per_sim.win_pct_sim - per_sim.win_pct_vs49).abs().max()), 4),
                   games_per_person=int(games[0])),
    robust=dict(mix_win_mean_range_pct=[float(rob.mix_win_mean_pct.min()), float(rob.mix_win_mean_pct.max())],
                mix_win_min_range_pct=[float(rob.mix_win_min_pct.min()), float(rob.mix_win_min_pct.max())],
                skewed_person_mean_range_pct=[float(rob.skewed_person_vs49_mean_pct.min()), float(rob.skewed_person_vs49_mean_pct.max())]),
)
with open(RES / "a1617_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# 図1：右に長い人と対称の人の1点ごとの確率（同じ平均・同じばらつき）
fig, ax = plt.subplots(figsize=(7.2, 4.2))
lo1, p1 = pmf_skew(140, 20.0, SKEW)
lo2, p2 = pmf_sym(140, 20.0)
k1 = lo1 + np.arange(len(p1)); k2 = lo2 + np.arange(len(p2))
m1, s1, md1 = pmf_stats(lo1, p1, 140, 20.0, SKEW)
ax.plot(k2, p2 * 100, color=BLUE, lw=1.6, label="左右対称の人（平均140点・ばらつき20点）")
ax.plot(k1, p1 * 100, color=ORANGE, lw=1.6, label="右に長い人（平均140点・ばらつき20点・ゆがみ1.0）")
ax.axvline(m1, color=INK, lw=1, ls="--")
ax.axvline(md1, color=ORANGE, lw=1, ls=":")
ax.text(m1 + 1, ax.get_ylim()[1] * 0.95, f"平均 {m1:.1f}点", fontsize=9, color=INK, va="top")
ax.text(md1 - 1, ax.get_ylim()[1] * 0.85, f"右に長い人の真ん中 {md1:.1f}点", fontsize=9, color=ORANGE, ha="right", va="top")
ax.set_xlim(70, 240)
ax.set_ylim(0, None)
ax.set_xlabel("1回の点")
ax.set_ylabel("その点になる確率（%）")
ax.set_title("平均とばらつきが同じでも、右に長い人は真ん中が平均より下にある")
ax.legend(frameon=False, loc="upper right", fontsize=9, bbox_to_anchor=(1.0, 0.78))
save(fig, "a1617_shape.png", SRC)

# 図2：右に長い人の勝つ割合と、ばらつきの比
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.scatter(mix.skewed_sd_ratio, mix.skewed_win_pct, s=12, color=ORANGE, alpha=0.7,
           label=f"右に長い人と対称の人（{len(mix)}組）")
ax.scatter(np.full(len(sym), 0.25), sym.upper_win_pct, s=12, color=BLUE, alpha=0.5,
           label=f"対称の人どうし（{len(sym)}組、すべて50%）")
ax.axhline(50, color=GRAY, lw=0.8)
ax.set_xscale("log")
from matplotlib.ticker import NullFormatter, NullLocator
ax.xaxis.set_minor_locator(NullLocator()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.25, 0.5, 1, 2, 3]); ax.set_xticklabels(["対称どうし", "0.5", "1", "2", "3"])
ax.set_xlabel("右に長い人のばらつき ÷ 相手のばらつき（目盛りは比）")
ax.set_ylabel("右に長い人の勝つ割合（%、本当の値）")
ax.set_title("本当の平均の差をハンデにした1対1：右に長い人だけ5割を下回る")
ax.legend(frameon=False, loc="lower left", fontsize=9)
save(fig, "a1617_win_vs_ratio.png", SRC)

# 図3：確かめ
fig, ax = plt.subplots(figsize=(7.2, 4.2))
cols = {5: LIGHT, 10: BLUE, 25: INK}
for nsk in ROB_NSKEW:
    s = rob[rob.n_skewed == nsk]
    ax.plot(s.skew_level, s.mix_win_mean_pct, marker="o", color=cols[nsk], label=f"右に長い人 {nsk}人：対称の人との組の平均")
s = rob[rob.n_skewed == 10]
ax.plot(s.skew_level, s.mix_win_min_pct, marker="s", ls="--", color=ORANGE, label="右に長い人 10人：いちばん低い組")
for xx, yy in zip(s.skew_level, s.mix_win_min_pct):
    ax.text(xx, yy - 0.6, f"{yy:.2f}", fontsize=8, color=ORANGE, ha="center", va="top")
for xx, yy in zip(s.skew_level, s.mix_win_mean_pct):
    ax.text(xx, yy + 0.4, f"{yy:.2f}", fontsize=8, color=BLUE, ha="center", va="bottom")
ax.axhline(50, color=GRAY, lw=0.8)
ax.set_xticks(ROB_SKEW)
ax.set_xlabel("右に長い分布のゆがみの度合い")
ax.set_ylabel("右に長い人の勝つ割合（%、本当の値）")
ax.set_title("ゆがみを変えた確かめ（各20通りの50人）")
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
save(fig, "a1617_robust.png", SRC)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(rob.to_string())
print("sec", round(time.time() - T0, 1))
