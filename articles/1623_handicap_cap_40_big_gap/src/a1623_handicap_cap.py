"""A1623 ハンデに上限（40点）を置くと、腕の差が上限を超える組で上手な人の勝つ割合はどれだけになり、
50人の総当たりの組のうち何組がそうなるのか。企画69の共通の場（架空の大会、参加者50人）。seed 1623"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1623
N = 50
MU_LO, MU_HI = 100.0, 180.0
SD_LO, SD_HI = 10.0, 30.0
N_REC = 20
CAP = 40.0
N_MATCH = 2000      # 乱数の対戦（式の確かめ）
N_REP = 1000        # 50人の作り直し
N_ROB = 200
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と乱数、seed 1623）"
rng = np.random.default_rng(SEED)


def make_people(rng, mlo=MU_LO, mhi=MU_HI, slo=SD_LO, shi=SD_HI, n=N):
    mu = np.round(rng.uniform(mlo, mhi, n), 1)
    sd = np.round(rng.uniform(slo, shi, n), 1)
    return mu, sd


def records(rng, mu, sd, k=N_REC):
    r = np.round(rng.normal(mu[:, None], sd[:, None], (len(mu), k)))
    return np.clip(r, 0, None).astype(int)


def pmf(mu, sd, K=np.arange(0, 401)):
    p = ndtr((K + 0.5 - mu) / sd) - ndtr((K - 0.5 - mu) / sd)
    p[0] += ndtr((0 - 0.5 - mu) / sd)  # 0点より下は0点
    return p / p.sum()


def diff_pmf(mu_a, sd_a, mu_b, sd_b):
    """D = A の点 − B の点（整数）の分布。値は −400〜400"""
    pa, pb = pmf(mu_a, sd_a), pmf(mu_b, sd_b)
    return np.convolve(pa, pb[::-1])


DV = np.arange(-400, 401)


def win_from_d(pd_, h):
    """A が勝つ割合。h は B に足すハンデ（負なら A に足す）。同点は半分の勝ち"""
    return float(pd_[DV > h + 1e-9].sum() + 0.5 * pd_[np.abs(DV - h) < 1e-9].sum())


def approx_win(d, h, s2):
    """左右対称の山の形で近づけた式（確かめ用）：A の平均−B の平均＝d、B に h を足す"""
    return ndtr((d - h) / np.sqrt(s2 + 1 / 6))


# ---- 基本の50人 ----
mu, sd = make_people(rng)
rec = records(rng, mu, sd)
rmean = rec.mean(1)
I, J = np.triu_indices(N, 1)
hi = np.where(mu[I] >= mu[J], I, J)
lo = np.where(mu[I] >= mu[J], J, I)
d_true = mu[hi] - mu[lo]
d_rec = rmean[hi] - rmean[lo]            # 記録の平均の差（上手な人−もう1人）
h_true_cap = np.minimum(d_true, CAP)
h_rec_nocap = d_rec
h_rec_cap = np.clip(d_rec, -CAP, CAP)
w = {k: [] for k in ["true_nocap", "true_cap", "rec_nocap", "rec_cap"]}
for a, b, dt, hrn, hrc, htc in zip(hi, lo, d_true, h_rec_nocap, h_rec_cap, h_true_cap):
    pdd = diff_pmf(mu[a], sd[a], mu[b], sd[b])
    w["true_nocap"].append(win_from_d(pdd, dt))
    w["true_cap"].append(win_from_d(pdd, htc))
    w["rec_nocap"].append(win_from_d(pdd, hrn))
    w["rec_cap"].append(win_from_d(pdd, hrc))
w = {k: np.array(v) for k, v in w.items()}
s2 = sd[hi] ** 2 + sd[lo] ** 2
pairs = pd.DataFrame(dict(hi=hi + 1, lo=lo + 1, mu_hi=mu[hi], mu_lo=mu[lo], sd_hi=sd[hi], sd_lo=sd[lo],
                          d_true=np.round(d_true, 1), d_rec=np.round(d_rec, 2),
                          h_rec_cap=np.round(h_rec_cap, 2), h_true_cap=np.round(h_true_cap, 1),
                          win_true_nocap=w["true_nocap"].round(4), win_true_cap=w["true_cap"].round(4),
                          win_rec_nocap=w["rec_nocap"].round(4), win_rec_cap=w["rec_cap"].round(4)))
pairs.to_csv(DATA / "pairs.csv", index=False)
pd.DataFrame(dict(id=np.arange(1, N + 1), mu=mu, sd=sd, rec_mean=rmean.round(2))).to_csv(DATA / "people.csv", index=False)
pd.DataFrame(rec, columns=[f"r{k+1}" for k in range(N_REC)]).assign(id=np.arange(1, N + 1)).to_csv(DATA / "records.csv", index=False)

over = d_true > CAP
over_rec = np.abs(d_rec) > CAP


def summ(x):
    return dict(mean=round(float(x.mean()), 4), min=round(float(x.min()), 4), max=round(float(x.max()), 4),
                p10=round(float(np.quantile(x, .1)), 4), p90=round(float(np.quantile(x, .9)), 4))


def pct_out(x, lo_=0.45, hi_=0.55):
    return round(float(((x < lo_) | (x > hi_)).mean() * 100), 2)


main = dict(seed=SEED, n_pairs=int(len(hi)), cap=CAP,
            n_over_true=int(over.sum()), share_over_true_pct=round(float(over.mean() * 100), 2),
            n_over_rec=int(over_rec.sum()), n_over_both=int((over & over_rec).sum()),
            formula_share_over_pct=round((1 - CAP / (MU_HI - MU_LO)) ** 2 * 100, 2),
            d_true_max=round(float(d_true.max()), 1))
for k in w:
    main[f"win_{k}_over"] = summ(w[k][over])
    main[f"win_{k}_under"] = summ(w[k][~over])
    main[f"win_{k}_over_out45_55_pct"] = pct_out(w[k][over])
    main[f"win_{k}_under_out45_55_pct"] = pct_out(w[k][~over])
    main[f"win_{k}_all_out45_55_pct"] = pct_out(w[k])
main["over_win_rec_cap_ge60_pct"] = round(float((w["rec_cap"][over] >= 0.6).mean() * 100), 2)
main["over_win_rec_cap_ge70_pct"] = round(float((w["rec_cap"][over] >= 0.7).mean() * 100), 2)
main["over_win_rec_cap_ge80_pct"] = round(float((w["rec_cap"][over] >= 0.8).mean() * 100), 2)
main["over_win_rec_cap_ge70_n"] = int((w["rec_cap"][over] >= 0.7).sum())
main["share_of_out_pairs_that_are_over_pct"] = round(float(over[(w["rec_cap"] > .55) | (w["rec_cap"] < .45)].mean() * 100), 2)
# 上限を超える組を差の幅で
bins = [0, 10, 20, 30, 40, 50, 60, 70, 80]
lab = [f"{a}〜{b}点" for a, b in zip(bins[:-1], bins[1:])]
cut = pd.cut(d_true, bins, labels=lab, include_lowest=True)
bybin = pd.DataFrame(dict(bin=cut, true_cap=w["true_cap"], rec_cap=w["rec_cap"], rec_nocap=w["rec_nocap"])).groupby("bin", observed=False)
bybin = pd.DataFrame(dict(n=bybin.size(), win_true_cap_mean=bybin["true_cap"].mean().round(4),
                          win_rec_cap_mean=bybin["rec_cap"].mean().round(4),
                          win_rec_cap_min=bybin["rec_cap"].min().round(4), win_rec_cap_max=bybin["rec_cap"].max().round(4),
                          win_rec_nocap_mean=bybin["rec_nocap"].mean().round(4))).reset_index()
bybin.to_csv(RES / "by_gap.csv", index=False)

# 式の確かめ：乱数の対戦（上限ありの記録のハンデ）
xa = np.clip(np.round(rng.normal(mu[hi][:, None], sd[hi][:, None], (len(hi), N_MATCH))), 0, None)
xb = np.clip(np.round(rng.normal(mu[lo][:, None], sd[lo][:, None], (len(hi), N_MATCH))), 0, None)
dd = xa - xb - h_rec_cap[:, None]
sim = ((dd > 1e-9).sum(1) + 0.5 * (np.abs(dd) < 1e-9).sum(1)) / N_MATCH
main["check_sim_minus_formula_maxabs"] = round(float(np.abs(sim - w["rec_cap"]).max()), 4)
main["check_sim_minus_formula_meanabs"] = round(float(np.abs(sim - w["rec_cap"]).mean()), 4)
main["check_sim_over_mean"] = round(float(sim[over].mean()), 4)
ap = approx_win(d_true, h_rec_cap, s2)
main["check_approx_minus_exact_maxabs"] = round(float(np.abs(ap - w["rec_cap"]).max()), 4)

# 1対1で上手な人が何点差まで来ると勝つ割合が上がるか（式、上限を超えた分 e と2人のばらつき）
curve = []
for sh in [10, 20, 30]:
    for e in range(0, 41, 5):
        curve.append(dict(sd_each=sh, excess=e, win=round(float(approx_win(e, 0, 2 * sh ** 2)), 4)))
pd.DataFrame(curve).to_csv(RES / "excess_curve.csv", index=False)

# ---- 50人を作り直す（何組が上限を超えるか、上限を超える組の勝つ割合） ----
rep = []
for r in range(N_REP):
    m2, s2_ = make_people(rng)
    rc = records(rng, m2, s2_).mean(1)
    a = np.where(m2[I] >= m2[J], I, J); b = np.where(m2[I] >= m2[J], J, I)
    dt = m2[a] - m2[b]; dr = rc[a] - rc[b]
    ww = approx_win(dt, np.clip(dr, -CAP, CAP), s2_[a] ** 2 + s2_[b] ** 2)
    ov = dt > CAP
    rep.append(dict(rep=r, n_over=int(ov.sum()), over_win_mean=float(ww[ov].mean()) if ov.any() else np.nan,
                    n_over_ge70=int((ww[ov] >= .7).sum()), d_max=float(dt.max())))
rep = pd.DataFrame(rep)
rep.round(4).to_csv(RES / "repeat.csv", index=False)
main["repeat"] = dict(n=N_REP, n_over_mean=round(float(rep.n_over.mean()), 2),
                      n_over_p5=float(rep.n_over.quantile(.05)), n_over_p95=float(rep.n_over.quantile(.95)),
                      n_over_min=int(rep.n_over.min()), n_over_max=int(rep.n_over.max()),
                      over_win_mean=round(float(rep.over_win_mean.mean()), 4),
                      over_win_p5=round(float(rep.over_win_mean.quantile(.05)), 4),
                      over_win_p95=round(float(rep.over_win_mean.quantile(.95)), 4),
                      n_over_ge70_mean=round(float(rep.n_over_ge70.mean()), 2))

# ---- 確かめ：上限 × 腕の平均の幅 × ばらつきの幅 ----
rob = []
for cap in [30.0, 40.0, 50.0]:
    for (ml, mh) in [(120.0, 160.0), (100.0, 180.0), (80.0, 200.0)]:
        for (sl, sh_) in [(10.0, 30.0), (5.0, 15.0)]:
            no, wm, g7 = [], [], []
            for r in range(N_ROB):
                m2, s2_ = make_people(rng, ml, mh, sl, sh_)
                rc = records(rng, m2, s2_).mean(1)
                a = np.where(m2[I] >= m2[J], I, J); b = np.where(m2[I] >= m2[J], J, I)
                dt = m2[a] - m2[b]; dr = rc[a] - rc[b]
                ww = approx_win(dt, np.clip(dr, -cap, cap), s2_[a] ** 2 + s2_[b] ** 2)
                ov = dt > cap
                no.append(ov.sum()); wm.append(ww[ov].mean() if ov.any() else np.nan); g7.append((ww[ov] >= .7).sum())
            frac = max(0.0, 1 - cap / (mh - ml)) ** 2
            rob.append(dict(cap=cap, mu_range=f"{ml:.0f}〜{mh:.0f}", sd_range=f"{sl:.0f}〜{sh_:.0f}",
                            n_over_mean=round(float(np.mean(no)), 2), n_over_formula=round(frac * len(I), 2),
                            over_win_mean=round(float(np.nanmean(wm)), 4) if np.isfinite(wm).any() else None,
                            n_over_ge70_mean=round(float(np.mean(g7)), 2)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)
main["robust_over_win_min"] = round(float(rob.over_win_mean.dropna().min()), 4)
main["robust_over_win_max"] = round(float(rob.over_win_mean.dropna().max()), 4)
main["robust_n_over_minus_formula_maxabs"] = round(float((rob.n_over_mean - rob.n_over_formula).abs().max()), 2)
main["robust_n_over_min"] = float(rob.n_over_mean.min()); main["robust_n_over_max"] = float(rob.n_over_mean.max())
main["run_sec"] = round(time.time() - T0, 1)
with open(RES / "a1623_main.json", "w", encoding="utf-8") as f:
    json.dump({k: v for k, v in main.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)

# ---- 図 ----
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.scatter(d_true[~over], w["rec_cap"][~over], s=9, color=LIGHT, label="腕の差40点以下の組")
ax.scatter(d_true[over], w["rec_cap"][over], s=9, color=ORANGE, label="腕の差が40点を超える組")
ax.axhline(0.5, color=GRAY, lw=1, ls="--"); ax.axvline(CAP, color=INK, lw=1, ls=":")
ax.text(CAP + 1, 0.06, "上限40点", fontsize=9)
ax.set_xlabel("2人の腕の差（本当の平均の点の差）"); ax.set_ylabel("上手な人の勝つ割合（式）")
ax.set_ylim(0, 1); ax.set_xlim(0, 82)
ax.set_title("ハンデの上限40点：上限を超えた組では、差が大きいほど上手な人が勝ちやすい")
ax.legend(loc="upper left", fontsize=9, frameon=False)
save(fig, "a1623_gap_vs_win.png", SRC + "。ハンデは20回の記録の平均の差（上限40点）。1,225組")

fig, ax = plt.subplots(figsize=(7.6, 4.4))
x = np.arange(len(bybin))
ax.bar(x, bybin.win_rec_cap_mean, color=[LIGHT if i < 4 else ORANGE for i in range(len(bybin))])
for i, (v, n_) in enumerate(zip(bybin.win_rec_cap_mean, bybin.n)):
    if n_ > 0:
        ax.text(i, v + 0.015, f"{v*100:.2f}%\n{n_}組", ha="center", fontsize=8.5)
ax.axhline(0.5, color=GRAY, lw=1, ls="--")
ax.set_xticks(x); ax.set_xticklabels(bybin.bin, fontsize=9)
ax.set_ylim(0, 1.12); ax.set_ylabel("上手な人の勝つ割合（組の平均）"); ax.set_xlabel("2人の腕の差")
ax.set_title("腕の差の幅ごとの、上手な人の勝つ割合と組の数")
save(fig, "a1623_by_gap.png", SRC + "。ハンデは20回の記録の平均の差（上限40点）")

fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.2))
for k, (ml, col) in enumerate(zip(["120〜160", "100〜180", "80〜200"], [GREEN, BLUE, ORANGE])):
    sub = rob[(rob.mu_range == ml) & (rob.sd_range == "10〜30")]
    axs[0].bar(np.arange(3) + (k - 1) * 0.27, sub.n_over_mean, width=0.27, color=col, label=f"腕の平均 {ml}点")
    sub2 = rob[(rob.mu_range == ml)]
    for j, (sr, mk) in enumerate([("10〜30", "o"), ("5〜15", "s")]):
        s3 = sub2[sub2.sd_range == sr]
        axs[1].plot([30, 40, 50], s3.over_win_mean, marker=mk, color=col, ls="-" if j == 0 else "--",
                    label=f"{ml}点・ばらつき{sr}点")
axs[0].set_xticks(range(3)); axs[0].set_xticklabels(["上限30点", "上限40点", "上限50点"])
axs[0].set_ylabel("上限を超える組の数（1,225組のうち、平均）"); axs[0].legend(fontsize=8, frameon=False)
axs[0].set_title("上限を超える組の数", fontsize=11)
axs[1].set_ylim(0.5, 1); axs[1].set_xticks([30, 40, 50]); axs[1].set_xlabel("ハンデの上限（点）")
axs[1].set_ylabel("上限を超える組での上手な人の勝つ割合"); axs[1].legend(fontsize=7, frameon=False, loc="lower right")
axs[1].set_title("上限を超える組の勝つ割合（平均）", fontsize=11)
fig.tight_layout()
save(fig, "a1623_robust.png", SRC + f"。50人を各{N_ROB}回作り直した平均。ばらつきの点線は5〜15点の置き方。120〜160点は上限40・50点を超える組がない")
print(json.dumps(main, ensure_ascii=False)[:3000])
