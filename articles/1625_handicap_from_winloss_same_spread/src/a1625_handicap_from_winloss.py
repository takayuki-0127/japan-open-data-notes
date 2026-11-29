"""A1625 勝ち負けの記録だけから、2人の勝つ割合が5割になる点のハンデを逆に決めると、
ばらつきの違う人どうしでは、ハンデはどれだけ外れるのか。企画69の共通の場（架空の大会、参加者50人）。seed 1625"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import ndtr, ndtri
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1625
N = 50
MU_LO, MU_HI = 100.0, 180.0
SD_LO, SD_HI = 10.0, 30.0
N_REC = 20          # 1人の点の記録（共通の場）／2人の対戦の勝ち負けの記録（この記事）
S0 = 20.0           # 運営が置く「1人の1回の点のばらつき」
N_ROB = 50
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と乱数、seed 1625）"
rng = np.random.default_rng(SEED)
K = np.arange(0, 401)
DV = np.arange(-400, 401)


def make_people(rng, mlo=MU_LO, mhi=MU_HI, slo=SD_LO, shi=SD_HI, n=N):
    mu = np.round(rng.uniform(mlo, mhi, n), 1)
    sd = np.round(rng.uniform(slo, shi, n), 1)
    return mu, sd


def records(rng, mu, sd, k=N_REC):
    r = np.round(rng.normal(mu[:, None], sd[:, None], (len(mu), k)))
    return np.clip(r, 0, None).astype(int)


def pmf(mu, sd):
    p = ndtr((K + 0.5 - mu) / sd) - ndtr((K - 0.5 - mu) / sd)
    p[0] += ndtr((-0.5 - mu) / sd)
    return p / p.sum()


def win_from_d(pd_, h):
    """上手な人が勝つ割合。h はもう1人に足すハンデ。同点は半分の勝ち"""
    return float(pd_[DV > h + 1e-9].sum() + 0.5 * pd_[np.abs(DV - h) < 1e-9].sum())


def inv_hcp(p, s0=S0):
    """勝つ割合 p から、2人のばらつきを s0 ずつと置いて点の差へ直す"""
    return ndtri(p) * np.sqrt(2) * s0


# ---- 基本の50人 ----
mu, sd = make_people(rng)
rec = records(rng, mu, sd)
I, J = np.triu_indices(N, 1)
hi = np.where(mu[I] >= mu[J], I, J)
lo = np.where(mu[I] >= mu[J], J, I)
d = mu[hi] - mu[lo]                                   # 正しいハンデ（平均の差）
S = np.sqrt(sd[hi] ** 2 + sd[lo] ** 2)                # 2人のばらつきを合わせた大きさ
rows = []
for a, b, dd, s_ in zip(hi, lo, d, S):
    pdd = np.convolve(pmf(mu[a], sd[a]), pmf(mu[b], sd[b])[::-1])
    p0 = win_from_d(pdd, 0.0)                          # ハンデなしの本当の勝つ割合
    w_true = win_from_d(pdd, dd)                       # 正しいハンデでの勝つ割合
    # A：勝つ割合が正確に分かっているとき
    hA = float(inv_hcp(np.clip(p0, 1e-12, 1 - 1e-12)))
    # B：2人の対戦20回の勝ち負けから（同点は半分。0勝・20勝を避けて (勝ち＋0.5)÷21）
    xa = np.clip(np.round(rng.normal(mu[a], sd[a], N_REC)), 0, None)
    xb = np.clip(np.round(rng.normal(mu[b], sd[b], N_REC)), 0, None)
    wins = float((xa > xb).sum() + 0.5 * (xa == xb).sum())
    pB = (wins + 0.5) / (N_REC + 1)
    hB = float(inv_hcp(pB))
    # C：共通の場の基本（点の記録20回の平均の差）
    hC = float(rec[a].mean() - rec[b].mean())
    rows.append(dict(hi=a + 1, lo=b + 1, mu_hi=mu[a], mu_lo=mu[b], sd_hi=sd[a], sd_lo=sd[b], d=round(dd, 1),
                     S=round(s_, 3), p_nohcp=round(p0, 5), win_true_hcp=round(w_true, 5),
                     hA=round(hA, 3), winA=round(win_from_d(pdd, hA), 5),
                     wins20=wins, pB=round(pB, 5), hB=round(hB, 3), winB=round(win_from_d(pdd, hB), 5),
                     hC=round(hC, 3), winC=round(win_from_d(pdd, hC), 5)))
pairs = pd.DataFrame(rows)
pairs.to_csv(DATA / "pairs.csv", index=False)
pd.DataFrame(dict(id=np.arange(1, N + 1), mu=mu, sd=sd, rec_mean=rec.mean(1).round(2))).to_csv(DATA / "people.csv", index=False)

S0c = S0 * np.sqrt(2)
pairs["ratioA"] = pairs.hA / pairs.d
pairs["ratio_formula"] = S0c / np.sqrt(pairs.S ** 2 + 1 / 6)


def out(x):
    return round(float(((x < .45) | (x > .55)).mean() * 100), 2)


main = dict(seed=SEED, n_pairs=len(pairs), s0=S0, S0_combined=round(S0c, 3),
            S_min=round(float(S.min()), 3), S_max=round(float(S.max()), 3), S_mean=round(float(S.mean()), 3),
            share_S_lt_S0c_pct=round(float((S < S0c).mean() * 100), 2),
            win_true_hcp_min=round(float(pairs.win_true_hcp.min()), 4), win_true_hcp_max=round(float(pairs.win_true_hcp.max()), 4))
for m in "ABC":
    e = pairs[f"h{m}"] - pairs.d
    wv = pairs[f"win{m}"]
    main[m] = dict(err_mean=round(float(e.mean()), 3), abs_err_mean=round(float(e.abs().mean()), 3),
                   abs_err_p90=round(float(e.abs().quantile(.9)), 3), abs_err_max=round(float(e.abs().max()), 3),
                   win_mean=round(float(wv.mean()), 4), win_min=round(float(wv.min()), 4), win_max=round(float(wv.max()), 4),
                   out45_55_pct=out(wv), lt40_pct=round(float((wv < .4).mean() * 100), 2),
                   gt60_pct=round(float((wv > .6).mean() * 100), 2))
mA = (pairs.d >= 1)
main["A"]["ratio_vs_formula_maxabs_d_ge10"] = round(float((pairs.ratioA - pairs.ratio_formula)[pairs.d >= 10].abs().max()), 4)
main["A"]["ratio_min_d_ge10"] = round(float(pairs.ratioA[pairs.d >= 10].min()), 4)
main["A"]["ratio_max_d_ge10"] = round(float(pairs.ratioA[pairs.d >= 10].max()), 4)
main["B"]["hcp_max"] = round(float(pairs.hB.max()), 3)
main["B"]["n_all_win_or_lose"] = int(((pairs.wins20 == 0) | (pairs.wins20 == N_REC)).sum())

# 2人のばらつきを合わせた大きさ S ごと
bins = [10, 20, 25, 30, 35, 40, 45]
lab = [f"{a}〜{b}" for a, b in zip(bins[:-1], bins[1:])]
pairs["S_bin"] = pd.cut(pairs.S, bins, labels=lab, include_lowest=True)
g = pairs.groupby("S_bin", observed=False)
byS = pd.DataFrame(dict(n=g.size(), ratio_formula_mid=[round(S0c / ((a + b) / 2), 4) for a, b in zip(bins[:-1], bins[1:])],
                        ratioA_mean=g.apply(lambda x: (x.hA / x.d)[x.d >= 10].mean()).round(4),
                        errA_mean=g.apply(lambda x: (x.hA - x.d).mean()).round(3),
                        winA_mean=g.winA.mean().round(4), winA_min=g.winA.min().round(4), winA_max=g.winA.max().round(4),
                        winA_out_pct=g.winA.apply(out), winB_out_pct=g.winB.apply(out), winC_out_pct=g.winC.apply(out))).reset_index()
byS.to_csv(RES / "by_spread.csv", index=False)
# 腕の差 d ごと（A）
dbins = [0, 20, 40, 60, 80]
dlab = [f"{a}〜{b}点" for a, b in zip(dbins[:-1], dbins[1:])]
pairs["d_bin"] = pd.cut(pairs.d, dbins, labels=dlab, include_lowest=True)
g2 = pairs.groupby("d_bin", observed=False)
byD = pd.DataFrame(dict(n=g2.size(), abs_errA_mean=g2.apply(lambda x: (x.hA - x.d).abs().mean()).round(3),
                        winA_out_pct=g2.winA.apply(out), abs_errB_mean=g2.apply(lambda x: (x.hB - x.d).abs().mean()).round(3),
                        winB_out_pct=g2.winB.apply(out), n_B_all=g2.apply(lambda x: ((x.wins20 == 0) | (x.wins20 == N_REC)).sum()),
                        abs_errC_mean=g2.apply(lambda x: (x.hC - x.d).abs().mean()).round(3), winC_out_pct=g2.winC.apply(out))).reset_index()
byD.to_csv(RES / "by_gap.csv", index=False)
pairs.drop(columns=["S_bin", "d_bin"]).round(5).to_csv(DATA / "pairs.csv", index=False)

# ---- 確かめ：置くばらつき s0 × 人のばらつきの幅（式で近づけた勝つ割合、50人を各50回作り直す） ----
def approx(dd, h, s2):
    return ndtr((dd - h) / np.sqrt(s2 + 1 / 6))


rob = []
for (sl, sh) in [(10.0, 30.0), (15.0, 25.0), (5.0, 35.0), (19.0, 21.0)]:
    for s0 in [15.0, 20.0, 25.0, "mean"]:
        oa, ob, ea = [], [], []
        for r in range(N_ROB):
            m2, s2_ = make_people(rng, slo=sl, shi=sh)
            a = np.where(m2[I] >= m2[J], I, J); b = np.where(m2[I] >= m2[J], J, I)
            dd = m2[a] - m2[b]; ss = s2_[a] ** 2 + s2_[b] ** 2
            s0v = float(np.sqrt(np.mean(s2_ ** 2))) if s0 == "mean" else s0  # "mean"：全員のばらつきの2乗平均の平方根
            p0 = approx(dd, 0, ss)
            hA = inv_hcp(np.clip(p0, 1e-12, 1 - 1e-12), s0v)
            wins = rng.binomial(N_REC, p0)
            hB = inv_hcp((wins + 0.5) / (N_REC + 1), s0v)
            wa, wb = approx(dd, hA, ss), approx(dd, hB, ss)
            oa.append(((wa < .45) | (wa > .55)).mean()); ob.append(((wb < .45) | (wb > .55)).mean())
            ea.append(np.abs(hA - dd).mean())
        rob.append(dict(sd_range=f"{sl:.0f}〜{sh:.0f}", s0=("全員の平均" if s0 == "mean" else s0),
                        A_out_pct=round(float(np.mean(oa) * 100), 2), B_out_pct=round(float(np.mean(ob) * 100), 2),
                        A_abs_err=round(float(np.mean(ea)), 3)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)
main["robust_A_out_range"] = [float(rob.A_out_pct.min()), float(rob.A_out_pct.max())]
main["robust_B_out_range"] = [float(rob.B_out_pct.min()), float(rob.B_out_pct.max())]
with open(RES / "a1625_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図 ----
fig, ax = plt.subplots(figsize=(7.6, 4.6))
sc = ax.scatter(pairs.d, pairs.hA, c=pairs.S, cmap="coolwarm", s=10, vmin=14, vmax=42)
ax.plot([0, 80], [0, 80], color=INK, lw=1, ls="--", label="正しいハンデと同じ値の線")
ax.legend(fontsize=9, frameon=False, loc="upper left")
cb = fig.colorbar(sc, ax=ax); cb.set_label("2人のばらつきを合わせた大きさ（点）")
ax.set_xlabel("正しいハンデ＝2人の本当の平均の点の差"); ax.set_ylabel("勝つ割合から逆に決めたハンデ")
ax.set_xlim(0, 82); ax.set_ylim(0, None)
ax.set_title("ばらつきを全員20点と置いて直すと、合わせたばらつきの小さい組は大きく、\n大きい組は小さく出た", fontsize=12)
save(fig, "a1625_hcp_vs_true.png", SRC + "。勝つ割合は式で出した本当の値（A）。合わせた大きさ＝√（2人の標準偏差の2乗の和）")

fig, ax = plt.subplots(figsize=(7.8, 4.4))
x = np.arange(len(byS))
for k, (col, c, labl) in enumerate([("winA_out_pct", BLUE, "A 勝つ割合が正確に分かる"), ("winB_out_pct", ORANGE, "B 対戦20回の勝ち負けから"),
                                    ("winC_out_pct", GRAY, "（参考）点の記録20回の平均の差")]):
    ax.bar(x + (k - 1) * 0.27, byS[col], width=0.27, color=c, label=labl)
    for i, v in enumerate(byS[col]):
        if byS.n[i] > 0:
            ax.text(i + (k - 1) * 0.27, v + 1, f"{v:.2f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
ax.set_xticks(x); ax.set_xticklabels([f"{l}点\n{n}組" for l, n in zip(byS.S_bin, byS.n)], fontsize=9)
ax.axvline(np.searchsorted(bins, S0c) - 1.5 + (S0c - 25) / 5, color=INK, lw=1, ls=":")
ax.set_ylim(0, 130); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("勝つ割合が45〜55%の外に出た組（%）")
ax.set_xlabel("2人のばらつきを合わせた大きさ（置いた値は28.28点）")
ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=3)
ax.set_title("ハンデを付けたあと、勝つ割合が5割から外れた組の割合")
save(fig, "a1625_out_by_spread.png", SRC + "。点線は置いた値（20点×√2）の位置")

fig, ax = plt.subplots(figsize=(8.4, 4.4))
lab_r = [f"{a}点" for a in rob.sd_range.unique()]
s0s = list(rob.s0.unique())
cols = [GREEN, BLUE, ORANGE, GRAY]
for k, s0 in enumerate(s0s):
    sub = rob[rob.s0 == s0]
    ax.bar(np.arange(4) + (k - 1.5) * 0.2, sub.A_out_pct, width=0.2, color=cols[k],
           label=f"置くばらつき {s0:.0f}点" if s0 != "全員の平均" else "置くばらつき 全員の2乗平均")
    for i, v in enumerate(sub.A_out_pct):
        ax.text(i + (k - 1.5) * 0.2, v + 1, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
ax.set_xticks(range(4)); ax.set_xticklabels([f"ばらつき{r}点" for r in rob.sd_range.unique()])
ax.set_ylim(0, 115); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("45〜55%の外に出た組（%、A）")
ax.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)
ax.set_title("置くばらつきと人のばらつきの幅を変えると（A 勝つ割合が正確に分かる）")
save(fig, "a1625_robust.png", SRC + f"。50人を各{N_ROB}回作り直した平均。勝つ割合は左右対称の山の形で近づけた式")
print(json.dumps(main, ensure_ascii=False)); print(round(time.time() - T0, 1))
