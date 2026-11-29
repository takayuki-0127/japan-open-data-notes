"""A1624 ハンデが正しくても、3人・5人・50人で回ってハンデ付きの点で1位を決めると、
ばらつきの大きい人が1位になる割合はどれだけ高いのか。企画69の共通の場（架空の大会、参加者50人）。seed 1624"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1624
N = 50
MU_LO, MU_HI = 100.0, 180.0
SD_LO, SD_HI = 10.0, 30.0
N_REC = 20
SIZES = [2, 3, 5, 10, 50]
N_GROUPS = {2: 400_000, 3: 300_000, 5: 200_000, 10: 100_000, 50: 100_000}
N_GROUPS_ROB = 60_000
SRC = "出典：架空の大会の参加者50人（作成者が置いた腕と乱数、seed 1624）"
rng = np.random.default_rng(SEED)


def make_people(rng, mlo=MU_LO, mhi=MU_HI, slo=SD_LO, shi=SD_HI, n=N):
    mu = np.round(rng.uniform(mlo, mhi, n), 1)
    sd = np.round(rng.uniform(slo, shi, n), 1)
    return mu, sd


def records(rng, mu, sd, k=N_REC):
    r = np.round(rng.normal(mu[:, None], sd[:, None], (len(mu), k)))
    return np.clip(r, 0, None).astype(int)


def play(rng, mu, sd, hcp, size, n_groups):
    """size 人の組を n_groups 回、でたらめに作り、ハンデ付きの点の1位を数える。同点の1位は人数で分ける"""
    n = len(mu)
    if size == n:
        idx = np.tile(np.arange(n), (n_groups, 1))
    else:
        idx = np.argsort(rng.random((n_groups, n)), axis=1)[:, :size]
    x = np.clip(np.round(rng.normal(mu[idx], sd[idx])), 0, None) + hcp[idx]
    top = x.max(1, keepdims=True)
    is_top = np.abs(x - top) < 1e-9
    share = is_top / is_top.sum(1, keepdims=True)
    played = np.bincount(idx.ravel(), minlength=n)
    won = np.bincount(idx.ravel(), weights=share.ravel(), minlength=n)
    tie_pct = float((is_top.sum(1) > 1).mean() * 100)
    return won / played, played, tie_pct


# ---- 基本の50人：ハンデは本当の平均の差（正しいハンデ） ----
mu, sd = make_people(rng)
rec = records(rng, mu, sd)
hcp_true = mu.max() - mu                       # いちばん上手な人に合わせて、点の低い人に足す
hcp_rec = rec.mean(1).max() - rec.mean(1)       # 共通の場の基本：20回の記録の平均の差
people = pd.DataFrame(dict(id=np.arange(1, N + 1), mu=mu, sd=sd, rec_mean=rec.mean(1).round(2),
                           hcp_true=hcp_true.round(1), hcp_rec=hcp_rec.round(2)))
grp_edges = [10, 15, 20, 25, 30]
grp_lab = ["10〜15点", "15〜20点", "20〜25点", "25〜30点"]
people["sd_group"] = pd.cut(sd, grp_edges, labels=grp_lab, include_lowest=True)

main = dict(seed=SEED, n=N, sd_min=float(sd.min()), sd_max=float(sd.max()),
            n_by_sd_group={g: int((people.sd_group == g).sum()) for g in grp_lab})
rows = []
for size in SIZES:
    for mode, h in [("true", hcp_true), ("rec", hcp_rec)]:
        rate, played, tie = play(rng, mu, sd, h, size, N_GROUPS[size])
        people[f"first_{mode}_{size}"] = rate.round(5)
        fair = 1 / size
        ratio = rate / fair
        corr = float(np.corrcoef(sd, ratio)[0, 1])
        d = dict(size=size, mode=mode, n_groups=N_GROUPS[size], fair_pct=round(fair * 100, 4), tie_pct=round(tie, 3),
                 corr_sd_ratio=round(corr, 4),
                 top_sd_person_ratio=round(float(ratio[np.argmax(sd)]), 4),
                 low_sd_person_ratio=round(float(ratio[np.argmin(sd)]), 4),
                 ratio_min=round(float(ratio.min()), 4), ratio_max=round(float(ratio.max()), 4))
        for g in grp_lab:
            m = (people.sd_group == g).values
            d[f"ratio_{g}"] = round(float(ratio[m].mean()), 4)
            d[f"first_pct_{g}"] = round(float(rate[m].mean() * 100), 4)
        # 1位のうち、ばらつき25点以上の人が取った割合（人数の割合と比べる）
        m25 = sd >= 25
        d["share_of_wins_sd25_pct"] = round(float((rate[m25] * played[m25]).sum() / (rate * played).sum() * 100), 3)
        d["share_of_seats_sd25_pct"] = round(float(played[m25].sum() / played.sum() * 100), 3)
        rows.append(d)
by_size = pd.DataFrame(rows)
by_size.to_csv(RES / "by_size.csv", index=False)
main["n_sd25"] = int((sd >= 25).sum())
main["top_sd_id"] = int(np.argmax(sd) + 1); main["low_sd_id"] = int(np.argmin(sd) + 1)
main["by_size_true"] = by_size[by_size["mode"] == "true"].drop(columns="mode").to_dict("records")

# 式の確かめ：50人全員で1位を決めるとき、整数に丸めない山の形で、人ごとに「自分の点が残り49人の点をすべて上回る」割合を数値で積分
from math import erf, sqrt, pi
xs = np.linspace(-200, 200, 8001)
cdf = 0.5 * (1 + np.vectorize(erf)(xs[None, :] / (sd[:, None] * sqrt(2))))
pdf_ = np.exp(-0.5 * (xs[None, :] / sd[:, None]) ** 2) / (sd[:, None] * sqrt(2 * pi))
logc = np.log(np.clip(cdf, 1e-300, None)).sum(0)
p_int = np.array([np.trapezoid(pdf_[i] * np.exp(logc - np.log(np.clip(cdf[i], 1e-300, None))), xs) for i in range(N)])
people["first_formula_50"] = p_int.round(5)
main["check_formula50_sum"] = round(float(p_int.sum()), 4)
main["check_sim_minus_formula50_maxabs_pt"] = round(float(np.abs(people["first_true_50"] - p_int).max() * 100), 3)
main["formula50_top_sd_ratio"] = round(float(p_int[np.argmax(sd)] * N), 4)
main["formula50_low_sd_ratio"] = round(float(p_int[np.argmin(sd)] * N), 4)
people.to_csv(DATA / "people.csv", index=False)
# ---- 確かめ：ばらつきの幅 × ハンデの付け方 × 人数 ----
rob = []
for (sl, sh) in [(10.0, 30.0), (15.0, 25.0), (5.0, 35.0), (19.0, 21.0)]:
    m2, s2 = make_people(rng, slo=sl, shi=sh)
    r2 = records(rng, m2, s2).mean(1)
    for mode, h in [("true", m2.max() - m2), ("rec", r2.max() - r2)]:
        for size in [2, 3, 5, 50]:
            rate, played, tie = play(rng, m2, s2, h, size, N_GROUPS_ROB)
            ratio = rate * size
            q = np.quantile(s2, [0.2, 0.8])
            rob.append(dict(sd_range=f"{sl:.0f}〜{sh:.0f}", mode=mode, size=size,
                            ratio_low20=round(float(ratio[s2 <= q[0]].mean()), 4),
                            ratio_high20=round(float(ratio[s2 >= q[1]].mean()), 4),
                            corr_sd_ratio=round(float(np.corrcoef(s2, ratio)[0, 1]), 4)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)
rt = rob[rob["size"] >= 3]
main["robust_high20_ratio_range_size_ge3"] = [float(rt.ratio_high20.min()), float(rt.ratio_high20.max())]
main["robust_low20_ratio_range_size_ge3"] = [float(rt.ratio_low20.min()), float(rt.ratio_low20.max())]
r2_ = rob[rob["size"] == 2]
main["robust_size2_ratio_range"] = [float(min(r2_.ratio_low20.min(), r2_.ratio_high20.min())),
                                    float(max(r2_.ratio_low20.max(), r2_.ratio_high20.max()))]
run = round(time.time() - T0, 1)
with open(RES / "a1624_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図 ----
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for size, col, mk in [(3, GREEN, "o"), (5, BLUE, "s"), (50, ORANGE, "^")]:
    ax.scatter(sd, people[f"first_true_{size}"] * size, s=16, color=col, marker=mk, label=f"{size}人で1位を決める")
ax.scatter(sd, people["first_true_2"] * 2, s=10, color=GRAY, marker="x", label="2人（1対1）")
ax.axhline(1, color=INK, lw=1, ls="--")
ax.set_xlabel("その人の1回ごとの点のばらつき（標準偏差、点）")
ax.set_ylabel("1位になった割合 ÷ 人数どおりの割合（1÷人数）")
ax.set_ylim(0, None)
ax.set_title("正しいハンデでも、3人以上ではばらつきの大きい人が1位になりやすい")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a1624_sd_vs_first.png", SRC + "。ハンデは本当の平均の差（正しいハンデ）")

fig, ax = plt.subplots(figsize=(7.8, 4.4))
bt = by_size[by_size["mode"] == "true"].reset_index(drop=True)
w_ = 0.2
cols = [LIGHT, GREEN, BLUE, ORANGE]
for k, g in enumerate(grp_lab):
    v = bt[f"ratio_{g}"].values
    ax.bar(np.arange(len(bt)) + (k - 1.5) * w_, v, width=w_, color=cols[k], label=f"ばらつき{g}")
    for i, vv in enumerate(v):
        ax.text(i + (k - 1.5) * w_, vv + 0.03, f"{vv:.4f}", ha="center", va="bottom", fontsize=6.5, rotation=90, bbox=dict(facecolor="white", edgecolor="none", pad=0.3))
ax.axhline(1, color=INK, lw=1, ls="--")
ax.set_xticks(range(len(bt))); ax.set_xticklabels([f"{s}人" for s in bt["size"]])
ax.set_ylabel("1位になった割合 ÷ 人数どおりの割合"); ax.set_ylim(0, max(3.0, float(bt[[f'ratio_{g}' for g in grp_lab]].values.max()) + 0.6))
ax.set_xlabel("1位を決める人数"); ax.legend(fontsize=8.5, frameon=False, ncol=2, loc="upper left")
ax.set_title("ばらつきの幅ごとの、1位になった割合（人数どおりを1とした倍率）")
save(fig, "a1624_by_group.png", SRC + "。ハンデは本当の平均の差（正しいハンデ）。人の組の平均")

fig, axs = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True)
for ax, mode, tt in [(axs[0], "true", "ハンデ＝本当の平均の差"), (axs[1], "rec", "ハンデ＝20回の記録の平均の差")]:
    for (sr, col) in zip(["5〜35", "10〜30", "15〜25", "19〜21"], [ORANGE, BLUE, GREEN, GRAY]):
        s = rob[(rob["mode"] == mode) & (rob.sd_range == sr)]
        ax.plot(range(4), s.ratio_high20, marker="o", color=col, label=f"ばらつき{sr}点：上位2割")
        ax.plot(range(4), s.ratio_low20, marker="s", ls="--", color=col, label=f"ばらつき{sr}点：下位2割")
    ax.axhline(1, color=INK, lw=1, ls=":")
    ax.set_xticks(range(4)); ax.set_xticklabels(["2人", "3人", "5人", "50人"]); ax.set_title(tt, fontsize=11)
    ax.set_ylim(0, None)
axs[0].set_ylabel("1位になった割合 ÷ 人数どおりの割合")
axs[1].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
save(fig, "a1624_robust.png", SRC + f"。ばらつきの上位2割・下位2割の人の平均。各{N_GROUPS_ROB:,}組")
print(json.dumps(main, ensure_ascii=False)[:2500]); print(run)
