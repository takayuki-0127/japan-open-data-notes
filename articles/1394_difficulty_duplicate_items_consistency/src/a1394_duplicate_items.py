"""1394 ほとんど同じことを聞く問題が何問か入っていると、点のそろい方はどれだけ高く見えるのか（問題の難しさ）

架空の会社の業務知識の確認問題（4択・正誤で採点）。答える人の力・問題の難しさ・問題ごとの個別の知識を作成者が置き、乱数で答えを作る。seed 1394
点のそろい方：問題の数 k、問題ごとの点のばらつき（分散）の合計 S、合計の点のばらつき V から  k/(k−1)×(1−S/V)
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT

T0 = time.time()
SEED = 1394
SRC = "出典：架空の業務知識の確認問題（作成者が置いた力・難しさ・個別の知識からの乱数、seed 1394）"
J0 = 20      # もとの問題の数
N0 = 500


def consistency(x):
    k = x.shape[1]
    return k / (k - 1) * (1 - x.var(0, ddof=1).sum() / x.sum(1).var(ddof=1))


def make_form(rng, th, d, tau, lam, extra_indep=0):
    """もとの20問＋ほとんど同じ問題 d 問（もとの1〜d問目と同じことを聞く）＋新しい独立の問題 extra_indep 問。
    ほとんど同じ問題の正誤は、確率 lam でもとの問題と同じ（同じ知識・同じ当て推量）、残りはもとの問題と同じ確率で別に引く。"""
    n = len(th)
    j = J0 + extra_indep
    a = rng.uniform(0.8, 2.0, j)
    b = rng.normal(0, 1, j)
    u = rng.normal(0, tau, (n, j))                           # 問題ごとの個別の知識（人×問題）
    pc = 0.25 + 0.75 / (1 + np.exp(-(1.7 * a * (th[:, None] - b) + u)))
    x = (rng.random(pc.shape) < pc).astype(float)
    if d:
        fresh = (rng.random((n, d)) < pc[:, :d]).astype(float)
        same = rng.random((n, d)) < lam
        x = np.concatenate([x, np.where(same, x[:, :d], fresh)], 1)
        a = np.concatenate([a, a[:d]])
        b = np.concatenate([b, b[:d]])
    return x, a, b


def one(rng, n, d, tau, lam, extra=0):
    th = rng.normal(0, 1, n)
    x1, _, _ = make_form(rng, th, d, tau, lam, extra)
    x2, _, _ = make_form(rng, th, d, tau, lam, extra)        # 同じ作り方の別の回（問題も個別の知識も新しい）
    return consistency(x1), float(np.corrcoef(x1.sum(1), x2.sum(1))[0, 1]), float(np.corrcoef(x1.sum(1), th)[0, 1])


def run(rng, n, d, tau, lam, reps, extra=0):
    r = np.array([one(rng, n, d, tau, lam, extra) for _ in range(reps)])
    return dict(consistency=r[:, 0].mean(), retest=r[:, 1].mean(), score_ability_corr=r[:, 2].mean(),
                gap=(r[:, 0] - r[:, 1]).mean(), gap_min=(r[:, 0] - r[:, 1]).min(), gap_max=(r[:, 0] - r[:, 1]).max(),
                pct_gap_pos=100 * float((r[:, 0] > r[:, 1]).mean()))


rng = np.random.default_rng(SEED)
TAU0, LAM0, D0, REPS = 1.0, 0.8, 5, 200

# 1回目を data に
r1 = np.random.default_rng(SEED + 1)
th1 = r1.normal(0, 1, N0)
x1, a1, b1 = make_form(r1, th1, D0, TAU0, LAM0)
cols = [f"q{j+1:02d}" for j in range(J0 + D0)]
pd.DataFrame(x1.astype(int), columns=cols).assign(person=np.arange(1, N0 + 1)).set_index("person").to_csv(DATA / "answers_rep1.csv")
pd.DataFrame(dict(item=cols, copy_of=[""] * J0 + [f"q{j+1:02d}" for j in range(D0)], slope=a1.round(4), difficulty=b1.round(4))).to_csv(DATA / "items_rep1.csv", index=False)
C = np.corrcoef(x1.T)
pd.DataFrame(C.round(4), index=cols, columns=cols).to_csv(RES / "item_corr_rep1.csv")
off = C[~np.eye(len(cols), dtype=bool)]
pair_corr = [C[j, J0 + j] for j in range(D0)]

# ---- 基本：20問＋ほとんど同じ問題5問 と 20問＋新しい問題5問 と 20問だけ（各200回） ----
base = {
    "only20": run(rng, N0, 0, TAU0, LAM0, REPS),
    "plus5_duplicate": run(rng, N0, D0, TAU0, LAM0, REPS),
    "plus5_new": run(rng, N0, 0, TAU0, LAM0, REPS, extra=D0),
}
base = {k: {kk: round(float(vv), 4) for kk, vv in v.items()} for k, v in base.items()}

# ---- 足す問題の数を変える（ほとんど同じ問題か新しい問題か、各60回） ----
rows = []
for d in range(0, 11):
    rd = run(rng, N0, d, TAU0, LAM0, 60)
    ri = run(rng, N0, 0, TAU0, LAM0, 60, extra=d)
    rows.append(dict(added=d, dup_consistency=rd["consistency"], dup_retest=rd["retest"], dup_gap=rd["gap"],
                     new_consistency=ri["consistency"], new_retest=ri["retest"], new_gap=ri["gap"]))
by_added = pd.DataFrame(rows).round(4)
by_added.to_csv(RES / "by_added.csv", index=False)

# ---- 確かめ：個別の知識の強さ×似ている度合い×足す数（各40回） ----
grows = []
for tau in [0.5, 1.0, 1.5]:
    for lam in [0.5, 0.8, 1.0]:
        for d in [2, 5, 10]:
            rd = run(rng, N0, d, tau, lam, 40)
            r0 = run(rng, N0, 0, tau, lam, 40)
            grows.append(dict(item_specific_sd=tau, similarity=lam, added_duplicates=d,
                              only20_consistency=r0["consistency"], only20_retest=r0["retest"],
                              dup_consistency=rd["consistency"], dup_retest=rd["retest"], dup_gap=rd["gap"],
                              consistency_rise=rd["consistency"] - r0["consistency"], retest_rise=rd["retest"] - r0["retest"]))
grid = pd.DataFrame(grows).round(4)
grid.to_csv(RES / "grid.csv", index=False)

# ---- 人数を変える（各60回） ----
nrows = []
for n in [50, 100, 500, 2000]:
    rd = run(rng, n, D0, TAU0, LAM0, 60)
    nrows.append(dict(n_people=n, dup_consistency=rd["consistency"], dup_retest=rd["retest"], dup_gap=rd["gap"],
                      gap_min=rd["gap_min"], gap_max=rd["gap_max"], pct_gap_pos=rd["pct_gap_pos"]))
byn = pd.DataFrame(nrows).round(4)
byn.to_csv(RES / "by_n.csv", index=False)

main = dict(
    setting=dict(items=J0, added=D0, n_people=N0, item_specific_sd=TAU0, similarity=LAM0, reps=REPS,
                 consistency_formula="k/(k-1)*(1-問題ごとの分散の合計/合計の点の分散)",
                 retest="同じ人が、同じ作り方の別の回（問題も個別の知識も新しく作る）を受けたときの合計の点との相関"),
    base=base,
    base_rise=dict(
        dup_consistency_rise=round(base["plus5_duplicate"]["consistency"] - base["only20"]["consistency"], 4),
        dup_retest_rise=round(base["plus5_duplicate"]["retest"] - base["only20"]["retest"], 4),
        new_consistency_rise=round(base["plus5_new"]["consistency"] - base["only20"]["consistency"], 4),
        new_retest_rise=round(base["plus5_new"]["retest"] - base["only20"]["retest"], 4),
    ),
    rep1_consistency=dict(all25=round(float(consistency(x1)), 4), first20=round(float(consistency(x1[:, :J0])), 4)),
    rep1_item_corr=dict(mean_all_pairs=round(float(off.mean()), 4), duplicate_pairs=[round(float(c), 4) for c in pair_corr],
                        max_non_duplicate=round(float(max(C[i, j] for i in range(len(cols)) for j in range(len(cols))
                                                          if i < j and not (j - i == J0 and i < D0))), 4)),
    by_added_10=dict(dup=by_added.iloc[-1][["dup_consistency", "dup_retest", "dup_gap"]].to_dict(),
                     new=by_added.iloc[-1][["new_consistency", "new_retest", "new_gap"]].to_dict()),
    grid_summary=dict(combos=int(len(grid)), dup_gap=[float(grid.dup_gap.min()), float(grid.dup_gap.max())],
                      consistency_rise=[float(grid.consistency_rise.min()), float(grid.consistency_rise.max())],
                      retest_rise=[float(grid.retest_rise.min()), float(grid.retest_rise.max())],
                      only20_gap=[round(float((grid.only20_consistency - grid.only20_retest).min()), 4), round(float((grid.only20_consistency - grid.only20_retest).max()), 4)],
                      combos_gap_pos=int((grid.dup_gap > 0).sum())),
    by_n=byn.to_dict("records"),
)
with open(RES / "a1394_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：足す数ごと ----
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(by_added.added, by_added.dup_consistency, color=ORANGE, lw=2.4, marker="o", label="ほとんど同じ問題を足す：点のそろい方")
ax.plot(by_added.added, by_added.dup_retest, color=ORANGE, lw=1.6, ls="--", marker="o", mfc="white", label="ほとんど同じ問題を足す：別の回との相関")
ax.plot(by_added.added, by_added.new_consistency, color=BLUE, lw=2.4, marker="s", label="新しい問題を足す：点のそろい方")
ax.plot(by_added.added, by_added.new_retest, color=BLUE, lw=1.6, ls="--", marker="s", mfc="white", label="新しい問題を足す：別の回との相関")
ax.set_ylim(0.7, 0.9)
ax.set_xlabel("もとの20問に足した問題の数")
ax.set_ylabel("値（1に近いほどそろう、各60回の平均）")
ax.set_title("ほとんど同じ問題を足すと、点のそろい方だけが上がる（縦軸は0.7から）", fontsize=12)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
save(fig, "a1394_by_added.png", SRC)

# ---- 図2：1回目の問題どうしの相関 ----
fig, ax = plt.subplots(figsize=(6.8, 6))
Cm = C.copy()
np.fill_diagonal(Cm, np.nan)
im = ax.imshow(Cm, cmap="Blues", vmin=0, vmax=max(0.4, float(np.nanmax(Cm))))
ax.set_xticks(range(len(cols)), [str(j + 1) for j in range(len(cols))], fontsize=6.5)
ax.set_yticks(range(len(cols)), [str(j + 1) for j in range(len(cols))], fontsize=6.5)
for j in range(D0):
    ax.add_patch(plt.Rectangle((J0 + j - 0.5, j - 0.5), 1, 1, fill=False, ec=ORANGE, lw=1.6))
    ax.add_patch(plt.Rectangle((j - 0.5, J0 + j - 0.5), 1, 1, fill=False, ec=ORANGE, lw=1.6))
ax.set_xlabel("問題（21〜25問目は1〜5問目とほとんど同じ）")
ax.set_ylabel("問題")
ax.set_title("1回目の問題どうしの正誤の相関（橙の枠がほとんど同じ組）", fontsize=11)
fig.colorbar(im, ax=ax, shrink=0.75, label="相関")
save(fig, "a1394_item_corr.png", SRC)

# ---- 図3：確かめ（足す数5問、個別の知識の強さ×似ている度合い） ----
sub = grid[grid.added_duplicates == 5]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
x = np.arange(3)
wd = 0.26
cl = [LIGHT, BLUE, ORANGE]
for i, lam in enumerate([0.5, 0.8, 1.0]):
    v = sub[sub.similarity == lam].sort_values("item_specific_sd").dup_gap.values
    ax.bar(x + (i - 1) * wd, v, wd, color=cl[i], label=f"似ている度合い {lam}")
    for xi, vi in zip(x, v):
        ax.text(xi + (i - 1) * wd, vi + 0.001, f"{vi:.4f}", ha="center", fontsize=7.5)
ax.set_xticks(x, ["0.5", "1.0", "1.5"])
ax.set_xlabel("問題ごとの個別の知識の強さ（標準偏差）")
ax.set_ylabel("点のそろい方−別の回との相関")
ax.set_ylim(0, float(sub.dup_gap.max()) * 1.2)
ax.set_title("ほとんど同じ問題5問を足したときの見かけの上乗せ（各40回）", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1394_grid.png", SRC)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(by_added.to_string()); print(grid.to_string()); print(byn.to_string())
print(f"{time.time() - T0:.1f} 秒")
