"""1393 時間切れで後ろの問題まで届かない人がいると、無回答を誤りに数えた後ろの問題の正答率と見分ける力はどれだけずれるのか（問題の難しさ）

架空の会社の研修のあとの確認テスト（4択・40問・制限時間あり）。答える人の力・問題の難しさ・答える速さを作成者が置き、乱数で答えを作る。seed 1393
"""
import json
import time
from statistics import NormalDist
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, GREEN

T0 = time.time()
SEED = 1393
SRC = "出典：架空の確認テスト（作成者が置いた力・難しさ・答える速さからの乱数、seed 1393）"
J = 40
SIGMA_SPEED = 0.25


def make_test(rng, n, p_not, rho):
    th = rng.normal(0, 1, n)
    a = rng.uniform(0.8, 2.0, J)
    b = rng.normal(0, 1, J)                                   # 難しさは並び順と関係なし
    pc = 0.25 + 0.75 / (1 + np.exp(-1.7 * a * (th[:, None] - b)))
    full = (rng.random((n, J)) < pc).astype(float)            # 全員が最後まで答えたときの正誤
    z = rho * th + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, n)
    m = -SIGMA_SPEED * NormalDist().inv_cdf(p_not)            # 最後まで届かない人が p_not になる
    s = np.exp(m + SIGMA_SPEED * z)
    reached = np.minimum(J, np.floor(J * s)).astype(int)      # 届いた問題の数
    mask = np.arange(J)[None, :] < reached[:, None]
    return th, full, mask, reached


def disc(rng, sc, valid=None):
    """見分ける力：その問題を除いた合計の点で上位3分の1と下位3分の1に分け、正答率の差。valid は数える人の印。"""
    n = sc.shape[0]
    tot = sc.sum(1)
    out = np.empty(J)
    for j in range(J):
        idx = np.arange(n) if valid is None else np.flatnonzero(valid[:, j])
        rest = tot[idx] - sc[idx, j]
        o = idx[np.lexsort((rng.random(len(idx)), rest))]
        k3 = len(idx) // 3
        out[j] = sc[o[-k3:], j].mean() - sc[o[:k3], j].mean()
    return out


def one_rep(rng, n, p_not, rho):
    th, full, mask, reached = make_test(rng, n, p_not, rho)
    obs = full * mask                                          # 無回答を誤りに数える
    with np.errstate(invalid="ignore"):
        p_reach_only = (full * mask).sum(0) / mask.sum(0)
    return dict(
        p_true=full.mean(0), p_obs=obs.mean(0), p_reach=p_reach_only,
        d_true=disc(rng, full), d_obs=disc(rng, obs), d_reach=disc(rng, obs, valid=mask),
        reach_rate=mask.mean(0), finish=float((reached == J).mean()),
        th_not_finish=float(th[reached < J].mean()) if (reached < J).any() else np.nan,
    ), (th, full, mask, reached)


def run(rng, n, p_not, rho, reps):
    acc = {}
    fin = []
    for _ in range(reps):
        r, _ = one_rep(rng, n, p_not, rho)
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in acc.items()}


rng = np.random.default_rng(SEED)
N0, PNOT0, RHO0, REPS = 300, 0.3, 0.3, 200

# 1回目を data に
_, (th1, full1, mask1, reached1) = one_rep(np.random.default_rng(SEED + 1), N0, PNOT0, RHO0)
ans = pd.DataFrame(np.where(mask1, full1, np.nan), columns=[f"q{j+1:02d}" for j in range(J)])
ans.insert(0, "reached", reached1)
ans.insert(0, "person", np.arange(1, N0 + 1))
ans.to_csv(DATA / "answers_rep1.csv", index=False, float_format="%.0f")
rep1_info = dict(finish_pct=round(100 * float((reached1 == J).mean()), 2),
                 back_31_40_p_noanswer_wrong=round(float((full1 * mask1)[:, 30:].mean()), 4),
                 back_31_40_p_reached_only=round(float((full1 * mask1)[:, 30:].sum() / mask1[:, 30:].sum()), 4))

base = run(rng, N0, PNOT0, RHO0, REPS)
pos = pd.DataFrame(dict(
    position=np.arange(1, J + 1),
    reach_pct=(100 * base["reach_rate"].mean(0)).round(2),
    p_true=base["p_true"].mean(0).round(4), p_noanswer_wrong=base["p_obs"].mean(0).round(4), p_reached_only=np.nanmean(base["p_reach"], 0).round(4),
    d_true=base["d_true"].mean(0).round(4), d_noanswer_wrong=base["d_obs"].mean(0).round(4), d_reached_only=base["d_reach"].mean(0).round(4),
))
pos["p_gap_pt"] = (100 * (pos.p_noanswer_wrong - pos.p_true)).round(2)
pos["d_gap"] = (pos.d_noanswer_wrong - pos.d_true).round(4)
pos.to_csv(RES / "by_position.csv", index=False)


def block(res, lo, hi):
    sl = slice(lo - 1, hi)
    pt, po, pr = res["p_true"][:, sl].mean(), res["p_obs"][:, sl].mean(), np.nanmean(res["p_reach"][:, sl])
    dt, do, dr = res["d_true"][:, sl].mean(), res["d_obs"][:, sl].mean(), res["d_reach"][:, sl].mean()
    # 1回ごとの、後ろの10問の平均の差の範囲
    per_rep_dgap = (res["d_obs"][:, sl] - res["d_true"][:, sl]).mean(1)
    return dict(reach_pct=round(100 * float(res["reach_rate"][:, sl].mean()), 2),
                p_true=round(float(pt), 4), p_noanswer_wrong=round(float(po), 4), p_reached_only=round(float(pr), 4),
                p_gap_pt=round(100 * float(po - pt), 2), p_ratio=round(float(po / pt), 4), p_reached_only_gap_pt=round(100 * float(pr - pt), 2),
                d_true=round(float(dt), 4), d_noanswer_wrong=round(float(do), 4), d_reached_only=round(float(dr), 4),
                d_gap=round(float(do - dt), 4), d_ratio=round(float(do / dt), 4),
                d_gap_rep_min_max=[round(float(per_rep_dgap.min()), 4), round(float(per_rep_dgap.max()), 4)])


main = dict(
    setting=dict(items=J, options=4, n_people=N0, pct_not_finish=int(PNOT0 * 100), speed_ability_corr=RHO0, speed_spread=SIGMA_SPEED, reps=REPS),
    base=dict(finish_pct=round(100 * float(base["finish"].mean()), 2),
              rep1=rep1_info, front_1_10=block(base, 1, 10), back_31_40=block(base, 31, 40), last_item_40=block(base, 40, 40)),
)

# ---- 確かめ：届かない人の割合×速さと力の相関（各50回） ----
rows = []
for p_not in [0.1, 0.3, 0.5]:
    for rho in [-0.3, 0.0, 0.3, 0.6]:
        res = run(rng, N0, p_not, rho, 50)
        bk = block(res, 31, 40)
        rows.append(dict(pct_not_finish=int(p_not * 100), speed_ability_corr=rho, reach_pct_back10=bk["reach_pct"],
                         p_true=bk["p_true"], p_noanswer_wrong=bk["p_noanswer_wrong"], p_true_times_reach=round(bk["p_true"] * bk["reach_pct"] / 100, 4),
                         p_reached_only=bk["p_reached_only"], p_gap_pt=bk["p_gap_pt"],
                         p_reached_only_gap_pt=round(100 * (bk["p_reached_only"] - bk["p_true"]), 2),
                         d_true=bk["d_true"], d_noanswer_wrong=bk["d_noanswer_wrong"], d_reached_only=bk["d_reached_only"], d_gap=bk["d_gap"],
                         d_reached_only_gap=round(bk["d_reached_only"] - bk["d_true"], 4)))
grid = pd.DataFrame(rows)
grid.to_csv(RES / "grid.csv", index=False)
main["grid_summary"] = dict(
    combos=int(len(grid)),
    p_gap_pt=[float(grid.p_gap_pt.min()), float(grid.p_gap_pt.max())],
    d_gap=[float(grid.d_gap.min()), float(grid.d_gap.max())],
    combos_d_up=int((grid.d_gap > 0).sum()),
    p_reached_only_gap_pt=[float(grid.p_reached_only_gap_pt.min()), float(grid.p_reached_only_gap_pt.max())],
    d_reached_only_gap=[float(grid.d_reached_only_gap.min()), float(grid.d_reached_only_gap.max())],
)

# ---- 人数を変える（届かない30%・相関0.3、各50回） ----
nrows = []
for n in [50, 100, 300, 1000]:
    res = run(rng, n, PNOT0, RHO0, 50)
    bk = block(res, 31, 40)
    nrows.append(dict(n_people=n, p_gap_pt=bk["p_gap_pt"], d_true=bk["d_true"], d_noanswer_wrong=bk["d_noanswer_wrong"], d_gap=bk["d_gap"]))
byn = pd.DataFrame(nrows)
byn.to_csv(RES / "by_n.csv", index=False)
main["by_n"] = byn.to_dict("records")

with open(RES / "a1393_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# ---- 図1：正答率 ----
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(pos.position, 100 * pos.p_true, color=BLUE, lw=2.2, label="全員が最後まで答えたとき（本当）")
ax.plot(pos.position, 100 * pos.p_noanswer_wrong, color=ORANGE, lw=2.2, label="無回答を誤りに数える")
ax.plot(pos.position, 100 * pos.p_reached_only, color=GREEN, lw=1.6, ls="--", label="届いた人だけで数える")
ax.set_ylim(0, 100)
ax.set_xlabel("問題の位置（1〜40問目）")
ax.set_ylabel("正答率（%、200回の平均）")
ax.set_title("最後まで届かない人30%・速さと力の相関0.3：後ろの問題ほど正答率が低く出る", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "a1393_rate_by_position.png", SRC)

# ---- 図2：見分ける力 ----
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.plot(pos.position, pos.d_true, color=BLUE, lw=2.2, label="全員が最後まで答えたとき（本当）")
ax.plot(pos.position, pos.d_noanswer_wrong, color=ORANGE, lw=2.2, label="無回答を誤りに数える")
ax.plot(pos.position, pos.d_reached_only, color=GREEN, lw=1.6, ls="--", label="届いた人だけで数える")
ax.set_ylim(0, max(0.8, float(pos.d_noanswer_wrong.max()) + 0.05))
ax.set_xlabel("問題の位置（1〜40問目）")
ax.set_ylabel("見分ける力（上位3分の1−下位3分の1の正答率）")
ax.set_title("最後まで届かない人30%・速さと力の相関0.3：後ろの問題の見分ける力が高く出る", fontsize=12)
ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "a1393_disc_by_position.png", SRC)

# ---- 図3：確かめ ----
fig, ax = plt.subplots(figsize=(9, 4.8))
rhos = [-0.3, 0.0, 0.3, 0.6]
x = np.arange(3)
wd = 0.2
cols = [GRAY, BLUE, GREEN, ORANGE]
for i, rho in enumerate(rhos):
    v = grid[grid.speed_ability_corr == rho].sort_values("pct_not_finish").d_gap.values
    ax.bar(x + (i - 1.5) * wd, v, wd, color=cols[i], label=f"速さと力の相関 {rho:+.1f}".replace("-", "−").replace("+0.0", "0"))
    for xi, vi in zip(x, v):
        ax.text(xi + (i - 1.5) * wd, vi + (0.004 if vi >= 0 else -0.012), f"{vi:.4f}", ha="center", fontsize=7)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x, ["10%", "30%", "50%"])
ax.set_xlabel("最後まで届かない人の割合")
ax.set_ylabel("見分ける力のずれ（無回答を誤り−本当）")
ax.set_title("無回答を誤りに数えたときの、後ろの10問（31〜40問目）の見分ける力のずれ（各50回）", fontsize=12)
ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
save(fig, "a1393_grid.png", SRC, y=-0.16)

print(json.dumps(main, ensure_ascii=False, indent=1))
print(grid.to_string())
print(f"{time.time() - T0:.1f} 秒")
