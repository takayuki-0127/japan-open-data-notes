"""1401 勝ち点で並んだ2チームを、得失点差で決めるか、直接の対戦の成績で決めるか（架空のリーグ、seed 1401）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN

T0 = time.time()
SEED = 1401
N = 12
SRC = "出典：架空の大人の社内リーグ（作成者が置いた強さからの乱数、seed 1401）"
IU = np.triu(np.ones((N, N), bool), 1)
PI, PJ = np.where(IU)  # 66 組


def simulate(S, sig, g, R, rng):
    """S シーズン。どの2チームも R 試合。本拠地の有利なし。"""
    th = rng.normal(0, sig, (S, N))
    d = th[:, :, None] - th[:, None, :]
    lam_i, lam_j = g * np.exp(d / 2), g * np.exp(-d / 2)
    H = np.zeros((S, N, N), np.int32)   # i が j から取った勝ち点
    GH = np.zeros((S, N, N), np.int32)  # i が j から取った点
    draws = 0
    for _ in range(R):
        gi = np.where(IU, rng.poisson(lam_i), 0)
        gj = np.where(IU, rng.poisson(lam_j), 0)
        G = gi + gj.transpose(0, 2, 1)
        off = ~np.eye(N, dtype=bool)
        P = np.where(off, 3 * (G > G.transpose(0, 2, 1)) + (G == G.transpose(0, 2, 1)), 0)
        GH += G
        H += P
        draws += ((gi == gj) & IU).sum()
    pts = H.sum(2)
    gf = GH.sum(2)
    gd = gf - GH.sum(1)
    return dict(th=th, H=H, GH=GH, pts=pts, gf=gf, gd=gd, draw_share=draws / (S * R * IU.sum()))


def compare(sim, rng):
    th, H, GH, pts, gf, gd = (sim[k] for k in ["th", "H", "GH", "pts", "gf", "gd"])
    S = th.shape[0]
    cnt = (pts[:, :, None] == pts[:, None, :]).sum(2)
    pi, pj = pts[:, PI], pts[:, PJ]
    tied = (pi == pj) & (cnt[:, PI] == 2)            # ちょうど2チームの並び
    lot = rng.random(tied.shape) < 0.5                  # 抽選（両方の決まりで共通）
    sgn = lambda a: np.sign(a).astype(int)
    d_gd, d_gf = sgn(gd[:, PI] - gd[:, PJ]), sgn(gf[:, PI] - gf[:, PJ])
    d_lot = np.where(lot, 1, -1)
    # 決まり A：得失点差 → 総得点 → 抽選
    a = np.where(d_gd != 0, d_gd, np.where(d_gf != 0, d_gf, d_lot))
    step_a = np.where(d_gd != 0, 0, np.where(d_gf != 0, 1, 2))
    # 決まり B：直接の対戦の勝ち点 → 直接の対戦の得失点差 → 得失点差 → 総得点 → 抽選
    hp = sgn(H[:, PI, PJ] - H[:, PJ, PI])
    hg = sgn(GH[:, PI, PJ] - GH[:, PJ, PI])
    b = np.where(hp != 0, hp, np.where(hg != 0, hg, a))
    step_b = np.where(hp != 0, 0, np.where(hg != 0, 1, 2 + step_a))
    true = sgn(th[:, PI] - th[:, PJ])
    m = tied
    nt = m.sum()
    dis = m & (a != b)
    top = m & (pi == pts.max(1, keepdims=True))
    res = dict(
        seasons=int(S),
        draw_share=round(float(sim["draw_share"]) * 100, 2),
        tied_pairs_per_season=round(nt / S, 3),
        seasons_with_tied_pair=round(m.any(1).mean() * 100, 2),
        disagree_share=round(dis.sum() / nt * 100, 2),
        seasons_with_disagree=round(dis.any(1).mean() * 100, 2),
        seasons_top_tied=round(top.any(1).mean() * 100, 2),
        seasons_champion_differs=round((top & (a != b)).any(1).mean() * 100, 2),
        correct_lot_only=50,
        correct_goal_diff_rule=round((a == true)[m].mean() * 100, 2),
        correct_head_to_head_rule=round((b == true)[m].mean() * 100, 2),
        correct_goal_diff_rule_when_disagree=round((a == true)[dis].mean() * 100, 2) if dis.any() else None,
        correct_head_to_head_rule_when_disagree=round((b == true)[dis].mean() * 100, 2) if dis.any() else None,
        head_to_head_step_share={k: round((step_b[m] == i).mean() * 100, 2) for i, k in enumerate(
            ["head_to_head_points", "head_to_head_goal_diff", "goal_diff", "goals_for", "lot"])},
        goal_diff_step_share={k: round((step_a[m] == i).mean() * 100, 2) for i, k in enumerate(
            ["goal_diff", "goals_for", "lot"])},
        correct_head_to_head_when_decided_by_head_to_head_points=round((b == true)[m & (step_b == 0)].mean() * 100, 2),
        correct_goal_diff_when_head_to_head_decided_by_head_to_head_points=round((a == true)[m & (step_b == 0)].mean() * 100, 2),
    )
    return res, dict(tied=tied, a=a, b=b, true=true, step_b=step_b)


rng = np.random.default_rng(SEED)
BASE = dict(sig=0.3, g=1.3, R=2)
sim = simulate(20000, **BASE, rng=rng)
base, det = compare(sim, rng)

# 1回分のシーズン（data）
s0 = int(np.argmax((det["tied"] & (det["a"] != det["b"])).any(1)))  # 2つの決まりが食い違った最初のシーズン
order = np.argsort(-sim["th"][s0])
true_rank = np.empty(N, int); true_rank[order] = np.arange(1, N + 1)
names = [chr(65 + k) for k in range(N)]
one = pd.DataFrame(dict(team=names, true_strength=np.round(sim["th"][s0], 4), true_rank=true_rank,
                        points=sim["pts"][s0], goals_for=sim["gf"][s0], goal_diff=sim["gd"][s0]))
one = one.sort_values(["points", "goal_diff", "goals_for"], ascending=False)
one.to_csv(DATA / "season_one.csv", index=False)
pairs = []
for k in np.where(det["tied"][s0])[0]:
    i, j = PI[k], PJ[k]
    pairs.append(dict(team_1=names[i], team_2=names[j], points=int(sim["pts"][s0, i]),
                      head_to_head_points_1=int(sim["H"][s0, i, j]), head_to_head_points_2=int(sim["H"][s0, j, i]),
                      goal_diff_1=int(sim["gd"][s0, i]), goal_diff_2=int(sim["gd"][s0, j]),
                      ahead_by_goal_diff_rule=names[i] if det["a"][s0, k] > 0 else names[j],
                      ahead_by_head_to_head_rule=names[i] if det["b"][s0, k] > 0 else names[j],
                      truly_stronger=names[i] if det["true"][s0, k] > 0 else names[j]))
pd.DataFrame(pairs).to_csv(DATA / "season_one_tied_pairs.csv", index=False)

# 確かめ：27通り
rows = []
for sig in [0.15, 0.3, 0.45]:
    for g in [0.9, 1.3, 1.8]:
        for R in [1, 2, 4]:
            r, _ = compare(simulate(4000, sig, g, R, rng), rng)
            rows.append(dict(strength_sd=sig, goals_mean=g, games_per_pair=R, draw_share=r["draw_share"],
                             tied_pairs_per_season=r["tied_pairs_per_season"], disagree_share=r["disagree_share"],
                             correct_goal_diff_rule=r["correct_goal_diff_rule"], correct_head_to_head_rule=r["correct_head_to_head_rule"],
                             correct_goal_diff_rule_when_disagree=r["correct_goal_diff_rule_when_disagree"],
                             decided_by_head_to_head_points=r["head_to_head_step_share"]["head_to_head_points"],
                             correct_head_to_head_when_decided_by_head_to_head_points=r["correct_head_to_head_when_decided_by_head_to_head_points"],
                             seasons_champion_differs=r["seasons_champion_differs"]))
grid = pd.DataFrame(rows)
grid["goal_diff_minus_head_to_head"] = (grid["correct_goal_diff_rule"] - grid["correct_head_to_head_rule"]).round(2)
grid.to_csv(RES / "grid.csv", index=False)

out = dict(base_setting=dict(teams=N, games_per_pair=2, games_per_team=2 * (N - 1), games_per_team_outside_the_pair=2 * (N - 2),
                           strength_sd=0.3, goals_mean=1.3, home_advantage=0), base=base,
           grid_summary=dict(
               settings=len(grid), seasons_per_setting=4000,
               disagree_share_min=float(grid.disagree_share.min()), disagree_share_max=float(grid.disagree_share.max()),
               goal_diff_minus_head_to_head_min=float(grid.goal_diff_minus_head_to_head.min()), goal_diff_minus_head_to_head_max=float(grid.goal_diff_minus_head_to_head.max()),
               settings_goal_diff_better=int((grid.goal_diff_minus_head_to_head > 0).sum()),
               correct_head_to_head_when_decided_by_head_to_head_points_min=float(grid.correct_head_to_head_when_decided_by_head_to_head_points.min()),
               correct_head_to_head_when_decided_by_head_to_head_points_max=float(grid.correct_head_to_head_when_decided_by_head_to_head_points.max()),
               correct_goal_diff_rule_when_disagree_min=float(grid.correct_goal_diff_rule_when_disagree.min()),
               correct_goal_diff_rule_when_disagree_max=float(grid.correct_goal_diff_rule_when_disagree.max()),
               by_games_per_pair={int(R): dict(disagree_share_min=float(x.disagree_share.min()),
                                               disagree_share_max=float(x.disagree_share.max()),
                                               goal_diff_minus_head_to_head_min=float(x.goal_diff_minus_head_to_head.min()),
                                               goal_diff_minus_head_to_head_max=float(x.goal_diff_minus_head_to_head.max()))
                                  for R, x in grid.groupby("games_per_pair")}))
with open(RES / "a1401_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# 図1：本当に強いほうを上にした割合
fig, ax = plt.subplots(figsize=(7.2, 4))
labels = ["抽選だけ", "直接の対戦\n（並び全体）", "得失点差\n（並び全体）", "直接の対戦\n（食い違った\n並びだけ）", "得失点差\n（食い違った\n並びだけ）"]
vals = [50, base["correct_head_to_head_rule"], base["correct_goal_diff_rule"], base["correct_head_to_head_rule_when_disagree"], base["correct_goal_diff_rule_when_disagree"]]
cols = [GRAY, ORANGE, BLUE, ORANGE, BLUE]
bars = ax.bar(range(5), vals, color=cols)
for b_, v in zip(bars, vals):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 1.2, f"{v:g}%", ha="center", fontsize=10)
ax.set_xticks(range(5)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("本当に強いほうを上にした割合（%）")
ax.set_title("勝ち点で並んだ2チーム：本当に強いほうを上にした割合")
save(fig, "a1401_correct.png", SRC + "　12チーム・2回総当たり・20,000シーズン", y=-0.05)

# 図2：直接の対戦の決まりは、どこで決まったか
fig, ax = plt.subplots(figsize=(7.2, 3.8))
st = base["head_to_head_step_share"]
labs = ["直接の対戦の\n勝ち点", "直接の対戦の\n得失点差", "全体の\n得失点差", "総得点", "抽選"]
v2 = [st[k] for k in ["head_to_head_points", "head_to_head_goal_diff", "goal_diff", "goals_for", "lot"]]
bars = ax.bar(range(5), v2, color=[ORANGE, ORANGE, BLUE, BLUE, GRAY])
for b_, v in zip(bars, v2):
    ax.text(b_.get_x() + b_.get_width() / 2, v + 1, f"{v:g}%", ha="center", fontsize=10)
ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("並びの中の割合（%）")
ax.set_title("直接の対戦で決める決まりで、順が決まった段")
save(fig, "a1401_head_to_head_steps.png", SRC + "　12チーム・2回総当たり・20,000シーズン")

# 図3：27通りの、得失点差と直接の対戦の当たりの差
fig, ax = plt.subplots(figsize=(7.2, 4))
for R, c, mk in [(1, GREEN, "o"), (2, BLUE, "s"), (4, ORANGE, "^")]:
    x = grid[grid.games_per_pair == R]
    ax.scatter(x.disagree_share, x.goal_diff_minus_head_to_head, color=c, marker=mk, label=f"どの2チームも{R}試合", s=36)
ax.axhline(0, color=GRAY, lw=1)
ax.set_xlim(0, max(60, grid.disagree_share.max() + 5))
ax.set_xlabel("2つの決まりで順が食い違った並びの割合（%）")
ax.set_ylabel("当たりの差（得失点差−直接の対戦、ポイント）")
ax.set_title("置き方27通り：得失点差の決まりの当たりの上回り")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1401_grid.png", SRC + "　強さの散らばり・点の入りやすさ・試合数の27通り、各4,000シーズン")

print(json.dumps(base, ensure_ascii=False))
print(grid.to_string())
print("sec", round(time.time() - T0, 1))
