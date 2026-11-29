"""1402 3チームが勝ち点で並んだとき、直接の対戦で決める決まりはどこまで決められるか（架空のリーグ、seed 1402）"""
import json
import time
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT

T0 = time.time()
SEED = 1402
N = 12
SRC = "出典：架空の大人の社内リーグ（作成者が置いた強さからの乱数、seed 1402）"
IU = np.triu(np.ones((N, N), bool), 1)
TRI = np.array(list(combinations(range(N), 3)))  # 220 組
STAGES = ["head_to_head_points", "head_to_head_goal_diff", "head_to_head_goals_for", "goal_diff", "goals_for", "lot"]
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def simulate(S, sig, g, R, rng):
    th = rng.normal(0, sig, (S, N))
    d = th[:, :, None] - th[:, None, :]
    lam_i, lam_j = g * np.exp(d / 2), g * np.exp(-d / 2)
    H = np.zeros((S, N, N), np.int32)
    GH = np.zeros((S, N, N), np.int32)
    off = ~np.eye(N, dtype=bool)
    for _ in range(R):
        gi = np.where(IU, rng.poisson(lam_i), 0)
        gj = np.where(IU, rng.poisson(lam_j), 0)
        G = gi + gj.transpose(0, 2, 1)
        GT = G.transpose(0, 2, 1)
        H += np.where(off, 3 * (G > GT) + (G == GT), 0)
        GH += G
    pts = H.sum(2)
    gf = GH.sum(2)
    return th, H, GH, pts, gf, gf - GH.sum(1)


def triples(S, sig, g, R, rng, chunk=10000):
    """ちょうど3チームが勝ち点で並んだ組を集める"""
    out = []
    n_ties4 = 0
    done = 0
    while done < S:
        s = min(chunk, S - done)
        th, H, GH, pts, gf, gd = simulate(s, sig, g, R, rng)
        cnt = (pts[:, :, None] == pts[:, None, :]).sum(2)
        n_ties4 += int((cnt >= 4).any(1).sum())
        a, b, c = TRI[:, 0], TRI[:, 1], TRI[:, 2]
        tied = (pts[:, a] == pts[:, b]) & (pts[:, a] == pts[:, c]) & (cnt[:, a] == 3)
        si, ti = np.where(tied)
        tm = TRI[ti]  # (n,3)
        x, y = tm[:, [0, 1, 2]], tm[:, [1, 2, 0]]
        z = tm[:, [2, 0, 1]]
        sv = si[:, None]
        mp = H[sv, x, y] + H[sv, x, z]
        mgf = GH[sv, x, y] + GH[sv, x, z]
        mga = GH[sv, y, x] + GH[sv, z, x]
        lot = rng.random(mp.shape)
        K = np.stack([mp, mgf - mga, mgf, gd[sv, x], gf[sv, x], lot], 2).astype(float)
        out.append(dict(K=K, th=th[sv, x], season=si + done, teams=tm, pts=pts[si, tm[:, 0]],
                        top=(pts[si, tm[:, 0]] == pts[si].max(1))))
        done += s
    cat = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    cat["n_season_any4"] = n_ties4
    return cat


def decide(K, cols):
    """cols の順に並べ、何段目で3チームの順が決まりきったか（0始まり）と、並べた順"""
    Kc = K[:, :, cols]
    n = len(Kc)
    stage = np.full(n, len(cols) - 1)
    found = np.zeros(n, bool)
    for k in range(1, len(cols) + 1):
        eq = np.zeros(n, bool)
        for p, q in [(0, 1), (0, 2), (1, 2)]:
            eq |= (Kc[:, p, :k] == Kc[:, q, :k]).all(1)
        new = ~eq & ~found
        stage[new] = k - 1
        found |= ~eq
    # 並べた順（大きい順）
    ahead = np.zeros((n, 3), int)  # 自分より上のチームの数
    for p, q in [(0, 1), (0, 2), (1, 2)]:
        dif = Kc[:, p] - Kc[:, q]
        first = np.argmax(dif != 0, 1)
        p_up = dif[np.arange(n), first] > 0
        ahead[:, q] += p_up
        ahead[:, p] += ~p_up
    best = np.argsort(ahead, 1, kind="stable")
    return stage, best


def summarize(cat, S):
    K, th = cat["K"], cat["th"]
    n = len(K)
    st_h, ord_h = decide(K, [0, 1, 2, 3, 4, 5])
    st_g, ord_g = decide(K, [3, 4, 5])
    true = np.argsort(-th, 1)
    mp = K[:, :, 0]
    all_eq = (mp[:, 0] == mp[:, 1]) & (mp[:, 1] == mp[:, 2])
    res = dict(
        seasons=int(S),
        triple_ties=int(n),
        triple_ties_per_season=round(n / S, 4),
        seasons_with_triple_tie=round(len(np.unique(cat["season"])) / S * 100, 2),
        seasons_with_four_or_more_tie=round(cat["n_season_any4"] / S * 100, 2),
        head_to_head_points_decided_all=round((st_h == 0).mean() * 100, 2),
        head_to_head_points_not_decided=round((st_h > 0).mean() * 100, 2),
        head_to_head_points_all_equal=round(all_eq.mean() * 100, 2),
        head_to_head_points_two_equal=round(((st_h > 0) & ~all_eq).mean() * 100, 2),
        head_to_head_stage_share={k: round((st_h == i).mean() * 100, 2) for i, k in enumerate(STAGES)},
        reached_overall_goal_diff_or_later=round((st_h >= 3).mean() * 100, 2),
        goal_diff_rule_stage_share={k: round((st_g == i).mean() * 100, 2) for i, k in enumerate(["goal_diff", "goals_for", "lot"])},
        whole_order_correct_head_to_head_rule=round((ord_h == true).all(1).mean() * 100, 2),
        whole_order_correct_goal_diff_rule=round((ord_g == true).all(1).mean() * 100, 2),
        whole_order_correct_lot=round(100 / 6, 2),
        first_correct_head_to_head_rule=round((ord_h[:, 0] == true[:, 0]).mean() * 100, 2),
        first_correct_goal_diff_rule=round((ord_g[:, 0] == true[:, 0]).mean() * 100, 2),
        first_correct_lot=round(100 / 3, 2),
        order_differs_between_rules=round((ord_h != ord_g).any(1).mean() * 100, 2),
        seasons_top_triple_tie=round(len(np.unique(cat["season"][cat["top"]])) / S * 100, 2),
        seasons_champion_differs=round(len(np.unique(cat["season"][cat["top"] & (ord_h[:, 0] != ord_g[:, 0])])) / S * 100, 2),
    )
    return res, st_h, ord_h, ord_g, true


rng = np.random.default_rng(SEED)
S0 = 60000
cat = triples(S0, 0.3, 1.3, 2, rng)
base, st_h, ord_h, ord_g, true = summarize(cat, S0)
cat1 = triples(S0, 0.3, 1.3, 1, rng)
one_rr, st_h1, *_ = summarize(cat1, S0)
mp1 = cat1["K"][:, :, 0]
one_rr["head_to_head_one_win_each_in_a_cycle"] = round(((mp1 == 3).all(1)).mean() * 100, 2)  # 1勝ずつで回った
one_rr["head_to_head_all_three_games_drawn"] = round(((mp1 == 2).all(1)).mean() * 100, 2)  # 3試合とも引き分け

# data：基本の最初の300組
rows = []
for i in range(min(300, len(cat["K"]))):
    for t in range(3):
        rows.append(dict(case=i + 1, season=int(cat["season"][i]) + 1, team_no=int(cat["teams"][i, t]) + 1,
                         points=int(cat["pts"][i]), true_strength=round(float(cat["th"][i, t]), 4),
                         head_to_head_points=int(cat["K"][i, t, 0]), head_to_head_goal_diff=int(cat["K"][i, t, 1]),
                         head_to_head_goals_for=int(cat["K"][i, t, 2]), goal_diff=int(cat["K"][i, t, 3]), goals_for=int(cat["K"][i, t, 4]),
                         place_by_head_to_head_rule=int(np.where(ord_h[i] == t)[0][0]) + 1,
                         place_by_goal_diff_rule=int(np.where(ord_g[i] == t)[0][0]) + 1,
                         true_place=int(np.where(true[i] == t)[0][0]) + 1,
                         head_to_head_rule_decided_at=STAGES[st_h[i]]))
pd.DataFrame(rows).to_csv(DATA / "triple_ties_300.csv", index=False)

# 確かめ：27通り
grid = []
for sig in [0.15, 0.3, 0.45]:
    for g in [0.9, 1.3, 1.8]:
        for R in [1, 2, 4]:
            r, *_ = summarize(triples(12000, sig, g, R, rng), 12000)
            grid.append(dict(strength_sd=sig, goals_mean=g, games_per_pair=R,
                             triple_ties_per_season=r["triple_ties_per_season"], triple_ties=r["triple_ties"],
                             head_to_head_points_not_decided=r["head_to_head_points_not_decided"], head_to_head_points_all_equal=r["head_to_head_points_all_equal"],
                             reached_overall_goal_diff_or_later=r["reached_overall_goal_diff_or_later"],
                             reached_lot=r["head_to_head_stage_share"]["lot"],
                             whole_order_correct_head_to_head_rule=r["whole_order_correct_head_to_head_rule"],
                             whole_order_correct_goal_diff_rule=r["whole_order_correct_goal_diff_rule"]))
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)

out = dict(base_setting=dict(teams=N, games_per_pair=2, games_among_three_tied_teams=6,
                           games_among_three_tied_teams_single_round_robin=3, strength_sd=0.3, goals_mean=1.3, home_advantage=0),
           base=base, single_round_robin=one_rr,
           grid_summary=dict(settings=len(grid), seasons_per_setting=12000,
                             head_to_head_points_not_decided_min=float(grid.head_to_head_points_not_decided.min()),
                             head_to_head_points_not_decided_max=float(grid.head_to_head_points_not_decided.max()),
                             head_to_head_points_all_equal_min=float(grid.head_to_head_points_all_equal.min()),
                             head_to_head_points_all_equal_max=float(grid.head_to_head_points_all_equal.max()),
                             reached_overall_goal_diff_or_later_min=float(grid.reached_overall_goal_diff_or_later.min()),
                             reached_overall_goal_diff_or_later_max=float(grid.reached_overall_goal_diff_or_later.max()),
                             reached_lot_max=float(grid.reached_lot.max()),
                             settings_goal_diff_rule_more_correct=int((grid.whole_order_correct_goal_diff_rule > grid.whole_order_correct_head_to_head_rule).sum()),
                             triple_ties_min=int(grid.triple_ties.min()),
                             # レビューで追加：並びのいちばん少ない通りで、決まりきらない割合が乱数でどれだけ振れるか（95%の幅の半分、ポイント）
                             not_decided_at_fewest_ties=float(grid.loc[grid.triple_ties.idxmin(), "head_to_head_points_not_decided"]),
                             not_decided_95_half_width_at_fewest_ties=round(float(1.96 * np.sqrt(grid.loc[grid.triple_ties.idxmin(), "head_to_head_points_not_decided"] / 100 * (1 - grid.loc[grid.triple_ties.idxmin(), "head_to_head_points_not_decided"] / 100) / grid.triple_ties.min()) * 100), 2),
                             not_decided_95_half_width_max=round(float((1.96 * np.sqrt(grid.head_to_head_points_not_decided / 100 * (1 - grid.head_to_head_points_not_decided / 100) / grid.triple_ties) * 100).max()), 2),
                             whole_order_correct_head_to_head_rule_min=float(grid.whole_order_correct_head_to_head_rule.min()),
                             whole_order_correct_head_to_head_rule_max=float(grid.whole_order_correct_head_to_head_rule.max()),
                             whole_order_correct_goal_diff_rule_min=float(grid.whole_order_correct_goal_diff_rule.min()),
                             whole_order_correct_goal_diff_rule_max=float(grid.whole_order_correct_goal_diff_rule.max()),
                             by_games_per_pair={int(R): dict(not_decided_min=float(x.head_to_head_points_not_decided.min()),
                                                             not_decided_max=float(x.head_to_head_points_not_decided.max()),
                                                             all_equal_min=float(x.head_to_head_points_all_equal.min()),
                                                             all_equal_max=float(x.head_to_head_points_all_equal.max()))
                                                for R, x in grid.groupby("games_per_pair")}))
with open(RES / "a1402_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)

# 図1：直接の対戦で決める決まりは、どの段で決まりきったか（2回総当たりと1回総当たり）
labs = ["直接の対戦の\n勝ち点", "直接の対戦の\n得失点差", "直接の対戦の\n総得点", "全体の\n得失点差", "全体の\n総得点", "抽選"]
fig, ax = plt.subplots(figsize=(7.6, 4))
x = np.arange(6)
v2 = [base["head_to_head_stage_share"][k] for k in STAGES]
v1 = [one_rr["head_to_head_stage_share"][k] for k in STAGES]
b2 = ax.bar(x - 0.2, v2, 0.4, color=BLUE, label="2回総当たり（直接の対戦は6試合）")
b1 = ax.bar(x + 0.2, v1, 0.4, color=ORANGE, label="1回総当たり（直接の対戦は3試合）")
for bars, vals in [(b2, v2), (b1, v1)]:
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 1, f"{v:g}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("3チームの並びの中の割合（%）")
ax.set_title("勝ち点で並んだ3チームの順が、決まりきった段")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1402_stages.png", SRC + "　12チーム・各60,000シーズン", y=-0.05)

# 図2：3チームの順がまるごと本当の強さの順だった割合
fig, ax = plt.subplots(figsize=(7.2, 4))
labs = ["抽選だけ\n（式どおり）", "直接の対戦で\n決める決まり", "得失点差で\n決める決まり"]
v = [base["whole_order_correct_lot"], base["whole_order_correct_head_to_head_rule"], base["whole_order_correct_goal_diff_rule"]]
vf = [base["first_correct_lot"], base["first_correct_head_to_head_rule"], base["first_correct_goal_diff_rule"]]
bb = ax.bar(x[:3] - 0.2, v, 0.4, color=[GRAY, ORANGE, BLUE], label="濃い棒：3チームの順がまるごと合った")
bf = ax.bar(x[:3] + 0.2, vf, 0.4, color=[LIGHT, LIGHT, LIGHT], edgecolor=[GRAY, ORANGE, BLUE], label="薄い棒：いちばん上のチームが合った")
for bars, vals in [(bb, v), (bf, vf)]:
    for b_, val in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 1, f"{val:g}%", ha="center", fontsize=9)
ax.set_xticks(x[:3]); ax.set_xticklabels(labs, fontsize=9)
ax.set_ylim(0, 100); ax.set_ylabel("割合（%）")
ax.set_title("並んだ3チームの順が、本当の強さの順と合った割合")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1402_correct.png", SRC + "　12チーム・2回総当たり・60,000シーズン", y=-0.05)

# 図3：27通り
fig, ax = plt.subplots(figsize=(7.2, 4))
for R, c, mk in [(1, ORANGE, "o"), (2, BLUE, "s"), (4, GREEN, "^")]:
    q = grid[grid.games_per_pair == R]
    ax.scatter(q.head_to_head_points_not_decided, q.reached_overall_goal_diff_or_later, color=c, marker=mk, s=36,
               label=f"どの2チームも{R}試合")
ax.set_xlim(0, 50); ax.set_ylim(0, 20)
ax.set_xlabel("直接の対戦の勝ち点で決まりきらなかった割合（%）")
ax.set_ylabel("全体の得失点差まで回った割合（%）")
ax.set_title("置き方27通り：決まりきらなかった割合")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a1402_grid.png", SRC + "　強さの散らばり・点の入りやすさ・試合数の27通り、各12,000シーズン")

print(json.dumps(base, ensure_ascii=False))
print(json.dumps(one_rr, ensure_ascii=False))
print(grid.to_string())
print("sec", round(time.time() - T0, 1))
