"""1403 強い相手と先に多く当たったチームは、途中の順位表でどれだけ下に出て、何節目で戻るか（架空のリーグ、seed 1403）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN

T0 = time.time()
SEED = 1403
N = 12
R1 = N - 1          # 1回目の総当たりの節の数
SRC = "出典：架空の地域の大人のリーグ（作成者が置いた強さと日程からの乱数、seed 1403）"

# 輪の形で回す日程（位置0を固定し、ほかを1つずつ回す）
POS_PAIRS = np.zeros((R1, N // 2, 2), int)
ring = list(range(1, N))
for r in range(R1):
    arr = [0] + ring[r:] + ring[:r]
    POS_PAIRS[r] = [(arr[i], arr[N - 1 - i]) for i in range(N // 2)]
T_OPP_POS = POS_PAIRS[:, 0, 1]  # 位置0のチームの各節の相手の位置


def strengths(sig):
    h = sig / np.sqrt((N + 1) / (3 * (N - 1)))  # 等間隔で標準偏差が sig になる幅
    return np.linspace(h, -h, N)  # 0 番が本当の1位


def run(S, sig, t_rank, k, scenario, second, rng, g=1.3):
    """t_rank 位のチーム T の日程を scenario（front・back・random）で組む。second は mirror か reverse"""
    th = strengths(sig)
    T = t_rank - 1
    others = np.array([i for i in range(N) if i != T])  # 強い順
    strong, weak = others[:k], others[k:]
    ps = rng.permuted(np.tile(strong, (S, 1)), axis=1)
    pw = rng.permuted(np.tile(weak, (S, 1)), axis=1)
    if scenario == "front":
        order = np.concatenate([ps, pw], 1)
    elif scenario == "back":
        order = np.concatenate([pw, ps], 1)
    else:
        order = rng.permuted(np.tile(others, (S, 1)), axis=1)
    team_of_pos = np.zeros((S, N), int)
    team_of_pos[:, 0] = T
    team_of_pos[np.arange(S)[:, None], T_OPP_POS[None, :]] = order
    first = team_of_pos[:, POS_PAIRS]  # (S, 11, 6, 2)
    sched = np.concatenate([first, first if second == "mirror" else first[:, ::-1]], 1)  # (S, 22, 6, 2)
    a, b = sched[..., 0], sched[..., 1]
    d = th[a] - th[b]
    ga, gb = rng.poisson(g * np.exp(d / 2)), rng.poisson(g * np.exp(-d / 2))
    nr = sched.shape[1]
    pts = np.zeros((S, nr, N)); gf = np.zeros((S, nr, N)); gag = np.zeros((S, nr, N))
    si = np.arange(S)[:, None, None]
    ri = np.arange(nr)[None, :, None]
    # どのチームも1節に1試合なので、足し込みは代入でよい
    pts[si, ri, a] = 3 * (ga > gb) + (ga == gb)
    pts[si, ri, b] = 3 * (gb > ga) + (ga == gb)
    gf[si, ri, a] = ga; gf[si, ri, b] = gb
    gag[si, ri, a] = gb; gag[si, ri, b] = ga
    P, F, A = pts.cumsum(1), gf.cumsum(1), gag.cumsum(1)
    key = P * 1e6 + (F - A + 500) * 1e3 + F + rng.random(P.shape) * 0.5  # 勝ち点→得失点差→総得点→抽選
    pos = 1 + (key > key[:, :, T:T + 1]).sum(2)  # T の順位（S, 22）
    opp_strength = th[order]  # T の相手の強さ（1回目の総当たり）
    return dict(pos=pos, pts=P[:, :, T], opp=opp_strength, sched=sched, P=P, F=F, A=A, th=th)


def by_round(o):
    return dict(mean_position=o["pos"].mean(0), lower_half=(o["pos"] >= 7).mean(0) * 100,
                mean_points=o["pts"].mean(0))


rng = np.random.default_rng(SEED)
S0 = 20000
BASE = dict(sig=0.3, t_rank=4, k=5)
rows = []
runs = {}
for second in ["mirror", "reverse"]:
    for sc in ["front", "random", "back"]:
        o = run(S0, **BASE, scenario=sc, second=second, rng=rng)
        runs[(sc, second)] = o
        br = by_round(o)
        for r in range(22):
            rows.append(dict(second_half=second, schedule=sc, round=r + 1,
                             mean_position=round(float(br["mean_position"][r]), 3),
                             lower_half_share=round(float(br["lower_half"][r]), 2),
                             mean_points=round(float(br["mean_points"][r]), 3)))
rb = pd.DataFrame(rows)
rb.to_csv(RES / "by_round.csv", index=False)


def gap_stats(front, rand, k):
    gap = front["mean_position"] - rand["mean_position"]
    worst = int(np.argmax(gap[:R1]))
    back_r = next((r for r in range(worst, R1) if gap[r] < 0.5), None)
    return gap, worst, back_r


m = {sc: rb[(rb.second_half == "mirror") & (rb.schedule == sc)].reset_index(drop=True) for sc in ["front", "random", "back"]}
v = {sc: rb[(rb.second_half == "reverse") & (rb.schedule == sc)].reset_index(drop=True) for sc in ["front", "random", "back"]}
gap = (m["front"].mean_position - m["random"].mean_position).round(3)
worst = int(gap[:R1].idxmax())
back_r = next(r for r in range(worst, R1) if gap[r] < 0.5)
worst2 = int(gap[R1:].idxmax())
gap_v = (v["front"].mean_position - v["random"].mean_position).round(3)
best_v = int(gap_v[R1:].idxmin())

# 試合の相手の強さと途中の順位（でたらめな日程）
o = runs[("random", "mirror")]
k5 = o["opp"][:, :5].mean(1)
q = np.quantile(k5, [0.1, 0.9])
pos5 = o["pos"][:, 4]

base = dict(
    setting=dict(teams=N, games_per_pair=2, rounds=22, rounds_in_one_round_robin=R1, games_in_one_round_robin=N * (N - 1) // 2, strength_sd=0.3, strength_spacing="equal", goals_mean=1.3,
                 home_advantage=0, team_true_rank=4, strong_opponents_first=5, seasons_per_schedule=S0,
                 strong_opponent_true_ranks=[1, 2, 3, 5, 6], back_schedule_strong_rounds=[7, 8, 9, 10, 11],
                 lower_half_from_position=7, gap_threshold_places=0.5),
    mirror=dict(
        worst_round=worst + 1,
        front_mean_position_at_worst=float(m["front"].mean_position[worst]),
        random_mean_position_at_worst=float(m["random"].mean_position[worst]),
        gap_at_worst=float(gap[worst]),
        front_points_at_worst=float(m["front"].mean_points[worst]),
        random_points_at_worst=float(m["random"].mean_points[worst]),
        front_lower_half_at_worst=float(m["front"].lower_half_share[worst]),
        random_lower_half_at_worst=float(m["random"].lower_half_share[worst]),
        first_round_gap_below_half_place=back_r + 1,
        gap_at_round_11=float(gap[R1 - 1]),
        gap_at_round_22=float(gap[21]),
        second_half_worst_round=worst2 + 1,
        second_half_gap_at_worst=float(gap[worst2]),
        back_mean_position_at_worst=float(m["back"].mean_position[worst]),
        back_mean_position_at_round_10=float(m["back"].mean_position[9]),
        random_mean_position_at_round_10=float(m["random"].mean_position[9]),
        random_mean_position_at_round_22=float(m["random"].mean_position[21]),
        random_lower_half_at_round_22=float(m["random"].lower_half_share[21]),
    ),
    reverse=dict(
        gap_at_round_11=float(gap_v[R1 - 1]),
        most_above_round=best_v + 1,
        gap_at_most_above=float(gap_v[best_v]),
        gap_at_round_22=float(gap_v[21]),
    ),
    random_schedule_round5=dict(
        hardest_tenth_mean_position=round(float(pos5[k5 >= q[1]].mean()), 3),
        easiest_tenth_mean_position=round(float(pos5[k5 <= q[0]].mean()), 3),
        all_mean_position=round(float(pos5.mean()), 3),
    ),
)

# 確かめ：27通り（後半は前半と同じ順）
grid = []
for sig in [0.15, 0.3, 0.45]:
    for tr in [2, 4, 7]:
        for k in [3, 5, 7]:
            f = by_round(run(3000, sig, tr, k, "front", "mirror", rng))
            ra = by_round(run(3000, sig, tr, k, "random", "mirror", rng))
            gp = f["mean_position"] - ra["mean_position"]
            w = int(np.argmax(gp[:R1]))
            br_ = next((r for r in range(w, R1) if gp[r] < 0.5), None)
            grid.append(dict(strength_sd=sig, team_true_rank=tr, strong_opponents_first=k, worst_round=w + 1,
                             gap_at_worst=round(float(gp[w]), 3),
                             front_mean_position_at_worst=round(float(f["mean_position"][w]), 3),
                             random_mean_position_at_worst=round(float(ra["mean_position"][w]), 3),
                             front_lower_half_at_worst=round(float(f["lower_half"][w]), 2),
                             random_lower_half_at_worst=round(float(ra["lower_half"][w]), 2),
                             first_round_gap_below_half_place=None if br_ is None else br_ + 1,
                             gap_at_round_11=round(float(gp[R1 - 1]), 3),
                             second_half_gap_max=round(float(gp[R1:].max()), 3)))
grid = pd.DataFrame(grid)
grid.to_csv(RES / "grid.csv", index=False)
base["grid_summary"] = dict(
    settings=len(grid), seasons_per_schedule_per_setting=3000,
    gap_at_worst_min=float(grid.gap_at_worst.min()), gap_at_worst_max=float(grid.gap_at_worst.max()),
    worst_round_min=int(grid.worst_round.min()), worst_round_max=int(grid.worst_round.max()),
    settings_worst_round_equals_strong_opponents_first=int((grid.worst_round == grid.strong_opponents_first).sum()),
    first_round_gap_below_half_place_min=int(grid.first_round_gap_below_half_place.min()),
    first_round_gap_below_half_place_max=int(grid.first_round_gap_below_half_place.max()),
    gap_at_round_11_abs_max=float(grid.gap_at_round_11.abs().max()),
    second_half_gap_max_min=float(grid.second_half_gap_max.min()),
    second_half_gap_max_max=float(grid.second_half_gap_max.max()),
    by_strength_sd={str(s): dict(gap_at_worst_min=float(x.gap_at_worst.min()), gap_at_worst_max=float(x.gap_at_worst.max()))
                    for s, x in grid.groupby("strength_sd")})
with open(RES / "a1403_main.json", "w", encoding="utf-8") as f:
    json.dump(base, f, ensure_ascii=False, indent=1)

# data：強い相手を先に当てた日程の1シーズン分の T の歩み
o = runs[("front", "mirror")]
names = [chr(65 + i) for i in range(N)]
sched0 = o["sched"][0]
rows = []
for r in range(22):
    for a_, b_ in sched0[r]:
        if 3 in (a_, b_):
            opp = b_ if a_ == 3 else a_
            rows.append(dict(round=r + 1, opponent=names[opp], opponent_true_rank=int(opp) + 1,
                             points_so_far=int(o["P"][0, r, 3]), position=int(o["pos"][0, r])))
pd.DataFrame(rows).to_csv(DATA / "team_d_front_one_season.csv", index=False)

# 図1：T の途中の順位の平均（後半は前半と同じ順）
x = np.arange(1, 23)
fig, ax = plt.subplots(figsize=(7.6, 4.2))
for sc, c, lab in [("front", ORANGE, "強い5チームと先に当たる"), ("random", GRAY, "当たる順はでたらめ"), ("back", BLUE, "強い5チームと後に当たる")]:
    ax.plot(x, m[sc].mean_position, color=c, marker="o", ms=3.5, label=lab)
ax.axhline(4, color=GREEN, ls="--", lw=1)
ax.text(1, 3.8, "本当の4位", color=GREEN, va="bottom", fontsize=9)
ax.axvline(11.5, color=GRAY, lw=0.8, ls=":")
ax.set_ylim(9, 1)
ax.set_xticks([1, 5, 11, 16, 22])
ax.set_xlabel("節（11節までで全チームと1回ずつ当たる。後半は前半と同じ順）")
ax.set_ylabel("途中の順位の平均（上ほど上位）")
ax.set_title("本当の4位のチームの、途中の順位の平均")
ax.legend(fontsize=9, frameon=False, loc="lower right")
save(fig, "a1403_position_by_round.png", SRC + "　12チーム・2回総当たり・各20,000シーズン", y=-0.05)

# 図2：下半分（7位以下）にいたシーズンの割合
fig, ax = plt.subplots(figsize=(7.6, 4))
for sc, c, lab in [("front", ORANGE, "強い5チームと先に当たる"), ("random", GRAY, "当たる順はでたらめ")]:
    ax.plot(x, m[sc].lower_half_share, color=c, marker="o", ms=3.5, label=lab)
ax.set_ylim(0, 100)
ax.set_xticks([1, 5, 11, 16, 22])
ax.set_xlabel("節")
ax.set_ylabel("7位以下にいたシーズン（%）")
ax.set_title("本当の4位のチームが、途中で下半分にいた割合")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1403_lower_half.png", SRC + "　12チーム・2回総当たり・各20,000シーズン", y=-0.05)

# 図3：27通り（いちばん離れた節の、でたらめな日程との差）
fig, ax = plt.subplots(figsize=(7.6, 4))
labels = []
xs = np.arange(9)
for j, (sig, c) in enumerate([(0.15, GREEN), (0.3, BLUE), (0.45, ORANGE)]):
    q = grid[grid.strength_sd == sig]
    ax.bar(xs + (j - 1) * 0.27, q.gap_at_worst, 0.27, color=c, label=f"強さの散らばり{sig}")
labels = [f"{r}位・{k}チーム" for r in [2, 4, 7] for k in [3, 5, 7]]
ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
ax.set_ylim(0, max(3.5, grid.gap_at_worst.max() + 0.3))
ax.set_ylabel("でたらめな日程より下に出た幅（位）")
ax.set_xlabel("本当の順位・先に当てた強いチームの数")
ax.set_title("置き方27通り：いちばん離れた節での下がり")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1403_grid.png", SRC + "　27通り、各3,000シーズン", y=-0.12)

print(json.dumps(base, ensure_ascii=False, indent=0))
print(grid.to_string())
print("sec", round(time.time() - T0, 1))
