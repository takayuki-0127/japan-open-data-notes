"""1571 前の大会の成績でシードを付けると、くじと比べて何が動くか（勝ち抜き戦）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1571
SRC = "出典：架空の大人の大会16チーム（作成者が乱数で作成、seed 1571）"
N_TEAM, SPREAD, REPS, NOISE = 16, 0.6, 20000, 0.6
SEED_ORDER16 = np.array([1, 16, 8, 9, 4, 13, 5, 12, 2, 15, 7, 10, 3, 14, 6, 11]) - 1  # 829 と同じ並べ方（1位と2位は別の半分）


def dfround(df, k=2):
    """表の丸め（json と同じ Python の round を使う）"""
    return df.apply(lambda c: c.map(lambda v: round(float(v), k)) if c.dtype.kind == "f" else c)


def p_win(d):
    return 1 / (1 + np.exp(-d))


def knockout(rng, S, order):
    """order: 枠→チーム。各チームの勝ち進んだ回（0=1回戦で負け…4=優勝）を返す"""
    reps = S.shape[0]
    rows = np.arange(reps)[:, None]
    out = np.full((reps, N_TEAM), 4)
    idx = order.copy()
    r = 0
    while idx.shape[1] > 1:
        a, b = idx[:, 0::2], idx[:, 1::2]
        win_a = rng.random(a.shape) < p_win(S[rows, a] - S[rows, b])
        out[rows, np.where(win_a, b, a)] = r
        idx = np.where(win_a, a, b)
        r += 1
    return out


def draw_order(rng, reps):
    return np.argsort(rng.random((reps, N_TEAM)), axis=1)


def seed4_order(rng, seed_rank):
    """seed_rank: (reps,16) シードの順位（0=1位）。1位を山1、2位を山4、3位・4位を山2・山3にくじで、山の中の枠もくじ。
    残り12チームは残りの枠にくじ。1位と2位は決勝まで、1〜4位は準決勝まで当たらない"""
    reps = seed_rank.shape[0]
    by = np.argsort(seed_rank, axis=1)  # シード順→チーム
    u = rng.random((reps, 4))
    s1 = (u[:, 0] * 4).astype(int)
    s2 = 12 + (u[:, 1] * 4).astype(int)
    swap = rng.random(reps) < 0.5
    s3 = np.where(swap, 8, 4) + (u[:, 2] * 4).astype(int)
    s4 = np.where(swap, 4, 8) + (u[:, 3] * 4).astype(int)
    order = np.full((reps, N_TEAM), -1)
    r = np.arange(reps)
    order[r, s1], order[r, s2], order[r, s3], order[r, s4] = by[:, 0], by[:, 1], by[:, 2], by[:, 3]
    # 残りの12枠にシード5位以下をくじで
    free = order < 0
    key = np.where(free, rng.random((reps, N_TEAM)), 9)
    slots = np.argsort(key, axis=1)[:, :12]
    order[r[:, None], slots] = by[:, 4:]
    return order


def full_seed_order(seed_rank):
    by = np.argsort(seed_rank, axis=1)
    return by[:, SEED_ORDER16]


def to_rank(score):
    return np.argsort(np.argsort(-score, axis=1), axis=1)


def evaluate(S, out):
    rank = to_rank(S)
    reps = S.shape[0]
    r = np.arange(reps)
    t1 = np.argmin(rank, axis=1)
    champ = np.argmax(out == 4, axis=1)
    top4 = rank < 4
    sf_top4 = ((out >= 2) & top4).sum(axis=1)
    t2 = np.argmax(rank == 1, axis=1)
    return {
        "rank1_champion_pct": 100 * np.mean(champ == t1),
        "rank1_reach_final_pct": 100 * np.mean(out[r, t1] >= 3),
        "rank1_reach_sf_pct": 100 * np.mean(out[r, t1] >= 2),
        "top4_in_sf_mean": float(sf_top4.mean()),
        "top4_all_in_sf_pct": 100 * np.mean(sf_top4 == 4),
        "final_rank1_vs_rank2_pct": 100 * np.mean((out[r, t1] >= 3) & (out[r, t2] >= 3)),
        "champion_true_rank_mean": float(rank[r, champ].mean() + 1),
    }


SLOTS = np.arange(N_TEAM)
MASKS = [((SLOTS[:, None] // (2 ** r)) == ((SLOTS[None, :] // (2 ** r)) ^ 1)).astype(float) for r in range(4)]


def exact_eval(S, order):
    """組み合わせ表から、各チームが各回まで勝ち進む確率を式で計算する（試合の乱数の振れを除いた値）"""
    reps = S.shape[0]
    rows = np.arange(reps)[:, None]
    Ss = S[rows, order]  # 枠の順の強さ
    W = p_win(Ss[:, :, None] - Ss[:, None, :])
    P = [np.ones((reps, N_TEAM))]
    for r in range(4):
        P.append(P[-1] * np.einsum("nij,nj,ij->ni", W, P[-1], MASKS[r]))
    rk = to_rank(Ss)  # 枠ごとの本当の順位
    top4 = rk < 4
    r = np.arange(reps)
    s1 = np.argmin(rk, axis=1)
    s2 = np.argmax(rk == 1, axis=1)
    q = np.where(top4, SLOTS[None, :] // 4, -1)
    distinct_q = np.array([len(set(x[x >= 0])) == 4 for x in q])
    all4 = np.where(distinct_q, np.prod(np.where(top4, P[2], 1.0), axis=1), 0.0)
    diff_half = (s1 // 8) != (s2 // 8)
    return {
        "rank1_champion_pct": 100 * P[4][r, s1].mean(),
        "rank1_reach_final_pct": 100 * P[3][r, s1].mean(),
        "rank1_reach_sf_pct": 100 * P[2][r, s1].mean(),
        "top4_in_sf_mean": float((P[2] * top4).sum(axis=1).mean()),
        "top4_all_in_sf_pct": 100 * all4.mean(),
        "final_rank1_vs_rank2_pct": 100 * np.mean(np.where(diff_half, P[3][r, s1] * P[3][r, s2], 0.0)),
        "champion_true_rank_mean": float((P[4] * (rk + 1)).sum(axis=1).mean()),
    }


def prev_tournament_rank(rng, S):
    """同じ強さで前の大会（くじ）を1回流し、勝ち進んだ回の順（同じ回はくじ）を前の成績の順とする"""
    out = knockout(rng, S, draw_order(rng, S.shape[0]))
    return to_rank(out + rng.random(out.shape) * 0.5)


def run_all(rng, spread, reps, noise=NOISE, methods=("draw", "prev_noise", "prev_tour", "true4", "true16")):
    S = rng.normal(0, spread, (reps, N_TEAM))
    rank = to_rank(S)
    res, info = {}, {}
    for m in methods:
        if m == "draw":
            order = draw_order(rng, reps)
        elif m == "prev_noise":
            sr = to_rank(S + rng.normal(0, noise, S.shape))
            info["prev_noise"] = sr
            order = seed4_order(rng, sr)
        elif m == "prev_tour":
            sr = prev_tournament_rank(rng, S)
            info["prev_tour"] = sr
            order = seed4_order(rng, sr)
        elif m == "true4":
            order = seed4_order(rng, rank)
        elif m == "true16":
            order = full_seed_order(rank)
        res[m] = evaluate(S, knockout(rng, S, order))
        res[m].update({"exact_" + k: v for k, v in exact_eval(S, order).items()})
    for k, sr in info.items():
        res[k]["seed1_is_true_rank1_pct"] = 100 * np.mean((sr == 0) & (rank == 0)) * N_TEAM
        res[k]["seeds1to4_true_top4_mean"] = float(((sr < 4) & (rank < 4)).sum(axis=1).mean())
    return S, res


def rnd(x, k=2):
    if isinstance(x, dict):
        return {kk: rnd(v, k) for kk, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), k)
    return x


LAB = {"draw": "くじ", "prev_noise": "前の成績（本当の強さ＋振れ0.6）でシード", "prev_tour": "前の大会で勝ち進んだ回でシード",
       "true4": "本当の強さの1〜4位をシード（使えない物差し）", "true16": "本当の強さで16チームすべて並べる（829 と同じ並べ方、使えない物差し）"}

rng = np.random.default_rng(SEED)
S, base = run_all(rng, SPREAD, REPS)
tab = dfround(pd.DataFrame([{"method": k, "label": LAB[k], **v} for k, v in base.items()]), 3)
tab.to_csv(RES / "by_method.csv", index=False)

# 確かめ：前の成績の振れ × 強さの差
grid = []
for i, sp in enumerate([0.3, 0.6, 1.0]):
    for j, nz in enumerate([0.0, 0.3, 0.6, 1.0, 2.0]):
        g_rng = np.random.default_rng(SEED * 100 + i * 10 + j)
        _, res = run_all(g_rng, sp, REPS, noise=nz, methods=("draw", "prev_noise"))
        grid.append({"spread": sp, "prev_noise_sd": nz,
                     "draw_rank1_champion_pct": res["draw"]["exact_rank1_champion_pct"],
                     "seed_rank1_champion_pct": res["prev_noise"]["exact_rank1_champion_pct"],
                     "diff_rank1_champion_pt": res["prev_noise"]["exact_rank1_champion_pct"] - res["draw"]["exact_rank1_champion_pct"],
                     "draw_top4_in_sf_mean": res["draw"]["exact_top4_in_sf_mean"],
                     "seed_top4_in_sf_mean": res["prev_noise"]["exact_top4_in_sf_mean"],
                     "diff_top4_in_sf": res["prev_noise"]["exact_top4_in_sf_mean"] - res["draw"]["exact_top4_in_sf_mean"],
                     "seeds1to4_true_top4_mean": res["prev_noise"]["seeds1to4_true_top4_mean"]})
grid_df = dfround(pd.DataFrame(grid), 3) + 0.0
grid_df.to_csv(RES / "grid.csv", index=False)

d0 = base["draw"]
main = {"setup": {"teams": N_TEAM, "strength_sd": SPREAD, "prev_noise_sd": NOISE, "reps": REPS, "seed": SEED},
        "by_method": rnd(base, 3),
        "diff_exact_minus_draw": {k: rnd({"rank1_champion_pt": base[k]["exact_rank1_champion_pct"] - d0["exact_rank1_champion_pct"],
                                           "rank1_reach_final_pt": base[k]["exact_rank1_reach_final_pct"] - d0["exact_rank1_reach_final_pct"],
                                           "top4_in_sf": base[k]["exact_top4_in_sf_mean"] - d0["exact_top4_in_sf_mean"],
                                           "final_rank1_vs_rank2_pt": base[k]["exact_final_rank1_vs_rank2_pct"] - d0["exact_final_rank1_vs_rank2_pct"]}, 3)
                                  for k in ["prev_noise", "prev_tour", "true4", "true16"]},
        "diff_sim_minus_draw": {k: rnd({"rank1_champion_pt": base[k]["rank1_champion_pct"] - d0["rank1_champion_pct"],
                                         "top4_in_sf": base[k]["top4_in_sf_mean"] - d0["top4_in_sf_mean"]}, 3)
                                for k in ["prev_noise", "prev_tour", "true4", "true16"]},
        "sim_minus_exact_rank1_champion_pt": {k: round(base[k]["rank1_champion_pct"] - base[k]["exact_rank1_champion_pct"], 3) for k in base},
        "sim_se_pt_for_25pct": round(100 * float(np.sqrt(0.25 * 0.75 / REPS)), 3),
        "grid_range": rnd({"diff_rank1_champion_pt_min": grid_df["diff_rank1_champion_pt"].min(),
                           "diff_rank1_champion_pt_max": grid_df["diff_rank1_champion_pt"].max(),
                           "diff_top4_in_sf_min": grid_df["diff_top4_in_sf"].min(),
                           "diff_top4_in_sf_max": grid_df["diff_top4_in_sf"].max()}, 3),
        "ref_829": {"draw_rank1_champion_pct": 25.4, "true_seed_rank1_champion_pct": 29.1},
        "ref_1408": {"draw_top8_in_final": 5.18, "prev_year_top8_in_final": 5.23, "prev_year_minus_draw": 0.05, "true_strength_top8_in_final": 5.47}}
with open(RES / "a1571_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# データ：はじめの500大会の強さと前の成績の順
r_ = np.random.default_rng(SEED + 1)
S5 = r_.normal(0, SPREAD, (500, N_TEAM))
sr5 = to_rank(S5 + r_.normal(0, NOISE, S5.shape))
rk5 = to_rank(S5)
pd.DataFrame({"tournament": np.repeat(np.arange(1, 501), N_TEAM), "team": np.tile(np.arange(1, 17), 500),
              "strength": S5.ravel().round(4), "true_rank": rk5.ravel() + 1, "prev_result_rank": sr5.ravel() + 1}
             ).to_csv(DATA / "sample500_strength_and_prev_rank.csv", index=False)

# 図1：方式ごとの、いちばん強いチームの優勝
keys = ["draw", "prev_tour", "prev_noise", "true4", "true16"]
short = ["くじ", "前の大会で勝ち進んだ\n回でシード", "前の成績（強さ＋振れ0.6）\nでシード", "本当の強さの1〜4位を\nシード（使えない）", "本当の強さで16チーム\n並べる（使えない）"]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
v = [base[k]["exact_rank1_champion_pct"] for k in keys]
cols = [GRAY, LIGHT, BLUE, GREEN, GREEN]
ax.barh(short[::-1], v[::-1], color=cols[::-1], height=0.55)
for i, x in enumerate(v[::-1]):
    ax.text(x + 0.5, i, f"{x:.2f}%", va="center", fontsize=10)
ax.set_xlim(0, 40)
ax.set_xlabel("いちばん強いチームが優勝する確率（%、2万大会の組み合わせ表から式で計算した平均）")
ax.set_title("シードの付け方と、いちばん強いチームの優勝")
save(fig, "a1571_rank1_champion.png", SRC)

# 図2：本当の上位4が準決勝に残る数
fig, ax = plt.subplots(figsize=(8.4, 4.4))
v = [base[k]["exact_top4_in_sf_mean"] for k in keys]
ax.barh(short[::-1], v[::-1], color=cols[::-1], height=0.55)
for i, x in enumerate(v[::-1]):
    ax.text(x + 0.03, i, f"{x:.2f}", va="center", fontsize=10)
ax.set_xlim(0, 4)
ax.set_xlabel("準決勝に残る本当の上位4の数（平均、2万大会の組み合わせ表から式で計算）")
ax.set_title("シードの付け方と、準決勝に残る本当の上位4")
save(fig, "a1571_top4_in_sf.png", SRC)

# 図3：前の成績の振れごとの差
fig, ax = plt.subplots(figsize=(8.4, 4.4))
for sp, c, mk in [(0.3, LIGHT, "s"), (0.6, BLUE, "o"), (1.0, GREEN, "^")]:
    g = grid_df[grid_df["spread"] == sp]
    ax.plot(g["prev_noise_sd"], g["diff_rank1_champion_pt"], mk + "-", color=c, label=f"強さの標準偏差{sp}")
g = grid_df[grid_df["spread"] == 0.6]
for xs, ys in zip(g["prev_noise_sd"], g["diff_rank1_champion_pt"]):
    if xs < 1.5:
        ax.text(xs + 0.03, ys + 0.05, f"{ys:+.3f}", fontsize=8.5, color=BLUE)
    else:
        ax.text(xs + 0.03, ys - 0.12, f"{ys:+.3f}", fontsize=8.5, color=BLUE)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xlabel("前の成績の振れ（標準偏差、0は本当の強さそのもの、基本0.6）")
ax.set_ylabel("シード−くじ（ポイント）")
ax.set_title("いちばん強いチームの優勝の確率の差（各2万大会、式で計算）")
ax.legend(frameon=False, fontsize=9)
save(fig, "a1571_grid.png", SRC)

print(tab.to_string())
print(json.dumps({k: v for k, v in main.items() if k != "by_method"}, ensure_ascii=False, indent=1))
print(grid_df.to_string())
print("sec", round(time.time() - T0, 1))
