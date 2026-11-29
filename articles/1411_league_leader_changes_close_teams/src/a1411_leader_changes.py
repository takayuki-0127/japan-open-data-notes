"""1411 力の近いチームどうしのリーグで、首位は1シーズンに何回入れかわり、優勝したチームは何節目から首位にいたのか？（架空のデータ）

作成者が置いた架空の大人の社内リーグ。12チーム・2回総当たり（22節、1節に1チーム1試合）。本拠地の有利はなし。
チームの本当の強さ θ は平均0・標準偏差 s の正規分布からシーズンごとに引く。基本は力の近いリーグ s＝0.15。
比べるため、力がまったく同じ s＝0 と、力の差の大きい s＝0.3 も数えた。
1試合の点は、i の点の平均＝μ×exp(θi−θj)、j の点の平均＝μ×exp(θj−θi)（μ は基本1.3）の、まれに起きることの回数の散らばり方の乱数。
勝ち3・引き分け1・負け0。
首位の決め方（数え方）を3つ比べた。
 A：勝ち点→得失点差→総得点→シーズンの初めに引いた抽選の順（基本）
 B：勝ち点で単独の首位だけを数える。勝ち点で並んだ節は首位なしとして飛ばし、単独の首位が前の単独の首位と違えば入れかわり1回
 C：勝ち点だけで、並んだら節ごとに引き直す抽選で首位を決める
入れかわり：その節の首位が前の節の首位と違うとき1回（2節目〜22節目）。
優勝したチームが首位にいた節：最終節の首位（A）が、何節目から最後までずっと首位だったか、22節のうち何節首位だったか。
確かめ：s 3通り × μ 3通り × チーム数 3通り（8・12・16）の27通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1411
SRC = "出典：架空の社内リーグ（作成者が置いた強さ・点の入り方からの乱数、seed 1411）"
N_BASE, S_BASE, MU_BASE = 12, 0.15, 1.3
SEASONS, GRID_SEASONS = 20000, 4000
NAMES = list("ABCDEFGHIJKLMNOP")


def r(x, d=4):
    return round(float(x), d) + 0.0


def schedule(n):
    """円の形に並べて回す組み方。前半 n−1 節、後半は同じ組を同じ順でもう一度。"""
    t = list(range(n))
    rounds = []
    for _ in range(n - 1):
        rounds.append([(t[k], t[n - 1 - k]) for k in range(n // 2)])
        t = [t[0]] + [t[-1]] + t[1:-1]
    rounds = rounds + [[(b, a) for a, b in rd] for rd in rounds]
    H = np.array([[a for a, b in rd] for rd in rounds])
    A = np.array([[b for a, b in rd] for rd in rounds])
    return H, A


def simulate(rng, S, n, s, mu):
    H, A = schedule(n)
    R = H.shape[0]
    th = rng.normal(0, s, (S, n))
    d = th[:, H] - th[:, A]
    gh = rng.poisson(mu * np.exp(d))
    ga = rng.poisson(mu * np.exp(-d))
    ph = 3 * (gh > ga) + (gh == ga)
    pa = 3 * (ga > gh) + (gh == ga)
    P = np.zeros((S, R, n)); GD = np.zeros((S, R, n)); GF = np.zeros((S, R, n))
    for k in range(R):
        P[:, k, H[k]] = ph[:, k]; P[:, k, A[k]] = pa[:, k]
        GD[:, k, H[k]] = gh[:, k] - ga[:, k]; GD[:, k, A[k]] = ga[:, k] - gh[:, k]
        GF[:, k, H[k]] = gh[:, k]; GF[:, k, A[k]] = ga[:, k]
    P = P.cumsum(1); GD = GD.cumsum(1); GF = GF.cumsum(1)
    lot = np.argsort(rng.random((S, n)), 1) / n
    keyA = P * 1e6 + (GD + 1000) * 1e3 + GF + lot[:, None, :]
    leadA = keyA.argmax(2)
    # B：勝ち点で単独の首位
    top = P.max(2)
    ntop = (P == top[:, :, None]).sum(2)
    leadB = np.where(ntop == 1, P.argmax(2), -1)
    # C：勝ち点だけ、並んだら節ごとに引き直す抽選
    keyC = P + rng.random((S, R, n)) * 0.5
    leadC = keyC.argmax(2)
    draws = (gh == ga).mean()
    return dict(th=th, P=P, GD=GD, GF=GF, keyA=keyA, leadA=leadA, leadB=leadB, leadC=leadC,
                tied_top=(ntop > 1), R=R, n=n, draws=draws)


def changes(lead):
    return (lead[:, 1:] != lead[:, :-1]).sum(1)


def changes_sole(leadB):
    S, R = leadB.shape
    out = np.zeros(S, int)
    last = np.full(S, -1)
    for k in range(R):
        cur = leadB[:, k]
        m = cur >= 0
        out += (m & (last >= 0) & (cur != last))
        last = np.where(m, cur, last)
    return out


def analyze(sim):
    leadA, R, n = sim["leadA"], sim["R"], sim["n"]
    S = leadA.shape[0]
    cA = changes(leadA); cB = changes_sole(sim["leadB"]); cC = changes(sim["leadC"])
    champ = leadA[:, -1]
    same = leadA == champ[:, None]
    tail = np.flip(np.cumprod(np.flip(same, 1), 1), 1).astype(bool)
    since = R - tail.sum(1) + 1
    rounds_top = same.sum(1)
    distinct = np.array([len(set(row)) for row in leadA])
    strongest = sim["th"].argmax(1)
    return dict(cA=cA, cB=cB, cC=cC, since=since, rounds_top=rounds_top, distinct=distinct,
                champ_strongest=(champ == strongest), tied_top=sim["tied_top"], R=R, draws=sim["draws"])


def summary(a):
    R = a["R"]
    return {
        "rounds": int(R), "share_draw": r(a["draws"]),
        "changes_A_mean": r(a["cA"].mean(), 3), "changes_A_median": float(np.median(a["cA"])),
        "changes_A_p10": float(np.percentile(a["cA"], 10)), "changes_A_p90": float(np.percentile(a["cA"], 90)),
        "changes_B_mean": r(a["cB"].mean(), 3), "changes_C_mean": r(a["cC"].mean(), 3),
        "distinct_leaders_mean": r(a["distinct"].mean(), 3),
        "share_rounds_top_tied_on_points": r(a["tied_top"].mean()),
        "champion_since_mean": r(a["since"].mean(), 3), "champion_since_median": float(np.median(a["since"])),
        "share_champion_since_last_round": r((a["since"] == R).mean()),
        "share_champion_since_last3": r((a["since"] >= R - 2).mean()),
        "share_champion_since_first_half": r((a["since"] <= R // 2).mean()),
        "champion_rounds_top_mean": r(a["rounds_top"].mean(), 3),
        "share_champion_strongest": r(a["champ_strongest"].mean()),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    base = {}
    dists = {}
    sims_cmp = {}
    for s in [0.0, 0.15, 0.3]:
        sim = simulate(rng, SEASONS, N_BASE, s, MU_BASE)
        a = analyze(sim)
        base[str(s)] = summary(a)
        dists[s] = a
        if s == S_BASE:
            sim_base = sim
    R = dists[S_BASE]["R"]
    # 入れかわり回数の分布
    rows = []
    for k in range(0, 22):
        row = {"changes": k}
        for s in [0.0, 0.15, 0.3]:
            row[f"share_sd_{s}"] = r((dists[s]["cA"] == k).mean())
        rows.append(row)
    cd = pd.DataFrame(rows); cd.to_csv(RES / "changes_dist.csv", index=False)
    # 優勝チームが首位に立ち続けた最初の節
    rows = []
    for k in range(1, R + 1):
        row = {"since_round": k}
        for s in [0.0, 0.15, 0.3]:
            row[f"share_sd_{s}"] = r((dists[s]["since"] == k).mean())
        rows.append(row)
    sd_ = pd.DataFrame(rows); sd_.to_csv(RES / "champion_since_dist.csv", index=False)
    # 数え方の比べ
    cmp_rows = []
    for s in [0.0, 0.15, 0.3]:
        b = base[str(s)]
        cmp_rows.append({"strength_sd": s, "A_points_gd_gf_fixed_lot": b["changes_A_mean"],
                         "B_sole_leader_on_points": b["changes_B_mean"], "C_points_lot_each_round": b["changes_C_mean"]})
    cmp_df = pd.DataFrame(cmp_rows); cmp_df.to_csv(RES / "count_rules.csv", index=False)

    # 1シーズン分のデータ
    i = 0
    P, GD, GF, key = sim_base["P"][i], sim_base["GD"][i], sim_base["GF"][i], sim_base["keyA"][i]
    dr = []
    for k in range(R):
        order = np.argsort(-key[k])
        for rank, t in enumerate(order, 1):
            dr.append({"round": k + 1, "team": NAMES[t], "rank": rank, "points": int(P[k, t]),
                       "goal_diff": int(GD[k, t]), "goals_for": int(GF[k, t])})
    pd.DataFrame(dr).to_csv(DATA / "season_one.csv", index=False)
    aa = dists[S_BASE]
    one = {"changes_A": int(aa["cA"][i]), "changes_B": int(aa["cB"][i]), "changes_C": int(aa["cC"][i]),
           "champion": NAMES[sim_base["leadA"][i, -1]], "champion_since": int(aa["since"][i]),
           "leaders_in_order": "".join(NAMES[t] for t in sim_base["leadA"][i])}
    seq = one["leaders_in_order"]
    one["rounds_top_by_team"] = {c: seq.count(c) for c in sorted(set(seq))}
    one["final_points_top3"] = [{"team": NAMES[t], "points": int(P[-1, t]), "goal_diff": int(GD[-1, t])} for t in np.argsort(-key[-1])[:3]]

    grid = []
    for n in [8, 12, 16]:
        for s in [0.0, 0.15, 0.3]:
            for mu in [1.0, 1.3, 1.8]:
                g = analyze(simulate(rng, GRID_SEASONS, n, s, mu))
                grid.append({"teams": n, "strength_sd": s, "mean_goals": mu, **summary(g)})
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)
    g12 = grid[grid.teams == 12]
    out = {"base_settings": {"teams": N_BASE, "strength_sd": S_BASE, "mean_goals": MU_BASE, "seasons": SEASONS},
           "by_strength_sd": base, "one_in_teams": r(1 / N_BASE), "season_one": one,
           "grid": {"settings": int(len(grid)),
                    "changes_A_mean_min": r(grid.changes_A_mean.min(), 3), "changes_A_mean_max": r(grid.changes_A_mean.max(), 3),
                    "teams12_changes_A_mean_min": r(g12.changes_A_mean.min(), 3), "teams12_changes_A_mean_max": r(g12.changes_A_mean.max(), 3),
                    "changes_C_over_A_min": r((grid.changes_C_mean / grid.changes_A_mean).min(), 3),
                    "changes_C_over_A_max": r((grid.changes_C_mean / grid.changes_A_mean).max(), 3),
                    "changes_B_over_A_min": r((grid.changes_B_mean / grid.changes_A_mean).min(), 3),
                    "changes_B_over_A_max": r((grid.changes_B_mean / grid.changes_A_mean).max(), 3),
                    "since_per_rounds_min": r((grid.champion_since_mean / grid.rounds).min()),
                    "since_per_rounds_max": r((grid.champion_since_mean / grid.rounds).max()),
                    "teams12_since_mean_min": r(g12.champion_since_mean.min(), 3),
                    "teams12_since_mean_max": r(g12.champion_since_mean.max(), 3)}}
    with open(RES / "a1411_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：入れかわり回数の分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = cd.changes.values
    for j, (s, c, lab) in enumerate([(0.0, GRAY, "力がまったく同じ（差0）"), (0.15, BLUE, "力の近いリーグ（差0.15、基本）"), (0.3, ORANGE, "力の差の大きいリーグ（差0.3）")]):
        ax.bar(x + (j - 1) * 0.27, cd[f"share_sd_{s}"] * 100, 0.27, color=c, label=lab)
    ax.set_xlabel("1シーズンの首位の入れかわり（回、決め方A）"); ax.set_ylabel("シーズンの割合（%）"); ax.set_ylim(0, None)
    ax.set_xticks(range(0, 22, 2)); ax.set_xlim(-0.8, 18.8)
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("12チーム・22節の首位の入れかわり（各20,000シーズン）")
    save(fig, "a1411_changes.png", SRC)

    # 図2：優勝チームが首位に立ち続けた最初の節
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = sd_.since_round.values
    for j, (s, c, lab) in enumerate([(0.0, GRAY, "差0"), (0.15, BLUE, "差0.15（基本）"), (0.3, ORANGE, "差0.3")]):
        ax.bar(x + (j - 1) * 0.27, sd_[f"share_sd_{s}"] * 100, 0.27, color=c, label=lab)
    ax.set_xlabel("優勝したチームが、最後まで首位のままになった最初の節"); ax.set_ylabel("シーズンの割合（%）"); ax.set_ylim(0, None)
    ax.set_xticks(range(1, R + 1)); ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("優勝したチームは何節目から首位にいたか（各20,000シーズン）")
    save(fig, "a1411_since.png", SRC)

    # 図3：数え方で回数が変わる
    fig, ax = plt.subplots(figsize=(7.5, 4))
    xs = np.arange(3)
    labs = ["A：勝ち点→得失点差→\n総得点→初めの抽選", "B：勝ち点で単独の\n首位だけ数える", "C：勝ち点だけ、並んだら\n節ごとに抽選"]
    cols = ["A_points_gd_gf_fixed_lot", "B_sole_leader_on_points", "C_points_lot_each_round"]
    for j, (s, c) in enumerate([(0.0, GRAY), (0.15, BLUE), (0.3, ORANGE)]):
        ax.bar(xs + (j - 1) * 0.27, cmp_df.loc[cmp_df.strength_sd == s, cols].values[0], 0.27, color=c, label=f"差{s:g}")
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("1シーズンの入れかわり（回、平均）"); ax.set_ylim(0, None)
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("首位の決め方（数え方）で、入れかわりの回数が変わる")
    save(fig, "a1411_count_rules.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
