"""1407 1試合の点差に上限を置いて得失点差を数えると、順位はどれだけ動き、本当の強さの順に近づくのか（架空のリーグ、seed 1407）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, LIGHT, GREEN

SEED = 1407
N_TEAM = 12
BASE = 1.3          # 力の同じチームどうしの1チームの点の平均
K = 0.5             # 強さの差の効き方
CAPS = [None, 5, 3, 2, 1]
CAP_LABEL = {None: "上限なし", 5: "5点まで", 3: "3点まで", 2: "2点まで", 1: "1点まで"}
SOURCE = "出典：架空のリーグ（作成者が置いた強さ・点の入り方からの乱数、seed 1407）"


def pairs(n, rounds):
    p = [(i, j) for i in range(n) for j in range(n) if i < j]
    return np.array(p * rounds)


def simulate(rng, n_season, sd_theta, sd_vol, rounds):
    """シーズンを n_season 回流す。チームの強さ・打ち合いやすさは毎回引き直す"""
    pr = pairs(N_TEAM, rounds)
    theta = rng.normal(0, sd_theta, (n_season, N_TEAM))
    vol = rng.normal(0, sd_vol, (n_season, N_TEAM)) if sd_vol > 0 else np.zeros((n_season, N_TEAM))
    a, b = pr[:, 0], pr[:, 1]
    d = theta[:, a] - theta[:, b]
    v = np.exp(vol[:, a] + vol[:, b])
    ga = rng.poisson(BASE * v * np.exp(K * d))
    gb = rng.poisson(BASE * v * np.exp(-K * d))
    u = rng.random((n_season, N_TEAM))  # 抽選（どの上限でも同じくじを使う）
    return theta, vol, a, b, ga, gb, u


def table(a, b, ga, gb, cap):
    n_season = ga.shape[0]
    pts = np.zeros((n_season, N_TEAM))
    gd = np.zeros((n_season, N_TEAM))
    pa = np.where(ga > gb, 3, np.where(ga == gb, 1, 0))
    pb = np.where(gb > ga, 3, np.where(ga == gb, 1, 0))
    m = ga - gb
    if cap is not None:
        m = np.clip(m, -cap, cap)
    for col in range(len(a)):
        pts[:, a[col]] += pa[:, col]
        pts[:, b[col]] += pb[:, col]
        gd[:, a[col]] += m[:, col]
        gd[:, b[col]] -= m[:, col]
    return pts, gd


def ranks_from(pts, gd, u):
    key = pts * 10000 + (gd + 2000) + u
    order = np.argsort(-key, axis=1)
    rank = np.empty_like(order)
    rows = np.arange(order.shape[0])[:, None]
    rank[rows, order] = np.arange(1, N_TEAM + 1)
    return rank


def spearman(rank, theta):
    tr = np.empty_like(rank)
    order = np.argsort(-theta, axis=1)
    rows = np.arange(order.shape[0])[:, None]
    tr[rows, order] = np.arange(1, N_TEAM + 1)
    n = N_TEAM
    return 1 - 6 * ((rank - tr) ** 2).sum(axis=1) / (n * (n * n - 1)), tr


def evaluate(theta, a, b, ga, gb, u):
    pts, gd0 = table(a, b, ga, gb, None)
    i, j = np.triu_indices(N_TEAM, 1)
    tied = pts[:, i] == pts[:, j]                      # 勝ち点で並んだ組（並んだチームのすべての2チームの組）
    truth_i_above = theta[:, i] > theta[:, j]
    base_rank = ranks_from(pts, gd0, u)
    wins = np.zeros_like(pts)
    for col in range(len(a)):
        wins[:, a[col]] += ga[:, col] > gb[:, col]
        wins[:, b[col]] += gb[:, col] > ga[:, col]
    w_diff = tied & (wins[:, i] != wins[:, j])
    i_more_wins = wins[:, i] > wins[:, j]
    out = {}
    for cap in CAPS:
        _, gd = table(a, b, ga, gb, cap)
        rank = ranks_from(pts, gd, u)
        rho, tr = spearman(rank, theta)
        i_above = rank[:, i] < rank[:, j]
        base_above = base_rank[:, i] < base_rank[:, j]
        decided_by_gd = tied & (gd[:, i] != gd[:, j])
        out[CAP_LABEL[cap]] = {
            "tied_pair_correct": float((i_above == truth_i_above)[tied].mean()),
            "tied_pair_decided_by_gd": float(decided_by_gd.sum() / tied.sum()),
            "tied_pair_flip_vs_nocap": float((i_above != base_above)[tied].mean()),
            "teams_rank_changed_vs_nocap": float((rank != base_rank).sum(axis=1).mean()),
            "seasons_any_change": float((rank != base_rank).any(axis=1).mean()),
            "seasons_top_changed": float((np.argmin(rank, axis=1) != np.argmin(base_rank, axis=1)).mean()),
            "rank_corr_true": float(rho.mean()),
            "true_best_first": float((rank[tr == 1] == 1).mean()),
            "mean_abs_rank_error": float(np.abs(rank - tr).mean()),
            "tied_more_wins_ranked_above": float((i_above == i_more_wins)[w_diff].mean()),
        }
    tied_per_season = float(tied.sum(axis=1).mean())
    seasons_with_tie = float(tied.any(axis=1).mean())
    return out, tied_per_season, seasons_with_tie, pts, gd0


def r4(x):
    return round(float(x), 4)


def main():
    rng = np.random.default_rng(SEED)
    # 基本：12チーム・2回総当たり、強さの標準偏差0.4、打ち合いやすさの差なし
    th, vol, a, b, ga, gb, u = simulate(rng, 20000, 0.4, 0.0, 2)
    base, tps, swt, pts, gd0 = evaluate(th, a, b, ga, gb, u)
    margin = np.abs(ga - gb)
    games = {
        "draw_share": r4((margin == 0).mean()),
        "margin_ge_2": r4((margin >= 2).mean()),
        "margin_ge_4": r4((margin >= 4).mean()),
        "margin_ge_6": r4((margin >= 6).mean()),
    }
    # 打ち合いやすさの差あり（強さとは関係なく、点が多く入るチームがある）
    th2, vol2, a2, b2, ga2, gb2, u2 = simulate(rng, 20000, 0.4, 0.4, 2)
    vol_res, tps2, swt2, _, _ = evaluate(th2, a2, b2, ga2, gb2, u2)

    rows = []
    for name, res in [("打ち合いやすさの差なし", base), ("打ち合いやすさの差あり（0.4）", vol_res)]:
        for cap, m in res.items():
            rows.append({"setting": name, "cap": cap, **{k: r4(v) for k, v in m.items()}})
    pd.DataFrame(rows).to_csv(RES / "by_cap.csv", index=False)

    # 確かめ：強さの差 × 打ち合いやすさ × 総当たりの回数（各4,000シーズン）
    grid = []
    for sdt in [0.2, 0.4, 0.6]:
        for sdv in [0.0, 0.2, 0.4]:
            for rounds in [1, 2, 4]:
                t, _, ga_a, ga_b, g1, g2, uu = simulate(rng, 4000, sdt, sdv, rounds)
                res, tp, _, _, _ = evaluate(t, ga_a, ga_b, g1, g2, uu)
                for cap, m in res.items():
                    grid.append({"sd_strength": sdt, "sd_volume": sdv, "rounds": rounds, "cap": cap,
                                 "tied_pairs_per_season": r4(tp), **{k: r4(v) for k, v in m.items()}})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    piv = gdf.pivot_table(index=["sd_strength", "sd_volume", "rounds"], columns="cap", values="tied_pair_correct")
    diff3 = (piv["3点まで"] - piv["上限なし"])
    diff1 = (piv["1点まで"] - piv["上限なし"])
    pivr = gdf.pivot_table(index=["sd_strength", "sd_volume", "rounds"], columns="cap", values="rank_corr_true")
    rdiff3 = pivr["3点まで"] - pivr["上限なし"]
    flip3 = gdf[gdf.cap == "3点まで"]["tied_pair_flip_vs_nocap"]
    chg3 = gdf[gdf.cap == "3点まで"]["seasons_any_change"]

    main_json = {
        "setting": {"teams": N_TEAM, "rounds": 2, "games_per_team": 22, "sd_strength": 0.4, "base_goals": BASE,
                    "k": K, "seasons": 20000, "seed": SEED},
        "games": games,
        "tied_pairs_per_season": r4(tps),
        "seasons_with_points_tie": r4(swt),
        "no_volume": {k: {kk: r4(vv) for kk, vv in v.items()} for k, v in base.items()},
        "with_volume_04": {k: {kk: r4(vv) for kk, vv in v.items()} for k, v in vol_res.items()},
        "tied_pairs_per_season_volume": r4(tps2),
        "grid": {
            "conditions": int(len(piv)),
            "cap3_minus_nocap_tied_correct_min": r4(diff3.min() * 100),
            "cap3_minus_nocap_tied_correct_max": r4(diff3.max() * 100),
            "cap3_closer_count": int((diff3 > 0).sum()),
            "cap3_closer_conditions": [list(map(float, ix)) for ix in diff3[diff3 > 0].index],
            "cap1_minus_nocap_tied_correct_min": r4(diff1.min() * 100),
            "cap1_minus_nocap_tied_correct_max": r4(diff1.max() * 100),
            "cap3_minus_nocap_rankcorr_min": r4(rdiff3.min()),
            "cap3_minus_nocap_rankcorr_max": r4(rdiff3.max()),
            "cap3_flip_min": r4(flip3.min()), "cap3_flip_max": r4(flip3.max()),
            "cap3_seasons_change_min": r4(chg3.min()), "cap3_seasons_change_max": r4(chg3.max()),
            "nocap_tied_correct_min": r4(piv["上限なし"].min()), "nocap_tied_correct_max": r4(piv["上限なし"].max()),
        },
    }
    with open(RES / "a1407_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # data：基本の1シーズン目の順位表
    _, gd3 = table(a[:], b[:], ga[:1], gb[:1], 3)
    p1, g1 = pts[0], gd0[0]
    rk0 = ranks_from(pts[:1], gd0[:1], u[:1])[0]
    rk3 = ranks_from(pts[:1], gd3, u[:1])[0]
    df = pd.DataFrame({"team": [f"チーム{chr(65 + t)}" for t in range(N_TEAM)], "strength": np.round(th[0], 4),
                       "points": p1.astype(int), "goal_diff": g1.astype(int), "goal_diff_cap3": gd3[0].astype(int),
                       "rank_nocap": rk0, "rank_cap3": rk3}).sort_values("rank_nocap")
    df.to_csv(DATA / "season_one.csv", index=False)

    # 図1：勝ち点で並んだ2チームの順が本当の強さの順と合う割合
    labels = [CAP_LABEL[c] for c in CAPS]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    v0 = [base[l]["tied_pair_correct"] * 100 for l in labels]
    v1 = [vol_res[l]["tied_pair_correct"] * 100 for l in labels]
    ax.bar(x - 0.2, v0, 0.4, color=BLUE, label="打ち合いやすさの差なし")
    ax.bar(x + 0.2, v1, 0.4, color=ORANGE, label="打ち合いやすさの差あり（0.4）")
    for xi, vv in zip(x, v0):
        ax.text(xi - 0.2, vv + 1, f"{vv:.2f}", ha="center", fontsize=8)
    for xi, vv in zip(x, v1):
        ax.text(xi + 0.2, vv + 1, f"{vv:.2f}", ha="center", fontsize=8)
    ax.axhline(50, color=GRAY, ls="--", lw=1, label="抽選なら50%")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 90)
    ax.set_ylabel("並んだ2チームの順が本当の強さの順と合う割合（%）")
    ax.set_title("勝ち点で並んだ2チームの順と本当の強さ（2万シーズン）")
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    save(fig, "a1407_tied_correct.png", SOURCE)

    # 図2：上限なしから順位の変わったチームの数
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    lab2 = labels[1:]
    w = [base[l]["teams_rank_changed_vs_nocap"] for l in lab2]
    ax.bar(np.arange(len(lab2)), w, 0.55, color=BLUE)
    for xi, vv in enumerate(w):
        s = base[lab2[xi]]["seasons_any_change"] * 100
        ax.text(xi, vv + 0.05, f"{vv:.4f}チーム\n（動いたシーズン{s:.2f}%）", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(lab2)), lab2)
    ax.set_ylim(0, max(w) * 1.35)
    ax.set_ylabel("順位の変わったチーム（12チーム中、平均）")
    ax.set_title("点差の上限で順位の変わったチームの数（打ち合いやすさの差なし）")
    save(fig, "a1407_rank_changed.png", SOURCE)

    # 図3：27通りでの「3点まで」と「上限なし」の当たりの差
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    cols = {0.0: BLUE, 0.2: GREEN, 0.4: ORANGE}
    xs = []
    for k, (ix, val) in enumerate(diff3.items()):
        sdt, sdv, rounds = ix
        ax.scatter(k, val * 100, color=cols[sdv], s=28, zorder=3)
        xs.append(f"{sdt}/{int(rounds)}")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(range(len(xs)), xs, rotation=90, fontsize=7)
    ax.set_xlabel("強さの標準偏差／総当たりの回数")
    ax.set_ylabel("3点までの当たり − 上限なしの当たり（ポイント）")
    ax.set_title("並んだ2チームの当たりの差（27通り、各4,000シーズン）")
    for sdv, c in cols.items():
        ax.scatter([], [], color=c, label=f"打ち合いやすさの差 {sdv}")
    ax.legend(fontsize=8)
    save(fig, "a1407_grid_diff.png", SOURCE)


if __name__ == "__main__":
    main()
