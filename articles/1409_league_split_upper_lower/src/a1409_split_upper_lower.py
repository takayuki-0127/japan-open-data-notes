"""1409 前半の順位で上位の組と下位の組に分けて後半を戦う方式で、前半にたまたま下位に入った強いチームはどこまで上がれるのか（架空のリーグ、seed 1409）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, LIGHT, GREEN

SEED = 1409
N = 12
HALF = 6
BASE = 1.3
K = 0.5
SOURCE = "出典：架空のリーグ（作成者が置いた強さ・点の入り方からの乱数、seed 1409）"


def play(rng, theta, teams, pairs, pts, gd, gf):
    """teams[s, k] の番号のチームどうしで pairs の試合をし、pts・gd・gf（チーム番号で引く）に足す"""
    S = theta.shape[0]
    rows = np.arange(S)
    for a, b in pairs:
        ta, tb = teams[:, a], teams[:, b]
        d = theta[rows, ta] - theta[rows, tb]
        ga = rng.poisson(BASE * np.exp(K * d)); gb = rng.poisson(BASE * np.exp(-K * d))
        pts[rows, ta] += np.where(ga > gb, 3, np.where(ga == gb, 1, 0))
        pts[rows, tb] += np.where(gb > ga, 3, np.where(ga == gb, 1, 0))
        gd[rows, ta] += ga - gb; gd[rows, tb] += gb - ga
        gf[rows, ta] += ga; gf[rows, tb] += gb


def order_of(pts, gd, gf, u):
    return np.argsort(-(pts * 1e6 + (gd + 500) * 1e3 + gf + u), axis=1)


def rr_pairs(n, rounds):
    return [(i, j) for i in range(n) for j in range(n) if i < j] * rounds


def run(rng, S, sd, first_rounds, carry):
    """carry：後半に持ち越す前半の勝ち点の割合（1＝そのまま、0.5＝半分）"""
    theta = rng.normal(0, sd, (S, N))
    allteams = np.tile(np.arange(N), (S, 1))
    p1 = np.zeros((S, N)); g1 = np.zeros((S, N)); f1 = np.zeros((S, N))
    play(rng, theta, allteams, rr_pairs(N, first_rounds), p1, g1, f1)
    u = rng.random((S, N))
    o1 = order_of(p1, g1, f1, u)
    upper, lower = o1[:, :HALF], o1[:, HALF:]

    # 分ける方式：組の中で2回総当たり（10試合）
    p2 = p1 * carry; g2 = g1.copy(); f2 = f1.copy()
    p2_raw = np.zeros((S, N))
    for grp in (upper, lower):
        play(rng, theta, grp, rr_pairs(HALF, 2), p2_raw, g2, f2)
    p2 = p2 + p2_raw
    up_order = np.take_along_axis(upper, order_of(np.take_along_axis(p2, upper, 1), np.take_along_axis(g2, upper, 1),
                                                  np.take_along_axis(f2, upper, 1), np.take_along_axis(u, upper, 1)), 1)
    lo_order = np.take_along_axis(lower, order_of(np.take_along_axis(p2, lower, 1), np.take_along_axis(g2, lower, 1),
                                                  np.take_along_axis(f2, lower, 1), np.take_along_axis(u, lower, 1)), 1)
    split_final = np.concatenate([up_order, lo_order], axis=1)
    split_pts_total = p2  # その方式で順位に使う勝ち点（持ち越した前半の分＋後半）

    # 分けない方式：同じ前半のあと、全チームでもう1回総当たり（11試合）
    p3 = p1.copy(); g3 = g1.copy(); f3 = f1.copy()
    play(rng, theta, allteams, rr_pairs(N, 1), p3, g3, f3)
    plain_final = order_of(p3, g3, f3, u)

    rows = np.arange(S)[:, None]
    def rank_from(order):
        r = np.empty_like(order); r[rows, order] = np.arange(1, N + 1); return r
    true_rank = rank_from(np.argsort(-theta, axis=1))
    r1 = rank_from(o1)
    rs = rank_from(split_final)
    rp = rank_from(plain_final)

    strong = true_rank <= 3
    fell = strong & (r1 > HALF)
    best_fell = (true_rank == 1) & (r1 > HALF)
    # 上位の組の6位と下位の組のチームの勝ち点（合計）の比べ
    up6 = split_final[:, HALF - 1]
    up6_pts = split_pts_total[np.arange(S), up6]
    lower_beats_up6 = (np.take_along_axis(split_pts_total, lower, 1) > up6_pts[:, None]).any(axis=1)
    fell_pts_more_than_up6 = (split_pts_total > up6_pts[:, None]) & fell

    def corr(r):
        return float((1 - 6 * ((r - true_rank) ** 2).sum(axis=1) / (N * (N * N - 1))).mean())

    res = {
        "seasons_strong3_fell": float(fell.any(axis=1).mean()),
        "strong3_fell_per_team": float(fell.sum() / strong.sum()),
        "best_fell": float(best_fell.mean()),
        "fell_final_rank_split_mean": float(rs[fell].mean()),
        "fell_final_7th_split": float((rs[fell] == 7).mean()),
        "fell_final_rank_plain_mean": float(rp[fell].mean()),
        "fell_top6_plain": float((rp[fell] <= 6).mean()),
        "fell_top3_plain": float((rp[fell] <= 3).mean()),
        "fell_pts_more_than_upper6th": float(fell_pts_more_than_up6.sum() / fell.sum()),
        "seasons_lower_team_more_pts_than_upper6th": float(lower_beats_up6.mean()),
        "rank_corr_split": corr(rs),
        "rank_corr_plain": corr(rp),
        "rank_corr_first_half": corr(r1),
        "true_best_champion_split": float((rs[true_rank == 1] == 1).mean()),
        "true_best_champion_plain": float((rp[true_rank == 1] == 1).mean()),
        "fell_count": int(fell.sum()),
    }
    dist_split = np.bincount(rs[fell], minlength=N + 1)[1:] / fell.sum()
    dist_plain = np.bincount(rp[fell], minlength=N + 1)[1:] / fell.sum()
    one = (theta[0], r1[0], rs[0], rp[0], true_rank[0], split_pts_total[0], p3[0])
    return res, dist_split, dist_plain, one


def r4(x):
    return round(float(x), 4)


def main():
    rng = np.random.default_rng(SEED)
    base, ds, dp, one = run(rng, 20000, 0.4, 1, 1.0)
    half, _, _, _ = run(rng, 20000, 0.4, 1, 0.5)

    pd.DataFrame({"final_rank": np.arange(1, N + 1), "split": np.round(ds, 4), "plain": np.round(dp, 4)}).to_csv(
        RES / "fell_final_rank_dist.csv", index=False)

    grid = []
    for sd in [0.2, 0.4, 0.6]:
        for fr in [1, 2]:
            for carry in [1.0, 0.5]:
                res, *_ = run(rng, 5000, sd, fr, carry)
                grid.append({"sd_strength": sd, "first_half_rounds": fr, "carry_points": carry,
                             **{k: (r4(v) if k != "fell_count" else v) for k, v in res.items()}})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)

    th, r1, rs, rp, tr, spt, ppt = one
    pd.DataFrame({"team": [f"チーム{chr(65 + t)}" for t in range(N)], "strength": np.round(th, 4), "true_rank": tr,
                  "first_half_rank": r1, "final_rank_split": rs, "points_split_total": spt.astype(int),
                  "final_rank_plain": rp, "points_plain": ppt.astype(int)}).sort_values("final_rank_split").to_csv(
        DATA / "season_one.csv", index=False)

    mj = {
        "setting": {"teams": N, "first_half": "1回総当たり（11試合）", "second_half_split": "組の中で2回総当たり（10試合）",
                    "second_half_plain": "全チームでもう1回総当たり（11試合）", "sd_strength": 0.4, "seasons": 20000,
                    "strong": "本当の強さの上位3チーム", "seed": SEED},
        "carry_full": {k: (r4(v) if k != "fell_count" else v) for k, v in base.items()},
        "carry_half": {k: (r4(v) if k != "fell_count" else v) for k, v in half.items()},
        "grid": {
            "conditions": int(len(gdf)),
            "strong3_fell_per_team_min": r4(gdf.strong3_fell_per_team.min()),
            "strong3_fell_per_team_max": r4(gdf.strong3_fell_per_team.max()),
            "seasons_strong3_fell_min": r4(gdf.seasons_strong3_fell.min()),
            "seasons_strong3_fell_max": r4(gdf.seasons_strong3_fell.max()),
            "fell_final_7th_split_min": r4(gdf.fell_final_7th_split.min()),
            "fell_final_7th_split_max": r4(gdf.fell_final_7th_split.max()),
            "fell_top6_plain_min": r4(gdf.fell_top6_plain.min()),
            "fell_top6_plain_max": r4(gdf.fell_top6_plain.max()),
            "fell_pts_more_than_upper6th_min": r4(gdf.fell_pts_more_than_upper6th.min()),
            "fell_pts_more_than_upper6th_max": r4(gdf.fell_pts_more_than_upper6th.max()),
            "corr_split_minus_plain_min": r4((gdf.rank_corr_split - gdf.rank_corr_plain).min()),
            "corr_split_minus_plain_max": r4((gdf.rank_corr_split - gdf.rank_corr_plain).max()),
        },
    }
    with open(RES / "a1409_main.json", "w", encoding="utf-8") as f:
        json.dump(mj, f, ensure_ascii=False, indent=1)

    # 図1：下位の組に入った強いチームの最終の順位の分け方
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(1, N + 1)
    sv = np.round(ds, 4) * 100; pv = np.round(dp, 4) * 100
    ax.bar(x - 0.2, pv, 0.4, color=GRAY, label="分けずにもう1回総当たり（同じ前半）")
    ax.bar(x + 0.2, sv, 0.4, color=ORANGE, label="上位と下位の組に分ける")
    ax.axvline(6.5, color=INK_LINE, ls="--", lw=1)
    ax.text(6.4, 40, "7位から下は\n下位の組", fontsize=8, color="#444444", ha="right")
    ax.set_xticks(x, [f"{i}位" for i in x])
    ax.set_ylim(0, max(sv) * 1.12)
    ax.set_ylabel("割合（%）")
    ax.set_title("前半に下位の組に入った本当の上位3チームの最終の順位（2万シーズン）")
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "a1409_fell_final_rank.png", SOURCE)

    # 図2：勝ち点では上位の組の6位より多いのに7位以下
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labs = ["勝ち点をそのまま\n持ち越す", "前半の勝ち点を\n半分にして持ち越す"]
    v = [r4(base["fell_pts_more_than_upper6th"]) * 100, r4(half["fell_pts_more_than_upper6th"]) * 100]
    w = [r4(base["seasons_lower_team_more_pts_than_upper6th"]) * 100, r4(half["seasons_lower_team_more_pts_than_upper6th"]) * 100]
    xx = np.arange(2)
    ax.bar(xx - 0.18, v, 0.36, color=ORANGE, label="下位の組に入った強いチームのうち、順位に使う勝ち点が上位の組の6位より多い")
    ax.bar(xx + 0.18, w, 0.36, color=BLUE, label="下位の組のどれかが、順位に使う勝ち点で上位の組の6位より多いシーズン")
    for xi, a_, b_ in zip(xx, v, w):
        ax.text(xi - 0.18, a_ + 1.5, f"{a_:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, b_ + 1.5, f"{b_:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xx, labs)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("割合（%）")
    ax.set_title("勝ち点では上位の組の6位より上でも、順位は7位以下（2万シーズン）")
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "a1409_points_inversion.png", SOURCE)

    # 図3：12通りでの、下位の組に入った強いチームが分けない方式なら6位以内だった割合
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    labels = [f"{r.sd_strength}/{r.first_half_rounds}回/{'全部' if r.carry_points == 1.0 else '半分'}" for r in gdf.itertuples()]
    xs = np.arange(len(gdf))
    ax.bar(xs, gdf.fell_top6_plain * 100, 0.6, color=GRAY)
    for xi, vv in zip(xs, gdf.fell_top6_plain * 100):
        ax.text(xi, vv + 1.2, f"{vv:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xs, labels, rotation=60, ha="right", fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("強さの標準偏差／前半の総当たりの回数／持ち越す勝ち点")
    ax.set_ylabel("分けない方式なら6位以内（%）")
    ax.set_title("下位の組に入った強いチーム：分けなければ6位以内だった割合（12通り）")
    save(fig, "a1409_grid_top6_plain.png", SOURCE, y=-0.2)


INK_LINE = "#555555"

if __name__ == "__main__":
    main()
