"""1410 数の上で優勝が決まる節と、首位がそのあと入れかわらなくなった節は、どれだけ離れているのか？（架空のデータ）

作成者が置いた架空の大人の社内リーグ。12チーム・2回総当たり（22節、1節に1チーム1試合）。本拠地の有利はなし。
チームの本当の強さ θ は平均0・標準偏差 s（基本0.3）の正規分布からシーズンごとに引く。
1試合の点は、i の点の平均＝μ×exp(θi−θj)、j の点の平均＝μ×exp(θj−θi)（μ は基本1.3）の、まれに起きることの回数の散らばり方の乱数。
勝ち3・引き分け1・負け0。順位は勝ち点→得失点差→総得点→シーズンの初めに引いた抽選の順。
数の上で優勝が決まる節：その節のあとの首位が、残りを全部負けても、ほかのどのチームが残りを全部勝っても勝ち点で上回れない（並ぶこともない）最初の節。
首位がそのあと入れかわらなくなった節：その節から最終節まで、首位がずっと最後の優勝チームだった最初の節（終わってからしか分からない）。
確かめ：s 3通り × μ 3通り × チーム数 3通り（8・12・16）の27通り。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1410
SRC = "出典：架空の社内リーグ（作成者が置いた強さ・点の入り方からの乱数、seed 1410）"
N_BASE, S_BASE, MU_BASE = 12, 0.3, 1.3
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
    key = P * 1e6 + (GD + 1000) * 1e3 + GF + lot[:, None, :]
    leader = key.argmax(2)  # (S, R)
    return dict(th=th, P=P, GD=GD, GF=GF, key=key, leader=leader, R=R, n=n)


def analyze(sim):
    P, leader, R, n = sim["P"], sim["leader"], sim["R"], sim["n"]
    S = P.shape[0]
    champ = leader[:, -1]
    idx = np.arange(S)
    # 首位がそのあと入れかわらなくなった節（1始まり）
    same = leader == champ[:, None]
    tail = np.flip(np.cumprod(np.flip(same, 1), 1), 1).astype(bool)
    lock = R - tail.sum(1) + 1
    # 数の上で優勝が決まる節
    rem = R - np.arange(1, R + 1)  # 各節のあとの残り試合
    Pl = np.take_along_axis(P, leader[:, :, None], 2)[:, :, 0]
    others = P.copy()
    np.put_along_axis(others, leader[:, :, None], -1e9, 2)
    maxo = others.max(2)
    ok = Pl > maxo + 3 * rem[None, :]
    has = ok.any(1)
    clinch = np.where(has, ok.argmax(1) + 1, -1)
    # 首位の勝ち点の差（その節の2位との差）
    srt = np.sort(P, 2)
    lead = srt[:, :, -1] - srt[:, :, -2]
    lead_at_lock = lead[idx, lock - 1]
    strongest = sim["th"].argmax(1)
    gap = np.where(has, clinch - lock, -1)
    return dict(lock=lock, clinch=clinch, has=has, gap=gap, lead_at_lock=lead_at_lock,
                champ_is_strongest=(champ == strongest), R=R)


def summary(a):
    has, lock, clinch, gap, R = a["has"], a["lock"], a["clinch"], a["gap"], a["R"]
    g = gap[has]
    return {
        "rounds": int(R),
        "share_clinched_before_last": r(((clinch < R) & has).mean()),
        "share_clinched_on_last": r(((clinch == R) & has).mean()),
        "share_not_clinched_tie_on_points": r((~has).mean()),
        "lock_mean": r(lock.mean(), 3), "lock_median": float(np.median(lock)),
        "clinch_mean": r(clinch[has].mean(), 3), "clinch_min": int(clinch[has].min()), "clinch_median": float(np.median(clinch[has])),
        "gap_mean": r(g.mean(), 3), "gap_median": float(np.median(g)),
        "gap_p90": float(np.percentile(g, 90)),
        "share_gap_0": r((g == 0).mean()), "share_gap_ge5": r((g >= 5).mean()), "share_gap_ge10": r((g >= 10).mean()),
        "share_lock_first_half": r((lock <= R // 2).mean()),
        "lead_at_lock_after_r1_median": float(np.median(a["lead_at_lock"][lock > 1])),
        "lead_at_lock_after_r1_max": float(a["lead_at_lock"][lock > 1].max()),
        "gap_mean_per_rounds": r(g.mean() / R),
        "share_champion_strongest": r(a["champ_is_strongest"].mean()),
    }


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    sim = simulate(rng, SEASONS, N_BASE, S_BASE, MU_BASE)
    a = analyze(sim)
    base = summary(a)
    R = a["R"]
    # 引き分けの割合
    base["share_draw"] = r(((np.diff(np.concatenate([np.zeros((SEASONS, 1, N_BASE)), sim["P"]], 1), axis=1) == 1).sum() / 2) / (SEASONS * R * N_BASE / 2))
    # 節ごとの分布
    rows = []
    for k in range(1, R + 1):
        rows.append({"round": k, "share_lock": r((a["lock"] == k).mean()),
                     "share_clinch": r(((a["clinch"] == k) & a["has"]).mean())})
    by_round = pd.DataFrame(rows)
    by_round.to_csv(RES / "by_round.csv", index=False)
    g = a["gap"][a["has"]]
    gap_rows = [{"gap_rounds": k, "share": r((g == k).mean())} for k in range(0, int(g.max()) + 1)]
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(RES / "gap_dist.csv", index=False)
    # 首位がそのあと入れかわらなくなった節ごとの、決まるまでの節数
    lk = []
    for k in [1, 6, 11, 16, 19, 21, 22]:
        m = a["has"] & (a["lock"] == k)
        if m.sum() > 0:
            lk.append({"lock_round": k, "seasons": int(m.sum()), "gap_mean": r(a["gap"][m].mean(), 3),
                       "lead_at_lock_median": float(np.median(a["lead_at_lock"][m])),
                       "share_clinch_on_last": r((a["clinch"][m] == R).mean())})
    pd.DataFrame(lk).to_csv(RES / "by_lock_round.csv", index=False)

    # 1シーズン分のデータ
    i = 0
    P, GD, GF, key = sim["P"][i], sim["GD"][i], sim["GF"][i], sim["key"][i]
    dr = []
    for k in range(R):
        order = np.argsort(-key[k])
        for rank, t in enumerate(order, 1):
            dr.append({"round": k + 1, "team": NAMES[t], "rank": rank, "points": int(P[k, t]),
                       "goal_diff": int(GD[k, t]), "goals_for": int(GF[k, t])})
    pd.DataFrame(dr).to_csv(DATA / "season_one.csv", index=False)
    top2 = []
    for k in range(R):
        order = np.argsort(-key[k])
        top2.append({"round": k + 1, "leader": NAMES[order[0]], "leader_points": int(P[k, order[0]]),
                     "second": NAMES[order[1]], "second_points": int(P[k, order[1]]),
                     "lead": int(P[k, order[0]] - P[k, order[1]]), "rounds_left": R - k - 1,
                     "clinched": bool(P[k, order[0]] > np.delete(P[k], order[0]).max() + 3 * (R - k - 1))})
    pd.DataFrame(top2).to_csv(RES / "season_one_top2.csv", index=False)
    one = {"lock": int(a["lock"][i]), "clinch": int(a["clinch"][i]), "champion": NAMES[sim["leader"][i, -1]]}

    # 確かめ：27通り
    grid = []
    for n in [8, 12, 16]:
        for s in [0.15, 0.3, 0.5]:
            for mu in [1.0, 1.3, 1.8]:
                sm = simulate(rng, GRID_SEASONS, n, s, mu)
                aa = analyze(sm)
                sm_ = summary(aa)
                grid.append({"teams": n, "strength_sd": s, "mean_goals": mu, **sm_})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    out = {"base": {"teams": N_BASE, "strength_sd": S_BASE, "mean_goals": MU_BASE, "seasons": SEASONS, **base},
           "season_one": one,
           "grid": {"settings": int(len(grid)),
                    "gap_mean_min": r(grid.gap_mean.min(), 3),
                    "gap_mean_per_rounds_min": r(grid.gap_mean_per_rounds.min()), "gap_mean_per_rounds_max": r(grid.gap_mean_per_rounds.max()), "gap_mean_max": r(grid.gap_mean.max(), 3),
                    "gap_median_min": float(grid.gap_median.min()), "gap_median_max": float(grid.gap_median.max()),
                    "share_gap_ge5_min": r(grid.share_gap_ge5.min()), "share_gap_ge5_max": r(grid.share_gap_ge5.max()),
                    "share_not_clinched_min": r(grid.share_not_clinched_tie_on_points.min()),
                    "share_not_clinched_max": r(grid.share_not_clinched_tie_on_points.max()),
                    "teams12_gap_mean_min": r(grid[grid.teams == 12].gap_mean.min(), 3),
                    "teams12_gap_mean_max": r(grid[grid.teams == 12].gap_mean.max(), 3)}}
    out["run_sec"] = round(time.time() - t0, 1)
    rs = out.pop("run_sec")
    with open(RES / "a1410_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：節ごとの分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = by_round["round"].values
    ax.bar(x - 0.2, by_round.share_lock * 100, 0.4, color=BLUE, label="首位がそのあと入れかわらなくなった節（終わってから分かる）")
    ax.bar(x + 0.2, by_round.share_clinch * 100, 0.4, color=ORANGE, label="数の上で優勝が決まった節")
    ax.set_xlabel("節"); ax.set_ylabel("シーズンの割合（%）"); ax.set_ylim(0, None)
    ax.set_xticks(range(1, R + 1, 1)); ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("12チーム・22節：首位がそのあと入れかわらなくなった節と、数の上で決まった節", fontsize=12)
    save(fig, "a1410_rounds.png", SRC)

    # 図2：差の分布
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(gap_df.gap_rounds, gap_df.share * 100, color=GRAY)
    ax.axvline(base["gap_mean"], color=INK, lw=1, ls="--")
    ax.text(base["gap_mean"] + 0.2, ax.get_ylim()[1] * 0.92, f"平均 {base['gap_mean']}節", fontsize=9)
    ax.set_xlabel("数の上で決まった節 − 首位がそのあと入れかわらなくなった節（節）")
    ax.set_ylabel("シーズンの割合（%）"); ax.set_ylim(0, None)
    ax.set_title("2つの節の離れ（数の上で決まったシーズン）")
    save(fig, "a1410_gap.png", SRC)

    # 図3：27通りの平均の離れ
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    cols = {8: LIGHT, 12: BLUE, 16: INK}
    labels = []
    xs = np.arange(9)
    for j, n in enumerate([8, 12, 16]):
        sub = grid[grid.teams == n]
        ax.bar(xs + (j - 1) * 0.27, sub.gap_mean.values, 0.27, color=cols[n], label=f"{n}チーム（{2*(n-1)}節）")
    lab = [f"差{s}\n点{mu}" for s in [0.15, 0.3, 0.5] for mu in [1.0, 1.3, 1.8]]
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=8)
    ax.set_ylabel("平均の離れ（節）"); ax.set_ylim(0, None)
    ax.set_xlabel("強さの標準偏差（差）と、力が同じときの1チームの平均の点（点）")
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("置き方を変えた27通りの平均の離れ（各4,000シーズン）")
    save(fig, "a1410_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print("sec", rs)


if __name__ == "__main__":
    main()
