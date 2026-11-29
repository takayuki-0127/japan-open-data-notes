"""1412 前の年の優勝に要った勝ち点を今年の目安にすると、目安はどれだけ外れるのか？（架空のデータ）

作成者が置いた架空の大人の社内リーグ。12チーム・2回総当たり（22試合ずつ）。本拠地の有利はなし。勝ち3・引き分け1・負け0。
チームの本当の強さ θ は平均0・標準偏差 s の正規分布から年ごとに引き直す。
1試合の点は、i の点の平均＝μ×exp(θi−θj)、j の点の平均＝μ×exp(θj−θi) の、まれに起きることの回数の散らばり方の乱数。
μ が小さいほど点が入りにくく、引き分けが増える。
年の置き方：力の差 s（0.15・0.3・0.45）× 点の入り方 μ（1.0・1.3・1.8）の9通り。各20,000シーズン。
目安：前の年の優勝チームの勝ち点。外れ＝今年の優勝チームの勝ち点 − 目安。
 ①置き方が同じ年どうし（s＝0.3・μ＝1.3 が2年続く）：偶然だけの外れ
 ②置き方が年ごとに9通りから等しい確からしさで変わる：偶然＋置き方の違い
 前の年と今年の置き方の81の組で、外れの平均・目安に届かずに優勝した割合を数えた。
順位は勝ち点→得失点差→総得点→抽選。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1412
SRC = "出典：架空の社内リーグ（作成者が置いた強さ・点の入り方からの乱数、seed 1412）"
N = 12
SDS, MUS = [0.15, 0.3, 0.45], [1.0, 1.3, 1.8]
S_BASE, MU_BASE = 0.3, 1.3
SEASONS, PAIRS = 20000, 20000


def r(x, d=4):
    return round(float(x), d) + 0.0


def schedule(n):
    t = list(range(n))
    rounds = []
    for _ in range(n - 1):
        rounds.append([(t[k], t[n - 1 - k]) for k in range(n // 2)])
        t = [t[0]] + [t[-1]] + t[1:-1]
    rounds = rounds + [[(b, a) for a, b in rd] for rd in rounds]
    H = np.array([[a for a, b in rd] for rd in rounds]).ravel()
    A = np.array([[b for a, b in rd] for rd in rounds]).ravel()
    return H, A


def simulate(rng, S, s, mu, th=None):
    H, A = schedule(N)
    if th is None:
        th = rng.normal(0, s, (S, N))
    d = th[:, H] - th[:, A]
    gh = rng.poisson(mu * np.exp(d)); ga = rng.poisson(mu * np.exp(-d))
    P = np.zeros((S, N)); GD = np.zeros((S, N)); GF = np.zeros((S, N))
    ph = 3 * (gh > ga) + (gh == ga); pa = 3 * (ga > gh) + (gh == ga)
    for k in range(len(H)):
        P[:, H[k]] += ph[:, k]; P[:, A[k]] += pa[:, k]
        GD[:, H[k]] += gh[:, k] - ga[:, k]; GD[:, A[k]] += ga[:, k] - gh[:, k]
        GF[:, H[k]] += gh[:, k]; GF[:, A[k]] += ga[:, k]
    key = P * 1e6 + (GD + 1000) * 1e3 + GF + rng.random((S, N)) * 0.5
    order = np.argsort(-key, 1)
    P1 = np.take_along_axis(P, order[:, :1], 1)[:, 0]
    P2 = np.take_along_axis(P, order[:, 1:2], 1)[:, 0]
    return dict(P1=P1, P2=P2, draw=(gh == ga).mean(), P=P, GD=GD, GF=GF, th=th, order=order)


def err_stats(last1, this1, this2):
    e = this1 - last1
    return {"error_mean": r(e.mean(), 3), "error_abs_mean": r(np.abs(e).mean(), 3), "error_sd": r(e.std(), 3),
            "error_p5": float(np.percentile(e, 5)), "error_p95": float(np.percentile(e, 95)),
            "share_abs_error_ge5": r((np.abs(e) >= 5).mean()),
            "share_champion_below_target": r((this1 < last1).mean()),
            "share_second_reached_target": r((this2 >= last1).mean())}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    pools = {}
    rows = []
    for s in SDS:
        for mu in MUS:
            sm = simulate(rng, SEASONS, s, mu)
            pools[(s, mu)] = sm
            rows.append({"strength_sd": s, "mean_goals": mu, "share_draw": r(sm["draw"]),
                         "champion_points_mean": r(sm["P1"].mean(), 3), "champion_points_sd": r(sm["P1"].std(), 3),
                         "champion_points_p5": float(np.percentile(sm["P1"], 5)),
                         "champion_points_p95": float(np.percentile(sm["P1"], 95)),
                         "second_points_mean": r(sm["P2"].mean(), 3)})
    types = pd.DataFrame(rows); types.to_csv(RES / "by_year_setting.csv", index=False)

    # ① 置き方が同じ年どうし
    b = pools[(S_BASE, MU_BASE)]
    i = rng.integers(0, SEASONS, PAIRS); j = rng.integers(0, SEASONS, PAIRS)
    keep = i != j
    i, j = i[keep], j[keep]
    same = err_stats(b["P1"][i], b["P1"][j], b["P2"][j])
    e_same = b["P1"][j] - b["P1"][i]
    # ② 置き方が年ごとに変わる
    keys = list(pools.keys())
    ta = rng.integers(0, 9, PAIRS); tb = rng.integers(0, 9, PAIRS)
    ia = rng.integers(0, SEASONS, PAIRS); ib = rng.integers(0, SEASONS, PAIRS)
    L1 = np.array([pools[keys[t]]["P1"][k] for t, k in zip(ta, ia)])
    T1 = np.array([pools[keys[t]]["P1"][k] for t, k in zip(tb, ib)])
    T2 = np.array([pools[keys[t]]["P2"][k] for t, k in zip(tb, ib)])
    vary = err_stats(L1, T1, T2)
    e_vary = T1 - L1
    # 外れの分布
    lo, hi = int(min(e_same.min(), e_vary.min())), int(max(e_same.max(), e_vary.max()))
    dist = pd.DataFrame({"error_points": np.arange(lo, hi + 1)})
    dist["share_same_setting"] = [r((e_same == k).mean()) for k in dist.error_points]
    dist["share_setting_varies"] = [r((e_vary == k).mean()) for k in dist.error_points]
    dist.to_csv(RES / "error_dist.csv", index=False)

    # 81の組
    pr = []
    for (s0, m0) in keys:
        for (s1, m1) in keys:
            A = pools[(s0, m0)]; B = pools[(s1, m1)]
            ii = rng.integers(0, SEASONS, 4000); jj = rng.integers(0, SEASONS, 4000)
            st = err_stats(A["P1"][ii], B["P1"][jj], B["P2"][jj])
            pr.append({"last_strength_sd": s0, "last_mean_goals": m0, "this_strength_sd": s1, "this_mean_goals": m1,
                       "mean_gap_of_setting": r(B["P1"].mean() - A["P1"].mean(), 3), **st})
    pr = pd.DataFrame(pr)
    pr["error_mean_1d"] = [round(float(x), 1) + 0.0 for x in pr.error_mean]
    pr.to_csv(RES / "pairs81.csv", index=False)
    same_set = pr[(pr.last_strength_sd == pr.this_strength_sd) & (pr.last_mean_goals == pr.this_mean_goals)]

    # 1年分のデータ（基本の置き方の1シーズン目）
    k = 0
    o = b["order"][k]
    tab = pd.DataFrame({"rank": np.arange(1, N + 1), "team": [chr(65 + t) for t in o],
                        "points": b["P"][k, o].astype(int), "goal_diff": b["GD"][k, o].astype(int),
                        "goals_for": b["GF"][k, o].astype(int)})
    tab.to_csv(DATA / "season_one.csv", index=False)

    bt = types.set_index(["strength_sd", "mean_goals"])
    out = {"settings": {"teams": N, "games_each": 2 * (N - 1), "seasons_each": SEASONS, "pairs": int(PAIRS),
                        "base_strength_sd": S_BASE, "base_mean_goals": MU_BASE},
           "by_year_setting": {"champion_points_mean_min": r(types.champion_points_mean.min(), 3),
                               "champion_points_mean_max": r(types.champion_points_mean.max(), 3),
                               "share_draw_min": r(types.share_draw.min()), "share_draw_max": r(types.share_draw.max()),
                               "base_champion_points_mean": r(bt.loc[(S_BASE, MU_BASE), "champion_points_mean"], 3),
                               "base_share_draw": r(bt.loc[(S_BASE, MU_BASE), "share_draw"])},
           "same_setting": same, "setting_varies": vary,
           "pairs81": {"error_mean_min": r(pr.error_mean.min(), 3), "error_mean_max": r(pr.error_mean.max(), 3),
                       "share_champion_below_target_min": r(pr.share_champion_below_target.min()),
                       "share_champion_below_target_max": r(pr.share_champion_below_target.max()),
                       "base_last_error_mean_min": r(pr[(pr.last_strength_sd == S_BASE) & (pr.last_mean_goals == MU_BASE)].error_mean.min(), 3),
                       "base_last_error_mean_max": r(pr[(pr.last_strength_sd == S_BASE) & (pr.last_mean_goals == MU_BASE)].error_mean.max(), 3),
                       "base_last_max_abs_error_minus_gap": r((pr[(pr.last_strength_sd == S_BASE) & (pr.last_mean_goals == MU_BASE)].error_mean - pr[(pr.last_strength_sd == S_BASE) & (pr.last_mean_goals == MU_BASE)].mean_gap_of_setting).abs().max(), 3),
                       "same_setting_error_abs_mean_min": r(same_set.error_abs_mean.min(), 3),
                       "same_setting_error_abs_mean_max": r(same_set.error_abs_mean.max(), 3),
                       "same_setting_share_below_min": r(same_set.share_champion_below_target.min()),
                       "same_setting_share_below_max": r(same_set.share_champion_below_target.max())}}
    # レビューで追加：同じ12チーム（強さを引き直さない）が2年続くときの外れ。ほかの結果を変えないよう別の乱数の列で数える
    rng2 = np.random.default_rng(SEED + 100000)
    th_fixed = rng2.normal(0, S_BASE, (PAIRS, N))
    y1 = simulate(rng2, PAIRS, S_BASE, MU_BASE, th=th_fixed)
    y2 = simulate(rng2, PAIRS, S_BASE, MU_BASE, th=th_fixed)
    out["same_teams_check"] = err_stats(y1["P1"], y2["P1"], y2["P2"])
    out["same_teams_check"]["share_same_champion_team"] = r((y1["order"][:, 0] == y2["order"][:, 0]).mean())
    with open(RES / "a1412_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：年の置き方ごとの優勝の勝ち点
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = np.arange(3)
    for jx, (mu, c) in enumerate(zip(MUS, [INK, BLUE, LIGHT])):
        sub = types[types.mean_goals == mu]
        ax.bar(xs + (jx - 1) * 0.27, sub.champion_points_mean, 0.27, color=c,
               label=f"点の入り方{mu}（引き分け{sub.share_draw.min()*100:.2f}〜{sub.share_draw.max()*100:.2f}%）")
    ax.set_xticks(xs); ax.set_xticklabels([f"力の差 {s}" for s in SDS])
    ax.set_ylabel("優勝チームの勝ち点（平均）"); ax.set_ylim(0, 66)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_title("年の置き方9通りの、優勝チームの勝ち点（22試合、各20,000シーズン）", fontsize=12)
    save(fig, "a1412_by_setting.png", SRC)

    # 図2：外れの分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(dist.error_points - 0.2, dist.share_same_setting * 100, 0.4, color=BLUE, label="置き方が同じ年どうし")
    ax.bar(dist.error_points + 0.2, dist.share_setting_varies * 100, 0.4, color=ORANGE, label="置き方が年ごとに9通りから変わる")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("今年の優勝チームの勝ち点 − 前の年の優勝チームの勝ち点（点）")
    ax.set_ylabel("年の組の割合（%）"); ax.set_ylim(0, None); ax.set_xlim(-25, 25)
    ax.legend(fontsize=9, frameon=False)
    ax.set_title("前の年の優勝の勝ち点を目安にしたときの外れ（各20,000組）")
    save(fig, "a1412_error.png", SRC)

    # 図3：81の組の外れの平均
    fig, ax = plt.subplots(figsize=(7.5, 6))
    lab = [f"差{s}・点{m}" for s, m in keys]
    M = pr.pivot_table(index=["last_strength_sd", "last_mean_goals"], columns=["this_strength_sd", "this_mean_goals"], values="error_mean_1d").values
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for a_ in range(9):
        for b_ in range(9):
            ax.text(b_, a_, f"{M[a_, b_]}", ha="center", va="center", fontsize=7, color=("white" if abs(M[a_, b_]) >= 9 else INK))
    ax.set_xticks(range(9)); ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(9)); ax.set_yticklabels(lab, fontsize=8)
    ax.set_xlabel("今年の置き方"); ax.set_ylabel("前の年の置き方")
    fig.colorbar(im, ax=ax, shrink=0.7, label="外れの平均（点）")
    ax.set_title("前の年と今年の置き方の81の組の、外れの平均（各4,000組）", fontsize=12)
    save(fig, "a1412_pairs81.png", SRC, y=-0.1)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print(types.to_string()); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
