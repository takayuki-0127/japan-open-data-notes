"""1406 途中で抜けたチームの記録を全部消すか、それまでの試合を残すかで、ほかのチームの順位はどれだけ動くか（架空のリーグ）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1406
N_TEAM = 12
SRC = "出典：架空の地域の大人のリーグ（作成者が置いた強さ・抜けたチームからの乱数、seed 1406）"


def schedule(n=N_TEAM):
    """2回総当たり（22節）。返り値は (節, 本拠地, 相手) の配列（節は0から）"""
    rows = []
    for r in range(n - 1):
        pairs = [(n - 1, r)] + [((r + k) % (n - 1), (r - k) % (n - 1)) for k in range(1, n // 2)]
        for k, (a, b) in enumerate(pairs):
            if k == 0:
                home, away = (a, b) if r % 2 == 0 else (b, a)
            else:
                home, away = (a, b) if k % 2 == 1 else (b, a)
            rows.append((r, home, away))
    first = np.array(rows)
    second = first[:, [0, 2, 1]].copy()
    second[:, 0] += n - 1
    return np.vstack([first, second])


def count_draw(u, lam, kmax=20):
    """平均 lam の点の数の乱数（1点ずつが独立に入ると置いた分布）を、一様乱数 u から逆に引く"""
    p = np.exp(-lam)
    cum = p.copy()
    g = np.zeros(u.shape, dtype=np.int64)
    for k in range(1, kmax + 1):
        g += (u > cum)
        p = p * lam / k
        cum = cum + p
    return g


def table(gh, ga, sch, played, T=N_TEAM):
    S = gh.shape[0]
    hm, aw = sch[:, 1], sch[:, 2]
    m = played.astype(float)
    ph = np.where(gh > ga, 3, np.where(gh == ga, 1, 0)) * m
    pa = np.where(ga > gh, 3, np.where(gh == ga, 1, 0)) * m
    out = {k: np.zeros((S, T)) for k in ("pts", "gd", "gf", "gp")}
    for idx, sp, gfor, gagn in ((hm, ph, gh, ga), (aw, pa, ga, gh)):
        for t in range(T):
            sel = idx == t
            out["pts"][:, t] += sp[:, sel].sum(1)
            out["gd"][:, t] += ((gfor - gagn) * m)[:, sel].sum(1)
            out["gf"][:, t] += (gfor * m)[:, sel].sum(1)
            out["gp"][:, t] += m[:, sel].sum(1)
    return out


def rank(keys, exclude):
    """keys は上位から。exclude のチーム（抜けたチーム）は最下位の外に置き、ほかの11チームに1〜11を付ける"""
    k0 = np.where(exclude, -np.inf, keys[0])
    order = np.lexsort(tuple([k for k in keys[:0:-1]] + [k0]), axis=-1)[:, ::-1]
    S, T = order.shape
    r = np.empty_like(order)
    r[np.arange(S)[:, None], order] = np.arange(1, T + 1)
    return r


def rcorr_masked(a, b, keep):
    """抜けたチームを除いた11チームの順位どうしの相関"""
    out = np.empty(a.shape[0])
    for s in range(a.shape[0]):
        x, y = a[s, keep[s]].astype(float), b[s, keep[s]].astype(float)
        x -= x.mean(); y -= y.mean()
        out[s] = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())
    return out


def run(rng, S, k_days, w_type="random", theta_sd=0.3, h=0.25, style_sd=0.15, mu=np.log(1.3)):
    sch = schedule()
    M = len(sch)
    theta = rng.normal(0, theta_sd, (S, N_TEAM))
    style = rng.normal(0, style_sd, (S, N_TEAM))
    hm, aw = sch[:, 1], sch[:, 2]
    base = mu - style[:, hm] - style[:, aw]
    gh = count_draw(rng.random((S, M)), np.exp(base + theta[:, hm] - theta[:, aw] + h))
    ga = count_draw(rng.random((S, M)), np.exp(base + theta[:, aw] - theta[:, hm]))
    lot = rng.random((S, N_TEAM))
    if w_type == "random":
        w = rng.integers(0, N_TEAM, S)
    elif w_type == "weakest":
        w = theta.argmin(1)
    else:
        w = theta.argmax(1)
    isw = np.zeros((S, N_TEAM), bool); isw[np.arange(S), w] = True
    w_in = (hm[None, :] == w[:, None]) | (aw[None, :] == w[:, None])      # 抜けたチームの試合
    before = sch[:, 0][None, :] < k_days                                   # 抜ける前に行えた試合
    played_no_w = ~w_in                                                    # A：抜けたチームの試合を全部消す
    played_keep = ~w_in | (w_in & before)                                  # B：抜ける前の試合は残す
    A = table(gh, ga, sch, played_no_w)
    B = table(gh, ga, sch, played_keep)
    rA = rank([A["pts"], A["gd"], A["gf"], lot], isw)
    rB = rank([B["pts"], B["gd"], B["gf"], lot], isw)
    rB2 = rank([B["pts"] / B["gp"], B["gd"] / B["gp"], B["gf"] / B["gp"], lot], isw)
    rT = rank([theta], isw)
    keep = ~isw
    # 抜けたチームと抜ける前に当たった回数
    met = np.zeros((S, N_TEAM), int)
    for t in range(N_TEAM):
        met[:, t] = (w_in & before & ((hm == t) | (aw == t))[None, :]).sum(1)
    met[isw] = -1
    return dict(theta=theta, w=w, isw=isw, keep=keep, A=A, B=B, rA=rA, rB=rB, rB2=rB2, rT=rT, met=met,
                sch=sch, gh=gh, ga=ga)


def summarize(o):
    rA, rB, rB2, rT, keep = o["rA"], o["rB"], o["rB2"], o["rT"], o["keep"]
    met = o["met"]
    d = o["B"]["pts"] - o["A"]["pts"]
    out = {
        "teams_differ_A_B": float(((rA != rB) & keep).sum(1).mean()),
        "seasons_any_differ_A_B": float(((rA != rB) & keep).any(1).mean()),
        "champion_differ_A_B": float((rA.argmin(1) != rB.argmin(1)).mean()),
        "teams_differ_A_Bpg": float(((rA != rB2) & keep).sum(1).mean()),
        "rank_corr_true_A": float(rcorr_masked(rA, rT, keep).mean()),
        "rank_corr_true_B": float(rcorr_masked(rB, rT, keep).mean()),
        "rank_corr_true_Bpg": float(rcorr_masked(rB2, rT, keep).mean()),
        "best_is_champion_A": float((rA.argmin(1) == rT.argmin(1)).mean()),
        "best_is_champion_B": float((rB.argmin(1) == rT.argmin(1)).mean()),
    }
    for c in (0, 1, 2):
        sel = met == c
        out[f"share_teams_met_{c}"] = float(sel.sum() / keep.sum())
        out[f"points_B_minus_A_met_{c}"] = float(d[sel].mean()) if sel.any() else float("nan")
        up = (rA - rB)[sel]
        out[f"rank_up_B_vs_A_met_{c}"] = float(up.mean()) if sel.any() else float("nan")
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S, K = 4000, 8
    o = run(rng, S, K)
    base = summarize(o)

    # 抜けたチームの強さの順位ごと（基本の置き方）
    w_true_rank = np.empty(S, int)
    full_rank = np.argsort(np.argsort(-o["theta"], 1), 1) + 1
    w_true_rank = full_rank[np.arange(S), o["w"]]
    d = o["B"]["pts"] - o["A"]["pts"]
    rows = []
    for wr in range(1, N_TEAM + 1):
        ss = w_true_rank == wr
        for c in (0, 1):
            sel = (o["met"] == c) & ss[:, None]
            rows.append({"withdrawn_true_rank": wr, "times_met_before": c, "team_seasons": int(sel.sum()),
                         "points_B_minus_A": round(float(d[sel].mean()), 3),
                         "rank_up_B_vs_A": round(float((o["rA"] - o["rB"])[sel].mean()), 3)})
    by_w = pd.DataFrame(rows)
    by_w.to_csv(RES / "by_withdrawn_strength.csv", index=False)

    # 確かめ：抜けた節 × 抜けたチームの強さ
    grid = []
    for wt in ("random", "weakest", "strongest"):
        for kd in (4, 8, 11, 14, 18):
            sm = summarize(run(rng, 1500, kd, w_type=wt))
            row = {"withdrawn_type": wt, "withdrew_after_matchday": kd}
            row.update({k: round(v, 2 if k.startswith(("teams_", "points_", "rank_up")) else 4) for k, v in sm.items()})
            grid.append(row)
    for tsd in (0.15, 0.45):
        sm = summarize(run(rng, 1500, K, theta_sd=tsd))
        row = {"withdrawn_type": f"random_strength_sd_{tsd}", "withdrew_after_matchday": K}
        row.update({k: round(v, 2 if k.startswith(("teams_", "points_", "rank_up")) else 4) for k, v in sm.items()})
        grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 1回分のシーズン
    s0 = 0
    one = pd.DataFrame({"team": [chr(65 + i) for i in range(N_TEAM)], "strength": np.round(o["theta"][s0], 3),
                        "withdrawn": o["isw"][s0].astype(int), "times_met_withdrawn": o["met"][s0],
                        "points_delete_all": o["A"]["pts"][s0].astype(int), "rank_delete_all": o["rA"][s0],
                        "points_keep_played": o["B"]["pts"][s0].astype(int), "rank_keep_played": o["rB"][s0],
                        "games_keep_played": o["B"]["gp"][s0].astype(int)})
    one.loc[one.withdrawn == 1, ["rank_delete_all", "rank_keep_played"]] = -1
    one.to_csv(DATA / "season_one.csv", index=False)

    main_json = {
        "setting": {"teams": N_TEAM, "games": 22, "withdrew_after_matchday": K, "withdrawn": "12チームからでたらめに1チーム",
                    "home_edge": 0.25, "strength_sd": 0.3, "style_sd": 0.15, "mean_goals_per_team": 1.3, "seasons": S},
        "base": {k: round(v, 2 if k.startswith(("teams_", "points_", "rank_up")) else 4) for k, v in base.items()},
        "grid_range": {
            "teams_differ_A_B": [float(grid.teams_differ_A_B.min()), float(grid.teams_differ_A_B.max())],
            "champion_differ_A_B": [float(grid.champion_differ_A_B.min()), float(grid.champion_differ_A_B.max())],
            "rank_corr_true_B_minus_A": [round(float((grid.rank_corr_true_B - grid.rank_corr_true_A).min()), 4),
                                         round(float((grid.rank_corr_true_B - grid.rank_corr_true_A).max()), 4)],
            "settings": int(len(grid)),
        },
    }
    with open(RES / "a1406_main.json", "w", encoding="utf-8") as fp:
        json.dump(main_json, fp, ensure_ascii=False, indent=1)

    # 図1：抜けたチームの本当の強さの順位ごとの、残す決まりで増える勝ち点と順位の動き
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    g1 = by_w[by_w.times_met_before == 1]
    ax1.bar(g1.withdrawn_true_rank, g1.points_B_minus_A, 0.7, color=BLUE)
    for x, v in zip(g1.withdrawn_true_rank, g1.points_B_minus_A):
        ax1.text(x, v + 0.03, f"{v:.2f}", ha="center", fontsize=7.5)
    ax1.set_ylim(0, g1.points_B_minus_A.max() * 1.2)
    ax1.set_xticks(range(1, N_TEAM + 1))
    ax1.set_xlabel("抜けたチームの本当の強さの順位（1がいちばん強い）")
    ax1.set_ylabel("残す決まりで増える勝ち点（平均）")
    ax1.set_title("抜ける前に当たっていたチーム", fontsize=11)
    w = 0.4
    for c, off, col, lb in ((1, -w / 2, BLUE, "抜ける前に当たっていた"), (0, w / 2, ORANGE, "まだ当たっていなかった")):
        g = by_w[by_w.times_met_before == c]
        ax2.bar(g.withdrawn_true_rank + off, g.rank_up_B_vs_A, w, color=col, label=lb)
    ax2.axhline(0, color=INK, lw=0.8)
    lim = float(np.abs(by_w.rank_up_B_vs_A).max()) * 1.3
    ax2.set_ylim(-lim, lim)
    ax2.set_xticks(range(1, N_TEAM + 1))
    ax2.set_xlabel("抜けたチームの本当の強さの順位（1がいちばん強い）")
    ax2.set_ylabel("消す決まりと比べた順位の上がり（平均）")
    ax2.set_title("順位の動き（＋が上がった）", fontsize=11)
    ax2.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("8節を終えて抜けたとき：残すと消すの違い（当たっていなかったチームの勝ち点は同じ）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1406_points_by_withdrawn.png", SRC)

    # 図2：抜けた節ごとの、2つの決まりで順位の違うチームの数
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for wt, c, lb in (("random", BLUE, "でたらめな1チームが抜ける"), ("weakest", ORANGE, "いちばん弱いチームが抜ける"),
                      ("strongest", GRAY, "いちばん強いチームが抜ける")):
        g = grid[grid.withdrawn_type == wt]
        ax.plot(g.withdrew_after_matchday, g.teams_differ_A_B, marker="o", color=c, label=lb)
    ax.set_ylim(0, grid.teams_differ_A_B.max() * 1.3)
    ax.set_xticks([4, 8, 11, 14, 18])
    ax.set_xlabel("何節を終えたところで抜けたか（全22節）")
    ax.set_ylabel("2つの決まりで順位の違う\nチームの数（11チーム中、平均）", linespacing=1.6)
    ax.set_title("抜けた節と抜けたチームの強さで、順位の違いは変わる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1406_differ_by_matchday.png", SRC)

    # 図3：本当の強さの順との相関（抜けた節ごと、でたらめな1チーム）
    fig, ax = plt.subplots(figsize=(7.5, 4))
    g = grid[grid.withdrawn_type == "random"]
    for col, c, lb in (("rank_corr_true_A", BLUE, "全部消す"), ("rank_corr_true_B", ORANGE, "それまでの試合を残す（勝ち点の合計）"),
                       ("rank_corr_true_Bpg", GRAY, "参考：残して1試合あたりで並べる")):
        ax.plot(g.withdrew_after_matchday, g[col], marker="o", color=c, label=lb)
    ax.set_ylim(0.80, 0.88)
    ax.set_xticks([4, 8, 11, 14, 18])
    ax.set_xlabel("何節を終えたところで抜けたか（全22節）")
    ax.set_ylabel("本当の強さの順位との相関\n（11チーム、平均）", linespacing=1.6)
    ax.set_title("本当の強さの順との近さ（でたらめな1チーム、縦軸は0.8から）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1406_corr_by_matchday.png", SRC)

    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 250)
    print(by_w.to_string()); print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
