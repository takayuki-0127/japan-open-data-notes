"""1405 中止で行えなかった試合を、引き分けと数えるか、1試合あたりの勝ち点で並べるかで、順位はどれだけ違うか（架空のリーグ）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1405
N_TEAM = 12
SRC = "出典：架空の地域の大人のリーグ（作成者が置いた強さ・中止の試合からの乱数、seed 1405）"


def schedule(n=N_TEAM):
    """2回総当たり（22節）。返り値は (節, 本拠地, 相手) の配列"""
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


def play(rng, theta, style, sch, h, mu=np.log(1.3)):
    S, M = theta.shape[0], len(sch)
    hm, aw = sch[:, 1], sch[:, 2]
    base = mu - style[:, hm] - style[:, aw]
    lam_h = np.exp(base + theta[:, hm] - theta[:, aw] + h)
    lam_a = np.exp(base + theta[:, aw] - theta[:, hm])
    return count_draw(rng.random((S, M)), lam_h), count_draw(rng.random((S, M)), lam_a)


def table(gh, ga, sch, played, T=N_TEAM):
    """played の試合だけで、勝ち点・得失点差・得点・試合数をチームごとに数える"""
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


def rank(keys):
    """keys は上位から（勝ち点, 得失点差, 得点, 抽選）。大きいほど上。1が首位"""
    order = np.lexsort(tuple(keys[::-1]), axis=-1)[:, ::-1]
    S, T = order.shape
    r = np.empty_like(order)
    r[np.arange(S)[:, None], order] = np.arange(1, T + 1)
    return r


def rcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def true_rank(theta):
    return rank([theta])


def pick_cancel(rng, S, sch, K, mode):
    """中止にする試合を K 試合選ぶ。mode="random"：全試合からでたらめに、
    mode="two_grounds"：2チームの本拠地の試合（22試合）の中からでたらめに"""
    M = len(sch)
    c = np.zeros((S, M), bool)
    for s in range(S):
        if mode == "random":
            pool = np.arange(M)
        else:
            t2 = rng.choice(N_TEAM, 2, replace=False)
            pool = np.where(np.isin(sch[:, 1], t2))[0]
        c[s, rng.choice(pool, K, replace=False)] = True
    return c


def run(rng, S, K, theta_sd=0.3, h=0.25, style_sd=0.15, mode="random", keep=False):
    sch = schedule()
    theta = rng.normal(0, theta_sd, (S, N_TEAM))
    style = rng.normal(0, style_sd, (S, N_TEAM))
    gh, ga = play(rng, theta, style, sch, h)
    lot = rng.random((S, N_TEAM))
    cancel = pick_cancel(rng, S, sch, K, mode)
    full = table(gh, ga, sch, np.ones_like(cancel))
    part = table(gh, ga, sch, ~cancel)
    # A：中止の試合を引き分け（0対0）と数える
    extra = np.zeros((S, N_TEAM))
    for t in range(N_TEAM):
        extra[:, t] = (cancel & ((sch[:, 1] == t) | (sch[:, 2] == t))[None, :]).sum(1)
    ptsA = part["pts"] + extra
    rA = rank([ptsA, part["gd"], part["gf"], lot])
    # B：行えた試合の1試合あたりで並べる
    gp = part["gp"]
    rB = rank([part["pts"] / gp, part["gd"] / gp, part["gf"] / gp, lot])
    # 参考：何もしない（行えた試合の合計の勝ち点のまま）
    rC = rank([part["pts"], part["gd"], part["gf"], lot])
    rF = rank([full["pts"], full["gd"], full["gf"], lot])
    tr = true_rank(theta)
    o = dict(sch=sch, theta=theta, cancel=cancel, gh=gh, ga=ga, full=full, part=part, extra=extra,
             ptsA=ptsA, ptsB22=part["pts"] / gp * 22, rA=rA, rB=rB, rC=rC, rF=rF, tr=tr)
    return o


def summarize(o):
    rA, rB, rC, rF, tr = o["rA"], o["rB"], o["rC"], o["rF"], o["tr"]
    best = tr.argmin(1)
    out = {
        "teams_differ_A_B": float((rA != rB).sum(1).mean()),
        "seasons_any_differ_A_B": float((rA != rB).any(1).mean()),
        "champion_differ_A_B": float((rA.argmin(1) != rB.argmin(1)).mean()),
        "teams_differ_from_full_A": float((rA != rF).sum(1).mean()),
        "teams_differ_from_full_B": float((rB != rF).sum(1).mean()),
        "teams_differ_from_full_none": float((rC != rF).sum(1).mean()),
        "champion_same_as_full_A": float((rA.argmin(1) == rF.argmin(1)).mean()),
        "champion_same_as_full_B": float((rB.argmin(1) == rF.argmin(1)).mean()),
        "champion_same_as_full_none": float((rC.argmin(1) == rF.argmin(1)).mean()),
        "rank_corr_true_A": float(rcorr(rA, tr).mean()),
        "rank_corr_true_B": float(rcorr(rB, tr).mean()),
        "rank_corr_true_none": float(rcorr(rC, tr).mean()),
        "rank_corr_true_full": float(rcorr(rF, tr).mean()),
        "best_is_champion_A": float((rA.argmin(1) == best).mean()),
        "best_is_champion_B": float((rB.argmin(1) == best).mean()),
        "best_is_champion_full": float((rF.argmin(1) == best).mean()),
    }
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S, K = 4000, 6
    o = run(rng, S, K)
    base = summarize(o)

    # チームごと：中止がちょうど1試合のチームで、相手との強さの差ごとの勝ち点の増減（全部行えた場合と比べる）
    one = o["extra"] == 1
    sch, cancel, theta = o["sch"], o["cancel"], o["theta"]
    opp_diff = np.full(theta.shape, np.nan)
    for s in range(S):
        for m in np.where(cancel[s])[0]:
            hmt, awt = sch[m, 1], sch[m, 2]
            if one[s, hmt]:
                opp_diff[s, hmt] = theta[s, awt] - theta[s, hmt]
            if one[s, awt]:
                opp_diff[s, awt] = theta[s, hmt] - theta[s, awt]
    gainA = o["ptsA"] - o["full"]["pts"]
    gainB = o["ptsB22"] - o["full"]["pts"]
    edges = [-np.inf, -0.4, -0.2, 0, 0.2, 0.4, np.inf]
    labels = ["−0.4未満", "−0.4〜−0.2", "−0.2〜0", "0〜0.2", "0.2〜0.4", "0.4以上"]
    rows = []
    for lo, hi, lb in zip(edges[:-1], edges[1:], labels):
        sel = one & (opp_diff >= lo) & (opp_diff < hi)
        rows.append({"opponent_minus_self_strength": lb, "team_seasons": int(sel.sum()),
                     "points_vs_full_draw_rule": round(float(gainA[sel].mean()), 3),
                     "points_vs_full_per_game_rule": round(float(gainB[sel].mean()), 3),
                     "sd_vs_full_draw_rule": round(float(gainA[sel].std()), 3),
                     "sd_vs_full_per_game_rule": round(float(gainB[sel].std()), 3)})
    by_opp = pd.DataFrame(rows)
    by_opp.to_csv(RES / "by_opponent_strength.csv", index=False)

    # 確かめ：中止の数 × 強さのばらつき × 中止の集まり方
    grid = []
    for mode in ("random", "two_grounds"):
        for Kc in (2, 6, 12, 18):
            for tsd in (0.15, 0.3, 0.45):
                sm = summarize(run(rng, 1500, Kc, theta_sd=tsd, mode=mode))
                row = {"cancel_mode": mode, "cancelled": Kc, "strength_sd": tsd}
                row.update({k: round(v, 2 if k.startswith("teams_") else 4) for k, v in sm.items()})
                grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 1回分のシーズン
    s0 = 0
    p = o["part"]
    one_df = pd.DataFrame({"team": [chr(65 + i) for i in range(N_TEAM)], "strength": np.round(theta[s0], 3),
                           "true_rank": o["tr"][s0], "games_played": p["gp"][s0].astype(int),
                           "points_played": p["pts"][s0].astype(int), "points_draw_rule": o["ptsA"][s0].astype(int),
                           "points_per_game": np.round(p["pts"][s0] / p["gp"][s0], 3),
                           "rank_draw_rule": o["rA"][s0], "rank_per_game_rule": o["rB"][s0],
                           "points_if_all_played": o["full"]["pts"][s0].astype(int), "rank_if_all_played": o["rF"][s0]})
    one_df.to_csv(DATA / "season_one.csv", index=False)
    cm = [{"matchday": int(sch[m, 0]) + 1, "home": chr(65 + sch[m, 1]), "away": chr(65 + sch[m, 2]),
           "goals_home_if_played": int(o["gh"][s0, m]), "goals_away_if_played": int(o["ga"][s0, m])}
          for m in np.where(cancel[s0])[0]]
    pd.DataFrame(cm).to_csv(DATA / "season_one_cancelled.csv", index=False)

    g = o["gh"]; a = o["ga"]
    main_json = {
        "setting": {"teams": N_TEAM, "games": 22, "cancelled": K, "cancel_mode": "全132試合からでたらめに",
                    "home_edge": 0.25, "strength_sd": 0.3, "style_sd": 0.15, "mean_goals_per_team": 1.3, "seasons": S},
        "draw_share": round(float((g == a).mean()), 4),
        "base": {k: round(v, 2 if k.startswith("teams_") else 4) for k, v in base.items()},
        "grid_range": {
            "teams_differ_A_B": [float(grid.teams_differ_A_B.min()), float(grid.teams_differ_A_B.max())],
            "champion_differ_A_B": [float(grid.champion_differ_A_B.min()), float(grid.champion_differ_A_B.max())],
            "champion_same_as_full_B_minus_A": [round(float((grid.champion_same_as_full_B - grid.champion_same_as_full_A).min()), 4),
                                                round(float((grid.champion_same_as_full_B - grid.champion_same_as_full_A).max()), 4)],
            "rank_corr_true_A_minus_B": [round(float((grid.rank_corr_true_A - grid.rank_corr_true_B).min()), 4),
                                         round(float((grid.rank_corr_true_A - grid.rank_corr_true_B).max()), 4)],
            "teams_differ_from_full_A_minus_B": [round(float((grid.teams_differ_from_full_A - grid.teams_differ_from_full_B).min()), 2),
                                                 round(float((grid.teams_differ_from_full_A - grid.teams_differ_from_full_B).max()), 2)],
            "settings_B_fewer_teams_differ_from_full": int((grid.teams_differ_from_full_B < grid.teams_differ_from_full_A).sum()),
            "settings": int(len(grid)),
        },
    }
    with open(RES / "a1405_main.json", "w", encoding="utf-8") as fp:
        json.dump(main_json, fp, ensure_ascii=False, indent=1)

    # 図1：相手との強さの差ごとの勝ち点の増減
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    xi = np.arange(len(by_opp)); w = 0.4
    for off, col, c, lb in ((-w / 2, "points_vs_full_draw_rule", ORANGE, "引き分けと数える"),
                            (w / 2, "points_vs_full_per_game_rule", BLUE, "1試合あたりで並べる（22試合分に直す）")):
        vals = by_opp[col]
        ax.bar(xi + off, vals, w, color=c, label=lb)
        for x, v in zip(xi + off, vals):
            ax.text(x, v + (0.03 if v >= 0 else -0.03), f"{v:+.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    lim = float(np.abs(by_opp[["points_vs_full_draw_rule", "points_vs_full_per_game_rule"]].values).max()) * 1.4
    ax.set_ylim(-lim, lim)
    ax.set_xticks(xi); ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("中止になった試合の相手の強さ − 自分の強さ（右ほど強い相手）")
    ax.set_ylabel("全部行えた場合と比べた\n勝ち点の増減（平均）", linespacing=1.6)
    ax.set_title("中止がちょうど1試合のチーム：相手の強さで増減の向きが変わる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1405_points_by_opponent.png", SRC)

    # 図2：中止の数ごとの、2つの決まりで順位の違うチームの数
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for mode, c, lb in (("random", BLUE, "全試合からでたらめに中止"), ("two_grounds", ORANGE, "2チームの本拠地の試合に中止が集まる")):
        gg = grid[(grid.cancel_mode == mode) & (grid.strength_sd == 0.3)]
        ax.plot(gg.cancelled, gg.teams_differ_A_B, marker="o", color=c, label=lb)
        for x, v in zip(gg.cancelled, gg.teams_differ_A_B):
            dy = 0.12 if mode == "two_grounds" else -0.12
            ax.text(x, v + dy, f"{v:.2f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=8, color=c)
    ax.set_ylim(0, grid.teams_differ_A_B.max() * 1.25)
    ax.set_xticks([2, 6, 12, 18])
    ax.set_xlabel("中止になった試合の数（全132試合のうち）")
    ax.set_ylabel("2つの決まりで順位の違う\nチームの数（平均）", linespacing=1.6)
    ax.set_title("中止が増えるほど、決まりで順位の違うチームが増える（強さのばらつき0.3）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1405_differ_by_count.png", SRC)

    # 図3：全部行えた場合と順位の違うチームの数
    fig, ax = plt.subplots(figsize=(7.5, 4))
    gg = grid[(grid.cancel_mode == "random") & (grid.strength_sd == 0.3)]
    for col, c, lb in (("teams_differ_from_full_A", ORANGE, "引き分けと数える"),
                       ("teams_differ_from_full_B", BLUE, "1試合あたりで並べる"),
                       ("teams_differ_from_full_none", GRAY, "参考：行えた試合の合計のまま")):
        ax.plot(gg.cancelled, gg[col], marker="o", color=c, label=lb)
    ax.set_ylim(0, gg[["teams_differ_from_full_A", "teams_differ_from_full_B", "teams_differ_from_full_none"]].values.max() * 1.25)
    ax.set_xticks([2, 6, 12, 18])
    ax.set_xlabel("中止になった試合の数（全132試合のうち、でたらめに中止）")
    ax.set_ylabel("全部行えた場合と順位の違う\nチームの数（平均）", linespacing=1.6)
    ax.set_title("全部行えた場合の順位との違い（強さのばらつき0.3）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1405_differ_from_full.png", SRC)

    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print(by_opp.to_string())
    pd.set_option("display.width", 250)
    print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
