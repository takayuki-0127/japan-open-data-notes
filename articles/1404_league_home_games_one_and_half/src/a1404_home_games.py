"""1404 2回総当たりを1回半に減らすと、本拠地の試合の数の偏りで勝ち点と順位はどれだけ動くか（架空のリーグ）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, FIG, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1404
N_TEAM = 12
SRC = "出典：架空の地域の大人のリーグ（作成者が置いた強さ・本拠地の有利からの乱数、seed 1404）"


def schedule(n=N_TEAM, rule="number"):
    """1回目の総当たり（11節）と、本拠地を入れかえた2回目（11節）。返り値は (節, 本拠地, 相手) の配列。
    rule="number"：2チームの番号の和の偶奇で本拠地を決める（1回目は各チーム5か6試合）
    rule="alternate"：節ごとに本拠地と相手先がなるべく交互になるよう決める（1回目は各チーム5か6試合）"""
    rows = []
    fixed = n - 1
    for r in range(n - 1):
        pairs = [(fixed, r)] + [((r + k) % (n - 1), (r - k) % (n - 1)) for k in range(1, n // 2)]
        for k, (a, b) in enumerate(pairs):
            if rule == "number":
                i, j = min(a, b), max(a, b)
                home, away = (i, j) if (i + j) % 2 == 1 else (j, i)
            elif k == 0:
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


def play(theta, style, U, V, sch, h, mu=np.log(1.3), split=False):
    """theta, style: (S, T)。U, V: (S, M) の一様乱数。本拠地の点の平均に exp(h) を掛ける。
    split=True は、同じ有利を両チームに半分ずつ掛ける（場所の偏りなし、点の入り方の全体はほぼ同じ）"""
    hm, aw = sch[:, 1], sch[:, 2]
    base = mu - style[:, hm] - style[:, aw]
    hh, ha = (h / 2, h / 2) if split else (h, 0.0)
    lam_h = np.exp(base + theta[:, hm] - theta[:, aw] + hh)
    lam_a = np.exp(base + theta[:, aw] - theta[:, hm] + ha)
    return count_draw(U, lam_h), count_draw(V, lam_a)


def table(gh, ga, sch, mask, S, T=N_TEAM):
    """mask の試合だけで勝ち点・得失点差・得点・試合数を数える"""
    hm, aw = sch[:, 1], sch[:, 2]
    m = mask.astype(float)
    ph = np.where(gh > ga, 3, np.where(gh == ga, 1, 0)) * m
    pa = np.where(ga > gh, 3, np.where(gh == ga, 1, 0)) * m
    pts = np.zeros((S, T)); gd = np.zeros((S, T)); gf = np.zeros((S, T)); gp = np.zeros((S, T))
    for idx, side_pts, gfor, gagn in ((hm, ph, gh, ga), (aw, pa, ga, gh)):
        for t in range(T):
            sel = idx == t
            pts[:, t] += side_pts[:, sel].sum(1)
            gd[:, t] += ((gfor - gagn) * m)[:, sel].sum(1)
            gf[:, t] += (gfor * m)[:, sel].sum(1)
            gp[:, t] += m[:, sel].sum(1)
    return pts, gd, gf, gp


def rank(pts, gd, gf, lot):
    """勝ち点 → 得失点差 → 得点 → 抽選。1が首位"""
    order = np.lexsort((lot, gf, gd, pts), axis=-1)[:, ::-1]
    r = np.empty_like(order)
    S, T = order.shape
    r[np.arange(S)[:, None], order] = np.arange(1, T + 1)
    return r


def rcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def true_rank(theta):
    order = np.argsort(-theta, axis=1)
    r = np.empty_like(order)
    r[np.arange(theta.shape[0])[:, None], order] = np.arange(1, theta.shape[1] + 1)
    return r


def run(rng, S, h, theta_sd, style_sd=0.15, keep_days=16, rule="number"):
    sch = schedule(rule=rule)
    M = len(sch)
    theta = rng.normal(0, theta_sd, (S, N_TEAM))
    style = rng.normal(0, style_sd, (S, N_TEAM))
    U = rng.random((S, M)); V = rng.random((S, M)); lot = rng.random((S, N_TEAM))
    gh, ga = play(theta, style, U, V, sch, h)
    gh0, ga0 = play(theta, style, U, V, sch, h, split=True)  # 同じ乱数で、有利を両チームに半分ずつにしたシーズン
    short = np.broadcast_to(sch[:, 0] < keep_days, (S, M))
    full = np.ones((S, M), bool)
    out = {"sch": sch, "theta": theta, "gh": gh, "ga": ga}
    for name, mk in (("short", short), ("full", full)):
        p, d, f, g = table(gh, ga, sch, mk, S)
        p0, d0, f0, g0 = table(gh0, ga0, sch, mk, S)
        out[name] = dict(pts=p, pts0=p0, rank=rank(p, d, f, lot), rank0=rank(p0, d0, f0, lot), gp=g)
    home_cnt = np.array([((sch[:, 1] == t) & (sch[:, 0] < keep_days)).sum() for t in range(N_TEAM)])
    out["home_cnt"] = home_cnt
    out["true_rank"] = true_rank(theta)
    return out


def summarize(o):
    hc = o["home_cnt"]
    s, f = o["short"], o["full"]
    hi, lo = hc == hc.max(), hc == hc.min()
    gain = s["pts"] - s["pts0"]           # 本拠地の有利で増えた勝ち点（チームごと）
    shift = s["rank0"] - s["rank"]        # 本拠地の有利で上がった順位（+が上がった）
    fgain = f["pts"] - f["pts0"]
    fshift = f["rank0"] - f["rank"]
    tr = o["true_rank"]
    return {
        "gain_gap_hi_lo": float(gain[:, hi].mean() - gain[:, lo].mean()),
        "shift_hi": float(shift[:, hi].mean()), "shift_lo": float(shift[:, lo].mean()),
        "teams_rank_changed_short": float((s["rank"] != s["rank0"]).sum(1).mean()),
        "teams_rank_changed_full": float((f["rank"] != f["rank0"]).sum(1).mean()),
        "champ_changed_short": float((s["rank"].argmin(1) != s["rank0"].argmin(1)).mean()),
        "champ_changed_full": float((f["rank"].argmin(1) != f["rank0"].argmin(1)).mean()),
        "corr_true_short": float(rcorr(s["rank"], tr).mean()),
        "corr_true_short_neutral": float(rcorr(s["rank0"], tr).mean()),
        "corr_true_full": float(rcorr(f["rank"], tr).mean()),
        "full_gain_sd_between_teams": float(fgain.std(1).mean()),
        "full_shift_abs": float(np.abs(fshift).mean()),
        "most_above_least": float((s["rank"][:, hi].min(1) < s["rank"][:, lo].max(1)).mean()) if hi.sum() == 1 and lo.sum() == 1 else float("nan"),
        "most_above_least_no_venue_gap": float((s["rank0"][:, hi].min(1) < s["rank0"][:, lo].max(1)).mean()) if hi.sum() == 1 and lo.sum() == 1 else float("nan"),
    }, gain, shift


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    S, H, TSD = 4000, 0.25, 0.3
    o = run(rng, S, H, TSD)
    hc = o["home_cnt"]
    s = o["short"]
    base, gain, shift = summarize(o)
    sch = o["sch"]
    # 本拠地と相手先の1試合あたりの勝ち点（1回目の総当たりの全試合）
    gh, ga = o["gh"], o["ga"]
    ppg_home = float(np.where(gh > ga, 3, np.where(gh == ga, 1, 0)).mean())
    ppg_away = float(np.where(ga > gh, 3, np.where(gh == ga, 1, 0)).mean())
    draw_share = float((gh == ga).mean())
    # 本拠地の試合の数ごと
    rows = []
    for c in sorted(set(hc.tolist())):
        sel = hc == c
        rows.append({"home_games": int(c), "away_games": int(16 - c), "teams": int(sel.sum()),
                     "points_mean": round(float(s["pts"][:, sel].mean()), 2),
                     "points_gain_from_venue_gap": round(float(gain[:, sel].mean()), 3),
                     "rank_up_from_venue_gap": round(float(shift[:, sel].mean()), 3),
                     "share_rank_up": round(float((shift[:, sel] > 0).mean()), 4),
                     "share_rank_down": round(float((shift[:, sel] < 0).mean()), 4)})
    by_home = pd.DataFrame(rows)
    by_home.to_csv(RES / "by_home_games.csv", index=False)

    # 確かめ：本拠地の有利の大きさ × 強さの差
    grid = []
    for h in (0.0, 0.15, 0.25, 0.4):
        for tsd in (0.15, 0.3, 0.45):
            og = run(rng, 2000, h, tsd)
            sm, g2, sh2 = summarize(og)
            ghh, gaa = og["gh"], og["ga"]
            grid.append({"home_edge": h, "strength_sd": tsd,
                         "draw_share": round(float((ghh == gaa).mean()), 4),
                         "ppg_home_minus_away": round(float(np.where(ghh > gaa, 3, np.where(ghh == gaa, 1, 0)).mean()
                                                            - np.where(gaa > ghh, 3, np.where(ghh == gaa, 1, 0)).mean()), 3),
                         "points_gap_most_vs_least_home": round(sm["gain_gap_hi_lo"], 3),
                         "rank_up_most_home": round(sm["shift_hi"], 3), "rank_up_least_home": round(sm["shift_lo"], 3),
                         "teams_rank_changed_short": round(sm["teams_rank_changed_short"], 3),
                         "teams_rank_changed_full": round(sm["teams_rank_changed_full"], 3),
                         "champion_changed_short": round(sm["champ_changed_short"], 4),
                         "champion_changed_full": round(sm["champ_changed_full"], 4),
                         "rank_corr_short": round(sm["corr_true_short"], 4),
                         "rank_corr_short_no_venue_gap": round(sm["corr_true_short_neutral"], 4),
                         "rank_corr_full": round(sm["corr_true_full"], 4),
                         "most_home_above_least_home": round(sm["most_above_least"], 4),
                         "most_home_above_least_home_no_venue_gap": round(sm["most_above_least_no_venue_gap"], 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # 1回分のシーズン
    one = pd.DataFrame({"team": [chr(65 + i) for i in range(N_TEAM)], "strength": np.round(o["theta"][0], 3),
                        "home_games": hc, "points": s["pts"][0].astype(int), "rank": s["rank"][0],
                        "points_no_venue_gap": s["pts0"][0].astype(int), "rank_no_venue_gap": s["rank0"][0],
                        "true_rank": o["true_rank"][0]})
    one.to_csv(DATA / "season_one.csv", index=False)

    spread = []
    for rule in ("number", "alternate"):
        sc = schedule(rule=rule)
        for kd in range(11, 23):
            c = np.array([((sc[:, 1] == t) & (sc[:, 0] < kd)).sum() for t in range(N_TEAM)])
            spread.append({"home_rule": rule, "matchdays_played": kd, "home_min": int(c.min()), "home_max": int(c.max())})
    oa = run(rng, S, H, TSD, rule="alternate")
    sa, _, _ = summarize(oa)
    pd.DataFrame(spread).to_csv(RES / "home_spread_by_matchdays.csv", index=False)
    main_json = {
        "setting": {"teams": N_TEAM, "games_full": 22, "games_short": 16, "matchdays_short": "1回目の11節＋2回目の5節",
                    "home_edge": H, "home_multiplier": round(float(np.exp(H)), 2), "strength_sd": TSD, "style_sd": 0.15, "mean_goals_per_team": 1.3, "seasons": S},
        "home_games_short": {str(int(c)): int((hc == c).sum()) for c in sorted(set(hc.tolist()))},
        "draw_share": round(draw_share, 4),
        "ppg_home": round(ppg_home, 3), "ppg_away": round(ppg_away, 3),
        "ppg_home_minus_away": round(ppg_home - ppg_away, 3),
        "points_gap_most_vs_least_home": round(base["gain_gap_hi_lo"], 3),
        "points_gap_formula": round((int(hc.max()) - int(hc.min())) * (ppg_home - ppg_away), 3),
        "home_games_diff_most_vs_least": int(hc.max()) - int(hc.min()),
        "rank_up_most_home": round(base["shift_hi"], 3), "rank_up_least_home": round(base["shift_lo"], 3),
        "teams_rank_changed_short": round(base["teams_rank_changed_short"], 3),
        "teams_rank_changed_full": round(base["teams_rank_changed_full"], 3),
        "champion_changed_short": round(base["champ_changed_short"], 4),
        "champion_changed_full": round(base["champ_changed_full"], 4),
        "rank_corr_short": round(base["corr_true_short"], 4),
        "rank_corr_short_no_venue_gap": round(base["corr_true_short_neutral"], 4),
        "rank_corr_full": round(base["corr_true_full"], 4),
        "alternate_rule_home_games_short": sorted(set(oa["home_cnt"].tolist())),
        "alternate_rule_rank_corr_short": round(sa["corr_true_short"], 4),
        "most_home_above_least_home": round(base["most_above_least"], 4),
        "most_home_above_least_home_no_venue_gap": round(base["most_above_least_no_venue_gap"], 4),
        "grid_range": {"points_gap": [float(grid.points_gap_most_vs_least_home.min()), float(grid.points_gap_most_vs_least_home.max())],
                       "champion_changed_short": [float(grid.champion_changed_short.min()), float(grid.champion_changed_short.max())]},
    }
    with open(RES / "a1404_main.json", "w", encoding="utf-8") as fp:
        json.dump(main_json, fp, ensure_ascii=False, indent=1)

    # 図1：本拠地の試合の数ごとの、本拠地の有利で増えた勝ち点
    fig, ax = plt.subplots(figsize=(7, 4))
    x = by_home.home_games.astype(str) + "試合"
    vals = by_home.points_gain_from_venue_gap
    bars = ax.bar(x, vals, color=[BLUE if v >= 0 else ORANGE for v in vals])
    for b, v, n in zip(bars, vals, by_home.teams):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.06 if v >= 0 else -0.06), f"{v:+.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    lim = float(np.abs(vals).max()) * 1.35
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("16試合のうち本拠地で戦う試合の数")
    ax.set_ylabel("場所の偏りで増えた勝ち点（平均）")
    ax.set_title("1回半の16試合：本拠地の試合の数ごとの勝ち点の増減")
    save(fig, "a1404_points_by_home.png", SRC)

    # 図2：順位の上がり下がり
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.4
    xi = np.arange(len(by_home))
    ax.bar(xi - w / 2, by_home.share_rank_up * 100, w, color=BLUE, label="順位が上がった")
    ax.bar(xi + w / 2, by_home.share_rank_down * 100, w, color=ORANGE, label="順位が下がった")
    for i, (u, d) in enumerate(zip(by_home.share_rank_up, by_home.share_rank_down)):
        ax.text(i - w / 2, u * 100 + 0.5, f"{u*100:.2f}", ha="center", fontsize=8)
        ax.text(i + w / 2, d * 100 + 0.5, f"{d*100:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xi); ax.set_xticklabels(x)
    ax.set_ylim(0, max(by_home.share_rank_up.max(), by_home.share_rank_down.max()) * 100 * 1.25)
    ax.set_xlabel("16試合のうち本拠地で戦う試合の数")
    ax.set_ylabel("シーズンの割合（%）")
    ax.set_title("有利を両チームに半分ずつにした同じシーズンと比べた順位の動き")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1404_rank_shift.png", SRC)

    # 図3：確かめ（本拠地の有利の大きさごとの勝ち点の差）
    fig, ax = plt.subplots(figsize=(7, 4))
    cols = {0.15: GRAY, 0.3: BLUE, 0.45: ORANGE}
    for tsd, c in cols.items():
        g = grid[grid.strength_sd == tsd]
        ax.plot(g.home_edge, g.points_gap_most_vs_least_home, marker="o", color=c, label=f"強さのばらつき {tsd}")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 0.15, 0.25, 0.4])
    ax.set_xlabel("本拠地の有利（本拠地の点の平均に掛ける倍率の対数）")
    ax.set_ylabel("本拠地11試合と5試合の\n勝ち点の差（平均）", linespacing=1.6)
    ax.set_title("確かめ：12通りの置き方（各2,000シーズン）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1404_grid.png", SRC)
    print(json.dumps(main_json, ensure_ascii=False, indent=1))
    print(by_home.to_string()); print(grid.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
