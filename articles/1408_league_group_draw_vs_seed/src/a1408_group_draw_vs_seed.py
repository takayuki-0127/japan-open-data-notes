"""1408 予選のグループをくじで分けるか、前の年の順位で分けるかで、決勝に残るチームの本当の強さはどれだけ違うのか（架空のゲームの大会、seed 1408）"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, LIGHT, GREEN

SEED = 1408
N = 16          # チーム数
G = 4           # 組の数（1組4チーム）
BASE = 1.3
K = 0.5
SOURCE = "出典：架空のゲームの大会（作成者が置いた強さ・点の入り方からの乱数、seed 1408）"
METHODS = ["くじ", "前の年の順位で4つに分けてから", "本当の強さで4つに分けてから（使えない）"]


def rank_rows(pts, gd, gf, u):
    key = pts * 1e6 + (gd + 500) * 1e3 + gf + u
    order = np.argsort(-key, axis=-1)
    return order


def prev_year_order(rng, theta_prev):
    """前の年の1回総当たり（16チーム・15試合）の順位。上から順のチーム番号を返す"""
    T = theta_prev.shape[0]
    i, j = np.triu_indices(N, 1)
    d = theta_prev[:, i] - theta_prev[:, j]
    gi = rng.poisson(BASE * np.exp(K * d))
    gj = rng.poisson(BASE * np.exp(-K * d))
    pts = np.zeros((T, N)); gd = np.zeros((T, N)); gf = np.zeros((T, N))
    pi = np.where(gi > gj, 3, np.where(gi == gj, 1, 0))
    pj = np.where(gj > gi, 3, np.where(gi == gj, 1, 0))
    for c in range(len(i)):
        pts[:, i[c]] += pi[:, c]; pts[:, j[c]] += pj[:, c]
        gd[:, i[c]] += gi[:, c] - gj[:, c]; gd[:, j[c]] += gj[:, c] - gi[:, c]
        gf[:, i[c]] += gi[:, c]; gf[:, j[c]] += gj[:, c]
    return rank_rows(pts, gd, gf, rng.random((T, N)))


def groups_from_pots(rng, order):
    """上から4チームずつを4つの入れ物に分け、各組に1チームずつくじで入れる。groups[t, g, slot]"""
    T = order.shape[0]
    groups = np.empty((T, G, 4), dtype=int)
    for pot in range(4):
        members = order[:, pot * 4:(pot + 1) * 4]
        perm = np.argsort(rng.random((T, 4)), axis=1)
        groups[:, :, pot] = np.take_along_axis(members, perm, axis=1)
    return groups


def groups_random(rng, T):
    perm = np.argsort(rng.random((T, N)), axis=1)
    return perm.reshape(T, G, 4)


def play_groups(rng, theta, groups, rounds):
    """組ごとに総当たり。各組の上位2チームを返す（勝ち点→得失点差→総得点→抽選）"""
    T = theta.shape[0]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] * rounds
    th = np.take_along_axis(theta[:, None, :].repeat(G, 1), groups, axis=2)  # (T,G,4)
    pts = np.zeros((T, G, 4)); gd = np.zeros((T, G, 4)); gf = np.zeros((T, G, 4))
    for a, b in pairs:
        d = th[:, :, a] - th[:, :, b]
        ga = rng.poisson(BASE * np.exp(K * d)); gb = rng.poisson(BASE * np.exp(-K * d))
        pts[:, :, a] += np.where(ga > gb, 3, np.where(ga == gb, 1, 0))
        pts[:, :, b] += np.where(gb > ga, 3, np.where(ga == gb, 1, 0))
        gd[:, :, a] += ga - gb; gd[:, :, b] += gb - ga
        gf[:, :, a] += ga; gf[:, :, b] += gb
    order = rank_rows(pts, gd, gf, rng.random((T, G, 4)))
    top2 = np.take_along_axis(groups, order[:, :, :2], axis=2)
    return top2.reshape(T, G * 2)


def evaluate(theta, groups, adv):
    T = theta.shape[0]
    true_order = np.argsort(-theta, axis=1)
    true_rank = np.empty_like(true_order)
    true_rank[np.arange(T)[:, None], true_order] = np.arange(1, N + 1)
    adv_rank = np.take_along_axis(true_rank, adv, axis=1)
    g_rank = np.take_along_axis(true_rank[:, None, :].repeat(G, 1), groups, axis=2)  # (T,G,4)
    top4_per_group = (g_rank <= 4).sum(axis=2)
    top8_per_group = (g_rank <= 8).sum(axis=2)
    adv_theta = np.take_along_axis(theta, adv, axis=1)
    best8_theta = np.sort(theta, axis=1)[:, -8:]
    return {
        "top8_in_final": float((adv_rank <= 8).sum(axis=1).mean()),
        "best_in_final": float((adv_rank == 1).any(axis=1).mean()),
        "top4_all_in_final": float(((adv_rank <= 4).sum(axis=1) == 4).mean()),
        "final_strength_mean": float(adv_theta.mean()),
        "final_strength_gap_to_best8": float((best8_theta.mean(axis=1) - adv_theta.mean(axis=1)).mean()),
        "tourn_group_with_2plus_top4": float((top4_per_group >= 2).any(axis=1).mean()),
        "tourn_group_with_3plus_top4": float((top4_per_group >= 3).any(axis=1).mean()),
        "groups_with_2plus_top4": float((top4_per_group >= 2).mean()),
        "tourn_group_with_3plus_top8": float((top8_per_group >= 3).any(axis=1).mean()),
        "top4_out_count": float((4 - (adv_rank <= 4).sum(axis=1)).mean()),
    }


def run(rng, T, rho, sd, rounds):
    theta = rng.normal(0, sd, (T, N))
    theta_prev = rho * theta + np.sqrt(1 - rho ** 2) * rng.normal(0, sd, (T, N))
    prev_order = prev_year_order(rng, theta_prev)
    true_order = np.argsort(-theta, axis=1)
    gs = {
        METHODS[0]: groups_random(rng, T),
        METHODS[1]: groups_from_pots(rng, prev_order),
        METHODS[2]: groups_from_pots(rng, true_order),
    }
    out = {}
    first = None
    for m, g in gs.items():
        adv = play_groups(rng, theta, g, rounds)
        out[m] = evaluate(theta, g, adv)
        if first is None:
            first = (theta, g, adv)
    prev_true_corr = []
    tr = np.empty_like(true_order); tr[np.arange(T)[:, None], true_order] = np.arange(1, N + 1)
    pr = np.empty_like(prev_order); pr[np.arange(T)[:, None], prev_order] = np.arange(1, N + 1)
    rc = 1 - 6 * ((tr - pr) ** 2).sum(axis=1) / (N * (N * N - 1))
    prev_top4_is_top4 = ((np.take_along_axis(tr, prev_order[:, :4], axis=1)) <= 4).sum(axis=1).mean()
    return out, float(rc.mean()), float(prev_top4_is_top4), gs, theta, prev_order


COUNT_KEYS = {"top8_in_final", "top4_out_count"}


def r4(x):
    return round(float(x), 4)


def rr(k, v):
    """件数（チームの数）は小数2けた、割合と強さは4けた"""
    return round(float(v), 2) if k in COUNT_KEYS else r4(v)


def main():
    rng = np.random.default_rng(SEED)
    T = 20000
    base, rc, p4, gs, theta, prev_order = run(rng, T, 0.7, 0.4, 1)
    formula = 1 - (12 / 15) * (8 / 14) * (4 / 13)

    rows = [{"method": m, **{k: rr(k, v) for k, v in d.items()}} for m, d in base.items()]
    pd.DataFrame(rows).to_csv(RES / "by_method.csv", index=False)

    # 前の年とのつながりごと（強さ0.4・1回総当たり、各8,000大会）
    rho_rows = []
    for rho in [0.0, 0.4, 0.7, 0.9, 1.0]:
        res, rcc, pp4, *_ = run(rng, 8000, rho, 0.4, 1)
        for m, d in res.items():
            rho_rows.append({"rho_prev_year": rho, "prev_true_rank_corr": r4(rcc), "prev_top4_still_top4": r4(pp4),
                             "method": m, **{k: rr(k, v) for k, v in d.items()}})
    rdf = pd.DataFrame(rho_rows)
    rdf.to_csv(RES / "by_prev_year_link.csv", index=False)

    # 確かめ：つながり × 強さの差 × 組の中の総当たりの回数（各4,000大会）
    grid = []
    for rho in [0.0, 0.4, 0.7, 0.9, 1.0]:
        for sd in [0.2, 0.4, 0.6]:
            for rounds in [1, 2]:
                res, rcc, pp4, *_ = run(rng, 4000, rho, sd, rounds)
                for m, d in res.items():
                    grid.append({"rho_prev_year": rho, "sd_strength": sd, "rounds_in_group": rounds, "method": m,
                                 **{k: rr(k, v) for k, v in d.items()}})
    gdf = pd.DataFrame(grid)
    gdf.to_csv(RES / "grid.csv", index=False)
    key = ["rho_prev_year", "sd_strength", "rounds_in_group"]
    pv = gdf.pivot_table(index=key, columns="method", values="top8_in_final")
    dpot = pv[METHODS[1]] - pv[METHODS[0]]
    pb = gdf.pivot_table(index=key, columns="method", values="best_in_final")
    dbest = pb[METHODS[1]] - pb[METHODS[0]]
    pd2 = gdf.pivot_table(index=key, columns="method", values="tourn_group_with_2plus_top4")
    by_rho = {}
    for rho in [0.0, 0.4, 0.7, 0.9, 1.0]:
        sel = dpot[dpot.index.get_level_values(0) == rho]
        selb = dbest[dbest.index.get_level_values(0) == rho]
        by_rho[str(rho)] = {"pot_minus_random_top8_min": round(float(sel.min()), 2),
                            "pot_minus_random_top8_max": round(float(sel.max()), 2),
                            "pot_minus_random_best_min_points": r4(selb.min() * 100),
                            "pot_minus_random_best_max_points": r4(selb.max() * 100)}

    mj = {
        "setting": {"teams": N, "groups": G, "per_group": 4, "advance_per_group": 2, "sd_strength": 0.4,
                    "rho_prev_year": 0.7, "rounds_in_group": 1, "tournaments": T, "seed": SEED},
        "prev_year_rank_corr_with_true": r4(rc),
        "prev_top4_still_true_top4": r4(p4),
        "random_draw_2plus_top4_formula": r4(formula),
        "base_diff": {
            "pot_minus_random_top8": round(round(base[METHODS[1]]["top8_in_final"], 2) - round(base[METHODS[0]]["top8_in_final"], 2), 2),
            "oracle_minus_random_top8": round(round(base[METHODS[2]]["top8_in_final"], 2) - round(base[METHODS[0]]["top8_in_final"], 2), 2),
            "pot_minus_random_best_points": r4((base[METHODS[1]]["best_in_final"] - base[METHODS[0]]["best_in_final"]) * 100),
            "pot_minus_random_2plus_top4_points": r4((base[METHODS[1]]["tourn_group_with_2plus_top4"] - base[METHODS[0]]["tourn_group_with_2plus_top4"]) * 100),
        },
        "by_method": {m: {k: rr(k, v) for k, v in d.items()} for m, d in base.items()},
        "grid": {
            "conditions": int(len(pv)),
            "pot_minus_random_top8_min": round(float(dpot.min()), 2), "pot_minus_random_top8_max": round(float(dpot.max()), 2),
            "by_rho": by_rho,
            "pot_minus_random_best_min_points": r4(dbest.min() * 100), "pot_minus_random_best_max_points": r4(dbest.max() * 100),
            "random_2plus_top4_min": r4(pd2[METHODS[0]].min()), "random_2plus_top4_max": r4(pd2[METHODS[0]].max()),
            "pot_2plus_top4_min": r4(pd2[METHODS[1]].min()), "pot_2plus_top4_max": r4(pd2[METHODS[1]].max()),
            "random_top8_min": round(float(pv[METHODS[0]].min()), 2), "random_top8_max": round(float(pv[METHODS[0]].max()), 2),
            "oracle_top8_min": round(float(pv[METHODS[2]].min()), 2), "oracle_top8_max": round(float(pv[METHODS[2]].max()), 2),
        },
    }
    with open(RES / "a1408_main.json", "w", encoding="utf-8") as f:
        json.dump(mj, f, ensure_ascii=False, indent=1)

    # data：基本の最初の大会の組分け（くじと前の年の順位）
    t0 = theta[0]
    trk = np.empty(N, dtype=int); trk[np.argsort(-t0)] = np.arange(1, N + 1)
    prk = np.empty(N, dtype=int); prk[prev_order[0]] = np.arange(1, N + 1)
    rows = []
    for m in METHODS[:2]:
        for g in range(G):
            for s in range(4):
                tm = gs[m][0, g, s]
                rows.append({"method": m, "group": chr(65 + g), "team": f"T{tm + 1:02d}", "strength": r4(t0[tm]),
                             "true_rank": int(trk[tm]), "prev_year_rank": int(prk[tm])})
    pd.DataFrame(rows).to_csv(DATA / "first_draw.csv", index=False)

    # 図1：決勝に残った8チームのうち本当の上位8の数
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    labs = ["くじ", "前の年の順位で\n4つに分けてから", "本当の強さで\n4つに分けてから\n（使えない）"]
    v = [base[m]["top8_in_final"] for m in METHODS]
    ax.bar(range(3), v, 0.55, color=[BLUE, ORANGE, GRAY])
    for x, vv in enumerate(v):
        ax.text(x, vv + 0.08, f"{vv:.2f}", ha="center", fontsize=9)
    ax.set_xticks(range(3), labs)
    ax.set_ylim(0, 8)
    ax.set_ylabel("決勝の8チームのうち本当の上位8（平均）")
    ax.set_title("決勝に残った本当の上位8の数（つながり0.7、2万大会）")
    save(fig, "a1408_top8_in_final.png", SOURCE)

    # 図2：本当の上位4のうち2チーム以上が同じ組に入った大会の割合
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    v2 = [round(r4(base[m]["tourn_group_with_2plus_top4"]) * 100, 2) for m in METHODS]
    v3 = [round(r4(base[m]["tourn_group_with_3plus_top4"]) * 100, 2) for m in METHODS]
    x = np.arange(3)
    ax.bar(x - 0.18, v2, 0.36, color=BLUE, label="上位4のうち2チーム以上が同じ組")
    ax.bar(x + 0.18, v3, 0.36, color=ORANGE, label="上位4のうち3チーム以上が同じ組")
    for xi, a_, b_ in zip(x, v2, v3):
        ax.text(xi - 0.18, a_ + 1.5, f"{a_:.2f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, b_ + 1.5, f"{b_:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, labs)
    ax.set_ylim(0, 100)
    ax.set_ylabel("大会の割合（%）")
    ax.set_title("本当の上位4が同じ組に入った大会（つながり0.7、2万大会）")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "a1408_strong_same_group.png", SOURCE)

    # 図3：前の年とのつながりごとの、決勝に残った本当の上位8の数
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for m, c, mk in zip(METHODS, [BLUE, ORANGE, GRAY], ["o", "s", "^"]):
        s = rdf[rdf.method == m]
        ax.plot(s.rho_prev_year, s.top8_in_final, marker=mk, color=c, label=m)
    ax.set_xlabel("前の年の強さと今年の強さのつながり（相関）")
    ax.set_ylabel("決勝の8チームのうち本当の上位8（平均）")
    ax.set_ylim(4.5, 6.0)
    ax.set_title("前の年とのつながりと、決勝に残った本当の上位8（各8,000大会）")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "a1408_by_prev_link.png", SOURCE)


if __name__ == "__main__":
    main()
