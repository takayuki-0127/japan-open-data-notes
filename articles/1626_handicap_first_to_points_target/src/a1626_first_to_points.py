"""1626 1点ずつ取り合う対戦で、上手な人は7点、もう1人は5点を先に取れば勝ちとするハンデでは、
勝つ割合はどれだけ5割に近づき、1点の取りやすさの差でどう変わるのか？（ハンディキャップ）

共通の場（企画69、tourney.py）の参加者50人（本当の腕の平均100〜180点）。総当たりの1,225組。
1点ずつ取り合う形（場面10だけ）：上手な人（平均の点の高い人）が1点を取る確率
  p＝0.5＋（2人の平均の点の差）÷200（作成者が置いた式。0.9 を上限）。1点ごとに独立。
上手な人は A 点、もう1人は b 点を先に取れば勝ち。上手な人の勝つ割合は式で出す（正しい答え）。
"""
import json
import time
from math import comb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT
import tourney

T0 = time.time()
SEED = 1626
SLOPE = 200.0
P_MAX = 0.9
SRC = "出典：架空の大会の参加者50人（作成者が乱数で作成、seed 1626）"


def p_point(d, slope=SLOPE):
    return np.minimum(0.5 + np.abs(d) / slope, P_MAX)


def win_first_to(p, a, b):
    """上手な人が a 点、もう1人が b 点を先に取れば勝ち。上手な人の勝つ割合（式）"""
    p = np.asarray(p, dtype=float)
    q = 1 - p
    return sum(comb(a - 1 + j, j) * p ** a * q ** j for j in range(b))


def best_b(p, a):
    """もう1人の点 b（1〜a）のうち、勝つ割合がいちばん5割に近いもの"""
    p = np.asarray(p, dtype=float)
    cand = np.stack([win_first_to(p, a, b) for b in range(1, a + 1)])
    i = np.argmin(np.abs(cand - 0.5), axis=0)
    return i + 1, np.take_along_axis(cand, i[None], 0)[0]


def summarize(w):
    w = np.asarray(w)
    return {"mean_abs_dev_pt": round(float(np.mean(np.abs(w - 0.5)) * 100), 2),
            "share_45_55": round(float(np.mean(np.abs(w - 0.5) <= 0.05)) * 100, 2),
            "mean_win": round(float(np.mean(w)) * 100, 2),
            "min_win": round(float(np.min(w)) * 100, 2), "max_win": round(float(np.max(w)) * 100, 2)}


def solve_p(a, b):
    lo, hi = 0.5, 0.999
    for _ in range(80):
        m = (lo + hi) / 2
        if win_first_to(m, a, b) < 0.5:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def main():
    rng = np.random.default_rng(SEED)
    mu, sd = tourney.make_players(rng)
    rec = tourney.scores(rng, mu, sd, tourney.RECORDS)
    est = rec.mean(axis=1)
    pd.DataFrame({"player": np.arange(1, tourney.N + 1), "true_mean": mu.astype(int), "true_sd": sd,
                  "record_mean_20": np.round(est, 2)}).to_csv(DATA / "players.csv", index=False)
    i, j = np.triu_indices(tourney.N, 1)
    d = mu[i] - mu[j]
    p = p_point(d)
    # 記録から見た上手な人（記録の平均の高い人）と、その見込みの p
    d_est = est[i] - est[j]
    same_side = np.sign(d_est) == np.sign(d)

    out = {"pairs": int(len(d)), "abs_gap_mean": round(float(np.mean(np.abs(d))), 2),
           "abs_gap_median": float(np.median(np.abs(d))), "abs_gap_max": int(np.max(np.abs(d))),
           "p_point_mean": round(float(np.mean(p)), 4), "p_point_max": round(float(np.max(p)), 4),
           "p_at_which_7_5_is_half": round(solve_p(7, 5), 4),
           "gap_at_which_7_5_is_half": round((solve_p(7, 5) - 0.5) * SLOPE, 2)}

    # p ごとの表
    rows = []
    for pp in [0.50, 0.52, 0.55, 0.58, 0.60, 0.65, 0.70, 0.80, 0.90]:
        bb, wb = best_b(pp, 7)
        rows.append({"p_point": pp, "gap_points": round((pp - 0.5) * SLOPE, 1),
                     "win_7_7": round(float(win_first_to(pp, 7, 7)) * 100, 2),
                     "win_7_5": round(float(win_first_to(pp, 7, 5)) * 100, 2),
                     "best_b_for_7": int(bb), "win_best_b_7": round(float(wb) * 100, 2),
                     "best_b_for_11": int(best_b(pp, 11)[0]), "win_best_b_11": round(float(best_b(pp, 11)[1]) * 100, 2)})
    tab = pd.DataFrame(rows)
    tab.to_csv(RES / "by_p_point.csv", index=False)

    # 総当たり 1,225 組
    w_none = win_first_to(p, 7, 7)
    w_75 = win_first_to(p, 7, 5)
    b7, w_b7 = best_b(p, 7)
    b11, w_b11 = best_b(p, 11)
    # 記録の平均から差を見込んで b を選び、本当の p で数える（上手な人を取り違えた組は、取り違えたまま点を割り付ける）
    p_est = p_point(d_est)
    b7e, _ = best_b(p_est, 7)
    p_true_for_est_strong = np.where(same_side, p, 1 - p)  # 記録で上手と見た人が1点を取る本当の確率
    w_b7e = np.array([win_first_to(pt, 7, int(bk)) for pt, bk in zip(p_true_for_est_strong, b7e)])
    # 記録で上手と見た人の勝つ割合を、本当に上手な人の勝つ割合に直す
    w_b7e_true = np.where(same_side, w_b7e, 1 - w_b7e)
    out["round_robin"] = {"none_7_7": summarize(w_none), "fixed_7_5": summarize(w_75),
                          "best_b_7_true_gap": summarize(w_b7), "best_b_11_true_gap": summarize(w_b11),
                          "best_b_7_record_gap": summarize(w_b7e_true)}
    out["fixed_7_5_share_weaker_favored"] = round(float(np.mean(w_75 < 0.5)) * 100, 2)
    out["fixed_7_5_share_weaker_favored_over_55"] = round(float(np.mean(w_75 < 0.45)) * 100, 2)
    out["record_wrong_side_pairs"] = int(np.sum(~same_side))
    out["best_b_7_counts"] = {str(k): int(np.sum(b7 == k)) for k in range(1, 8)}
    pd.DataFrame({"a": i + 1, "b": j + 1, "gap": d.astype(int), "p_point": np.round(p, 4),
                  "win_7_7": np.round(w_none, 4), "win_7_5": np.round(w_75, 4), "best_b_7": b7,
                  "win_best_b_7": np.round(w_b7, 4), "best_b_11": b11, "win_best_b_11": np.round(w_b11, 4),
                  "best_b_7_from_records": b7e, "win_best_b_7_from_records": np.round(w_b7e_true, 4)}
                 ).to_csv(RES / "pairs.csv", index=False)

    # 作りの確かめ：乱数で 200,000 試合（p＝0.60、7点対5点）
    sim_rng = np.random.default_rng(SEED + 1)
    n_sim = 200_000
    pts = sim_rng.random((n_sim, 11)) < 0.60  # 11点で必ず決まる（7＋5−1）
    strong_c = np.cumsum(pts, axis=1)
    weak_c = np.cumsum(~pts, axis=1)
    first7 = np.where((strong_c >= 7).any(1), np.argmax(strong_c >= 7, 1), 99)
    first5 = np.where((weak_c >= 5).any(1), np.argmax(weak_c >= 5, 1), 99)
    out["check_sim_p060_7_5"] = {"sim": round(float(np.mean(first7 < first5)) * 100, 2),
                                 "formula": round(float(win_first_to(0.60, 7, 5)) * 100, 2)}

    # 確かめ：式の傾き（÷100・÷200・÷400）
    grid = []
    for slope in [100.0, 200.0, 400.0]:
        ps = p_point(d, slope)
        for name, w in [("none_7_7", win_first_to(ps, 7, 7)), ("fixed_7_5", win_first_to(ps, 7, 5)),
                        ("best_b_7", best_b(ps, 7)[1]), ("best_b_11", best_b(ps, 11)[1]),
                        ("best_b_21", best_b(ps, 21)[1])]:
            s = summarize(w)
            grid.append({"slope": int(slope), "rule": name, **s})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    out["grid_mean_abs_dev_pt"] = {f"{r.slope}_{r.rule}": r.mean_abs_dev_pt for r in g.itertuples()}
    print("run_sec", round(time.time() - T0, 1))
    (RES / "a1626_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    # 図1：1点を取る確率ごとの勝つ割合
    pg = np.linspace(0.5, 0.9, 81)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(pg, win_first_to(pg, 7, 7) * 100, color=GRAY, lw=2, label="ハンデなし（7点対7点）")
    ax.plot(pg, win_first_to(pg, 7, 5) * 100, color=ORANGE, lw=2, label="7点対5点（全員同じ）")
    ax.plot(pg, best_b(pg, 7)[1] * 100, color=BLUE, lw=2, label="7点対b点（組ごとにbを選ぶ）")
    ax.axhline(50, color=INK, lw=0.8, ls=":")
    ax.axvline(out["p_at_which_7_5_is_half"], color=ORANGE, lw=0.8, ls="--")
    ax.set_xlabel("上手な人が1点を取る確率")
    ax.set_ylabel("上手な人の勝つ割合（%）")
    ax.set_ylim(0, 100)
    ax.set_title("7点対5点で5割になるのは、1点の取りやすさが1つの値のときだけ（式どおり）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a1626_by_p_point.png", SRC)

    # 図2：総当たり1,225組の勝つ割合の散らばり
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bins = np.arange(0, 101, 2.5)
    for w, c, lab in [(w_none, GRAY, "ハンデなし"), (w_75, ORANGE, "7点対5点"), (w_b7, BLUE, "組ごとにb（本当の差で）")]:
        ax.hist(w * 100, bins=bins, histtype="step", lw=2, color=c, label=lab)
    ax.axvline(50, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("上手な人の勝つ割合（%）")
    ax.set_ylabel("組の数")
    ax.set_title("総当たり1,225組の、上手な人の勝つ割合")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1626_round_robin_hist.png", SRC)

    # 図3：確かめ（5割からの離れの平均、ポイント）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    rules = ["none_7_7", "fixed_7_5", "best_b_7", "best_b_11", "best_b_21"]
    labels = ["ハンデなし", "7点対5点", "7点対b点", "11点対b点", "21点対b点"]
    x = np.arange(len(rules))
    for k, (slope, c) in enumerate([(100, LIGHT), (200, BLUE), (400, GREEN)]):
        v = [g[(g.slope == slope) & (g.rule == r)].mean_abs_dev_pt.iloc[0] for r in rules]
        ax.bar(x + (k - 1) * 0.27, v, 0.27, color=c, label=f"1点の確率＝0.5＋差÷{slope}")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, None)
    ax.set_ylabel("5割からの離れの平均（ポイント）")
    ax.set_title("総当たり1,225組で、勝つ割合が5割からどれだけ離れるか")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1626_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(tab.to_string())


if __name__ == "__main__":
    main()
