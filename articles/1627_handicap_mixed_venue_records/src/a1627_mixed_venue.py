"""1627 標準の会場と難しい会場の記録をまぜてハンデを決めると、難しい会場で多くやった人のハンデはどれだけ大きく出て、
標準の会場での勝つ割合はどれだけずれるのか？（ハンディキャップ）

共通の場（企画69、tourney.py）：参加者50人、記録20回、基本のハンデ＝記録の平均の点の差を点の低い人に足す。
会場（場面11だけ）：標準の会場と、点が全体に1割低く出る難しい会場（1回の点の平均と標準偏差に0.9を掛ける）。
この記事で置いたもの：20回のうち難しい会場の回数を、人ごとに0〜20回の一様で置く（腕とは関係なし）。
正しい答え：標準の会場で、本当の腕の平均の差をハンデにしたときの勝つ割合（ほぼ5割）。
勝つ割合は、2人の1回の点の分布から式で出す（同点は半分ずつ）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, GREEN, LIGHT
import tourney

T0 = time.time()
SEED = 1627
HARD = 0.9
REPS = 300
REPS_GRID = 100
SRC = "出典：架空の大会の参加者50人の記録（作成者が乱数で作成、seed 1627）"
GROUPS = [(0, 5), (6, 10), (11, 15), (16, 20)]
N = tourney.N
K = tourney.KMAX
II, JJ = np.triu_indices(N, 1)


def cdf_table(mu, sd):
    pm = [tourney.pmf(m, s) for m, s in zip(mu, sd)]
    dp = np.array([tourney.diff_pmf(pm[i], pm[j]) for i, j in zip(II, JJ)])  # i−j の差、添え字 d+K
    return dp, np.cumsum(dp, axis=1)


def win_i(dp, cdf, h):
    """組ごとに、i に h 点（負なら j に −h 点）を足したときの i の勝つ割合（同点は半分）"""
    t = -h
    ft = np.floor(t + 1e-9).astype(int)
    isint = np.abs(t - np.round(t)) < 1e-9
    idx = np.clip(ft + K, 0, 2 * K)
    rows = np.arange(len(h))
    p = 1 - cdf[rows, idx]
    p = p + np.where(isint, 0.5 * dp[rows, idx], 0.0)
    return p


def records(rng, mu, sd, khard, hard=HARD):
    """(N, 20) の記録と、難しい会場だったかの印"""
    std = tourney.scores(rng, mu, sd, tourney.RECORDS)
    hrd = tourney.scores(rng, mu * hard, sd * hard, tourney.RECORDS)
    is_h = np.arange(tourney.RECORDS)[None, :] < khard[:, None]
    return np.where(is_h, hrd, std), is_h


def estimates(rec, is_h, hard=HARD):
    naive = rec.mean(1)
    known = np.where(is_h, rec / hard, rec).mean(1)
    # 全員の記録をまとめた会場ごとの平均の比で直す
    f_pool = rec[is_h].mean() / rec[~is_h].mean()
    pooled = np.where(is_h, rec / f_pool, rec).mean(1)
    # 両方の会場でやった人の中で比を出し、その平均で直す
    both = is_h.any(1) & (~is_h).any(1)
    hm = np.array([rec[i][is_h[i]].mean() if both[i] else np.nan for i in range(len(rec))])
    sm = np.array([rec[i][~is_h[i]].mean() if both[i] else np.nan for i in range(len(rec))])
    f_within = float(np.nanmean(hm / sm))
    within = np.where(is_h, rec / f_within, rec).mean(1)
    return {"naive": naive, "known": known, "pooled": pooled, "within": within}, f_pool, f_within


def run(rng, mu, sd, khard, dp, cdf, reps, hard=HARD):
    rules = ["naive", "known", "pooled", "within", "all_standard"]
    win_sum = {r: np.zeros(len(II)) for r in rules}
    absdev_sum = {r: 0.0 for r in rules}
    shift_sum = {r: np.zeros(N) for r in rules}
    f_pools, f_withins = [], []
    for _ in range(reps):
        rec, is_h = records(rng, mu, sd, khard, hard)
        est, fp, fw = estimates(rec, is_h, hard)
        f_pools.append(fp); f_withins.append(fw)
        est["all_standard"] = tourney.scores(rng, mu, sd, tourney.RECORDS).mean(1)
        for r in rules:
            e = est[r]
            h = e[JJ] - e[II]  # i に足す点（正なら i が低いと見られて足してもらう）
            w = win_i(dp, cdf, h)
            win_sum[r] += w
            absdev_sum[r] += float(np.mean(np.abs(w - 0.5)))
            shift_sum[r] += (mu - e)  # 本当より低く見られた分＝その人に有利に出るハンデの分
    win = {r: win_sum[r] / reps for r in rules}
    absdev = {r: absdev_sum[r] / reps for r in rules}
    shift = {r: shift_sum[r] / reps for r in rules}
    return win, absdev, shift, float(np.mean(f_pools)), float(np.mean(f_withins))


def person_win(w_pair):
    """組ごとの i の勝つ割合から、人ごとの49人との平均の勝つ割合"""
    s = np.zeros(N); c = np.zeros(N)
    np.add.at(s, II, w_pair); np.add.at(s, JJ, 1 - w_pair)
    np.add.at(c, II, 1); np.add.at(c, JJ, 1)
    return s / c


def main():
    rng = np.random.default_rng(SEED)
    mu, sd = tourney.make_players(rng)
    khard = rng.integers(0, tourney.RECORDS + 1, N)
    dp, cdf = cdf_table(mu, sd)
    w_true = win_i(dp, cdf, (mu[JJ] - mu[II]))
    win, absdev, shift, fp, fw = run(rng, mu, sd, khard, dp, cdf, REPS)
    # 例の1回分の記録
    ex_rng = np.random.default_rng(SEED + 1)
    rec, is_h = records(ex_rng, mu, sd, khard)
    est_ex, _, _ = estimates(rec, is_h)
    pd.DataFrame({"player": np.arange(1, N + 1), "true_mean": mu.astype(int), "true_sd": sd, "hard_records": khard,
                  "record_mean_example": np.round(est_ex["naive"], 2),
                  "record_mean_standard_only_example": np.round([rec[i][~is_h[i]].mean() if (~is_h[i]).any() else np.nan for i in range(N)], 2)}
                 ).to_csv(DATA / "players.csv", index=False)

    out = {"pairs": int(len(II)), "reps": REPS, "hard_factor": HARD,
           "true_handicap_win_mean_abs_dev_pt": round(float(np.mean(np.abs(w_true - 0.5))) * 100, 4),
           "pooled_factor_mean": round(fp, 4), "within_factor_mean": round(fw, 4),
           "pair_mean_abs_dev_pt": {r: round(v * 100, 2) for r, v in absdev.items()}}
    rows = []
    for rule in ["naive", "known", "pooled", "within", "all_standard"]:
        pw = person_win(win[rule])
        for lo, hi in GROUPS:
            m = (khard >= lo) & (khard <= hi)
            rows.append({"rule": rule, "hard_records": f"{lo}-{hi}", "people": int(m.sum()),
                         "handicap_shift_in_favor_pt": round(float(shift[rule][m].mean()), 2),
                         "win_at_standard_pct": round(float(pw[m].mean()) * 100, 2)})
    g = pd.DataFrame(rows)
    g.to_csv(RES / "by_hard_group.csv", index=False)
    out["by_group_naive"] = {r.hard_records: {"shift": r.handicap_shift_in_favor_pt, "win": r.win_at_standard_pct}
                             for r in g[g.rule == "naive"].itertuples()}
    formula = (1 - HARD) * mu * khard / tourney.RECORDS  # 置いた1割と回数からの式
    out["shift_formula_by_group"] = {f"{lo}-{hi}": round(float(formula[(khard >= lo) & (khard <= hi)].mean()), 2)
                                     for lo, hi in GROUPS}
    out["corr_hard_records_true_mean"] = round(float(np.corrcoef(khard, mu)[0, 1]), 3)
    out["mean_true_mean_by_group"] = {f"{lo}-{hi}": round(float(mu[(khard >= lo) & (khard <= hi)].mean()), 1)
                                      for lo, hi in GROUPS}
    # いちばん離れた組：難しい会場20回の人と0回の人
    pw_naive = person_win(win["naive"])
    out["person_win_naive_min_max_pct"] = [round(float(pw_naive.min()) * 100, 2), round(float(pw_naive.max()) * 100, 2)]
    out["person_win_within_min_max_pct"] = [round(float(person_win(win["within"]).min()) * 100, 2),
                                            round(float(person_win(win["within"]).max()) * 100, 2)]
    out["slope_win_per_hard_record_pt"] = round(float(np.polyfit(khard, pw_naive * 100, 1)[0]), 3)
    out["slope_shift_per_hard_record_pt"] = round(float(np.polyfit(khard, shift["naive"], 1)[0]), 3)
    # 組ごと：難しい会場の回数の差ごとの勝つ割合（難しい会場の多い方から見る）
    dk = khard[II] - khard[JJ]
    w_more = np.where(dk >= 0, win["naive"], 1 - win["naive"])
    adk = np.abs(dk)
    pair_rows = []
    for lo, hi in [(0, 0), (1, 5), (6, 10), (11, 15), (16, 20)]:
        m = (adk >= lo) & (adk <= hi)
        pair_rows.append({"hard_records_gap": f"{lo}-{hi}", "pairs": int(m.sum()),
                          "win_of_more_hard_pct": round(float(w_more[m].mean()) * 100, 2),
                          "max_pct": round(float(w_more[m].max()) * 100, 2)})
    pg = pd.DataFrame(pair_rows)
    pg.to_csv(RES / "by_pair_gap.csv", index=False)
    out["by_pair_gap"] = {r.hard_records_gap: r.win_of_more_hard_pct for r in pg.itertuples()}
    pd.DataFrame({"player": np.arange(1, N + 1), "true_mean": mu.astype(int), "hard_records": khard,
                  **{f"shift_{r}": np.round(shift[r], 3) for r in shift},
                  **{f"win_{r}": np.round(person_win(win[r]), 4) for r in win}}).to_csv(RES / "by_player.csv", index=False)

    # 確かめ：難しさ（0.95・0.9・0.8）×難しい会場の割り振り（腕と無関係・上手な人ほど多い・下手な人ほど多い）
    grid = []
    order = np.argsort(np.argsort(mu))  # 0〜49
    assigns = {"independent": khard,
               "strong_more": np.round(order / (N - 1) * tourney.RECORDS).astype(int),
               "weak_more": np.round((N - 1 - order) / (N - 1) * tourney.RECORDS).astype(int)}
    grng = np.random.default_rng(SEED + 2)
    for hard in [0.95, 0.9, 0.8]:
        for an, kh in assigns.items():
            win_g, absdev_g, shift_g, fp_g, fw_g = run(grng, mu, sd, kh, dp, cdf, REPS_GRID, hard)
            pw = person_win(win_g["naive"])
            top = kh >= 16
            grid.append({"hard_factor": hard, "assign": an,
                         **{f"absdev_{r}_pt": round(absdev_g[r] * 100, 2) for r in absdev_g},
                         "win_hard16_20_naive_pct": round(float(pw[top].mean()) * 100, 2),
                         "shift_hard16_20_naive_pt": round(float(shift_g["naive"][top].mean()), 2),
                         "pooled_factor": round(fp_g, 4), "within_factor": round(fw_g, 4)})
    gd = pd.DataFrame(grid)
    gd.to_csv(RES / "grid.csv", index=False)
    out["grid_absdev_naive_range"] = [float(gd.absdev_naive_pt.min()), float(gd.absdev_naive_pt.max())]
    out["grid_absdev_pooled_range"] = [float(gd.absdev_pooled_pt.min()), float(gd.absdev_pooled_pt.max())]
    out["grid_absdev_within_range"] = [float(gd.absdev_within_pt.min()), float(gd.absdev_within_pt.max())]
    print("run_sec", round(time.time() - T0, 1))
    (RES / "a1627_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    # 図1：難しい会場の回数ごとの、ハンデが有利に出た分（まぜたまま）
    gn = g[g.rule == "naive"]
    gs = g[g.rule == "all_standard"]
    x = np.arange(len(GROUPS))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - 0.2, gn.handicap_shift_in_favor_pt, 0.4, color=ORANGE, label="会場をまぜた記録のまま")
    ax.bar(x + 0.2, gs.handicap_shift_in_favor_pt, 0.4, color=GRAY, label="比べ：20回とも標準の会場")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f"{lo}〜{hi}回" for lo, hi in GROUPS])
    ax.set_xlabel("記録20回のうち難しい会場の回数")
    ax.set_ylabel("本当より低く見られた点（平均）")
    ax.set_title("難しい会場で多くやった人ほど、腕が低く見られる")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1627_shift_by_hard.png", SRC)

    # 図2：標準の会場での勝つ割合（人ごと、49人との平均）
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(khard, person_win(win["naive"]) * 100, color=ORANGE, s=22, label="会場をまぜた記録のまま")
    ax.scatter(khard, person_win(win["within"]) * 100, color=BLUE, s=22, marker="s",
               label="同じ人の中で会場の比を出して直す")
    ax.axhline(50, color=INK, lw=0.8, ls=":")
    ax.set_xlabel("記録20回のうち難しい会場の回数")
    ax.set_ylabel("標準の会場での勝つ割合（%、49人との平均）")
    ax.set_ylim(30, 70)
    ax.set_title("標準の会場での勝つ割合（50人、点1つが1人）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1627_win_by_player.png", SRC)

    # 図3：確かめ（5割からの離れの平均）
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
    names = {"independent": "腕と無関係", "strong_more": "上手な人ほど多い", "weak_more": "下手な人ほど多い"}
    for ax, (an, nm) in zip(axs, names.items()):
        sub = gd[gd["assign"] == an]
        xx = np.arange(3)
        for k, (col, c, lab) in enumerate([("absdev_naive_pt", ORANGE, "まぜたまま"),
                                            ("absdev_pooled_pt", LIGHT, "全員の会場の平均の比で直す"),
                                            ("absdev_within_pt", BLUE, "同じ人の中の比で直す"),
                                            ("absdev_all_standard_pt", GRAY, "比べ：全部標準の会場")]):
            ax.bar(xx + (k - 1.5) * 0.2, sub[col], 0.2, color=c, label=lab)
        ax.set_xticks(xx, [f"{h}倍" for h in sub.hard_factor])
        ax.set_title(f"難しい会場の回数：{nm}", fontsize=11)
        ax.set_xlabel("難しい会場で点が何倍に出るか")
    axs[0].set_ylabel("5割からの離れの平均（ポイント）")
    axs[0].set_ylim(0, None)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("1,225組の、標準の会場での勝つ割合の5割からの離れ", y=1.02)
    save(fig, "a1627_grid.png", SRC)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(g.to_string()); print(pg.to_string()); print(gd.to_string())


if __name__ == "__main__":
    main()
