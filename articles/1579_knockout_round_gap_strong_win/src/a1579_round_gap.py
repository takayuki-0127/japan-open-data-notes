"""1579 後の回の試合ほど勝ち上がった強いチームどうしになるので、1回戦と決勝とで、2チームの強さの差の平均と、強い方が勝った割合はどれだけ違うのか
企画65の共通の場：16チーム、本当の強さは平均0・標準偏差0.6の正規、1試合は強い方が 1/(1+exp(−d)) で勝つ。くじの組み合わせ表。2万回。seed 1579
"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1579
REPS = 20000
N = 16
SD = 0.6
ROUND_NAMES = ["1回戦", "2回戦", "準決勝", "決勝"]
SRC = "出典：架空の大人の大会（作成者が置いた強さと勝ち負けの決まりからの乱数、seed 1579）"


def seeded_order(rng, s, noise_sd=SD):
    """前の大会の成績の順（本当の強さ＋振れ）で、1位を枠0、2位を枠15、3位・4位を残りの2つの山にくじで置き、
    ほかの12チームは残りの枠にくじで置く（共通の場のシード）。返り値：枠ごとのチームの番号 (回, 16)"""
    reps = s.shape[0]
    score = s + rng.normal(0, noise_sd, s.shape)
    rank = np.argsort(-score, axis=1)
    out = np.empty_like(rank)
    for i in range(reps):
        slots = np.full(N, -1)
        slots[0] = rank[i, 0]; slots[15] = rank[i, 1]
        if rng.random() < 0.5:
            slots[4], slots[8] = rank[i, 2], rank[i, 3]
        else:
            slots[4], slots[8] = rank[i, 3], rank[i, 2]
        free = np.where(slots < 0)[0]
        slots[rng.permutation(free)] = rank[i, 4:]
        out[i] = slots
    return out


def play(rng, s, order=None):
    """1回負けたら終わりの表を進める。返り値：回ごとの (差の大きさ, 強い方が勝つ見込み, 強い方が勝ったか, 2チームの強さの平均)"""
    reps = s.shape[0]
    alive = s if order is None else np.take_along_axis(s, order, axis=1)
    out = []
    while alive.shape[1] > 1:
        a, b = alive[:, 0::2], alive[:, 1::2]
        pa = 1.0 / (1.0 + np.exp(-(a - b)))
        awin = rng.random(a.shape) < pa
        gap = np.abs(a - b)
        p_strong = 1.0 / (1.0 + np.exp(-gap))
        strong_won = np.where(a >= b, awin, ~awin)
        out.append((gap, p_strong, strong_won, (a + b) / 2))
        alive = np.where(awin, a, b)
    return out


def r(v, k=3):
    return round(float(v), k)


def summarize(res, label):
    rows = []
    for k, (gap, p, w, m) in enumerate(res):
        rows.append({"setting": label, "round": ROUND_NAMES[k], "games_per_tournament": gap.shape[1],
                     "gap_mean": r(gap.mean()), "gap_median": r(np.median(gap)),
                     "gap_p10": r(np.percentile(gap, 10)), "gap_p90": r(np.percentile(gap, 90)),
                     "gap_under_0_2_pct": r((gap < 0.2).mean() * 100, 2),
                     "strong_won_pct": r(w.mean() * 100, 2), "strong_win_formula_pct": r(p.mean() * 100, 2),
                     "pair_strength_mean": r(m.mean())})
    return rows


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    rows = []
    s = rng.normal(0, SD, (REPS, N))
    base = play(rng, s)
    rows += summarize(base, "base")
    # data：最初の200大会の試合
    recs = []
    for k, (gap, p, w, m) in enumerate(base):
        for i in range(200):
            for j in range(gap.shape[1]):
                recs.append({"tournament": i + 1, "round": ROUND_NAMES[k], "match_no": j + 1, "gap": r(gap[i, j], 4),
                             "strong_win_chance": r(p[i, j], 4), "strong_won": int(w[i, j]), "pair_mean_strength": r(m[i, j], 4)})
    pd.DataFrame(recs).to_csv(DATA / "first200_matches.csv", index=False)

    # 確かめ：チームどうしの差の大きさ、シード
    for sd in (0.3, 1.0):
        s2 = rng.normal(0, sd, (REPS, N))
        rows += summarize(play(rng, s2), f"sd{sd}")
    s3 = rng.normal(0, SD, (REPS, N))
    rows += summarize(play(rng, s3, seeded_order(rng, s3)), "seeded")
    # 比べ：16チームからでたらめに2チームを選んだ組（勝ち上がりなし）
    s4 = rng.normal(0, SD, (REPS, N))
    ij = np.array([rng.choice(N, 2, replace=False) for _ in range(REPS)])
    g4 = np.abs(s4[np.arange(REPS), ij[:, 0]] - s4[np.arange(REPS), ij[:, 1]])
    # 比べ：16チームの中の本当の1位と2位の差
    srt = np.sort(s4, axis=1)
    top12 = srt[:, -1] - srt[:, -2]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "by_round.csv", index=False)

    b = df[df.setting == "base"].set_index("round")
    # 決勝の差の内訳：決勝が本当の1位と2位の組だった割合など（同じ回をもう一度、順位も持って回す）
    s5 = rng.normal(0, SD, (REPS, N))
    rk = np.argsort(np.argsort(-s5, axis=1), axis=1) + 1          # 1 が最強
    alive_s, alive_r = s5.copy(), rk.copy()
    while alive_s.shape[1] > 1:
        a, bb = alive_s[:, 0::2], alive_s[:, 1::2]
        awin = rng.random(a.shape) < 1.0 / (1.0 + np.exp(-(a - bb)))
        alive_r = np.where(awin, alive_r[:, 0::2], alive_r[:, 1::2])
        alive_s = np.where(awin, a, bb)
        if alive_s.shape[1] == 2:
            fin_r = np.sort(alive_r, axis=1)
            fin_gap = np.abs(alive_s[:, 0] - alive_s[:, 1])
    final_both_top4 = (fin_r[:, 1] <= 4).mean() * 100
    final_1v2 = ((fin_r[:, 0] == 1) & (fin_r[:, 1] == 2)).mean() * 100
    # 決勝の差を、ふつうの組と同じ見方で強い方の勝率に直すと、どれだけ外れるか
    r1_win = b.loc["1回戦", "strong_won_pct"]
    fn_win = b.loc["決勝", "strong_won_pct"]
    main_js = {
        "seed": SEED, "reps": REPS, "teams": N, "sd": SD,
        "base": {k: b.loc[k].drop("setting").to_dict() for k in ROUND_NAMES},
        "r1_minus_final_gap": r(b.loc["1回戦", "gap_mean"] - b.loc["決勝", "gap_mean"]),
        "final_gap_over_r1_gap": r(b.loc["決勝", "gap_mean"] / b.loc["1回戦", "gap_mean"]),
        "r1_minus_final_strong_won_pt": r(r1_win - fn_win, 2),
        "r1_minus_final_formula_pt": r(b.loc["1回戦", "strong_win_formula_pct"] - b.loc["決勝", "strong_win_formula_pct"], 2),
        "max_abs_won_vs_formula_pt": r((df.strong_won_pct - df.strong_win_formula_pct).abs().max(), 2),
        "final_strong_won_se_pt": r(np.sqrt(fn_win / 100 * (1 - fn_win / 100) / REPS) * 100, 2),
        "random_pair_gap_mean": r(g4.mean()), "random_pair_gap_formula": r(SD * np.sqrt(2) * np.sqrt(2 / np.pi)),
        "random_pair_strong_win_formula_pct": r((1 / (1 + np.exp(-g4))).mean() * 100, 2),
        "true_top1_top2_gap_mean": r(top12.mean()),
        "final_gap_mean_rerun": r(fin_gap.mean()),
        "final_both_true_top4_pct": r(final_both_top4, 2), "final_true_1_vs_2_pct": r(final_1v2, 2),
        "checks": {st: {"r1_gap": r(df[(df.setting == st) & (df["round"] == "1回戦")].gap_mean.iloc[0]),
                        "final_gap": r(df[(df.setting == st) & (df["round"] == "決勝")].gap_mean.iloc[0]),
                        "r1_strong_won_pct": r(df[(df.setting == st) & (df["round"] == "1回戦")].strong_won_pct.iloc[0], 2),
                        "final_strong_won_pct": r(df[(df.setting == st) & (df["round"] == "決勝")].strong_won_pct.iloc[0], 2),
                        "r1_minus_final_strong_won_pt": r(df[(df.setting == st) & (df["round"] == "1回戦")].strong_won_pct.iloc[0]
                                                          - df[(df.setting == st) & (df["round"] == "決勝")].strong_won_pct.iloc[0], 2)}
                   for st in ("base", "sd0.3", "sd1.0", "seeded")},
    }
    with open(RES / "a1579_main.json", "w", encoding="utf-8") as f:
        json.dump(main_js, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    # 図1：回ごとの差の大きさ（平均と10〜90%）と、2チームの強さの平均
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(4)
    ax.bar(x, b.gap_mean.values, color=[LIGHT, BLUE, ORANGE, GREEN], width=0.6)
    ax.errorbar(x, b.gap_mean.values, yerr=[b.gap_mean.values - b.gap_p10.values, b.gap_p90.values - b.gap_mean.values],
                fmt="none", ecolor=INK, capsize=4, lw=1)
    for xi, v in zip(x, b.gap_mean.values):
        ax.text(xi + 0.08, v + 0.02, f"{v:.3f}", fontsize=10, ha="left")
    ax.axhline(top12.mean(), color=GRAY, lw=1, ls="--", label=f"本当の1位と2位の差の平均 {top12.mean():.3f}")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_xticks(x, ROUND_NAMES); ax.set_ylim(0, 1.6)
    ax.set_ylabel("2チームの強さの差（大きさ）")
    ax.set_title("2チームの強さの差の平均（線は10〜90%）")
    ax = axes[1]
    ax.plot(x, b.pair_strength_mean.values, "o-", color=BLUE, lw=2)
    for xi, v in zip(x, b.pair_strength_mean.values):
        ax.text(xi, v + 0.03, f"{v:.3f}", ha="center", fontsize=9.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(x, ROUND_NAMES); ax.set_ylim(-0.1, 0.6); ax.set_xlim(-0.4, 3.4); ax.set_ylabel("2チームの強さの平均")
    ax.set_title("2チームの強さの平均（全体の平均は0）")
    fig.tight_layout()
    save(fig, "a1579_gap_by_round.png", SRC + "。16チーム・くじ・2万回")

    # 図2：強い方が勝った割合
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.bar(x, b.strong_won_pct.values, color=[LIGHT, BLUE, ORANGE, GREEN], width=0.6)
    for xi, v in zip(x, b.strong_won_pct.values):
        ax.text(xi, v + 1.2, f"{v:.2f}%", ha="center", fontsize=10)
    ax.axhline(50, color=GRAY, lw=0.8, ls="--")
    ax.text(3.45, 51, "50%", color=GRAY, fontsize=9, ha="right")
    ax.set_xticks(x, ROUND_NAMES); ax.set_ylim(0, 100); ax.set_ylabel("強い方が勝った割合（%）")
    ax.set_title("回ごとの、本当に強い方が勝った割合")
    fig.tight_layout()
    save(fig, "a1579_strong_won_by_round.png", SRC + "。16チーム・くじ・2万回")

    # 図3：確かめ（差の大きさ・シード）
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    sets = [("sd0.3", "差の標準偏差0.3", LIGHT), ("base", "0.6（基本）", BLUE), ("sd1.0", "1.0", ORANGE), ("seeded", "0.6・シードあり", GREEN)]
    w = 0.2
    for k, (st, lab, col) in enumerate(sets):
        d = df[df.setting == st].set_index("round").loc[ROUND_NAMES]
        axes[0].bar(x + (k - 1.5) * w, d.gap_mean.values, width=w, color=col, label=lab)
        axes[1].bar(x + (k - 1.5) * w, d.strong_won_pct.values, width=w, color=col, label=lab)
    axes[0].set_xticks(x, ROUND_NAMES); axes[1].set_xticks(x, ROUND_NAMES)
    axes[0].set_ylim(0, 2.6); axes[0].set_ylabel("強さの差の平均"); axes[0].set_title("強さの差の平均")
    axes[1].set_ylim(0, 100); axes[1].set_ylabel("強い方が勝った割合（%）"); axes[1].set_title("強い方が勝った割合")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, "a1579_checks.png", SRC + "。差の標準偏差はチームどうしの本当の強さの散らばり。各2万回")

    print(df.to_string()); print(json.dumps(main_js, ensure_ascii=False, default=str)[-1500:])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
