"""1345 統計を取ったあとに入った新しい日付を範囲の条件で絞ると、見込みの件数は実際の件数の何分の1になるのか？（架空のデータ）

架空の店の注文の表（1行が1件の注文、項目は注文の日付）。統計を取った日（0日目）までの360日分を、
同じ件数ずつの区切り100個（区切りごとの件数で持つ分布）にまとめる。その後も毎日注文が入る。
「日付が直近 k 日」の件数を、統計だけから見込む決まりで出し、実際の件数と比べる。実機では測らず、すべてシミュレーション。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1345
SRC = "架空の店の注文の表（作成者が置いた1日の注文の数からの乱数、seed 1345）"
WEEK = np.array([1.0, 1.0, 1.0, 1.0, 1.1, 1.4, 1.3])
KS = [1, 7, 30, 90]
DS = [1, 3, 7, 14, 30, 60]
RULES = {"A": "統計の範囲の外は0件（最低1行）",
         "C": "最後の区切りを今の最大の日付まで伸ばす",
         "D": "最後の区切りの1日あたりの件数で先へ伸ばす"}


def make_days(rng, hist=360, after=90, base=1000, growth_year=0.0, sigma=0.2):
    """日付 -hist+1 .. after の1日ごとの注文の数"""
    days = np.arange(-hist + 1, after + 1)
    g = np.log(1 + growth_year) / 365
    lam = base * WEEK[days % 7] * np.exp(g * days) * rng.lognormal(0, sigma, len(days))
    return days, rng.poisson(lam)


def buckets(days, cnt, nb=100):
    """同じ件数ずつの区切り（日付の整数で、区切りの下端・上端・件数）。1日は2つの区切りにまたがらせない"""
    cum = np.cumsum(cnt)
    targets = np.linspace(0, cum[-1], nb + 1)[1:]
    ends = np.unique(np.searchsorted(cum, targets - 1e-9))
    ends = ends[ends < len(days)]
    if ends[-1] != len(days) - 1:
        ends = np.r_[ends, len(days) - 1]
    starts = np.r_[0, ends[:-1] + 1]
    c = cum[ends] - np.r_[0, cum[ends[:-1]]]
    return days[starts], days[ends], c.astype(float)


def est_range(lo, hi, c, a, b):
    """日付 a..b（整数、両端を含む）に入る件数の見込み。区切りの中は日付ごとに同じ件数と見る"""
    ov = np.clip(np.minimum(hi, b) - np.maximum(lo, a) + 1, 0, None)
    return float((c * ov / (hi - lo + 1)).sum())


def estimates(lo, hi, c, today, k):
    a, b = today - k + 1, today
    smax = hi[-1]
    eA = max(est_range(lo, hi, c, a, b), 1.0)
    hi2 = hi.copy(); hi2[-1] = max(today, smax)
    eC = max(est_range(lo, hi2, c, a, b), 1.0)
    dens = c[-1] / (hi[-1] - lo[-1] + 1)
    eD = est_range(lo, hi, c, a, min(b, smax)) + dens * max(0, b - max(a, smax + 1) + 1) if b > smax else est_range(lo, hi, c, a, b)
    return {"A": eA, "C": eC, "D": max(eD, 1.0)}


def run(rng, hist=360, growth_year=0.0, theta=0.10, after=90, nb=100):
    days, cnt = make_days(rng, hist, after, growth_year=growth_year)
    m = days <= 0
    lo, hi, c = buckets(days[m], cnt[m], nb)
    stats_rows = int(cnt[m].sum())
    rows = []
    new = 0
    retake_day = None
    for d in range(1, after + 1):
        new += int(cnt[days == d][0])
        if retake_day is None and new >= theta * stats_rows:
            retake_day = d
        for k in KS:
            act = int(cnt[(days >= d - k + 1) & (days <= d)].sum())
            e = estimates(lo, hi, c, d, k)
            rows.append({"days_after_stats": d, "k": k, "actual": act,
                         **{f"est_{r}": round(e[r], 2) for r in RULES},
                         **{f"actual_over_est_{r}": round(act / e[r], 4) for r in RULES}})
    return pd.DataFrame(rows), retake_day, stats_rows, (lo, hi, c)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    df, retake_day, stats_rows, (lo, hi, c) = run(rng)
    df.to_csv(DATA / "estimates_by_day_and_k.csv", index=False)
    pd.DataFrame({"bucket": np.arange(1, len(c) + 1), "date_lo": lo, "date_hi": hi, "rows": c.astype(int)}).to_csv(
        DATA / "stats_buckets_day0.csv", index=False)

    tab = df[df.days_after_stats.isin(DS)].copy()
    tab.to_csv(RES / "by_days_and_k.csv", index=False)
    before = df[df.days_after_stats == retake_day - 1].copy()
    before.to_csv(RES / "just_before_retake.csv", index=False)

    # 区切りの数を変える（最後の区切りの幅が変わるので、伸ばす決まりCが動く）
    nbr = []
    for nb in [10, 50, 100, 200, 1000]:
        d2, rd, sr, (l2, h2, c2) = run(np.random.default_rng(SEED), nb=nb)
        for dd in [7, 30]:
            r = d2[(d2.days_after_stats == dd) & (d2.k == 7)].iloc[0]
            nbr.append({"n_buckets": nb, "n_buckets_used": int(len(c2)), "last_bucket_days": int(h2[-1] - l2[-1] + 1), "days_after_stats": dd, "k": 7,
                        "actual": int(r.actual), "est_A": r.est_A, "est_C": r.est_C, "est_D": r.est_D,
                        "actual_over_est_A": r.actual_over_est_A, "actual_over_est_C": r.actual_over_est_C,
                        "actual_over_est_D": r.actual_over_est_D})
    nbr = pd.DataFrame(nbr); nbr.to_csv(RES / "by_n_buckets.csv", index=False)

    # 27通り：統計に入っている日数 × 1年の伸び × 取り直す決まり
    grid = []
    k = 0
    for hist in [90, 360, 1080]:
        for gy in [0.0, 0.5, 1.0]:
            for theta in [0.05, 0.10, 0.20]:
                k += 1
                d2, rd, sr, (l2, h2, c2) = run(np.random.default_rng(SEED * 100 + k), hist=hist, growth_year=gy, theta=theta, after=400)
                r7 = d2[(d2.days_after_stats == rd - 1) & (d2.k == 7)].iloc[0] if rd and rd > 1 else None
                r30 = d2[(d2.days_after_stats == rd - 1) & (d2.k == 30)].iloc[0] if rd and rd > 1 else None
                grid.append({"days_in_stats": hist, "growth_per_year": gy, "theta_pct": theta * 100, "stats_rows": sr,
                             "retake_day": rd, "k7_actual": int(r7.actual), "k7_actual_over_est_A": r7.actual_over_est_A,
                             "k7_actual_over_est_C": r7.actual_over_est_C, "k7_actual_over_est_D": r7.actual_over_est_D,
                             "k30_actual_over_est_A": r30.actual_over_est_A, "k30_actual_over_est_C": r30.actual_over_est_C,
                             "last_bucket_days": int(h2[-1] - l2[-1] + 1),
                             # 式の目安（1日の行数が変わらないとき）：伸ばしたあとの最後の区切りの日数÷もとの日数
                             "k7_formula_C": round(((rd - 1) - l2[-1] + 1) / (h2[-1] - l2[-1] + 1), 4)})
    grid = pd.DataFrame(grid); grid.to_csv(RES / "grid.csv", index=False)

    def pick(d, k, r):
        return float(df[(df.days_after_stats == d) & (df.k == k)][f"actual_over_est_{r}"].iloc[0])

    out = {"setup": {"days_in_stats": 360, "base_per_day": 1000, "sigma": 0.2, "growth_per_year": 0.0, "n_buckets": 100,
                     "theta": 0.10, "rules": RULES},
           "stats_rows": stats_rows, "last_bucket": {"date_lo": int(lo[-1]), "date_hi": int(hi[-1]), "rows": int(c[-1])},
           "retake_day": int(retake_day),
           "formula_C_k7_before_retake": round(((retake_day - 1) - int(lo[-1]) + 1) / (int(hi[-1]) - int(lo[-1]) + 1), 4),
           "just_before_retake": before.to_dict("records"),
           "key": {f"d{d}_k{k}_{r}": pick(d, k, r) for d in DS for k in KS for r in RULES},
           "by_n_buckets": nbr.to_dict("records"),
           "grid_summary": {"retake_day_min": int(grid.retake_day.min()), "retake_day_max": int(grid.retake_day.max()),
                            "k7_A_min": float(grid.k7_actual_over_est_A.min()), "k7_A_max": float(grid.k7_actual_over_est_A.max()),
                            "k7_C_min": float(grid.k7_actual_over_est_C.min()), "k7_C_max": float(grid.k7_actual_over_est_C.max()),
                            "k7_D_min": float(grid.k7_actual_over_est_D.min()), "k7_D_max": float(grid.k7_actual_over_est_D.max()),
                            "k30_A_min": float(grid.k30_actual_over_est_A.min()), "k30_A_max": float(grid.k30_actual_over_est_A.max()),
                            "k30_C_min": float(grid.k30_actual_over_est_C.min()), "k30_C_max": float(grid.k30_actual_over_est_C.max())}}
    json.dump(out, open(RES / "a1345_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図1：直近7日の件数：実際と3つの見込み（統計のあと60日）
    s = df[(df.k == 7) & (df.days_after_stats <= 60)]
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.plot(s.days_after_stats, s.actual, color=INK, lw=1.6, label="実際の件数")
    ax.plot(s.days_after_stats, s.est_D, color=GREEN, lw=1.2, ls="--", label="見込み：" + RULES["D"])
    ax.plot(s.days_after_stats, s.est_C, color=ORANGE, lw=1.4, label="見込み：" + RULES["C"])
    ax.plot(s.days_after_stats, s.est_A, color=BLUE, lw=1.4, label="見込み：" + RULES["A"])
    ax.axvline(retake_day, color=GRAY, lw=.8, ls=":")
    ax.text(retake_day + .5, ax.get_ylim()[1] * .62, f"行の1割が入る日（{retake_day}日目）", fontsize=8, color=GRAY)
    ax.set_ylim(0, None); ax.set_xlabel("統計を取ってからの日数"); ax.set_ylabel("「日付が直近7日」の件数")
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    ax.set_title("範囲の外を0件と見る見込みと、区切りを伸ばす見込みは、日を追うごとに離れる")
    save(fig, "a1345_k7_timeline.png", SRC)

    # 図2：見込みは実際の何分の1か（決まりA・C、日数×直近k日）
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), sharey=True)
    for ax, r, col in zip(axes, ["A", "C"], [BLUE, ORANGE]):
        for j, kk in enumerate(KS):
            v = [pick(d, kk, r) for d in DS]
            ax.plot(range(len(DS)), v, "o-", color=[INK, BLUE, ORANGE, GRAY][j], lw=1.2, ms=4, label=f"直近{kk}日")
        ax.set_yscale("log"); ax.set_xticks(range(len(DS)), [str(d) for d in DS])
        ax.set_xlabel("統計を取ってからの日数"); ax.set_title(RULES[r], fontsize=10.5)
        ax.axhline(1, color=GRAY, lw=.6)
    axes[0].set_ylabel("実際の件数÷見込みの件数（対数の目盛り）")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle("見込みが実際の何分の1か：範囲の外を0件と見ると、新しい日付だけの範囲は最低の1行になる", fontsize=11.5, y=1.04)
    save(fig, "a1345_ratio_grid.png", SRC)

    # 図3：27通りの、取り直す前日の「直近7日」の実際÷見込み（決まりC）と取り直す日
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    lab = [f"{h}日・伸び{int(g*100)}%・{t:g}%" for h, g, t in zip(grid.days_in_stats, grid.growth_per_year, grid.theta_pct)]
    x = np.arange(len(grid))
    ax.bar(x, grid.k7_actual_over_est_C, color=ORANGE, label="乱数で数えた値")
    ax.plot(x, grid.k7_formula_C, "o", color=INK, ms=3, label="目安：伸ばしたあとの最後の区切りの日数÷もとの日数（1日の行数が変わらないとき）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for i, v in enumerate(grid.k7_actual_over_est_C):
        ax.text(i, max(v, grid.k7_formula_C.iloc[i]) + 0.4, f"{grid.retake_day.iloc[i]}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, lab, rotation=90, fontsize=7)
    ax.set_ylim(0, 40); ax.set_ylabel("直近7日：実際÷見込み（伸ばす決まり）")
    ax.set_xlabel("統計に入っている日数・1年の伸び・取り直す決まり（棒の上は取り直す日）")
    ax.set_title("27通り：取り直す前日の「直近7日」は、伸ばす決まりでも実際の何分の1か")
    save(fig, "a1345_grid.png", SRC, y=-0.33)
    print(json.dumps({k: v for k, v in out.items() if k != "just_before_retake"}, ensure_ascii=False, indent=1)[:5000])
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
