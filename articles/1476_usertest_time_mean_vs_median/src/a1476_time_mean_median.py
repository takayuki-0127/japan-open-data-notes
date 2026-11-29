"""1476 作業の時間を5人で測ると、1人が大きく迷っただけで平均はどれだけ動き、平均と中央値のどちらが、多くの人のふつうの時間に近いのか？（架空のデータ）

作成者が置いた架空の社内の申請の画面で、「交通費の申請を1件出す」課題の時間を数える。
  - 迷わずに進んだときの時間：中央値90秒、1人ずつの揺れ（対数の目盛りでの標準偏差）σ（基本0.35）の右に長い山の形
  - 1人が大きく迷う確率 q（基本0.15）。迷った人は、迷った分の時間（中央値 M 秒、基本240秒、対数の目盛りでの揺れ0.5）が足される
  - 「多くの人のふつうの時間」＝使う人全体（100万人分の乱数）の時間の中央値。全体の平均も合わせて数える
比べ方：5人を測ったテストを20,000回作り、①5人の平均、②5人の中央値、③いちばん長い1人を除いた4人の平均が、
       全体の中央値の±20%に入る割合と、全体の中央値との比を数える
確かめ：q（0.05・0.15・0.3）× σ（0.2・0.35・0.5）× M（60・240・600秒）の27通り（各5,000回）、人数5・8・10・20人。seed 1476
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1476
SRC = "出典：架空の社内の申請の画面の作業時間（作成者が置いた時間の分布と迷う確率からの乱数、seed 1476）"
BASE_MED = 90.0
BASE = dict(q=0.15, sigma=0.35, m=240.0)
N_POP = 1_000_000
REPS, GRID_REPS = 20000, 5000
TOL = 0.2


def r(v, d=4):
    return round(float(v), d) + 0.0


def draw(rng, size, q, sigma, m):
    base = BASE_MED * np.exp(sigma * rng.standard_normal(size))
    lost = rng.random(size) < q
    extra = m * np.exp(0.5 * rng.standard_normal(size))
    return base + lost * extra, lost


def population(rng, q, sigma, m):
    t, lost = draw(rng, N_POP, q, sigma, m)
    return dict(median=float(np.median(t)), mean=float(t.mean()), lost_share=float(lost.mean()),
                median_not_lost=float(np.median(t[~lost])))


def tests(rng, n, reps, q, sigma, m):
    t, lost = draw(rng, (reps, n), q, sigma, m)
    srt = np.sort(t, axis=1)
    return dict(mean=t.mean(1), median=np.median(t, 1), trim=srt[:, :-1].mean(1), n_lost=lost.sum(1), t=t)


def summarize(ts, pop):
    out = {}
    for k in ["mean", "median", "trim"]:
        ratio = ts[k] / pop["median"]
        out[k] = dict(within20_of_pop_median_pct=r(100 * np.mean(np.abs(ratio - 1) <= TOL), 2),
                      ratio_median=r(np.median(ratio)), ratio_p10=r(np.percentile(ratio, 10)),
                      ratio_p90=r(np.percentile(ratio, 90)),
                      above_pop_median_pct=r(100 * np.mean(ratio > 1), 2),
                      within20_of_pop_mean_pct=r(100 * np.mean(np.abs(ts[k] / pop["mean"] - 1) <= TOL), 2))
    out["median_closer_than_mean_pct"] = r(100 * np.mean(np.abs(ts["median"] - pop["median"]) <
                                                       np.abs(ts["mean"] - pop["median"])), 2)
    return out


def main():
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "base": BASE, "base_median_sec_without_getting_lost": BASE_MED, "tolerance": TOL}

    # 例：4人はふつう、5人目が大きく迷う（式どおりの計算）
    four = [80.0, 85.0, 90.0, 95.0]
    fifth_ok, fifth_lost = 100.0, 100.0 + 600.0
    ex_ok = four + [fifth_ok]
    ex_lost = four + [fifth_lost]
    res["example"] = dict(times_ok=ex_ok, times_one_lost=ex_lost,
                          mean_ok=r(np.mean(ex_ok), 2), mean_one_lost=r(np.mean(ex_lost), 2),
                          median_ok=r(np.median(ex_ok), 2), median_one_lost=r(np.median(ex_lost), 2),
                          mean_change_pct=r(100 * (np.mean(ex_lost) / np.mean(ex_ok) - 1), 2),
                          mean_shift_formula_sec=r(600 / 5, 2))

    pop = population(rng, **BASE)
    res["population"] = {k: r(v, 2) if k != "lost_share" else r(v) for k, v in pop.items()}
    res["population"]["mean_over_median"] = r(pop["mean"] / pop["median"])
    res["population"]["lost_share_pct"] = r(100 * pop["lost_share"], 2)
    ts = tests(rng, 5, REPS, **BASE)
    res["n5"] = summarize(ts, pop)
    p_any = 1 - (1 - BASE["q"]) ** 5
    res["n5"]["share_tests_with_lost_person_pct"] = r(100 * np.mean(ts["n_lost"] > 0), 2)
    res["n5"]["share_tests_with_lost_person_formula_pct"] = r(100 * p_any, 2)

    # 迷った人の数ごと
    rows = []
    for g, lab in [(0, "0人"), (1, "1人"), (2, "2人以上")]:
        msk = ts["n_lost"] == g if g < 2 else ts["n_lost"] >= 2
        rows.append(dict(lost_people=lab, share_pct=r(100 * msk.mean(), 2),
                         mean_ratio_median=r(np.median(ts["mean"][msk] / pop["median"])),
                         median_ratio_median=r(np.median(ts["median"][msk] / pop["median"])),
                         trim_ratio_median=r(np.median(ts["trim"][msk] / pop["median"])),
                         mean_within20_pct=r(100 * np.mean(np.abs(ts["mean"][msk] / pop["median"] - 1) <= TOL), 2),
                         median_within20_pct=r(100 * np.mean(np.abs(ts["median"][msk] / pop["median"] - 1) <= TOL), 2)))
    by_lost = pd.DataFrame(rows)
    by_lost.to_csv(RES / "by_lost_people_n5.csv", index=False)
    res["by_lost_people_n5"] = rows

    # 人数を変える
    nrows = []
    for n in [5, 8, 10, 20]:
        s = summarize(ts if n == 5 else tests(rng, n, REPS, **BASE), pop)
        nrows.append(dict(n=n, mean_within20_pct=s["mean"]["within20_of_pop_median_pct"],
                          median_within20_pct=s["median"]["within20_of_pop_median_pct"],
                          trim_within20_pct=s["trim"]["within20_of_pop_median_pct"],
                          mean_ratio_median=s["mean"]["ratio_median"], median_ratio_median=s["median"]["ratio_median"],
                          mean_within20_of_pop_mean_pct=s["mean"]["within20_of_pop_mean_pct"],
                          median_closer_pct=s["median_closer_than_mean_pct"]))
    by_n = pd.DataFrame(nrows)
    by_n.to_csv(RES / "by_people.csv", index=False)
    res["by_people"] = nrows

    # 27通り
    grows = []
    for q in [0.05, 0.15, 0.3]:
        for sg in [0.2, 0.35, 0.5]:
            for m in [60.0, 240.0, 600.0]:
                pp = population(rng, q, sg, m)
                s = summarize(tests(rng, 5, GRID_REPS, q, sg, m), pp)
                grows.append(dict(q=q, sigma=sg, m_sec=m, pop_median=r(pp["median"], 2), pop_mean=r(pp["mean"], 2),
                                  mean_within20_pct=s["mean"]["within20_of_pop_median_pct"],
                                  median_within20_pct=s["median"]["within20_of_pop_median_pct"],
                                  trim_within20_pct=s["trim"]["within20_of_pop_median_pct"],
                                  mean_ratio_median=s["mean"]["ratio_median"],
                                  median_ratio_median=s["median"]["ratio_median"],
                                  median_closer_pct=s["median_closer_than_mean_pct"]))
    grid = pd.DataFrame(grows)
    grid.to_csv(RES / "grid27.csv", index=False)
    res["grid27"] = dict(
        mean_within20_min=r(grid.mean_within20_pct.min(), 2), mean_within20_max=r(grid.mean_within20_pct.max(), 2),
        median_within20_min=r(grid.median_within20_pct.min(), 2),
        median_within20_max=r(grid.median_within20_pct.max(), 2),
        trim_within20_min=r(grid.trim_within20_pct.min(), 2), trim_within20_max=r(grid.trim_within20_pct.max(), 2),
        n_median_better=int((grid.median_within20_pct > grid.mean_within20_pct).sum()),
        median_closer_min=r(grid.median_closer_pct.min(), 2), median_closer_max=r(grid.median_closer_pct.max(), 2),
        mean_over_median_pop_min=r((grid.pop_mean / grid.pop_median).min()),
        mean_over_median_pop_max=r((grid.pop_mean / grid.pop_median).max()))
    mb = grid[grid.mean_within20_pct > grid.median_within20_pct]
    res["grid27"]["mean_better_cases"] = [dict(q=a, sigma=b, m_sec=c) for a, b, c in zip(mb.q, mb.sigma, mb.m_sec)]
    sub = grid[grid.q == 0.3]
    res["grid27"]["q03_median_within20_min"] = r(sub.median_within20_pct.min(), 2)
    res["grid27"]["q03_median_within20_max"] = r(sub.median_within20_pct.max(), 2)
    res["grid27"]["q03_median_ratio_max"] = r(sub.median_ratio_median.max())

    # データ：基本の置き方の最初の300回のテスト
    d = pd.DataFrame(np.round(ts["t"][:300], 1), columns=[f"person{i+1}_sec" for i in range(5)])
    d.insert(0, "test_id", np.arange(1, 301))
    d["lost_people"] = ts["n_lost"][:300]
    d.to_csv(DATA / "tests_n5_first300.csv", index=False)

    with open(RES / "a1476_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：例
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    for y, xs, lab in [(1, ex_ok, "5人とも迷わない"), (0, ex_lost, "5人目が10分迷う")]:
        ax.scatter(xs, [y] * 5, color=INK, s=30, zorder=3)
        mu, me = np.mean(xs), np.median(xs)
        ax.plot([mu, mu], [y - 0.25, y + 0.25], color=ORANGE, lw=2.5)
        ax.plot([me, me], [y - 0.25, y + 0.25], color=BLUE, lw=2.5)
        ax.text(mu + 8, y + 0.28, f"平均 {mu:.0f}秒", color=ORANGE, fontsize=9)
        ax.text(me + 8, y - 0.42, f"中央値 {me:.0f}秒", color=BLUE, fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["5人目が10分迷う", "5人とも迷わない"])
    ax.set_ylim(-0.7, 1.6); ax.set_xlim(0, 760); ax.set_xlabel("作業の時間（秒）")
    ax.set_title("1人が大きく迷うと平均は動き、中央値は動かない（式どおりの例）")
    save(fig, "a1476_example.png", SRC, y=-0.06)

    # 図2：比の分布
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bins = np.linspace(0.4, 3.0, 66)
    ax.hist(np.clip(ts["mean"] / pop["median"], 0.4, 2.99), bins=bins, color=ORANGE, alpha=0.6, label="5人の平均")
    ax.hist(np.clip(ts["median"] / pop["median"], 0.4, 2.99), bins=bins, color=BLUE, alpha=0.6, label="5人の中央値")
    ax.axvspan(1 - TOL, 1 + TOL, color=GRAY, alpha=0.15, label="全体の中央値の±20%")
    ax.axvline(pop["mean"] / pop["median"], color=INK, lw=1, ls="--")
    ax.text(pop["mean"] / pop["median"] + 0.03, ax.get_ylim()[1] * 0.85, "全体の平均", fontsize=9)
    ax.set_xlabel("全体の中央値との比（3.0以上は右端の棒に含めた）"); ax.set_ylabel("テストの回数（20,000回のうち）")
    ax.set_title("5人で測った値と、使う人全体の中央値との比（基本の置き方）")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1476_ratio_hist.png", SRC, y=-0.04)

    # 図3：27通り
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    cols = {0.05: LIGHT, 0.15: BLUE, 0.3: INK}
    for q, g in grid.groupby("q"):
        ax.scatter(g.mean_within20_pct, g.median_within20_pct, color=cols[q], s=36, label=f"迷う確率 {q:.0%}")
    ax.plot([0, 100], [0, 100], color=GRAY, lw=1, ls="--")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("5人の平均が全体の中央値の±20%に入る割合（%）")
    ax.set_ylabel("5人の中央値が±20%に入る割合（%）")
    ax.set_title("置き方27通り（点線より上は中央値の方が入りやすい）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    save(fig, "a1476_grid.png", SRC, y=-0.03)


if __name__ == "__main__":
    main()
