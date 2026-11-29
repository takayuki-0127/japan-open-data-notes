"""1475 8人中6人が課題をやり終えたとき、成功率の「95%の幅」は出し方によって、本当の成功率を何%含むのか？（架空のデータ）

作成者が置いた架空の会員サイトの画面の課題（例：登録した住所を変える）。使う人全体での本当の成功率 p を作成者が置く。
8人に課題を頼み、やり終えた人数 x を数えて、成功率の「95%の幅」を4つの出し方で出す。
 ①ふつうの式：割合 ± 1.96×√(割合×(1−割合)÷人数)。0〜100%の外は切る
 ②中心を寄せる式：割合と人数から、幅の中心を50%の側へ寄せて出す式（人数が少ないとき幅が片側に広がる）
 ③2人ずつ足す式：成功2人・失敗2人を足してから、①と同じ式で出す
 ④二項の確率から出す幅：その x 以上（以下）になる確率が2.5%になる成功率を両はしにする
「含む割合」は、人数 n と本当の成功率 p を決めれば x の出方（二項分布）から式で決まる（式どおり）。
人の違いは「1人ずつの、やり終えやすさの揺れ」として対数オッズに足し、使う人全体の平均が p になるよう中心をずらす（属性では分けない）。
1つの課題を別々の人がやる限り、揺れを入れても x の出方は変わらないことを乱数で確かめた（20,000回）。
確かめ：人数 5・8・10・15・20・30人 × 本当の成功率 50・60・75・90%。本当の成功率を1〜99%に1%きざみで動かしたときの平均と最小も数えた。
seed 1475
"""
import json
from math import comb, sqrt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1475
SRC = "架空の会員サイトの課題（作成者が置いた成功率からの式と乱数、seed 1475）"
Z = 1.959963984540054
N0, X0, P0 = 8, 6, 0.75
TESTS = 20000
METHODS = [("plain", "①ふつうの式"), ("center_shift", "②中心を寄せる式"), ("add2", "③2人ずつ足す式"), ("binom_tail", "④二項の確率から出す幅")]
COLS = {"plain": ORANGE, "center_shift": BLUE, "add2": GREEN, "binom_tail": GRAY}
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)
GH_W = GH_W / GH_W.sum()


def r(x, d=2):
    return round(float(x), d) + 0.0


def cdf(x, n, p):
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(0, x + 1))


def solve(f, lo=0.0, hi=1.0):
    """f が lo→hi で増える前提で f=0 の点"""
    for _ in range(100):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def interval(method, x, n):
    ph = x / n
    if method == "plain":
        h = Z * sqrt(ph * (1 - ph) / n)
        return max(0.0, ph - h), min(1.0, ph + h)
    if method == "center_shift":
        d = 1 + Z * Z / n
        c = (ph + Z * Z / (2 * n)) / d
        h = Z * sqrt(ph * (1 - ph) / n + Z * Z / (4 * n * n)) / d
        return max(0.0, c - h), min(1.0, c + h)
    if method == "add2":
        pt, nt = (x + 2) / (n + 4), n + 4
        h = Z * sqrt(pt * (1 - pt) / nt)
        return max(0.0, pt - h), min(1.0, pt + h)
    if method == "binom_tail":
        lo = 0.0 if x == 0 else solve(lambda p: (1 - cdf(x - 1, n, p)) - 0.025)
        hi = 1.0 if x == n else solve(lambda p: 0.025 - cdf(x, n, p))
        return lo, hi
    raise ValueError(method)


def table(n):
    return {m: [interval(m, x, n) for x in range(n + 1)] for m, _ in METHODS}


def coverage(tab, n, p):
    pm = np.array([comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)])
    out = {}
    for m, _ in METHODS:
        inside = np.array([lo - 1e-12 <= p <= hi + 1e-12 for lo, hi in tab[m]])
        out[m] = float((pm * inside).sum())
    return out


def expit(x):
    return 1 / (1 + np.exp(-x))


def center_for(p, s):
    cs = np.linspace(-25, 25, 4001)
    mean = (expit(cs[:, None] + s * GH_X[None, :]) * GH_W).sum(axis=1)
    return float(np.interp(np.log(p / (1 - p)), np.log(mean / (1 - mean)), cs))


def main():
    rng = np.random.default_rng(SEED)
    tab8 = table(N0)
    # 8人中6人のときの4つの幅
    iv = []
    for m, lab in METHODS:
        lo, hi = tab8[m][X0]
        iv.append({"method": m, "label": lab, "lower_pct": r(lo * 100), "upper_pct": r(hi * 100), "width_pt": r((hi - lo) * 100)})
    iv = pd.DataFrame(iv)
    iv.to_csv(RES / "interval_6_of_8.csv", index=False)
    # 8人のときの x ごとの幅
    allx = []
    for x in range(N0 + 1):
        row = {"successes_of_8": x}
        for m, _ in METHODS:
            row[m + "_lower_pct"] = r(tab8[m][x][0] * 100); row[m + "_upper_pct"] = r(tab8[m][x][1] * 100)
        allx.append(row)
    pd.DataFrame(allx).to_csv(RES / "intervals_8_users_all_x.csv", index=False)
    # 8人：本当の成功率 1〜99% の含む割合
    ps = np.round(np.arange(0.01, 1.0, 0.01), 2)
    cov8 = pd.DataFrame([{"true_success_pct": int(round(p * 100)), **{m + "_cover_pct": r(v * 100) for m, v in coverage(tab8, N0, p).items()}} for p in ps])
    cov8.to_csv(RES / "coverage_8_users_by_true_rate.csv", index=False)
    at75 = coverage(tab8, N0, P0)
    # 人数ごと
    rows, summ = [], []
    for n in [5, 8, 10, 15, 20, 30]:
        tb = table(n)
        for p in [0.5, 0.6, 0.75, 0.9]:
            rows.append({"users": n, "true_success_pct": int(p * 100), **{m + "_cover_pct": r(v * 100) for m, v in coverage(tb, n, p).items()}})
        cv = pd.DataFrame([coverage(tb, n, p) for p in ps])
        mid = (ps >= 0.05) & (ps <= 0.95)
        for m, _ in METHODS:
            summ.append({"users": n, "method": m, "mean_cover_1_99_pct": r(cv[m].mean() * 100), "min_cover_5_95_pct": r(cv[m][mid].min() * 100),
                         "share_true_rates_below_93_pct": r((cv[m][mid] < 0.93).mean() * 100),
                         "mean_width_at_75_pt": r(sum(comb(n, k) * 0.75 ** k * 0.25 ** (n - k) * (tb[m][k][1] - tb[m][k][0]) for k in range(n + 1)) * 100)})
    grid = pd.DataFrame(rows); grid.to_csv(RES / "grid.csv", index=False)
    summ = pd.DataFrame(summ); summ.to_csv(RES / "summary_by_users.csv", index=False)

    # 乱数で確かめ：人ごとの揺れあり・なしの8人テスト
    sims = {}
    keep = None
    for s in [0.0, 1.5]:
        c = center_for(P0, s) if s > 0 else np.log(P0 / (1 - P0))
        z = rng.normal(0, 1, (TESTS, N0))
        x = (rng.random((TESTS, N0)) < expit(c + s * z)).sum(axis=1)
        cv = {}
        for m, _ in METHODS:
            lo = np.array([tab8[m][k][0] for k in x]); hi = np.array([tab8[m][k][1] for k in x])
            cv[m] = r(((lo <= P0) & (P0 <= hi)).mean() * 100)
        sims[f"person_spread_{s}"] = {"cover_pct": cv, "share_6_of_8_pct": r((x == 6).mean() * 100), "mean_successes": r(x.mean(), 3)}
        if s > 0:
            keep = x
    pd.DataFrame({"test": np.arange(1, 1001), "successes_of_8_person_spread": keep[:1000]}).to_csv(DATA / "tests_first1000.csv", index=False)
    pm8 = [comb(N0, k) * P0 ** k * (1 - P0) ** (N0 - k) for k in range(N0 + 1)]
    s8 = summ[summ.users == 8].set_index("method")
    res = {"setup": {"users": N0, "successes": X0, "true_success_pct": P0 * 100, "tests": TESTS},
           "interval_6_of_8": {m: [r(tab8[m][X0][0] * 100), r(tab8[m][X0][1] * 100)] for m, _ in METHODS},
           "cover_at_75_8_users_pct": {m: r(v * 100) for m, v in at75.items()},
           "prob_x_at_75_8_users_pct": {str(k): r(v * 100) for k, v in enumerate(pm8)},
           "users8_mean_cover_1_99_pct": {m: float(s8.loc[m, "mean_cover_1_99_pct"]) for m, _ in METHODS},
           "users8_min_cover_5_95_pct": {m: float(s8.loc[m, "min_cover_5_95_pct"]) for m, _ in METHODS},
           "users8_share_true_rates_below_93_pct": {m: float(s8.loc[m, "share_true_rates_below_93_pct"]) for m, _ in METHODS},
           "simulation_8_users_75": sims,
           "grid_range_cover_pct": {m: [r(grid[m + "_cover_pct"].min()), r(grid[m + "_cover_pct"].max())] for m, _ in METHODS}}
    with open(RES / "a1475_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：8人中6人の4つの幅
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for i, (m, lab) in enumerate(METHODS):
        lo, hi = tab8[m][X0]
        y = len(METHODS) - 1 - i
        ax.plot([lo * 100, hi * 100], [y, y], color=COLS[m], lw=6, solid_capstyle="butt")
        ax.text(lo * 100 - 1, y, f"{lo*100:.2f}%", ha="right", va="center", fontsize=9)
        ax.text(min(hi * 100 + 1, 101), y, f"{hi*100:.2f}%", ha="left", va="center", fontsize=9)
    ax.axvline(75, color=INK, lw=0.8, ls="--"); ax.text(75, len(METHODS) - 0.45, "8人中6人＝75%", ha="center", fontsize=9)
    ax.set_yticks(range(len(METHODS))); ax.set_yticklabels([lab for _, lab in METHODS][::-1])
    ax.set_xlim(0, 112); ax.set_ylim(-0.6, len(METHODS) - 0.2); ax.set_xlabel("成功率の「95%の幅」（%）")
    los = [tab8[m][X0][0] * 100 for m, _ in METHODS]
    ax.set_title(f"同じ「8人中6人」でも、幅の下の端は出し方で{min(los):.2f}〜{max(los):.2f}%", fontsize=11.5)
    save(fig, "a1475_intervals.png", "出典：" + SRC + "。式の値")

    # 図2：8人のとき、本当の成功率ごとの含む割合
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for m, lab in METHODS:
        ax.plot(cov8.true_success_pct, cov8[m + "_cover_pct"], color=COLS[m], lw=1.4, label=lab)
    ax.axhline(95, color=INK, lw=0.8, ls="--"); ax.text(100.8, 95, "95%", fontsize=9, va="center")
    ax.axvline(75, color=GRAY, lw=0.6, ls=":")
    ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.set_xlabel("本当の成功率（%、作成者が置いた値）"); ax.set_ylabel("幅が本当の成功率を含む割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2)
    ax.set_title("8人のとき：含む割合は本当の成功率でぎざぎざに動く（式どおり）", fontsize=11.5)
    save(fig, "a1475_coverage8.png", "出典：" + SRC + "。二項分布からの式の値、成功率1〜99%の1%きざみ")

    # 図3：人数ごとの最小の含む割合（成功率5〜95%）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ns = [5, 8, 10, 15, 20, 30]
    xx = np.arange(len(ns)); w = 0.2
    for j, (m, lab) in enumerate(METHODS):
        v = [summ[(summ.users == n) & (summ.method == m)].min_cover_5_95_pct.iloc[0] for n in ns]
        ax.bar(xx + (j - 1.5) * w, v, w, color=COLS[m], label=lab)
    ax.axhline(95, color=INK, lw=0.8, ls="--")
    ax.set_xticks(xx); ax.set_xticklabels([f"{n}人" for n in ns]); ax.set_ylim(0, 105)
    ax.set_ylabel("含む割合のいちばん低い値（%）"); ax.set_xlabel("課題を頼んだ人数（本当の成功率5〜95%のうちで最も低い値）")
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    ax.set_title("ふつうの式は、人数を増やしても低い所が残る", fontsize=12)
    save(fig, "a1475_minimum.png", "出典：" + SRC + "。二項分布からの式の値", y=-0.16)


if __name__ == "__main__":
    main()
