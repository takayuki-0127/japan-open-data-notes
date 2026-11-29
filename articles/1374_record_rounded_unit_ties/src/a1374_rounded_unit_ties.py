"""1374 記録を丸めた単位で数えると、「更新」の回数はどれだけ減り、「タイ記録」はどれだけ出るのか？（架空のデータ）

作成者が置いた架空のB工場の年の生産量。毎年の本当の生産量は、平均10,000個・標準偏差300個の左右対称の山の形の乱数（正規分布）で、
年どうしは関係なし（力が同じ・ばらつきが同じ）。20年分。
発表する生産量は、本当の値を u 個単位に四捨五入した値（基本は100個単位）。
「更新」＝2年目以降で、発表の値がそれまでの最高を上回った年。「タイ」＝それまでの最高と同じだった年。
丸めない値の更新の回数の平均は 1/2＋1/3＋…＋1/20（式どおり）。丸めた値の更新・タイの回数の平均は、丸めた値の出方から計算した式でも求め、乱数と照らす。
タイの年を、丸める前の値で「本当は上回っていた」「本当は届いていなかった」に分ける。
確かめ：単位÷標準偏差（0.01・0.1・0.25・1/3・0.5・1・2）× 年数（10・20・50）× 伸び（0・年に標準偏差の0.1倍）の42通り。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1374
SRC = "架空のB工場の年の生産量（作成者が置いた平均・ばらつきからの乱数、seed 1374）"
MU, SD, N = 10_000.0, 300.0, 20
REPS, GRID_REPS = 20_000, 5_000
UNITS = [1, 10, 50, 100, 200, 300, 600]


def r(x, d=4):
    return round(float(x), d)


def harmonic(n):
    return sum(1 / k for k in range(1, n + 1))


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def formula_rounded(mu, sd, u, n):
    """丸めた値の出方から、更新とタイの回数の平均を計算する（年どうし関係なし・伸びなしのとき）"""
    lo = int(math.floor((mu - 9 * sd) / u)) - 1
    hi = int(math.ceil((mu + 9 * sd) / u)) + 1
    js = np.arange(lo, hi + 1)
    cdf_hi = np.array([phi(((j + 0.5) * u - mu) / sd) for j in js])
    cdf_lo = np.array([phi(((j - 0.5) * u - mu) / sd) for j in js])
    p = cdf_hi - cdf_lo
    F = np.cumsum(p)
    Fm = F - p
    upd = sum((p * Fm ** (k - 1)).sum() for k in range(2, n + 1))
    tie = sum((p * (F ** (k - 1) - Fm ** (k - 1))).sum() for k in range(2, n + 1))
    return upd, tie


def count(x, u):
    """x：(回, 年)。丸めない値と u 単位に丸めた値で、更新・タイを数える"""
    prev_x = np.maximum.accumulate(x, axis=1)[:, :-1]
    cur_x = x[:, 1:]
    exact_upd = cur_x > prev_x
    rx = np.floor(x / u + 0.5).astype(np.int64)
    prev_r = np.maximum.accumulate(rx, axis=1)[:, :-1]
    cur_r = rx[:, 1:]
    upd = cur_r > prev_r
    tie = cur_r == prev_r
    return {
        "exact_updates": exact_upd.sum(1),
        "rounded_updates": upd.sum(1),
        "ties": tie.sum(1),
        "ties_truly_above": (tie & exact_upd).sum(1),
        "ties_truly_below": (tie & ~exact_upd).sum(1),
        "updates_or_ties": (upd | tie).sum(1),
    }


def series(rng, reps, n, trend_sd=0.0, sd=SD, mu=MU):
    t = np.arange(n)
    return mu + trend_sd * sd * t + rng.normal(0, sd, (reps, n))


def summarize(c):
    out = {k: r(v.mean(), 4) for k, v in c.items()}
    out["share_any_tie"] = r((c["ties"] > 0).mean(), 4)
    out["share_lost_update"] = r(((c["exact_updates"] - c["rounded_updates"]) > 0).mean(), 4)
    return out


def main():
    t0 = time.time()
    H = harmonic(N)
    # 1 単位ごと（20年・伸びなし）
    rows = []
    for i, u in enumerate(UNITS):
        x = series(np.random.default_rng([SEED, 1, i]), REPS, N)
        c = count(x, u)
        s = summarize(c)
        fu, ft = formula_rounded(MU, SD, u, N)
        s.update({"unit": u, "unit_div_sd": r(u / SD, 4), "formula_exact_updates": r(H - 1, 4),
                  "formula_rounded_updates": r(fu, 4), "formula_ties": r(ft, 4)})
        rows.append(s)
        if u == 100:
            base = s
            xb = x
            cb = c
    by_unit = pd.DataFrame(rows)
    cols = ["unit", "unit_div_sd", "exact_updates", "rounded_updates", "ties", "ties_truly_above", "ties_truly_below",
            "updates_or_ties", "share_any_tie", "share_lost_update", "formula_exact_updates", "formula_rounded_updates", "formula_ties"]
    by_unit = by_unit[cols]
    by_unit.to_csv(RES / "by_unit.csv", index=False)

    # data：基本（100個単位）の最初の200回
    k = 200
    d = pd.DataFrame({"rep": np.repeat(np.arange(1, k + 1), N), "year": np.tile(np.arange(1, N + 1), k),
                      "true_units": np.round(xb[:k].ravel(), 2),
                      "announced_units": (np.floor(xb[:k] / 100 + 0.5) * 100).astype(np.int64).ravel()})
    d.to_csv(DATA / "factory_rep1_200.csv", index=False)

    # 2 得点の例（1点単位。平均70点、標準偏差5点・2点）
    score_rows = []
    for j, sd in enumerate([5.0, 2.0]):
        x = series(np.random.default_rng([SEED, 2, j]), REPS, N, sd=sd, mu=70.0)
        s = summarize(count(x, 1))
        fu, ft = formula_rounded(70.0, sd, 1, N)
        s.update({"score_sd": sd, "unit_div_sd": r(1 / sd, 4), "formula_rounded_updates": r(fu, 4), "formula_ties": r(ft, 4)})
        score_rows.append(s)
    pd.DataFrame(score_rows).to_csv(RES / "score_example.csv", index=False)

    # 3 確かめ：42通り
    grid = []
    ratios = [0.01, 0.1, 0.25, 1 / 3, 0.5, 1.0, 2.0]
    gi = 0
    for n in [10, 20, 50]:
        for tr in [0.0, 0.1]:
            for q in ratios:
                gi += 1
                u = q * SD
                x = series(np.random.default_rng([SEED, 3, gi]), GRID_REPS, n, trend_sd=tr)
                s = summarize(count(x, u))
                row = {"years": n, "trend_sd_per_year": tr, "unit_div_sd": r(q, 4)}
                row.update(s)
                row["kept_share"] = r(s["rounded_updates"] / s["exact_updates"], 4)
                if tr == 0:
                    fu, ft = formula_rounded(MU, SD, u, n)
                    row["formula_rounded_updates"] = r(fu, 4)
                    row["formula_ties"] = r(ft, 4)
                    row["formula_exact_updates"] = r(harmonic(n) - 1, 4)
                grid.append(row)
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    g0 = grid[grid.trend_sd_per_year == 0]
    main_json = {
        "setting": {"mean": MU, "sd": SD, "years": N, "reps": REPS, "grid_reps": GRID_REPS, "seed": SEED},
        "formula_exact_updates_20y": r(H - 1, 4),
        "base_unit100": base,
        "base_kept_share": r(base["rounded_updates"] / base["exact_updates"], 4),
        "by_unit": by_unit.to_dict(orient="records"),
        "score_example": score_rows,
        "grid_summary": {
            "max_abs_diff_formula_vs_sim_updates": r((g0.rounded_updates - g0.formula_rounded_updates).abs().max(), 4),
            "max_abs_diff_formula_vs_sim_ties": r((g0.ties - g0.formula_ties).abs().max(), 4),
            "kept_share_min": r(grid.kept_share.min(), 4), "kept_share_max": r(grid.kept_share.max(), 4),
            "ties_min": r(grid.ties.min(), 4), "ties_max": r(grid.ties.max(), 4),
            "kept_share_ratio1_by_cell": grid[grid.unit_div_sd == 1.0][["years", "trend_sd_per_year", "kept_share", "ties"]].to_dict(orient="records"),
            "updates_or_ties_div_exact_min": r((grid.updates_or_ties / grid.exact_updates).min(), 4),
            "updates_or_ties_div_exact_max": r((grid.updates_or_ties / grid.exact_updates).max(), 4),
        },
    }
    max_diff_unit = max(abs(by_unit.rounded_updates - by_unit.formula_rounded_updates).max(),
                        abs(by_unit.ties - by_unit.formula_ties).max())
    main_json["by_unit_max_abs_diff_formula_vs_sim"] = r(max_diff_unit, 4)
    with open(RES / "a1374_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)

    # 図1：単位ごとの更新とタイ（20年・伸びなし）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    xs = np.arange(len(UNITS))
    ax.bar(xs, by_unit.rounded_updates, color=BLUE, label="発表の値で「更新」")
    ax.bar(xs, by_unit.ties_truly_above, bottom=by_unit.rounded_updates, color=LIGHT, label="タイ（丸める前は上回っていた）")
    ax.bar(xs, by_unit.ties_truly_below, bottom=by_unit.rounded_updates + by_unit.ties_truly_above, color=ORANGE,
           label="タイ（丸める前は届いていなかった）")
    ax.axhline(H - 1, color=INK, lw=0.9, ls="--", label=f"丸めない値の更新 {H - 1:.4f}回（式どおり）")
    for i, row in by_unit.iterrows():
        ax.text(i, row.rounded_updates / 2, f"{row.rounded_updates:.4f}", ha="center", va="center", fontsize=7.5, color="white")
        top = row.rounded_updates + row.ties
        ax.text(i, top + 0.05, f"タイ{row.ties:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xs, [f"{u}個" for u in UNITS])
    ax.set_xlabel("発表の単位（標準偏差は300個）")
    ax.set_ylabel("20年の回数（2年目以降、平均）")
    ax.set_ylim(0, 8.8)
    ax.set_title("単位を粗くするほど「更新」は減り、タイが増えた")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, "a1374_by_unit.png", SRC + "。20年、伸びなし、各2万回")

    # 図2：単位÷標準偏差と、更新が残る割合（42通り）
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    sty = {(10, 0.0): (GREEN, "o", "-"), (20, 0.0): (BLUE, "s", "-"), (50, 0.0): (ORANGE, "^", "-"),
           (10, 0.1): (GREEN, "o", "--"), (20, 0.1): (BLUE, "s", "--"), (50, 0.1): (ORANGE, "^", "--")}
    for (n, tr), (c, m, ls) in sty.items():
        sub = grid[(grid.years == n) & (grid.trend_sd_per_year == tr)]
        ax.plot(range(len(ratios)), sub.kept_share, color=c, marker=m, ls=ls, lw=1, ms=5,
                label=f"{n}年・{'伸びなし' if tr == 0 else '伸びあり'}")
    ax.set_xticks(range(len(ratios)), ["0.01", "0.1", "0.25", "1/3", "0.5", "1", "2"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("発表の単位÷年ごとの標準偏差")
    ax.set_ylabel("発表の値で残る更新÷丸めない値の更新")
    ax.set_title("単位が標準偏差に近づくと、更新は大きく減った")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    save(fig, "a1374_grid.png", SRC + "。42通り、各5,000回。伸びありは年に標準偏差の0.1倍")

    # 図3：例の20年（丸める前は更新だったのにタイになった年と、届いていなかったのにタイになった年の両方がある最初の回）
    ex = int(np.flatnonzero((cb["ties_truly_above"] > 0) & (cb["ties_truly_below"] > 0))[0])
    main_json["example_rep"] = ex + 1
    with open(RES / "a1374_main.json", "w", encoding="utf-8") as f:
        json.dump(main_json, f, ensure_ascii=False, indent=1)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    x1 = xb[ex]
    a1 = np.floor(x1 / 100 + 0.5) * 100
    yrs = np.arange(1, N + 1)
    ax.plot(yrs, x1, color=GRAY, lw=1, marker="o", ms=3, label="丸める前の生産量")
    ax.plot(yrs, a1, color=BLUE, lw=0, marker="_", ms=14, mew=2, label="発表（100個単位）")
    pm = np.maximum.accumulate(a1)
    for k in range(1, N):
        if a1[k] > pm[k - 1]:
            ax.plot(yrs[k], a1[k], "o", color=BLUE, ms=9, mfc="none")
        elif a1[k] == pm[k - 1]:
            ax.plot(yrs[k], a1[k], "D", color=ORANGE, ms=9, mfc="none")
    ax.plot(yrs, np.maximum.accumulate(x1), color=GRAY, lw=0.8, ls=":", label="丸める前のそれまでの最高")
    ax.plot([], [], "o", color=BLUE, mfc="none", label="発表の値で更新")
    ax.plot([], [], "D", color=ORANGE, mfc="none", label="タイ")
    ax.set_xticks(yrs[::2])
    ax.set_xlabel("年目")
    ax.set_ylabel("年の生産量（個）")
    ax.set_title(f"例（{ex + 1}回目）の20年：発表の値で見た更新とタイ")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower right")
    save(fig, "a1374_example.png", SRC + f"。基本の{ex + 1}回目（2種類のタイがどちらもある最初の回）")
    print("done", round(time.time() - t0, 1), "sec")


if __name__ == "__main__":
    main()
