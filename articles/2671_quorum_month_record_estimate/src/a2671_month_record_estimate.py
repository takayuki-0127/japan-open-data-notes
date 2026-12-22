"""2671 止まっている割合を1か月の記録から見込むと、0.1%の台では1か月に止まりが1回も出ない割合は何%で、5台の全体の見込みはどれだけ振れるのか？（台の多数決）

make_field(seed=2671, years=10000, n=5, p=0.001, T=43200)：1か月（30日＝43,200分）の記録を10,000回。
1回も出ない＝その月にその台の止まっている分が0（月の始めから止まっている台も「出た」に数える）。
5台の全体の見込み＝その月の5台の止まった分の合計÷(5×43,200) を p の見込みとし、formula_down(5, 見込み)×525,600（1年あたりの分）。
本当の値＝formula_down(5, 0.001)×525,600。5台の値は式で出す（見込みの振れだけを記録から数える）。
確かめ：1% の台（seed 267101）、3か月・12か月の記録（seed 267102・267103）、台ごとに別々に見込む。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, formula_down, field_check, FIELD_EXPECTED, round_half_up, q_inv, T_YEAR, RES, DATA,
                    save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2671
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。1か月の記録の場（乱数 seed 2671）"
MONTH = 43_200
N = 5


def r(x, nd=4):
    return round_half_up(x, nd)


def f5(p):
    """5台の過半数が欠ける割合（式、p は配列でもよい）：Σ_{k≥3} C(5,k) p^k (1−p)^(5−k)"""
    p = np.asarray(p, dtype=float)
    q = 1 - p
    return 10 * p ** 3 * q ** 2 + 5 * p ** 4 * q + p ** 5


def f5_hetero(P):
    """台ごとに別々の割合（行×5）で、3台以上が止まっている割合"""
    dist = np.zeros((P.shape[0], N + 1)); dist[:, 0] = 1.0
    for i in range(N):
        pi = P[:, i:i + 1]
        new = dist * (1 - pi)
        new[:, 1:] += dist[:, :-1] * pi
        dist = new
    return dist[:, 3:].sum(1)


def estimate(seed, p, T):
    G = make_field(seed=seed, years=10_000, n=N, p=p, T=T)
    dm = (G["end"] - G["start"]).sum(2)                       # 回×台 の止まった分
    zero = (dm == 0)
    ph = dm.sum(1) / (N * T)
    true = float(formula_down(N, p)) * T_YEAR
    est = f5(ph) * T_YEAR
    ratio = est / true
    est_h = f5_hetero(dm / T) * T_YEAR
    ratio_h = est_h / true
    res = {
        "seed": seed, "p_pct": p * 100, "record_days": T // 1440, "mtbf_min": r(G["mtbf"], 2),
        "zero_machine_pct": r(zero.mean() * 100, 2),
        "zero_formula_pct": r((1 - p) * np.exp(-T / G["mtbf"]) * 100, 2),
        "all5_zero_pct": r((ph == 0).mean() * 100, 2),
        "ph_mean_pct": r(ph.mean() * 100, 4),
        "ph_p10_50_90_99_pct": [r(q_inv(ph, q) * 100, 4) for q in (.1, .5, .9, .99)],
        "ph_ratio_p10_50_90": [r(q_inv(ph / p, q), 4) for q in (.1, .5, .9)],
        "true_min_per_year": r(true, 6),
        "est_mean_min": r(est.mean(), 6),
        "est_p10_50_90_99_min": [r(q_inv(est, q), 6) for q in (.1, .5, .9, .99)],
        "ratio_mean": r(ratio.mean(), 4),
        "ratio_p10_50_90_99": [r(q_inv(ratio, q), 4) for q in (.1, .5, .9, .99)],
        "ratio_max": r(ratio.max(), 2),
        "ratio_below_half_pct": r((ratio < 0.5).mean() * 100, 2),
        "ratio_above_2_pct": r((ratio > 2).mean() * 100, 2),
        "cube_mean": r(((ph / p) ** 3).mean(), 4),
        "hetero_ratio_mean": r(ratio_h.mean(), 4),
        "hetero_ratio_p10_50_90_99": [r(q_inv(ratio_h, q), 4) for q in (.1, .5, .9, .99)],
    }
    return res, ph, ratio, zero


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    m, ph, ratio, zero = estimate(NO, 0.001, MONTH)
    out["main"] = m
    out["main"]["machine_zero_by_machine_pct"] = [r(x * 100, 2) for x in zero.mean(0)]
    out["main"]["true_formula_note"] = "formula_down(5, 0.001)×525,600"
    checks = []
    for seed, p, T, lab in ((NO * 100 + 1, 0.01, MONTH, "1% の台・1か月"), (NO * 100 + 2, 0.001, 3 * MONTH, "0.1% の台・3か月"),
                            (NO * 100 + 3, 0.001, 12 * MONTH, "0.1% の台・12か月（360日）")):
        c, phc, rc, _ = estimate(seed, p, T)
        c["setting"] = lab
        checks.append((c, rc))
    out["checks"] = [c for c, _ in checks]

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    rows = []
    for lab, c in [("0.1% の台・1か月（主）", m)] + [(c["setting"], c) for c, _ in checks]:
        rows.append({"setting": lab, "seed": c["seed"], "p_pct": c["p_pct"], "record_days": c["record_days"],
                     "zero_machine_pct": c["zero_machine_pct"], "zero_formula_pct": c["zero_formula_pct"],
                     "all5_zero_pct": c["all5_zero_pct"], "ph_mean_pct": c["ph_mean_pct"],
                     "true_min_per_year": c["true_min_per_year"], "ratio_mean": c["ratio_mean"],
                     "ratio_p10": c["ratio_p10_50_90_99"][0], "ratio_p50": c["ratio_p10_50_90_99"][1],
                     "ratio_p90": c["ratio_p10_50_90_99"][2], "ratio_p99": c["ratio_p10_50_90_99"][3],
                     "hetero_ratio_mean": c["hetero_ratio_mean"], "hetero_ratio_p50": c["hetero_ratio_p10_50_90_99"][1]})
    wcsv(RES / "settings.csv", rows)
    wcsv(DATA / "months_estimate.csv", [{"month": i + 1, "p_hat_pct": r(ph[i] * 100, 6), "ratio_to_true": r(ratio[i], 4),
                                         "zero_machines": int(zero[i].sum())} for i in range(len(ph))])

    # 図1：1か月の記録から見込んだ p の散らばり
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bins = np.arange(0, 0.62, 0.02)
    ax.hist(np.minimum(ph * 100, 0.6 - 1e-9), bins=bins, color=BLUE, edgecolor="white")
    ax.axvline(0.1, color=ORANGE, lw=1.5)
    ymax = ax.get_ylim()[1]
    ax.text(0.105, ymax * 0.92, "本当の割合 0.1%", color=ORANGE, fontsize=9)
    ax.text(0.22, ymax * 0.6, f"いちばん左の棒には、5台とも止まりが\n出なかった月（見込み0%）{m['all5_zero_pct']:.2f}% を含む", fontsize=8.5, color=INK)
    ax.set_xlabel("1か月の記録から見込んだ1台の止まっている割合（%）（0.6%以上は右端にまとめた）")
    ax.set_ylabel("月の数（10,000か月）")
    ax.set_title(f"見込んだ割合：平均 {m['ph_mean_pct']:.4f}%、中央値 {m['ph_p10_50_90_99_pct'][1]:.4f}%、90%点 {m['ph_p10_50_90_99_pct'][2]:.4f}%", fontsize=11)
    save(fig, f"a{NO}_p_hat_hist.png", SRC + "。もとの数は data/months_estimate.csv", y=-0.04)

    # 図2：見込んだ割合の倍率と、5台の全体の見込みの倍率（式で決まる関係）
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    xx = np.logspace(-1, np.log10(8), 300)
    ax.plot(xx, f5(xx * 0.001) / f5(0.001), color=BLUE, label="5台の全体の見込みの倍率（式）")
    ax.plot(xx, xx, color=GRAY, ls="--", label="見込んだ割合の倍率そのもの")
    for q, lab in zip((.5, .9, .99), ("中央値", "90%点", "99%点")):
        xq = float(q_inv(ph / 0.001, q))
        yq = float(f5(xq * 0.001) / f5(0.001))
        ax.scatter([xq], [yq], color=ORANGE, zorder=3)
        if lab == "中央値":
            ax.text(xq * 1.08, yq * 0.55, f"{lab}\n割合 {xq:.3f}倍→全体 {yq:.3f}倍", fontsize=8.5)
        else:
            ax.text(xq * 0.9, yq, f"{lab}\n割合 {xq:.3f}倍→全体 {yq:.3f}倍", fontsize=8.5, ha="right", va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("1か月の記録から見込んだ割合÷本当の割合（0.1%）")
    ax.set_ylabel("5台の全体の見込み÷本当の値")
    ax.set_title("割合の見込みの振れは、5台の全体では3乗ほどに広がる")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    save(fig, f"a{NO}_ratio_cube.png", SRC + "。本当の値は formula_down(5, 0.001)×525,600＝1年あたり0.005248分")

    # 図3：置き方ごとの、5台の全体の見込み÷本当の値（10%点〜90%点、中央値、平均）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    allc = [("0.1% の台\n1か月（主）", m)] + [(c["setting"].replace("・", "\n"), c) for c, _ in checks]
    floor = 1e-3
    for i, (lab, c) in enumerate(allc):
        p10, p50, p90, p99 = c["ratio_p10_50_90_99"]
        ax.plot([max(p10, floor), p90], [i, i], color=BLUE, lw=6, solid_capstyle="butt", alpha=0.6)
        ax.plot([p90, p99], [i, i], color=BLUE, lw=1.5)
        ax.scatter([max(p50, floor)], [i], color=INK, zorder=3, s=25)
        ax.scatter([c["ratio_mean"]], [i], color=ORANGE, marker="x", zorder=3, s=40)
        ax.text(1.02, i, f"10%点 {p10:.3f}／中央値 {p50:.3f}\n90%点 {p90:.3f}／平均 {c['ratio_mean']:.3f}", fontsize=8, va="center",
                transform=ax.get_yaxis_transform())
    ax.axvline(1, color=GRAY, ls="--", lw=1)
    ax.set_xscale("log"); ax.set_xlim(floor * 0.7, 300)
    ax.set_yticks(range(len(allc))); ax.set_yticklabels([a for a, _ in allc], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax.set_xticklabels(["0（左端）", "0.01", "0.1", "1", "10", "100"], fontsize=8.5)
    ax.set_xlabel("5台の全体の見込み÷本当の値\n（太線は10%点〜90%点、細線は99%点まで、黒点は中央値、×は平均）")
    ax.set_title("記録が長いほど振れは縮む")
    save(fig, f"a{NO}_ratio_by_setting.png", SRC + "。1% の台は seed 267101、3か月は 267102、12か月は 267103", y=-0.04)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=1))
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
