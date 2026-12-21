"""2593 縮む割合を試しの5個の平均で決めるのと30個で決めるのとで、本番10,000個が許容差に入る割合は何ポイント違うのか？（縮みの見込み）

企画150の共通の場（場の種2589）の10,000個を本番とする。試しの物を default_rng(2593) で1,000回作り
（1回ごとに 厚さ n個 → zd n個 → zx n個 の順）、試しの1個の合わせた縮み＝1−(1−d)(1−fx) の平均 Ŝ で
型＝100÷(1−Ŝ) を決め、本番10,000個（縦）が許容差±1%に入る割合を数える。試しの数 n ごとに default_rng(2593) から引き直す。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, sd_of, finish, mold_div, pass_rate, field_check, q_inv, round_half_up,
                    FIELD_EXPECTED, T_RANGE, D_MEAN, F_MEAN, S_TOTAL, MOLD, TARGET, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2593
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（乱数 seed 2589）、試しの物は seed {NO}"
REPS = 1000
NS = (5, 10, 15, 20, 30)


def trials(seed, n, reps=REPS):
    """試しの n 個を reps 回作り、1回ごとの合わせた縮みの平均 Ŝ を返す（scene_check.py の trials() と同じ引き方）"""
    rng = np.random.default_rng(seed)
    est = np.empty(reps)
    for k in range(reps):
        t = rng.uniform(*T_RANGE, n)
        zd = rng.standard_normal(n)
        zx = rng.standard_normal(n)
        s = sd_of(t)
        d = D_MEAN + s * zd
        fx = F_MEAN + s * zx
        est[k] = np.mean(1 - (1 - d) * (1 - fx))
    return est


def pass_for_est(est, unit, target=TARGET):
    """Ŝ ごとに型＝target÷(1−Ŝ) を作り、本番（unit＝(1−d)(1−fx)）の入る割合を返す"""
    lim = target * TOL + 1e-12
    return np.array([np.mean(np.abs(mold_div(target, e) * unit - target) <= lim) for e in est])


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std()), "min": float(x.min()), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    d, fx, _ = shrink(P)
    unit = (1 - d) * (1 - fx)
    s_true = float(np.mean(1 - unit))           # 本番10,000個の合わせた縮みの平均
    known = pass_rate(finish(MOLD, d, fx))       # 本当の平均（式の15.4%）で決めた型
    known_field = pass_rate(mold_div(TARGET, s_true) * unit)

    est, ps = {}, {}
    rows = []
    for n in NS:
        est[n] = trials(NO, n)
        ps[n] = pass_for_est(est[n], unit)
        e, p = est[n], ps[n]
        rows.append({"n": n, "S_hat_mean_pct": 100 * e.mean(), "S_hat_sd_pt": 100 * e.std(),
                     "mold_mean": float(np.mean(mold_div(TARGET, e))), "mold_sd": float(np.std(mold_div(TARGET, e))),
                     "pass_mean": p.mean(), "pass_q10": float(q_inv(p, 0.1)), "pass_q50": float(q_inv(p, 0.5)),
                     "pass_min": p.min(), "pass_max": p.max(),
                     "share_below_75": float(np.mean(p < 0.75)), "share_below_70": float(np.mean(p < 0.70))})
    by_n = {r["n"]: r for r in rows}
    main_ = {
        "s_formula": S_TOTAL, "s_true_field": s_true, "mold_formula": MOLD,
        "pass_known_formula_mold": known, "pass_known_field_mean_mold": known_field,
        "n5": {"S_hat": summ(est[5]), "pass": summ(ps[5])},
        "n30": {"S_hat": summ(est[30]), "pass": summ(ps[30])},
        "gap_pass_mean_30_minus_5_pt": 100 * (ps[30].mean() - ps[5].mean()),
        "loss_vs_known_pt": {n: 100 * (known - ps[n].mean()) for n in NS},
    }
    out["main"] = main_
    out["by_n"] = rows

    # 確かめ：場を作り直す（make_field(seed=259301〜259305)）。試しの Ŝ は同じものを当てる
    rob = []
    grid = np.linspace(0.140, 0.168, 141)        # 入る割合が最も高い Ŝ を探す並び（図3と同じ）
    for k in range(1, 6):
        Q = make_field(seed=NO * 100 + k)
        dq, fq, _ = shrink(Q)
        uq = (1 - dq) * (1 - fq)
        p5, p30 = pass_for_est(est[5], uq), pass_for_est(est[30], uq)
        rob.append({"field_seed": NO * 100 + k, "pass_known": pass_rate(finish(MOLD, dq, fq)),
                    "pass_mean_n5": p5.mean(), "pass_mean_n30": p30.mean(), "gap_pt": 100 * (p30.mean() - p5.mean()),
                    "pass_q10_n5": float(q_inv(p5, 0.1)), "pass_q10_n30": float(q_inv(p30, 0.1)),
                    "S_at_peak_pct": float(100 * grid[int(np.argmax(cq := pass_for_est(grid, uq)))]),
                    "pass_peak": float(cq.max())})
    out["robust_fields"] = rob

    # 入る割合を Ŝ の関数として（図3）
    curve = pass_for_est(grid, unit)
    out["curve_peak"] = {"S_at_peak": float(grid[int(np.argmax(curve))]), "pass_peak": float(curve.max())}

    # 書き出し
    with open(RES / f"a{NO}_by_n.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(RES / "robust_fields.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob[0].keys())); w.writeheader(); w.writerows(rob)
    with open(DATA / "trials_n5_n30.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["rep", "S_hat_n5", "pass_n5", "S_hat_n30", "pass_n30"])
        for k in range(REPS):
            w.writerow([k + 1, f"{est[5][k]:.8f}", f"{ps[5][k]:.4f}", f"{est[30][k]:.8f}", f"{ps[30][k]:.4f}"])
    with open(DATA / "pass_by_S_hat.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["S_hat", "mold", "pass"])
        for g, c in zip(grid, curve):
            w.writerow([f"{g:.5f}", f"{mold_div(TARGET, g):.4f}", f"{c:.4f}"])

    # 図1：1,000回の入る割合の分布（5個と30個）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bins = np.arange(0.20, 0.84, 0.01)
    ax.hist(100 * ps[5], bins=100 * bins, color=ORANGE, alpha=0.65, label="試し5個")
    ax.hist(100 * ps[30], bins=100 * bins, color=BLUE, alpha=0.65, label="試し30個")
    ax.axvline(100 * known, color=INK, lw=1.2, ls="--")
    ax.text(100 * known - 2.5, ax.get_ylim()[1] * 0.92, f"本当の平均で決めた型 {100 * known:.2f}%（破線）→", ha="right", fontsize=9, color=INK)
    for n, c in ((5, ORANGE), (30, BLUE)):
        ax.axvline(100 * ps[n].mean(), color=c, lw=1.5)
    ax.set_xlabel("本番10,000個が許容差±1%に入る割合（%）")
    ax.set_ylabel("回数（1,000回のうち）")
    ax.set_title("試しの数で決めた型：本番の入る割合（縦の線は1,000回の平均）")
    ax.legend(loc="upper left", frameon=False)
    save(fig, f"a{NO}_pass_hist_5_30.png", SRC)

    # 図2：試しの数ごとの入る割合（平均・10%点・いちばん悪い回）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.array(NS)
    ax.plot(x, [100 * by_n[n]["pass_mean"] for n in NS], "o-", color=BLUE, label="1,000回の平均")
    ax.plot(x, [100 * by_n[n]["pass_q10"] for n in NS], "s--", color=ORANGE, label="10%点")
    ax.plot(x, [100 * by_n[n]["pass_min"] for n in NS], "^:", color=GRAY, label="いちばん悪い回")
    ax.axhline(100 * known, color=INK, lw=1, ls="--")
    ax.text(30, 100 * known + 1.2, "本当の平均で決めた型", ha="right", fontsize=9, color=INK)
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xlabel("試しの数（個）")
    ax.set_ylabel("本番が許容差に入る割合（%）")
    ax.set_title("試しの数を増やすと、悪い回が減る")
    ax.legend(loc="lower right", frameon=False)
    save(fig, f"a{NO}_pass_by_n.png", SRC)

    # 図3：Ŝ と入る割合の関係、5個・30個の Ŝ の10%点〜90%点
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(100 * grid, 100 * curve, color=INK, lw=1.6, label="Ŝ で型を決めたときの入る割合")
    for n, c, yy in ((5, ORANGE, 8), (30, BLUE, 16)):
        lo, hi = q_inv(est[n], 0.1), q_inv(est[n], 0.9)
        ax.plot([100 * lo, 100 * hi], [yy, yy], color=c, lw=6, solid_capstyle="butt", label=f"試し{n}個の Ŝ（10%点〜90%点）")
    ax.axvline(100 * S_TOTAL, color=GRAY, lw=1, ls="--")
    ax.text(100 * S_TOTAL + 0.05, 92, "15.4%（式）", fontsize=9, color=GRAY)
    ax.set_ylim(0, 100)
    ax.set_xlabel("試しで見込んだ合わせた縮み Ŝ（%）")
    ax.set_ylabel("本番が許容差に入る割合（%）")
    ax.set_title("見込みが15.4%から離れるほど、入る割合が落ちる")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_pass_vs_S_hat.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
