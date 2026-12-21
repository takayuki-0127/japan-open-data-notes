"""2595 試しの5個を0.5mm刻みの物差しで測るのと0.1mm刻みで測るのとで、縮む割合の見込みはどれだけ振れ、本番の許容差に入る割合は何ポイント違うのか？（縮みの見込み）

試しの5個を default_rng(2595) で1,000回作り（1回ごとに 厚さ5個 → zd 5個 → zx 5個 の順、2593 と同じ引き方）、
共通の場の型118.2033mm で作った仕上がりを物差しの刻みで読む（四捨五入：floor(長さ÷刻み＋0.5)×刻み）。
Ŝ＝1−読みの平均÷型、型＝狙い÷(1−Ŝ) を決め、本番（企画150の共通の場、場の種2589、縦）の入る割合を数える。
同じ試しの物を刻みなし・0.1・0.5・1mm で読む（組にして比べる）。
確かめ：狙い50mm（同じ試しの物を型50÷0.846 で作ったとして読む）、試しの数10個（default_rng(2595) から引き直す）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, sd_of, mold_div, pass_rate, field_check, q_inv, FIELD_EXPECTED,
                    T_RANGE, D_MEAN, F_MEAN, S_TOTAL, MOLD, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2595
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（乱数 seed 2589）、試しの物は seed {NO}"
REPS = 1000
STEPS = (0.0, 0.1, 0.5, 1.0)


def draw_trials(seed, n, reps=REPS):
    """1回ごとに 厚さ n → zd n → zx n の順に引き、試しの1個の (1−d)(1−fx) を返す（reps×n）"""
    rng = np.random.default_rng(seed)
    unit = np.empty((reps, n))
    for k in range(reps):
        t = rng.uniform(*T_RANGE, n)
        zd = rng.standard_normal(n)
        zx = rng.standard_normal(n)
        s = sd_of(t)
        unit[k] = (1 - (D_MEAN + s * zd)) * (1 - (F_MEAN + s * zx))
    return unit


def read(L, step):
    return L if step == 0 else np.floor(L / step + 0.5) * step


def pass_for_est(est, unit_field, target):
    lim = target * TOL + 1e-12
    return np.array([np.mean(np.abs(mold_div(target, e) * unit_field - target) <= lim) for e in est])


def run(trial_unit, target, unit_field):
    mold = mold_div(target, S_TOTAL)
    L = mold * trial_unit
    res, est_all, ps_all = [], {}, {}
    for st in STEPS:
        r = read(L, st)
        est = 1 - r.mean(axis=1) / mold
        ps = pass_for_est(est, unit_field, target)
        err = (r - L).ravel()
        est_all[st], ps_all[st] = est, ps
        res.append({"target": target, "n": trial_unit.shape[1], "step_mm": st, "mold": mold,
                    "S_hat_mean_pct": 100 * float(est.mean()), "S_hat_sd_pt": 100 * float(est.std()),
                    "read_err_sd_mm": float(err.std()), "read_err_maxabs_mm": float(np.abs(err).max()),
                    "pass_mean": float(ps.mean()), "pass_q10": float(q_inv(ps, 0.1)), "pass_min": float(ps.min())})
    return res, est_all, ps_all


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    d, fx, _ = shrink(P)
    unit_field = (1 - d) * (1 - fx)

    tu5 = draw_trials(NO, 5)
    r100, est100, ps100 = run(tu5, 100.0, unit_field)
    r50, est50, ps50 = run(tu5, 50.0, unit_field)
    tu10 = draw_trials(NO, 10)
    r100_10, est100_10, ps100_10 = run(tu10, 100.0, unit_field)

    b = {r["step_mm"]: r for r in r100}
    trial_len = MOLD * tu5
    diff_pair = ps100[0.1] - ps100[0.5]
    out["main"] = {
        "mold": MOLD, "trial_len_sd_mm": float(trial_len.std()), "trial_len_mean_mm": float(trial_len.mean()),
        "S_hat_sd_pt": {str(k): b[k]["S_hat_sd_pt"] for k in STEPS},
        "pass_mean": {str(k): b[k]["pass_mean"] for k in STEPS},
        "read_err_sd_mm": {str(k): b[k]["read_err_sd_mm"] for k in STEPS},
        "gap_pass_mean_01_minus_05_pt": 100 * float(diff_pair.mean()),
        "pair_share_05_worse": float(np.mean(diff_pair > 0)), "pair_share_05_better": float(np.mean(diff_pair < 0)),
        "pair_share_same": float(np.mean(diff_pair == 0)),
        "pair_diff_pt_q10": 100 * float(q_inv(diff_pair, 0.1)), "pair_diff_pt_q90": 100 * float(q_inv(diff_pair, 0.9)),
        "gap_pass_mean_none_minus_1mm_pt": 100 * float((ps100[0.0] - ps100[1.0]).mean()),
        "ratio_spread_trial_over_read05": float(trial_len.std() / b[0.5]["read_err_sd_mm"]),
    }
    b50 = {r["step_mm"]: r for r in r50}
    out["target50"] = {"trial_len_sd_mm": float((mold_div(50.0, S_TOTAL) * tu5).std()),
                       "gap_pass_mean_01_minus_05_pt": 100 * float((ps50[0.1] - ps50[0.5]).mean()),
                       "gap_pass_mean_none_minus_1mm_pt": 100 * float((ps50[0.0] - ps50[1.0]).mean()),
                       "S_hat_sd_pt": {str(k): b50[k]["S_hat_sd_pt"] for k in STEPS},
                       "pass_mean": {str(k): b50[k]["pass_mean"] for k in STEPS}}
    b10 = {r["step_mm"]: r for r in r100_10}
    out["n10"] = {"gap_pass_mean_01_minus_05_pt": 100 * float((ps100_10[0.1] - ps100_10[0.5]).mean()),
                  "S_hat_sd_pt": {str(k): b10[k]["S_hat_sd_pt"] for k in STEPS},
                  "pass_mean": {str(k): b10[k]["pass_mean"] for k in STEPS}}
    out["pass_known"] = pass_rate(MOLD * unit_field)
    rows = r100 + r50 + r100_10
    out["by_case"] = rows

    with open(RES / "by_step.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(DATA / "trials_n5_target100.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rep"] + [f"S_hat_step{s}" for s in STEPS] + [f"pass_step{s}" for s in STEPS])
        for k in range(REPS):
            w.writerow([k + 1] + [f"{est100[s][k]:.8f}" for s in STEPS] + [f"{ps100[s][k]:.4f}" for s in STEPS])

    labels = ["刻みなし", "0.1mm", "0.5mm", "1mm"]
    x = np.arange(len(STEPS))
    # 図1：Ŝ の振れ（標準偏差）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    wdt = 0.38
    v100 = [b[s]["S_hat_sd_pt"] for s in STEPS]; v50 = [b50[s]["S_hat_sd_pt"] for s in STEPS]
    ax.bar(x - wdt / 2, v100, wdt, color=BLUE, label="狙い100mm")
    ax.bar(x + wdt / 2, v50, wdt, color=ORANGE, label="狙い50mm（確かめ）")
    for xi, a, c in zip(x, v100, v50):
        ax.text(xi - wdt / 2, a + 0.005, f"{a:.4f}", ha="center", fontsize=8.5)
        ax.text(xi + wdt / 2, c + 0.005, f"{c:.4f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, max(v50 + v100) * 1.18)
    ax.set_xlabel("物差しの刻み（試し5個、1,000回）")
    ax.set_ylabel("見込んだ縮み Ŝ の標準偏差（ポイント）")
    ax.set_title("刻みが粗いほど、見込んだ縮みの振れは少し大きくなる")
    ax.legend(loc="upper left", frameon=False)
    save(fig, f"a{NO}_S_hat_sd_by_step.png", SRC)

    # 図2：入る割合の平均
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    p100 = [100 * b[s]["pass_mean"] for s in STEPS]; p50 = [100 * b50[s]["pass_mean"] for s in STEPS]
    ax.bar(x - wdt / 2, p100, wdt, color=BLUE, label="狙い100mm")
    ax.bar(x + wdt / 2, p50, wdt, color=ORANGE, label="狙い50mm（確かめ）")
    for xi, a, c in zip(x, p100, p50):
        ax.text(xi - wdt / 2, a + 1, f"{a:.2f}", ha="center", fontsize=8.5)
        ax.text(xi + wdt / 2, c + 1, f"{c:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_xlabel("物差しの刻み（試し5個、1,000回）")
    ax.set_ylabel("本番が許容差±1%に入る割合の平均（%）")
    ax.set_title("入る割合の平均：100mm では刻みの差は小さい")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    save(fig, f"a{NO}_pass_by_step.png", SRC)

    # 図3：試しの長さの振れと読みの誤り（狙い100mm、試し5,000個分）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    dev = (trial_len - trial_len.mean()).ravel()
    err05 = (read(trial_len, 0.5) - trial_len).ravel()
    bins = np.round(np.arange(-3.0, 3.001, 0.05), 2)
    ax.hist(dev, bins=bins, color=BLUE, alpha=0.7, label=f"試しの物の長さの振れ（標準偏差 {trial_len.std():.3f}mm）")
    ax.hist(err05, bins=bins, color=ORANGE, alpha=0.7, label=f"0.5mm 刻みの読みの誤り（標準偏差 {b[0.5]['read_err_sd_mm']:.3f}mm）")
    ax.set_xlabel("mm（試し5個×1,000回＝5,000個）")
    ax.set_ylabel("個数")
    ax.set_title("読みの誤りは±0.25mm に収まり、物の振れより狭い")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    save(fig, f"a{NO}_spread_vs_read_error.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
