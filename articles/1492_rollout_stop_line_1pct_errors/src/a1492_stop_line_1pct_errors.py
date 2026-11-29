"""1492 「元の版の1.5倍を超えたら止める」と決めると、1%の段の件数で、同じ率の版を何回止め、2倍悪い版を何回通すか（段階配信）

架空の写真整理のアプリ（利用者20万人）。新しい版を1%（2,000人）に配り、2日たったところで1回だけ判定する。
判定：新しい版の起動1万回あたりの落ちる件数 ＞ 線 × 元の版（残りの利用者の同じ2日）の件数 なら止める。
1人の1日の起動は Poisson、1回ごとに落ちるかどうかは人ごとの確率。人の分を足すと、落ちた件数と落ちなかった起動は
それぞれ Poisson（人ごとの見込みの合計）になるので、人ごとの見込みを引いて合計してから2つの乱数を引く。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, FIG, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1492
SRC = "架空の写真整理のアプリの段階配信（作成者が置いた落ちる率・使う回数からの乱数、seed 1492）"
N_USERS = 200_000
DAYS = 2
DEV_SHARE = np.array([0.30, 0.25, 0.18, 0.12, 0.10, 0.05])
DEV_RATE = np.array([3, 4, 5, 7, 10, 15]) / 10_000
OLD_RATE = float((DEV_SHARE * DEV_RATE).sum())          # 元の版の、起動1回あたりの率（全体の見込み）
LAUNCH_MEAN, LAUNCH_SD = 4.0, 0.8
CUM = np.cumsum(DEV_SHARE)


def new_counts(rng, n, reps, sigma, r):
    """新しい版を配った n 人の、DAYS 日分の落ちた件数と起動の回数（reps 回分）"""
    crash = np.empty(reps, np.int64); launch = np.empty(reps, np.int64)
    step = max(1, 3_000_000 // n)
    for s in range(0, reps, step):
        c = min(step, reps - s)
        d = np.minimum(np.searchsorted(CUM, rng.random((c, n))), 5)
        g = np.exp(sigma * rng.standard_normal((c, n)) - sigma ** 2 / 2)
        lam = np.exp(np.log(LAUNCH_MEAN) + LAUNCH_SD * rng.standard_normal((c, n)) - LAUNCH_SD ** 2 / 2) * DAYS
        q = np.minimum(DEV_RATE[d] * g * r, 1.0)
        s1 = (lam * q).sum(1); s0 = lam.sum(1) - s1
        crash[s:s + c] = rng.poisson(s1)
        launch[s:s + c] = crash[s:s + c] + rng.poisson(s0)
    return crash, launch


def old_counts(rng, n_old, reps):
    """元の版の利用者（揺れなしの見込みのまわりの乱数）"""
    lam = n_old * LAUNCH_MEAN * DAYS
    c = rng.poisson(lam * OLD_RATE, reps)
    return c, c + rng.poisson(lam * (1 - OLD_RATE), reps)


def stop_share(rng, share, sigma, r, reps, lines):
    n = int(N_USERS * share)
    c, l = new_counts(rng, n, reps, sigma, r)
    c0, l0 = old_counts(rng, N_USERS - n, reps)
    ratio = (c / l) / (c0 / l0)
    need = np.floor(lines[-1] * (c0 / l0) * l).astype(int) + 1      # 止まるのに要る件数（いちばん後ろの線）
    return {ln: float((ratio > ln).mean() * 100) for ln in lines}, c, ratio, need


def pois_cdf(k, mu):
    return sum(math.exp(-mu) * mu ** i / math.factorial(i) for i in range(0, k + 1))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    LINES = [1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
    base_sigma, base_share, base_line, REPS = 1.0, 0.01, 1.5, 10_000
    s1, c1, ratio1, _ = stop_share(rng, base_share, base_sigma, 1.0, REPS, LINES)
    s2, c2, ratio2, _ = stop_share(rng, base_share, base_sigma, 2.0, REPS, LINES)
    pd.DataFrame({"run": np.arange(1000), "crashes_same_rate": c1[:1000], "ratio_same_rate": np.round(ratio1[:1000], 4),
                  "crashes_2x": c2[:1000], "ratio_2x": np.round(ratio2[:1000], 4)}).to_csv(DATA / "runs_first1000.csv", index=False)
    line_tab = pd.DataFrame({"line": LINES, "stop_same_rate_pct": [round(s1[x], 2) for x in LINES],
                             "pass_2x_pct": [round(100 - s2[x], 2) for x in LINES]})
    line_tab.to_csv(RES / "line_tradeoff.csv", index=False)
    # 揺れなし（σ=0）の乱数と式
    z1, cz1, _, need1 = stop_share(rng, base_share, 0.0, 1.0, REPS, [base_line])
    z2, cz2, _, _ = stop_share(rng, base_share, 0.0, 2.0, REPS, [base_line])
    mu1 = N_USERS * base_share * LAUNCH_MEAN * DAYS * OLD_RATE
    k_stop = math.floor(base_line * mu1)                       # この件数を超えると止まる（起動の回数を見込みに固定）
    formula = {"expected_crashes_same_rate": round(mu1, 2), "line_count": round(base_line * mu1, 2), "stop_if_more_than": k_stop,
               "stop_same_rate_pct": round((1 - pois_cdf(k_stop, mu1)) * 100, 2),
               "pass_2x_pct": round(pois_cdf(k_stop, 2 * mu1) * 100, 2)}
    # 本当の倍率ごとの止める割合（線1.5）
    curve = []
    for r in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
        s, _, _, _ = stop_share(rng, base_share, base_sigma, r, 4000, [base_line])
        curve.append({"true_ratio": r, "stop_pct": round(s[base_line], 2)})
    curve = pd.DataFrame(curve); curve.to_csv(RES / "stop_by_true_ratio.csv", index=False)
    # 27通り
    rows = []
    for share in [0.01, 0.05, 0.10]:
        for sigma in [0.0, 0.8, 1.5]:
            a, ca, _, _ = stop_share(rng, share, sigma, 1.0, 1000, [1.2, 1.5, 2.0])
            b, _, _, _ = stop_share(rng, share, sigma, 2.0, 1000, [1.2, 1.5, 2.0])
            for ln in [1.2, 1.5, 2.0]:
                rows.append({"stage_share_pct": share * 100, "user_spread": sigma, "line": ln,
                             "mean_crashes_same_rate": round(float(ca.mean()), 1),
                             "stop_same_rate_pct": round(a[ln], 1), "pass_2x_pct": round(100 - b[ln], 1),
                             "both_errors_pct": round(a[ln] + 100 - b[ln], 1)})
    grid = pd.DataFrame(rows); grid.to_csv(RES / "grid.csv", index=False)
    res = {"setup": {"users": N_USERS, "stage_share": base_share, "days": DAYS, "launch_mean_per_day": LAUNCH_MEAN,
                     "device_share": DEV_SHARE.tolist(), "device_old_rate_per10k": [3, 4, 5, 7, 10, 15],
                     "old_rate_per10k": round(OLD_RATE * 10_000, 2), "user_spread": base_sigma, "line": base_line, "reps": REPS},
           "base": {"mean_crashes_same_rate": round(float(c1.mean()), 2), "mean_crashes_2x": round(float(c2.mean()), 2),
                    "share_runs_0_to_4_crashes_same_rate_pct": round(float((c1 <= 4).mean() * 100), 2),
                    "stop_same_rate_pct": round(s1[base_line], 2), "pass_same_rate_pct": round(100 - s1[base_line], 2),
                    "stop_2x_pct": round(s2[base_line], 2), "pass_2x_pct": round(100 - s2[base_line], 2),
                    "ratio_same_rate_p5_p95": [round(float(np.quantile(ratio1, q)), 3) for q in (0.05, 0.95)],
                    "ratio_2x_p5_p95": [round(float(np.quantile(ratio2, q)), 3) for q in (0.05, 0.95)]},
           "no_spread": {"stop_same_rate_pct": round(z1[base_line], 2), "pass_2x_pct": round(100 - z2[base_line], 2),
                         "mean_crashes_same_rate": round(float(cz1.mean()), 2),
                         "need_crashes_share_pct": {str(k): round(float((need1 == k).mean() * 100), 2) for k in range(int(need1.min()), int(need1.max()) + 1)}},
           "formula_no_spread": formula,
           "grid_range": {"stop_same_rate_line15": [float(grid[grid.line == 1.5].stop_same_rate_pct.min()), float(grid[grid.line == 1.5].stop_same_rate_pct.max())],
                          "pass_2x_line15": [float(grid[grid.line == 1.5].pass_2x_pct.min()), float(grid[grid.line == 1.5].pass_2x_pct.max())]}}
    with open(RES / "a1492_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # 図1：線の高さと2つの誤り
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.plot(line_tab.line, line_tab.stop_same_rate_pct, marker="o", color=BLUE, label="同じ率の版を止める（%）")
    ax.plot(line_tab.line, line_tab.pass_2x_pct, marker="o", color=ORANGE, label="2倍悪い版を通す（%）")
    for _, rw in line_tab.iterrows():
        if rw.line == base_line:
            ax.annotate(f"{rw.stop_same_rate_pct:.2f}%", (rw.line, rw.stop_same_rate_pct), xytext=(8, -14), textcoords="offset points", fontsize=9, color=BLUE)
            ax.annotate(f"{rw.pass_2x_pct:.2f}%", (rw.line, rw.pass_2x_pct), xytext=(-30, 22), textcoords="offset points", fontsize=9, color=ORANGE)
    ax.axvline(base_line, color=GRAY, lw=1, ls="--")
    ax.set_ylim(0, 100); ax.set_xlabel("止める線（元の版の何倍を超えたら止めるか）"); ax.set_ylabel("10,000回のうちの割合（%）")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("1%の段（2,000人・2日）では、線を上げ下げしても2つの誤りが引きかわるだけ", fontsize=11)
    save(fig, "a1492_line.png", "出典：" + SRC + "。人ごとの揺れ1.0、各10,000回")

    # 図2：本当の倍率ごとの止める割合
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.bar(curve.true_ratio.astype(str), curve.stop_pct, color=[GRAY] + [ORANGE] * (len(curve) - 1), width=0.6)
    for i, v in enumerate(curve.stop_pct):
        ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 105); ax.set_xlabel("新しい版の本当の倍率（元の版の何倍落ちるか）"); ax.set_ylabel("止めた割合（%）")
    ax.set_title("線1.5倍・1%の段で止まる割合（本当の倍率ごと）", fontsize=11.5)
    save(fig, "a1492_true_ratio.png", "出典：" + SRC + "。人ごとの揺れ1.0、各4,000回")

    # 図3：段の大きさ×揺れ（線1.5）
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    g15 = grid[grid.line == 1.5]
    x = np.arange(3); w = 0.26
    for ax, col, ttl in zip(axes, ["stop_same_rate_pct", "pass_2x_pct"], ["同じ率の版を止めた割合", "2倍悪い版を通した割合"]):
        for j, (sg, c) in enumerate(zip([0.0, 0.8, 1.5], [LIGHT, BLUE, INK])):
            v = g15[g15.user_spread == sg][col].values
            ax.bar(x + (j - 1) * w, v, w, color=c, label=f"人ごとの揺れ {sg}")
            for xx, vv in zip(x + (j - 1) * w, v):
                ax.text(xx, vv + 1, f"{vv:.1f}", ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(["1%の段", "5%の段", "10%の段"])
        ax.set_title(ttl + "（線1.5倍）", fontsize=11)
        ax.set_ylim(0, 20)
    axes[0].set_ylabel("%（各1,000回）")
    axes[0].legend(frameon=False, fontsize=8.5)
    save(fig, "a1492_grid.png", "出典：" + SRC + "。2日で判定、各1,000回")
    print(json.dumps(res, ensure_ascii=False, indent=1), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
