"""1486 新しい版を自分で先に入れる人は、端末も使い方も全体と違うとき、先に入れた人だけで数えた落ちる率は、全員に配ったときの率からどれだけずれるのか？（架空のデータ）

作成者が置いた架空の写真整理のアプリ（利用者20万人）。
・利用者ごとに端末の種類（A〜F の記号だけ。割合22・20・18・16・14・10%）と、1日に開く（起動する）回数の平均を置く。
  開く回数の平均は全体で3回、人ごとの差は右に長い形の決まった分布（形0.8）
・新しい版の、起動1回あたりの落ちる（途中で止まる）確率を端末の種類ごとに置く：起動1万回あたり A 1・B 1.5・C 2・D 3・E 6・F 10件
・よく開く人ほど写真が多く、起動1回あたりの落ちる確率が高いと置く：（その人の開く回数÷全体の中央値）^γ 倍、γ＝0.3
・「先に入れる人」：配り始めの前に自分で新しい版を入れる人。全体の3%になるよう置き、入れやすさ（対数オッズ）に
  端末の種類の点（A＋1、B＋0.6、C＋0.2、D−0.2、E−0.6、F−1）×強さ1.0 と、開く回数（対数を標準化した値）×強さ0.8 を足す
・7日間の起動と落ちた件数を乱数で作り、先に入れた人だけで数えた率（起動1万回あたり）と、全員に配ったときの率を比べる
・直し方：先に入れた人の率を、端末の種類ごとに全員の起動の割合で重み付けし直す（端末でそろえる）。さらに端末×開く回数の5区分でそろえる
くり返し：先に入れる人を選び直して200回。確かめ：端末の傾き（0・1・2）×開く回数の傾き（0・0.8・1.6）×γ（0・0.3・0.6）の27通り（見込みの値）。
seed 1486
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1486
SRC = "架空の写真整理のアプリ（作成者が置いた端末・使い方・落ち方からの乱数、seed 1486）"
POP = 200000
DEV = list("ABCDEF")
DEV_SHARE = np.array([0.22, 0.20, 0.18, 0.16, 0.14, 0.10])
DEV_RATE = np.array([1.0, 1.5, 2.0, 3.0, 6.0, 10.0])     # 起動1万回あたり
DEV_SCORE = np.array([1.0, 0.6, 0.2, -0.2, -0.6, -1.0])
OPT = 0.03
DAYS = 7
REPS = 200
PER = 10000


def r(x, d=2):
    return round(float(x), d) + 0.0


def make_users(rng):
    dev = rng.choice(6, POP, p=DEV_SHARE)
    lam = rng.gamma(0.8, 3 / 0.8, POP)
    lg = np.log(lam)
    z = (lg - lg.mean()) / lg.std()
    band = pd.qcut(lam, 5, labels=False)
    return dev, lam, z, band


def crash_prob(dev, lam, gamma):
    return DEV_RATE[dev] * (lam / np.median(lam)) ** gamma / PER


def opt_prob(dev, z, s_dev, s_use):
    x = s_dev * DEV_SCORE[dev] + s_use * z
    lo, hi = -20.0, 5.0
    for _ in range(80):
        c = (lo + hi) / 2
        if (1 / (1 + np.exp(-(c + x)))).mean() > OPT:
            hi = c
        else:
            lo = c
    return 1 / (1 + np.exp(-(c + x)))


def rates_expected(dev, lam, band, p, w):
    """重み w（先に入れる確率など）での、起動1万回あたりの率の見込み。そのまま・端末でそろえる・端末×開く回数でそろえる"""
    L = lam * DAYS
    raw = (w * L * p).sum() / (w * L).sum() * PER
    full_l_dev = np.array([L[dev == k].sum() for k in range(6)])
    dev_w = full_l_dev / full_l_dev.sum()
    by_dev = np.array([(w * L * p)[dev == k].sum() / (w * L)[dev == k].sum() for k in range(6)]) * PER
    adj_dev = (dev_w * by_dev).sum()
    cell = dev * 5 + band
    cl = np.bincount(cell, weights=L, minlength=30)
    cw = np.bincount(cell, weights=w * L, minlength=30)
    cc = np.bincount(cell, weights=w * L * p, minlength=30)
    adj_cell = (cl / cl.sum() * np.where(cw > 0, cc / np.maximum(cw, 1e-300), 0)).sum() * PER
    return raw, adj_dev, adj_cell, by_dev


def main():
    rng = np.random.default_rng(SEED)
    dev, lam, z, band = make_users(rng)
    p = crash_prob(dev, lam, 0.3)
    q = opt_prob(dev, z, 1.0, 0.8)
    pd.DataFrame({"user": np.arange(1, POP + 1), "device": np.array(DEV)[dev], "launch_mean_per_day": np.round(lam, 4),
                  "crash_per10k": np.round(p * PER, 4), "early_prob": np.round(q, 6)}).to_csv(DATA / "users.csv", index=False)

    # 全員に配ったとき（見込みと1回分の乱数）
    full_exp, _, _, full_by_dev = rates_expected(dev, lam, band, p, np.ones(POP))
    Lf = rng.poisson(lam * DAYS)
    Cf = rng.poisson(Lf * p)
    full_sim = Cf.sum() / Lf.sum() * PER
    early_exp, early_dev_exp, early_cell_exp, early_by_dev = rates_expected(dev, lam, band, p, q)

    # 200回：先に入れる人を選び直す
    L = lam * DAYS
    cell = dev * 5 + band
    full_l_dev = np.array([L[dev == k].sum() for k in range(6)]); dev_w = full_l_dev / full_l_dev.sum()
    cl = np.bincount(cell, weights=L, minlength=30); cell_w = cl / cl.sum()
    reps = []
    for i in range(REPS):
        e = rng.random(POP) < q
        le = rng.poisson(L[e]); ce = rng.poisson(le * p[e])
        raw = ce.sum() / le.sum() * PER
        dl = np.bincount(dev[e], weights=le, minlength=6); dc = np.bincount(dev[e], weights=ce, minlength=6)
        adj_d = (dev_w * dc / dl).sum() * PER
        kl = np.bincount(cell[e], weights=le, minlength=30); kc = np.bincount(cell[e], weights=ce, minlength=30)
        adj_c = (cell_w * np.where(kl > 0, kc / np.maximum(kl, 1), 0)).sum() * PER
        reps.append({"rep": i + 1, "early_users": int(e.sum()), "early_launches": int(le.sum()), "early_crashes": int(ce.sum()),
                     "early_rate_per10k": r(raw, 4), "device_adjusted_per10k": r(adj_d, 4), "device_use_adjusted_per10k": r(adj_c, 4)})
    reps = pd.DataFrame(reps)
    reps.to_csv(DATA / "early_reps.csv", index=False)

    # 端末の内訳と開く回数
    comp = []
    for k in range(6):
        m = dev == k
        comp.append({"device": DEV[k], "crash_per10k_device": DEV_RATE[k], "share_all_users_pct": r(m.mean() * 100, 2),
                     "share_early_users_pct": r(q[m].sum() / q.sum() * 100, 2),
                     "share_all_launches_pct": r(L[m].sum() / L.sum() * 100, 2), "share_early_launches_pct": r((q * L)[m].sum() / (q * L).sum() * 100, 2),
                     "full_rate_per10k": r(full_by_dev[k], 3), "early_rate_per10k": r(early_by_dev[k], 3)})
    comp = pd.DataFrame(comp)
    comp.to_csv(RES / "device_mix.csv", index=False)
    use = {"launch_mean_all": r(lam.mean(), 3), "launch_mean_early": r((q * lam).sum() / q.sum(), 3),
           "launch_median_all": r(np.median(lam), 3)}

    # 確かめ：27通り（見込みの値）
    grid = []
    for sd_ in [0.0, 1.0, 2.0]:
        for su in [0.0, 0.8, 1.6]:
            for g in [0.0, 0.3, 0.6]:
                pp = crash_prob(dev, lam, g)
                qq = opt_prob(dev, z, sd_, su)
                fe, _, _, _ = rates_expected(dev, lam, band, pp, np.ones(POP))
                ee, ed, ec, _ = rates_expected(dev, lam, band, pp, qq)
                grid.append({"device_tilt": sd_, "use_tilt": su, "heavy_use_crash_power": g, "full_rate_per10k": r(fe, 4), "early_rate_per10k": r(ee, 4),
                             "early_over_full": r(ee / fe, 4), "device_adjusted_over_full": r(ed / fe, 4), "device_use_adjusted_over_full": r(ec / fe, 4),
                             "early_launch_mean": r((qq * lam).sum() / qq.sum(), 3)})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "grid.csv", index=False)

    # しくみを1つずつ（見込みの値）
    parts = []
    for name, sd_, su, g in [("端末の傾きだけ", 1.0, 0.0, 0.3), ("開く回数の傾きだけ", 0.0, 0.8, 0.3), ("両方（基本）", 1.0, 0.8, 0.3),
                             ("両方・よく開く人の落ちやすさなし（γ＝0）", 1.0, 0.8, 0.0)]:
        pp = crash_prob(dev, lam, g); qq = opt_prob(dev, z, sd_, su)
        fe, _, _, _ = rates_expected(dev, lam, band, pp, np.ones(POP))
        ee, ed, ec, _ = rates_expected(dev, lam, band, pp, qq)
        parts.append({"case": name, "device_tilt": sd_, "use_tilt": su, "heavy_use_crash_power": g, "full_rate_per10k": r(fe, 3), "early_rate_per10k": r(ee, 3),
                      "early_over_full": r(ee / fe, 4), "device_adjusted_over_full": r(ed / fe, 4), "device_use_adjusted_over_full": r(ec / fe, 4)})
    parts = pd.DataFrame(parts)
    parts.to_csv(RES / "parts.csv", index=False)

    def q5(x):
        return [r(np.percentile(x, 5), 3), r(np.percentile(x, 95), 3)]

    out = {"setup": {"users": POP, "early_share_pct": OPT * 100, "days": DAYS, "reps": REPS, "device_tilt": 1.0, "use_tilt": 0.8, "heavy_use_crash_power": 0.3},
           "full": {"expected_per10k": r(full_exp, 3), "simulated_once_per10k": r(full_sim, 3), "launches": int(Lf.sum()), "crashes": int(Cf.sum())},
           "early_expected": {"rate_per10k": r(early_exp, 3), "over_full": r(early_exp / full_exp, 4), "diff_per10k": r(early_exp - full_exp, 3),
                              "device_adjusted_per10k": r(early_dev_exp, 3), "device_adjusted_over_full": r(early_dev_exp / full_exp, 4),
                              "device_use_adjusted_per10k": r(early_cell_exp, 3), "device_use_adjusted_over_full": r(early_cell_exp / full_exp, 4)},
           "early_reps": {"users_mean": r(reps.early_users.mean(), 1), "launches_mean": r(reps.early_launches.mean(), 0), "crashes_mean": r(reps.early_crashes.mean(), 1),
                          "rate_mean_per10k": r(reps.early_rate_per10k.mean(), 3), "rate_p5_p95": q5(reps.early_rate_per10k),
                          "device_adjusted_mean": r(reps.device_adjusted_per10k.mean(), 3), "device_adjusted_p5_p95": q5(reps.device_adjusted_per10k),
                          "device_use_adjusted_mean": r(reps.device_use_adjusted_per10k.mean(), 3), "device_use_adjusted_p5_p95": q5(reps.device_use_adjusted_per10k),
                          "share_reps_below_full_pct": r((reps.early_rate_per10k < full_exp).mean() * 100, 2)},
           "use": use,
           "device_ab_share_launches_pct": {"all": r(comp.share_all_launches_pct[:2].sum(), 2), "early": r(comp.share_early_launches_pct[:2].sum(), 2)},
           "p5_p95_width": {"raw": r(np.percentile(reps.early_rate_per10k, 95) - np.percentile(reps.early_rate_per10k, 5), 3),
                            "device_adjusted": r(np.percentile(reps.device_adjusted_per10k, 95) - np.percentile(reps.device_adjusted_per10k, 5), 3),
                            "ratio_device_adjusted_to_raw": r((np.percentile(reps.device_adjusted_per10k, 95) - np.percentile(reps.device_adjusted_per10k, 5)) /
                                                              (np.percentile(reps.early_rate_per10k, 95) - np.percentile(reps.early_rate_per10k, 5)), 3)},
           "grid_range": {k: [r(grid[k].min(), 4), r(grid[k].max(), 4)] for k in ["early_over_full", "device_adjusted_over_full", "device_use_adjusted_over_full"]},
           "grid_counts": {"early_below_full": int((grid.early_over_full < 1 - 1e-9).sum()), "early_above_full": int((grid.early_over_full > 1 + 1e-9).sum()),
                           "device_adjusted_within_5pct": int(((grid.device_adjusted_over_full - 1).abs() <= 0.05).sum()),
                           "device_use_adjusted_within_5pct": int(((grid.device_use_adjusted_over_full - 1).abs() <= 0.05).sum()),
                           "use_and_power_cases": int(((grid.use_tilt > 0) & (grid.heavy_use_crash_power > 0)).sum()),
                           "use_and_power_device_adjusted_above_1": int(((grid.use_tilt > 0) & (grid.heavy_use_crash_power > 0) & (grid.device_adjusted_over_full > 1)).sum())},
           "use_and_power_device_use_adjusted_range": [r(grid[(grid.use_tilt > 0) & (grid.heavy_use_crash_power > 0)].device_use_adjusted_over_full.min(), 4),
                                                       r(grid[(grid.use_tilt > 0) & (grid.heavy_use_crash_power > 0)].device_use_adjusted_over_full.max(), 4)]}
    with open(RES / "a1486_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：端末の内訳（起動の割合）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(6)
    ax.bar(x - 0.19, comp.share_all_launches_pct, width=0.38, color=GRAY, label="全員の起動")
    ax.bar(x + 0.19, comp.share_early_launches_pct, width=0.38, color=BLUE, label="先に入れた人の起動")
    for xi, a, b_ in zip(x, comp.share_all_launches_pct, comp.share_early_launches_pct):
        ax.text(xi - 0.19, a + 0.6, f"{a:.2f}", ha="center", fontsize=7.5); ax.text(xi + 0.19, b_ + 0.6, f"{b_:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{d}\n{v:g}件" for d, v in zip(DEV, DEV_RATE)], fontsize=9.5)
    ax.set_xlabel("端末の種類（下の数字は置いた起動1万回あたりの落ちる件数）", fontsize=9.5)
    ax.set_ylabel("起動の割合（%）"); ax.set_ylim(0, comp.share_early_launches_pct.max() * 1.2); ax.legend(frameon=False, fontsize=9)
    ax.set_title("先に入れた人の起動は、落ちにくく置いた端末 A・B に寄る（見込みの値）", fontsize=11.5)
    save(fig, "a1486_device_mix.png", "出典：" + SRC + "。下の数字はよく開く人の分を掛ける前の値", y=-0.06)

    # 図2：率の比べ（200回）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labs = ["先に入れた人\nそのまま", "端末で\nそろえる", "端末×開く回数で\nそろえる"]
    vals = [reps.early_rate_per10k, reps.device_adjusted_per10k, reps.device_use_adjusted_per10k]
    means = [v.mean() for v in vals]
    ax.bar(range(3), means, color=[BLUE, ORANGE, GREEN], width=0.55)
    for i, v in enumerate(vals):
        lo, hi = np.percentile(v, 5), np.percentile(v, 95)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
        ax.text(i - 0.26, means[i] + 0.08, f"{means[i]:.3f}", fontsize=9.5, ha="center")
    ax.axhline(full_exp, color=INK, ls="--", lw=0.9); ax.text(-0.42, full_exp + 0.1, f"全員に配ったとき {full_exp:.3f}", ha="left", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_ylim(0, max(np.percentile(v, 95) for v in vals) * 1.15)
    ax.set_ylabel("起動1万回あたりの落ちる件数")
    ax.set_title("先に入れた人だけの率は低く出て、端末だけでそろえると高く出る", fontsize=11.5)
    save(fig, "a1486_rates.png", "出典：" + SRC + "。棒は200回の平均、縦線は5〜95%")

    # 図3：27通りの比
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    gx = np.arange(len(grid))
    ax.axhline(1, color=INK, lw=0.8)
    ax.plot(gx, grid.early_over_full, "o", color=BLUE, ms=5, label="そのまま")
    ax.plot(gx, grid.device_adjusted_over_full, "s", color=ORANGE, ms=4.5, label="端末でそろえる")
    ax.plot(gx, grid.device_use_adjusted_over_full, "^", color=GREEN, ms=4.5, label="端末×開く回数でそろえる")
    ax.set_xticks(gx); ax.set_xticklabels([f"{a:g}/{b:g}/{c:g}" for a, b, c in zip(grid.device_tilt, grid.use_tilt, grid.heavy_use_crash_power)], rotation=90, fontsize=7)
    ax.set_xlabel("端末の傾き／開く回数の傾き／よく開く人の落ちやすさγ"); ax.set_ylabel("全員に配ったときとの比（倍）")
    ax.set_ylim(0, max(grid.early_over_full.max(), 1) * 1.15); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("置き方27通り：ずれの向きは傾きの組で入れかわる（見込みの値）", fontsize=11.5)
    save(fig, "a1486_grid.png", "出典：" + SRC + "。比は乱数ではなく見込みの値", y=-0.16)


if __name__ == "__main__":
    main()
