"""1687 油や湿りで1個あたりの重さが増えた品を、乾いた見本で数えると、5,000個は何個多く出るか（重さで数える個数）

企画74の共通の場（種1677）：架空の部品Aのロット20個（平均2.00g・ロットの標準偏差0.02g）、1個の個体差0.06g。
1回ごとに（場面の乱数 seed 1687）、ロット → 5,000個の乾いた重さ → 同じロットの乾いた品から新しく見本 m 個
→ 数える品（湿った品）の中から見本 m 個の位置（確かめ：湿った品から見本を取る）の順に引く。
数える品だけ、1個ずつ重さ×(1＋f)。f＝0.5%・1%・2%（既定1%）、図には0〜3%を0.25%刻みで並べる。
全体は1g、見本は0.01gで読む。10,000回。確かめに見本50個・100個。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    read, count_from, metrics, SD_A, N_DEFAULT, M_DEFAULT, U_TOTAL, U_SAMPLE)

SEED = 1687
REPS = 10_000
F_MAIN = [0.0, 0.005, 0.01, 0.02]
F_GRID = [round(0.0025 * i, 4) for i in range(13)]   # 0〜3%
SRC = "出典：架空の部品の重さ（作成者が置いた値。共通の場は乱数 seed 1677、くり返しは seed 1687 で10,000回）"


def r4(x):
    return float(round(float(x), 4))


def mt4(dev):
    return {k: (r4(v) if isinstance(v, float) else v) for k, v in metrics(dev, N_DEFAULT).items()}


def simulate(lots, fs, m=M_DEFAULT, n=N_DEFAULT, keep_f=None):
    rng = np.random.default_rng(SEED)
    dry = {f: np.empty(REPS, np.int64) for f in fs}
    wet = {f: np.empty(REPS, np.int64) for f in fs}
    rows = []
    for i in range(REPS):
        k = int(rng.integers(0, 20))
        w = rng.normal(lots[k], SD_A, n)          # 乾いた重さ
        ds = rng.normal(lots[k], SD_A, m)         # 同じロットの乾いた品から新しく見本
        idx = rng.choice(n, m, replace=False)     # 確かめ：湿った品から取る見本の位置
        s_dry = float(read(ds.sum(), U_SAMPLE))
        for f in fs:
            ww = w * (1 + f)
            tot = float(read(ww.sum(), U_TOTAL))
            s_wet = float(read(ww[idx].sum(), U_SAMPLE))
            c = int(count_from(tot, s_dry / m))
            cw = int(count_from(tot, s_wet / m))
            dry[f][i] = c - n
            wet[f][i] = cw - n
            if keep_f is not None and f == keep_f:
                rows.append({"rep": i + 1, "lot": k + 1, "f": f, "total_read_g": tot,
                             "dry_sample_read_g": round(s_dry, 2), "wet_sample_read_g": round(s_wet, 2),
                             "count_dry_sample": c, "count_wet_sample": cw, "dev_dry_sample": c - n,
                             "dev_wet_sample": cw - n})
    return dry, wet, rows


def main():
    t0 = time.time()
    field = make_field()
    got, ok = check_field(field)
    lots = field["lots_a"]
    pd.DataFrame({"lot": np.arange(1, 21), "mean_g": np.round(lots, 6)}).to_csv(DATA / "field_lots_a.csv", index=False)

    dry, wet, rows = simulate(lots, F_GRID, keep_f=0.01)
    pd.DataFrame(rows).to_csv(DATA / "runs_f1pct.csv", index=False)

    grid = []
    for f in F_GRID:
        md, mw = mt4(dry[f]), mt4(wet[f])
        grid.append({"f_pct": r4(100 * f), "formula_dev": r4(N_DEFAULT * f),
                     **{f"dry_{k}": v for k, v in md.items() if k != "reps"},
                     **{f"wet_{k}": v for k, v in mw.items() if k != "reps"},
                     "dry_share_over_plus50": r4((dry[f] > 50).mean()),
                     "dry_share_under_minus50": r4((dry[f] < -50).mean())})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "by_f.csv", index=False)

    main = {}
    for f in F_MAIN:
        row = g[g.f_pct == r4(100 * f)].iloc[0].to_dict()
        main[f"f{r4(100 * f)}pct"] = {k: (r4(v) if isinstance(v, float) else v) for k, v in row.items()}
    d0 = main["f0.0pct"]
    shift = {key: {"mean_shift": r4(v["dry_mean"] - d0["dry_mean"]), "formula": v["formula_dev"],
                   "sd_ratio": r4(v["dry_sd"] / d0["dry_sd"]),
                   "over1pct_point_diff": r4(100 * (v["dry_share_over_1pct"] - d0["dry_share_over_1pct"]))}
             for key, v in main.items()}
    # 偏りが見本の誤差（ずれの標準偏差）と同じ大きさになる f（式からの目安）
    f_equal_sd_pct = r4(100 * d0["dry_sd"] / N_DEFAULT)

    # 確かめ：見本の個数
    robust = []
    for m in [10, 50, 100]:
        if m == 10:
            dd, ww = dry, wet
        else:
            dd, ww, _ = simulate(lots, F_MAIN, m=m)
        for f in F_MAIN:
            robust.append({"sample_m": m, "f_pct": r4(100 * f), "sample_from": "dry_new", **mt4(dd[f])})
            robust.append({"sample_m": m, "f_pct": r4(100 * f), "sample_from": "wet_counted", **mt4(ww[f])})
    rob = pd.DataFrame(robust)
    rob.to_csv(RES / "robustness.csv", index=False)

    res = {"field_check": got, "field_check_ok": ok, "seed_field": 1677, "seed_scene": SEED, "reps": REPS,
           "n": N_DEFAULT, "m": M_DEFAULT, "main": main, "shift_vs_f0": shift,
           "f_where_bias_equals_sd0_pct": f_equal_sd_pct}
    (RES / "a1687_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：f＝0・1%・2% のずれの分布
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(-200, 301, 10)
    for f, c, lab in [(0.0, GRAY, "湿りなし"), (0.01, BLUE, "1個あたり+1%"), (0.02, ORANGE, "1個あたり+2%")]:
        ax.hist(dry[f], bins=bins, histtype="step", lw=2, color=c,
                label=f"{lab}（ずれの平均 {main[f'f{r4(100 * f)}pct']['dry_mean']:+.1f}個）")
    ax.axvline(50, color=GRAY, ls="--", lw=1); ax.axvline(-50, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("出した個数−本当の個数（個、乾いた見本10個で5,000個を数えた10,000回）"); ax.set_ylabel("回数")
    ax.set_title("湿った品を乾いた見本で数えると、山がそのまま右へ動いた")
    ax.set_ylim(0, 1100)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1687_hist.png", SRC)

    # 図2：f ごとの平均のずれと50個を超えた回
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ax = axes[0]
    ax.plot(g.f_pct, g.formula_dev, color=GRAY, ls="--", lw=1.5, label="式どおり（5,000×増えた割合）")
    ax.plot(g.f_pct, g.dry_mean, "o-", color=BLUE, ms=4, label="乾いた見本（シミュレーション）")
    ax.plot(g.f_pct, g.wet_mean, "s-", color=GREEN, ms=4, label="数える品から見本を取る")
    ax.set_xlabel("1個あたりの重さの増え（%）"); ax.set_ylabel("ずれの平均（個）"); ax.set_ylim(-10, 160)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_title("ずれの平均", fontsize=11); ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.plot(g.f_pct, 100 * g.dry_share_over_1pct, "o-", color=BLUE, ms=4, label="乾いた見本")
    ax.plot(g.f_pct, 100 * g.wet_share_over_1pct, "s-", color=GREEN, ms=4, label="数える品から見本を取る")
    ax.set_ylim(0, 100); ax.set_xlabel("1個あたりの重さの増え（%）"); ax.set_ylabel("|ずれ| が50個を超えた回（%）")
    ax.set_title("ずれが50個（1%）を超えた回", fontsize=11); ax.legend(frameon=False, fontsize=8)
    fig.suptitle("増えた割合のぶん、個数は多く出た（数える品から見本を取ると片寄りは消えた）", fontsize=12, y=1.04)
    save(fig, "a1687_by_f.png", SRC)

    # 図3：見本の個数の確かめ（f＝1%）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sub = rob[(rob.sample_from == "dry_new")]
    xs = np.arange(3)
    width = 0.25
    for j, (f, c) in enumerate([(0.0, GRAY), (1.0, BLUE), (2.0, ORANGE)]):
        vals = [100 * sub[(sub.sample_m == m) & (sub.f_pct == f)].share_over_1pct.iloc[0] for m in [10, 50, 100]]
        ax.bar(xs + (j - 1) * width, vals, width, color=c, label=f"+{f:.0f}%" if f > 0 else "湿りなし")
        for x, v in zip(xs + (j - 1) * width, vals):
            ax.text(x, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels(["乾いた見本10個", "50個", "100個"])
    ax.set_ylim(0, 105); ax.set_ylabel("|ずれ| が50個を超えた回（%）")
    ax.set_title("見本を増やすと、湿りなしでは50個を超える回が減り、+2%では増えた", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1687_sample_m.png", SRC)
    print(json.dumps({"ok": ok, "sec": round(time.time() - t0, 1), "shift": shift}, ensure_ascii=False))


if __name__ == "__main__":
    main()
