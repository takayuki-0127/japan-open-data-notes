"""1686 前のロットで決めた1個の重さを次のロットに使い回すと、見本を取り直すときより個数のずれはどれだけ広がるか（重さで数える個数）

企画74の共通の場（種1677）：架空の部品Aのロット20個（平均2.00g・ロットの標準偏差0.02g）、1個の個体差0.06g。
1回ごとに（場面の乱数 seed 1686）、ロット k（1〜19 を同じ割合）→ ロット k+1 の5,000個の重さ →
ロット k の品から新しく見本 m 個（使い回す見本）→ ロット k+1 の5,000個から見本 m 個の位置（取り直す見本）の順に引く。
全体は1g、見本は0.01gで読む。10,000回。
確かめ：ロットの標準偏差を0.01g・0.04g（場のロットの標準化した値をそのまま伸び縮み）、見本50個。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    read, count_from, metrics, SD_A, N_DEFAULT, M_DEFAULT, U_TOTAL, U_SAMPLE)

SEED = 1686
REPS = 10_000
SRC = "出典：架空の部品の重さ（作成者が置いた値。共通の場は乱数 seed 1677、くり返しは seed 1686 で10,000回）"


def r4(x):
    return float(round(float(x), 4))


def mt4(dev):
    return {k: (r4(v) if isinstance(v, float) else v) for k, v in metrics(dev, N_DEFAULT).items()}


def simulate(lots, m=M_DEFAULT, n=N_DEFAULT, keep=False):
    rng = np.random.default_rng(SEED)
    out = {"k": np.empty(REPS, np.int64), "reuse": np.empty(REPS, np.int64),
           "fresh": np.empty(REPS, np.int64), "true_prev": np.empty(REPS, np.int64)}
    rows = []
    for i in range(REPS):
        k = int(rng.integers(0, 19))            # ロット k（0始まりで0〜18）、次は k+1
        w = rng.normal(lots[k + 1], SD_A, n)    # ロット k+1 の数える品
        old = rng.normal(lots[k], SD_A, m)      # ロット k の品から新しく見本
        idx = rng.choice(n, m, replace=False)   # ロット k+1 から取り直す見本
        tot = float(read(w.sum(), U_TOTAL))
        s_old = float(read(old.sum(), U_SAMPLE))
        s_new = float(read(w[idx].sum(), U_SAMPLE))
        c_reuse = int(count_from(tot, s_old / m))
        c_fresh = int(count_from(tot, s_new / m))
        c_true = int(count_from(tot, lots[k]))  # 前のロットの本当の平均で割る（見本の誤差なし）
        out["k"][i] = k + 1
        out["reuse"][i] = c_reuse - n
        out["fresh"][i] = c_fresh - n
        out["true_prev"][i] = c_true - n
        if keep:
            rows.append({"rep": i + 1, "prev_lot": k + 1, "count_lot": k + 2, "total_read_g": tot,
                         "prev_sample_read_g": round(s_old, 2), "fresh_sample_read_g": round(s_new, 2),
                         "count_reuse": c_reuse, "count_fresh": c_fresh,
                         "dev_reuse": c_reuse - n, "dev_fresh": c_fresh - n, "dev_true_prev_mean": c_true - n})
    return out, rows


def main():
    t0 = time.time()
    field = make_field()
    got, ok = check_field(field)
    lots = field["lots_a"]
    z = (lots - 2.00) / 0.02
    pd.DataFrame({"lot": np.arange(1, 21), "mean_g": np.round(lots, 6)}).to_csv(DATA / "field_lots_a.csv", index=False)

    # 式どおり：ロット k の本当の平均で割ったときの、ロット k+1 の5,000個の個数のずれ（≒5000×(μk+1÷μk−1)）
    pair = pd.DataFrame({"prev_lot": np.arange(1, 20), "count_lot": np.arange(2, 21),
                         "prev_mean_g": np.round(lots[:-1], 6), "next_mean_g": np.round(lots[1:], 6)})
    pair["diff_g"] = np.round(lots[1:] - lots[:-1], 6)
    pair["formula_dev"] = np.round(N_DEFAULT * (lots[1:] / lots[:-1] - 1), 4)

    out, rows = simulate(lots, keep=True)
    pd.DataFrame(rows).to_csv(DATA / "runs_main.csv", index=False)
    by = pd.DataFrame({"k": out["k"], "reuse": out["reuse"], "fresh": out["fresh"]}).groupby("k")
    pair["runs"] = by.size().values
    pair["mean_dev_reuse"] = np.round(by["reuse"].mean().values, 4)
    pair["mean_dev_fresh"] = np.round(by["fresh"].mean().values, 4)
    pair["sd_dev_reuse"] = np.round(by["reuse"].std(ddof=1).values, 4)
    pair.to_csv(RES / "pairs.csv", index=False)

    main = {"reuse": mt4(out["reuse"]), "fresh": mt4(out["fresh"]), "true_prev_mean": mt4(out["true_prev"])}
    ar, af = np.abs(out["reuse"]), np.abs(out["fresh"])
    cmp_ = {"sd_ratio_reuse_over_fresh": r4(main["reuse"]["sd"] / main["fresh"]["sd"]),
            "q90_ratio_reuse_over_fresh": r4(main["reuse"]["abs_q90"] / main["fresh"]["abs_q90"]),
            "over1pct_point_diff": r4(100 * (main["reuse"]["share_over_1pct"] - main["fresh"]["share_over_1pct"])),
            "share_reuse_worse": r4((ar > af).mean()), "share_same": r4((ar == af).mean()),
            "share_reuse_better": r4((ar < af).mean()),
            "sqrt_sd_fresh2_plus_true_prev2": r4(np.sqrt(main["fresh"]["sd"] ** 2 + main["true_prev_mean"]["sd"] ** 2))}
    formula = {"lot_diff_sd_field_g": r4(np.std(lots[1:] - lots[:-1], ddof=1)),
               "lot_diff_sd_model_g": r4(0.02 * np.sqrt(2)),
               "pair_formula_dev_mean": r4(pair["formula_dev"].mean()),
               "pair_formula_dev_sd": r4(pair["formula_dev"].std(ddof=1)),
               "pair_formula_dev_min": r4(pair["formula_dev"].min()),
               "pair_formula_dev_max": r4(pair["formula_dev"].max()),
               "pairs_formula_over_50": int((pair["formula_dev"].abs() > 50).sum()),
               "sample_rel_sd_pct": r4(100 * SD_A / np.sqrt(M_DEFAULT) / 2.00),
               "lot_diff_rel_sd_pct": r4(100 * 0.02 * np.sqrt(2) / 2.00),
               "sample_reuse_rel_sd_pct_model": r4(100 * np.sqrt((SD_A / np.sqrt(M_DEFAULT)) ** 2 + 2 * 0.02 ** 2) / 2.00),
               "sample_reuse_sd_count_model": r4(N_DEFAULT * np.sqrt((SD_A / np.sqrt(M_DEFAULT)) ** 2 + 2 * 0.02 ** 2) / 2.00),
               "sample_only_sd_count_model": r4(N_DEFAULT * SD_A / np.sqrt(M_DEFAULT) / 2.00)}
    keep = out["k"] != 4
    cmp_["reuse_excl_pair4to5"] = mt4(out["reuse"][keep])
    cmp_["fresh_excl_pair4to5"] = mt4(out["fresh"][keep])

    # 確かめ：ロットの標準偏差と見本の個数
    robust = []
    for lot_sd in [0.01, 0.02, 0.04]:
        lots_s = 2.00 + lot_sd * z
        for m in [10, 50]:
            if lot_sd == 0.02 and m == 10:
                o = out
            else:
                o, _ = simulate(lots_s, m=m)
            for name in ["reuse", "fresh", "true_prev"]:
                robust.append({"lot_sd_g": lot_sd, "sample_m": m, "method": name, **mt4(o[name])})
    rob = pd.DataFrame(robust)
    rob.to_csv(RES / "robustness.csv", index=False)

    res = {"field_check": got, "field_check_ok": ok, "seed_field": 1677, "seed_scene": SEED, "reps": REPS,
           "n": N_DEFAULT, "m": M_DEFAULT, "main": main, "compare": cmp_, "formula": formula,
           "robust_sd_ratio": {f"lotsd{r['lot_sd_g']}_m{r['sample_m']}": r4(
               rob[(rob.lot_sd_g == r["lot_sd_g"]) & (rob.sample_m == r["sample_m"]) & (rob.method == "reuse")].sd.iloc[0]
               / rob[(rob.lot_sd_g == r["lot_sd_g"]) & (rob.sample_m == r["sample_m"]) & (rob.method == "fresh")].sd.iloc[0])
               for _, r in rob[rob.method == "reuse"].iterrows()}}
    (RES / "a1686_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # 図1：ずれの分布
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bins = np.arange(-260, 261, 10)
    ax.hist(out["fresh"], bins=bins, color=BLUE, alpha=0.75, label=f"取り直す（標準偏差 {main['fresh']['sd']:.1f}個）")
    ax.hist(out["reuse"], bins=bins, histtype="step", lw=2, color=ORANGE,
            label=f"前のロットの見本を使い回す（標準偏差 {main['reuse']['sd']:.1f}個）")
    ax.axvline(50, color=GRAY, ls="--", lw=1); ax.axvline(-50, color=GRAY, ls="--", lw=1)
    ax.set_xlabel("出した個数−本当の個数（個、5,000個を数えた10,000回）"); ax.set_ylabel("回数")
    ax.set_title("見本を使い回すと、5,000個のずれの山が横に広がった")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a1686_hist.png", SRC)

    # 図2：ロットの組ごとの式どおりのずれ
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = pair["prev_lot"].values
    col = [ORANGE if abs(v) > 50 else LIGHT for v in pair["formula_dev"]]
    ax.bar(x, pair["formula_dev"], color=col, width=0.7, label="前のロットの本当の平均で割ったずれ（式どおり。橙は50個を超える組）")
    ax.plot(x, pair["mean_dev_reuse"], "o", color=INK, ms=4, label="使い回したときのずれの平均（シミュレーション）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(50, color=GRAY, ls="--", lw=1); ax.axhline(-50, color=GRAY, ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"{a}→{a + 1}" for a in x], rotation=60, fontsize=8)
    ax.set_xlabel("見本を取ったロット→数えたロット"); ax.set_ylabel("個数のずれ（個）")
    ax.set_title("使い回したときの片寄りは、2つのロットの平均の比で決まった")
    ax.set_ylim(-160, 330)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a1686_pairs.png", SRC, y=-0.06)

    # 図3：確かめ（標準偏差）
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    labels, xs = [], []
    width = 0.38
    i = 0
    for lot_sd in [0.01, 0.02, 0.04]:
        for m in [10, 50]:
            sub = rob[(rob.lot_sd_g == lot_sd) & (rob.sample_m == m)].set_index("method")
            ax.bar(i - width / 2, sub.loc["fresh", "sd"], width, color=BLUE, label="取り直す" if i == 0 else None)
            ax.bar(i + width / 2, sub.loc["reuse", "sd"], width, color=ORANGE, label="使い回す" if i == 0 else None)
            ax.text(i + width / 2, sub.loc["reuse", "sd"] + 2, f"{sub.loc['reuse', 'sd']:.1f}", ha="center", fontsize=8)
            ax.text(i - width / 2, sub.loc["fresh", "sd"] + 2, f"{sub.loc['fresh', 'sd']:.1f}", ha="center", fontsize=8)
            labels.append(f"ロット{lot_sd}g\n見本{m}個"); xs.append(i); i += 1
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, None)
    ax.set_ylabel("ずれの標準偏差（個）"); ax.set_title("ロットの振れが大きいほど、使い回しの広がりは大きかった")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "a1686_robust.png", SRC)
    print(json.dumps({"ok": ok, "sec": round(time.time() - t0, 1), "main": main, "cmp": cmp_}, ensure_ascii=False))


if __name__ == "__main__":
    main()
