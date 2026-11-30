"""1680 見本10個を1個数え違える回が2%あると、5,000個の個数はどれだけずれ、標準偏差と9割の回のずれはどう違って見えるか（重さで数える個数）

企画74の共通の場（種1677）：架空の部品Aのロット20個（平均2.00g・ロットの標準偏差0.02g）、1個の個体差0.06g。
1回ごとに、ロット → 5,000個の重さ → 数え違いの乱数 → 見本の位置 の順に引く（場面の乱数 seed 1680）。
数え違いの乱数が0.01未満なら見本は実は11個、0.01以上0.02未満なら9個で、どちらも10個として割る。
全体は1g、見本は0.01gで読む。10,000回。
確かめに、数え違いの割合（0%・0.5%・1%・5%・10%）、見本20個（21個・19個を20個として割る）を並べる。
"""
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save, make_field, check_field,
                    read, count_from, metrics, SD_A, N_DEFAULT, M_DEFAULT, U_TOTAL, U_SAMPLE)

SEED = 1680
REPS = 10_000
SRC = "出典：架空の部品の重さ（作成者が置いた値。共通の場は乱数 seed 1677、くり返しは seed 1680 で10,000回）"


def fmt(v):
    """図の数字：results と同じ小数第4位まで（末尾の0は省く）"""
    return f"{float(v):.4f}".rstrip("0").rstrip(".")


def r4(x):
    return float(round(float(x), 4))


def simulate(lots, rate, m=M_DEFAULT, n=N_DEFAULT, keep=False):
    """rate の半分で m+1 個、残りの半分で m−1 個を m 個として割る"""
    rng = np.random.default_rng(SEED)
    rows = []
    dev = np.empty(REPS, dtype=np.int64)
    actual = np.empty(REPS, dtype=np.int64)
    for i in range(REPS):
        k = int(rng.integers(0, 20))
        w = rng.normal(lots[k], SD_A, n)
        u = rng.random()
        mm = m + 1 if u < rate / 2 else (m - 1 if u < rate else m)
        idx = rng.choice(n, mm, replace=False)
        tot = float(read(w.sum(), U_TOTAL))
        sr = float(read(w[idx].sum(), U_SAMPLE))
        c = int(count_from(tot, sr / m))
        dev[i] = c - n
        actual[i] = mm
        if keep:
            rows.append({"rep": i + 1, "lot": k + 1, "sample_actual": mm, "sample_divided_by": m,
                         "total_read_g": tot, "sample_read_g": round(sr, 2), "count": c, "dev": c - n})
    return dev, actual, rows


def main():
    t0 = time.time()
    field = make_field()
    got, ok = check_field(field)
    lots = field["lots_a"]
    pd.DataFrame({"lot": np.arange(1, 21), "mean_g": np.round(lots, 6)}).to_csv(DATA / "field_lots_a.csv", index=False)

    rates = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    res = {}
    rows_all = []
    main_rows = None
    main_dev = base_dev = None
    main_actual = None
    for rate in rates:
        dev, actual, rows = simulate(lots, rate, keep=(rate == 0.02))
        if rate == 0.02:
            main_rows, main_dev, main_actual = rows, dev, actual
        if rate == 0.0:
            base_dev = dev
        mt = metrics(dev, N_DEFAULT)
        mis = actual != M_DEFAULT
        a = np.abs(dev)
        over = a > 50
        rec = {"case": f"m10_rate{rate}", "sample_m": M_DEFAULT, "miscount_rate": rate,
               **{k: (r4(v) if isinstance(v, float) else v) for k, v in mt.items()},
               "sd_x1645": r4(1.645 * mt["sd"]),
               "miscount_runs": int(mis.sum()), "runs_plus1": int((actual == M_DEFAULT + 1).sum()),
               "runs_minus1": int((actual == M_DEFAULT - 1).sum()),
               "share_over_1pct_from_miscount": r4((over & mis).mean()),
               "share_over_1pct_from_normal": r4((over & ~mis).mean()),
               "sd_normal_runs": r4(dev[~mis].std(ddof=1)),
               "abs_q90_normal_runs": r4(np.quantile(a[~mis], 0.9)),
               "mean_dev_runs_plus1": r4(dev[actual == 11].mean()) if (actual == 11).any() else None,
               "mean_dev_runs_minus1": r4(dev[actual == 9].mean()) if (actual == 9).any() else None,
               "max_abs_normal_runs": int(a[~mis].max()),
               "min_abs_miscount_runs": int(a[mis].min()) if mis.any() else None}
        res[rate] = rec
        rows_all.append(rec)

    # 確かめ：見本20個で2%（21個・19個を20個として割る）
    dev20, act20, _ = simulate(lots, 0.02, m=20)
    mt20 = metrics(dev20, N_DEFAULT)
    dev20b, act20b, _ = simulate(lots, 0.0, m=20)
    mt20b = metrics(dev20b, N_DEFAULT)
    for lab, mt, act, rate in (("m20_rate0.02", mt20, act20, 0.02), ("m20_rate0.0", mt20b, act20b, 0.0)):
        mis = act != 20
        a = np.abs(dev20 if rate else dev20b)
        rows_all.append({"case": lab, "sample_m": 20, "miscount_rate": rate,
                         **{k: (r4(v) if isinstance(v, float) else v) for k, v in mt.items()},
                         "sd_x1645": r4(1.645 * mt["sd"]), "miscount_runs": int(mis.sum()),
                         "runs_plus1": int((act == 21).sum()), "runs_minus1": int((act == 19).sum()),
                         "share_over_1pct_from_miscount": r4(((a > 50) & mis).mean()),
                         "share_over_1pct_from_normal": r4(((a > 50) & ~mis).mean()),
                         "sd_normal_runs": r4((dev20 if rate else dev20b)[~mis].std(ddof=1)),
                         "abs_q90_normal_runs": r4(np.quantile(a[~mis], 0.9)),
                         "mean_dev_runs_plus1": r4((dev20 if rate else dev20b)[act == 21].mean()) if (act == 21).any() else None,
                         "mean_dev_runs_minus1": r4((dev20 if rate else dev20b)[act == 19].mean()) if (act == 19).any() else None,
                         "max_abs_normal_runs": int(a[~mis].max()),
                         "min_abs_miscount_runs": int(a[mis].min()) if mis.any() else None})
    pd.DataFrame(rows_all).to_csv(RES / "conditions.csv", index=False)
    pd.DataFrame(main_rows).to_csv(DATA / "runs_rate2pct.csv", index=False)

    m2, m0 = res[0.02], res[0.0]
    formula = {"count_if_11_as_10": r4(N_DEFAULT * 10 / 11 - N_DEFAULT),
               "count_if_9_as_10": r4(N_DEFAULT * 10 / 9 - N_DEFAULT),
               "count_int_if_11_as_10": int(np.floor(N_DEFAULT * 10 / 11 + 0.5)) - N_DEFAULT,
               "count_int_if_9_as_10": int(np.floor(N_DEFAULT * 10 / 9 + 0.5)) - N_DEFAULT,
               "count_int_if_21_as_20": int(np.floor(N_DEFAULT * 20 / 21 + 0.5)) - N_DEFAULT,
               "count_int_if_19_as_20": int(np.floor(N_DEFAULT * 20 / 19 + 0.5)) - N_DEFAULT}
    out = {
        "field_check": {"got": got, "matches_expected": ok},
        "setting": {"n": N_DEFAULT, "m": M_DEFAULT, "reps": REPS, "scene_seed": SEED, "field_seed": 1677,
                    "miscount": "rand<0.01 -> 11 items as 10, 0.01<=rand<0.02 -> 9 items as 10"},
        "formula_jump": formula,
        "main_rate2pct": m2,
        "no_miscount": m0,
        "change": {"sd_ratio": r4(m2["sd"] / m0["sd"]), "sd_diff": r4(m2["sd"] - m0["sd"]),
                   "abs_q90_diff": r4(m2["abs_q90"] - m0["abs_q90"]),
                   "abs_median_diff": r4(m2["abs_median"] - m0["abs_median"]),
                   "share_over_diff_pt": r4(100 * (m2["share_over_1pct"] - m0["share_over_1pct"])),
                   "mean_diff": r4(m2["mean"] - m0["mean"]),
                   "q90_over_sd1645_2pct": r4(m2["abs_q90"] / m2["sd_x1645"]),
                   "q90_over_sd1645_0": r4(m0["abs_q90"] / m0["sd_x1645"])},
        "m20": {"rate2pct": {k: r4(v) if isinstance(v, float) else v for k, v in mt20.items()},
                "rate0": {k: r4(v) if isinstance(v, float) else v for k, v in mt20b.items()},
                "jump_21_as_20": r4(N_DEFAULT * 20 / 21 - N_DEFAULT), "jump_19_as_20": r4(N_DEFAULT * 20 / 19 - N_DEFAULT)},
    }
    out["rounded"] = {"sd_2pct": round(m2["sd"], 1), "sd_0": round(m0["sd"], 1),
                      "q90_2pct": round(m2["abs_q90"], 1), "q90_0": round(m0["abs_q90"], 1)}

    # 図1：ずれの分布
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bins = np.arange(-705, 806, 10)
    ax.hist(main_dev, bins=bins, color=BLUE, alpha=0.85, label="数え違い2%")
    ax.hist(base_dev, bins=bins, histtype="step", color=INK, lw=1.0, label="数え違いなし")
    for x, t in ((formula["count_if_11_as_10"], f"11個を10個として\n{formula['count_int_if_11_as_10']:+d}個（式どおり）".replace("-", "−")),
                 (formula["count_if_9_as_10"], f"9個を10個として\n{formula['count_int_if_9_as_10']:+d}個（式どおり）")):
        ax.axvline(x, color=ORANGE, lw=1, ls="--")
        ax.text(x, ax.get_ylim()[1] * 0.55, t, color=ORANGE, ha="center", fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.8))
    ax.set_xlabel("出した個数−本当の個数（5,000個）")
    ax.set_ylabel("回数（10,000回のうち、10個刻み）")
    ax.set_ylim(0, None)
    ax.set_title("数え違いの回は、真ん中の山から離れた所に小さな山を作る")
    ax.legend(frameon=False, loc="upper right")
    save(fig, "a1680_hist.png", SRC)

    # 図2：割合ごとの標準偏差と90%点
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    xs = np.arange(len(rates))
    sd = [res[r]["sd"] for r in rates]
    q90 = [res[r]["abs_q90"] for r in rates]
    med = [res[r]["abs_median"] for r in rates]
    wdt = 0.27
    b1 = ax.bar(xs - wdt, sd, wdt, color=ORANGE, label="ずれの標準偏差")
    b2 = ax.bar(xs, q90, wdt, color=BLUE, label="|ずれ| の90%点")
    b3 = ax.bar(xs + wdt, med, wdt, color=LIGHT, label="|ずれ| の中央値")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"{fmt(b.get_height())}", ha="center",
                    va="bottom", fontsize=7, rotation=90)
    ax.set_xticks(xs, [f"{fmt(100 * r)}%" for r in rates])
    ax.set_xlabel("見本の数を1個数え違える回の割合（半分は11個、半分は9個）")
    ax.set_ylabel("個")
    ax.set_ylim(0, max(sd + q90 + med) * 1.25)
    ax.set_title("標準偏差は数え違いで伸びる。90%点は5%まで78〜91個、10%で跳ぶ")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1680_sd_vs_q90.png", SRC)

    # 図3：1%（50個）を超えた回の割合と、その内訳
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    nor = [100 * res[r]["share_over_1pct_from_normal"] for r in rates]
    mis = [100 * res[r]["share_over_1pct_from_miscount"] for r in rates]
    ax.bar(xs, nor, 0.55, color=BLUE, label="数え違いのない回")
    ax.bar(xs, mis, 0.55, bottom=nor, color=ORANGE, label="数え違いの回")
    for x, a_, b_ in zip(xs, nor, mis):
        ax.text(x, a_ + b_ + 0.4, f"{a_ + b_:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(xs, [f"{fmt(100 * r)}%" for r in rates])
    ax.set_xlabel("見本の数を1個数え違える回の割合")
    ax.set_ylabel("ずれが50個（1%）を超えた回の割合（%）")
    ax.set_ylim(0, max(a_ + b_ for a_, b_ in zip(nor, mis)) * 1.15)
    ax.set_title("ずれが50個を超えた回の割合と、その内訳")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1680_over1pct.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    rs = out.pop("run_sec")
    (RES / "a1680_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("sec", rs)


if __name__ == "__main__":
    main()
