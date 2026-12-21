"""2557 弱い所を入れずに1cmごとの強さのばらつきだけの糸と、弱い所を入れた糸とで、長さによる強さの下がり方は何倍違うのか？（糸の強さ）

企画147の共通の場（場の種2553）。弱い所を入れた場（共通の場）と、同じ乱数で弱い所だけを入れない場
（make_field(with_weak=False)）で、10cm・50cm・1m・10m の切れる力の平均を出し、
10cm→10m の下がり方（%）の比を数える。式の値（区間が独立なら長さ L の平均＝∫ 区間が切れない割合^L df）も並べる。
この場面は場面の乱数を使わない（場を作り直す確かめだけ seed＝255701〜255705）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, pieces, field_check, cell_survival, q_inv, FIELD_EXPECTED, TEST_LENGTHS, USE_LENGTH,
                    WEAK_P, BASE_SD, WEAK_MULT, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2557）。企画147の共通の場、乱数 seed 2553"
LENGTHS = TEST_LENGTHS + (USE_LENGTH,)       # 10・50・100・1000 cm
LNAME = {10: "10cm", 50: "50cm", 100: "1m", 1000: "10m"}


def means_by_length(S):
    return {L: float(pieces(S, L).mean()) for L in LENGTHS}


def drop_pct(a, b):
    """a（短い方）から b（長い方）へ何%下がるか"""
    return (1 - b / a) * 100


_SURV = {}


def formula_mean(L, p, sd, mult, fmax):
    """式：区間が独立なら、長さ L の切れる力の平均＝∫0^fmax (区間が力 f で切れない割合)^L df（0.1 刻みの台形）"""
    key = (p, sd, mult, fmax)
    if key not in _SURV:
        f = np.arange(0, fmax + 1e-9, 0.1)
        _SURV[key] = np.array([cell_survival(v, p=p, sd=sd, mult=mult, grid=1001) for v in f])
    y = _SURV[key] ** L
    return float(((y[1:] + y[:-1]) / 2).sum() * 0.1)


def pair(seed=2553, sd=BASE_SD, mult=WEAK_MULT, keep=False):
    """弱い所あり・なしの2つの場で、長さごとの平均を出す（同じ乱数。前の場を消してから次を作る）"""
    F = make_field(seed=seed, sd=sd, mult=mult)
    w = means_by_length(F["S"])
    w10m = pieces(F["S"], USE_LENGTH)[:, 0].copy() if keep else None
    del F
    G = make_field(seed=seed, sd=sd, mult=mult, with_weak=False)
    g = means_by_length(G["S"])
    g10m = pieces(G["S"], USE_LENGTH)[:, 0].copy() if keep else None
    del G
    out = {"with_weak": {LNAME[L]: w[L] for L in LENGTHS}, "no_weak": {LNAME[L]: g[L] for L in LENGTHS}}
    for a, b in ((10, 1000), (10, 100), (100, 1000)):
        k = f"{LNAME[a]}_to_{LNAME[b]}"
        dw, dg = drop_pct(w[a], w[b]), drop_pct(g[a], g[b])
        out[f"drop_pct_{k}"] = {"with_weak": dw, "no_weak": dg, "times": dw / dg}
    return out, w10m, g10m


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    del F
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    main_res, w10m, g10m = pair(keep=True)
    # 式の値（区間が独立なら、場の作りから決まる平均）
    fm = {"with_weak": {LNAME[L]: formula_mean(L, WEAK_P, BASE_SD, WEAK_MULT, 130) for L in LENGTHS},
          "no_weak": {LNAME[L]: formula_mean(L, 0.0, BASE_SD, WEAK_MULT, 130) for L in LENGTHS}}
    fm["drop_pct_10cm_to_10m"] = {k: drop_pct(fm[k]["10cm"], fm[k]["10m"]) for k in ("with_weak", "no_weak")}
    fm["drop_pct_10cm_to_10m"]["times"] = fm["drop_pct_10cm_to_10m"]["with_weak"] / fm["drop_pct_10cm_to_10m"]["no_weak"]
    main_res["formula"] = fm
    main_res["q01_10m"] = {"with_weak": float(q_inv(w10m, 0.01)), "no_weak": float(q_inv(g10m, 0.01))}
    main_res["sd_10m"] = {"with_weak": float(w10m.std()), "no_weak": float(g10m.std())}
    out["main"] = main_res
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：ふだんの標準偏差10、弱い所の倍率0.5〜0.9、場を作り直す ----
    rob = [{"variant": "共通の場（主な比べ）", **_row(main_res)}]
    r, _, _ = pair(sd=10.0)
    rob.append({"variant": "ふだんの標準偏差10", **_row(r)})
    r, _, _ = pair(mult=(0.5, 0.9))
    rob.append({"variant": "弱い所の倍率0.5〜0.9", **_row(r)})
    for k in range(1, 6):
        r, _, _ = pair(seed=2557 * 100 + k)
        rob.append({"variant": f"場を作り直す seed {2557 * 100 + k}", **_row(r)})
        print("seed", k, round(time.time() - t0, 1))
    out["robust"] = rob

    # ---- 書き出し ----
    with open(RES / "a2557_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        ks = list(rob[0].keys()); f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "mean_by_length.csv", "w", encoding="utf-8") as f:
        f.write("length_cm,with_weak_mean,no_weak_mean,with_weak_formula,no_weak_formula\n")
        for L in LENGTHS:
            n = LNAME[L]
            f.write(f"{L},{main_res['with_weak'][n]:.6f},{main_res['no_weak'][n]:.6f},{fm['with_weak'][n]:.6f},{fm['no_weak'][n]:.6f}\n")
    bins = np.arange(0, 101, 2.0)
    hw, _ = np.histogram(w10m, bins=bins); hg, _ = np.histogram(g10m, bins=bins)
    with open(DATA / "hist_10m.csv", "w", encoding="utf-8") as f:
        f.write("bin_from,bin_to,with_weak_threads,no_weak_threads\n")
        for i in range(len(hw)):
            f.write(f"{bins[i]:g},{bins[i + 1]:g},{hw[i]},{hg[i]}\n")

    # ---- 図1：長さと平均 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.array(LENGTHS)
    yw = [main_res["with_weak"][LNAME[L]] for L in LENGTHS]
    yg = [main_res["no_weak"][LNAME[L]] for L in LENGTHS]
    ax.plot(x, yg, "o-", color=GRAY, lw=2, label="弱い所なし（ふだんの強さのばらつきだけ）")
    ax.plot(x, yw, "o-", color=BLUE, lw=2, label="弱い所あり（共通の場）")
    for xi, a, b in zip(x, yw, yg):
        ax.text(xi, a - 6, f"{a:.1f}", ha="center", va="top", fontsize=9, color=BLUE)
        ax.text(xi, b + 3, f"{b:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([LNAME[L] for L in LENGTHS])
    ax.set_ylim(0, 110); ax.set_xlim(7, 1500)
    ax.set_xlabel("糸の長さ（目盛りは10倍ごと）"); ax.set_ylabel("切れる力の平均")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("弱い所が入ると、長くなるほど大きく下がる")
    save(fig, "a2557_mean_by_length.png", SRC + "。10,000本の糸の片の平均")

    # ---- 図2：10cm→10m の下がり方の比べ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    labs = ["共通の場", "ふだんの\n標準偏差10", "弱い所の倍率\n0.5〜0.9"]
    dw = [rob[i]["drop_10cm_10m_with"] for i in range(3)]
    dg = [rob[i]["drop_10cm_10m_no"] for i in range(3)]
    xx = np.arange(3); wdt = 0.36
    ax.bar(xx - wdt / 2, dg, wdt, color=GRAY, label="弱い所なし")
    ax.bar(xx + wdt / 2, dw, wdt, color=BLUE, label="弱い所あり")
    for i in range(3):
        ax.text(xx[i] - wdt / 2, dg[i] + 1, f"{dg[i]:.2f}%", ha="center", fontsize=8.5)
        ax.text(xx[i] + wdt / 2, dw[i] + 1, f"{dw[i]:.2f}%", ha="center", fontsize=8.5)
        ax.text(xx[i], max(dw[i], dg[i]) + 8, f"{rob[i]['times_10cm_10m']:.2f}倍", ha="center", fontsize=10, color=INK)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(0, 80); ax.set_ylabel("10cm→10m で平均が下がる割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("10cm→10m の下がり方は、弱い所ありがなしの何倍か")
    save(fig, "a2557_drop_variants.png", SRC + "。ふだんの標準偏差・弱い所の倍率は確かめで変えた値")

    # ---- 図3：10m の切れる力の分かれ方 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(bins[:-1], hg, width=2, align="edge", color=GRAY, alpha=0.85, label="弱い所なし")
    ax.bar(bins[:-1], hw, width=2, align="edge", color=BLUE, alpha=0.85, label="弱い所あり")
    ax.set_xlim(0, 100)
    ax.set_xlabel("10m の糸の切れる力"); ax.set_ylabel("糸の本数（10,000本のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("10m の糸：弱い所なしは84のあたりに集まり、ありは低い方へ広がる")
    save(fig, "a2557_hist_10m.png", SRC + "。2刻みの本数")
    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


def _row(r):
    return {"with_10cm": r["with_weak"]["10cm"], "with_10m": r["with_weak"]["10m"],
            "no_10cm": r["no_weak"]["10cm"], "no_10m": r["no_weak"]["10m"],
            "drop_10cm_10m_with": r["drop_pct_10cm_to_10m"]["with_weak"], "drop_10cm_10m_no": r["drop_pct_10cm_to_10m"]["no_weak"],
            "times_10cm_10m": r["drop_pct_10cm_to_10m"]["times"],
            "drop_10cm_1m_with": r["drop_pct_10cm_to_1m"]["with_weak"], "drop_10cm_1m_no": r["drop_pct_10cm_to_1m"]["no_weak"],
            "times_10cm_1m": r["drop_pct_10cm_to_1m"]["times"]}


if __name__ == "__main__":
    main()
