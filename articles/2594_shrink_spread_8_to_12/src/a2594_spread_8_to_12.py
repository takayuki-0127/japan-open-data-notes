"""2594 縮む割合が平均10%で8〜12%にばらつくとき、平均で決めた型でも仕上がりの平均はずれるのか、許容差に入る割合は何%なのか？（縮みの見込み）

1段で縮む物（焼くだけ）とし、縮む割合 S＝0.08＋0.04×u（u は企画150の共通の場（場の種2589）の一様の数）。
型＝100÷(1−0.10)＝111.1111mm で作った仕上がり＝型×(1−S) の平均と、許容差±1%に入る割合を数える。
この場面は場面の乱数を使わない（場面の種2594は使わない。場の u と zx を当てるだけ）。
"""
import csv
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, mold_div, pass_rate, field_check, q_inv, FIELD_EXPECTED, TARGET, TOL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2594
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（乱数 seed 2589）の u・zx を使用"
S_MEAN = 0.10


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def describe(S, mold, label):
    fin = mold * (1 - S)
    return {"label": label, "mold": float(mold), "S_mean_pct": 100 * float(S.mean()), "S_sd_pt": 100 * float(S.std()),
            "S_min_pct": 100 * float(S.min()), "S_max_pct": 100 * float(S.max()),
            "fin_mean": float(fin.mean()), "fin_sd": float(fin.std()), "fin_min": float(fin.min()), "fin_max": float(fin.max()),
            "fin_mean_minus_target": float(fin.mean() - TARGET), "pass": pass_rate(fin)}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    u, zx = P["u"], P["zx"]
    mold = mold_div(TARGET, S_MEAN)                 # 111.1111mm
    lim = TARGET * TOL / mold                      # 入るのは |S−0.10| ≤ 0.009
    S6 = 0.08 + 0.04 * u
    fin = mold * (1 - S6)
    main_ = describe(S6, mold, "一様8〜12%、平均で決めた型")
    main_.update({
        "formula_fin_mean_if_S_mean_10": mold * (1 - S_MEAN),
        "formula_fin_mean_with_field_S_mean": mold * (1 - S6.mean()),
        "formula_pass": 2 * lim / 0.04, "pass_window_S_pct": [100 * (S_MEAN - lim), 100 * (S_MEAN + lim)],
        "n_pass": int(np.sum(np.abs(fin - TARGET) <= TARGET * TOL + 1e-12)),
        "share_short": float(np.mean(fin < TARGET - TARGET * TOL - 1e-12)),
        "share_long": float(np.mean(fin > TARGET + TARGET * TOL + 1e-12)),
    })
    out["main"] = main_

    # 確かめ
    rob = []
    # ① 1個ずつ正しい型の平均を型にする
    m_b = float(np.mean(mold_div(TARGET, S6)))
    r = describe(S6, m_b, "一様8〜12%、1個ずつの型の平均を型にする"); rob.append(r)
    # ② 同じ標準偏差の山の形（S＝0.10＋sd×zx）
    sd_u = 0.04 / math.sqrt(12)
    Sn = S_MEAN + sd_u * zx
    r = describe(Sn, mold, "山の形（同じ標準偏差1.1547ポイント）、平均で決めた型")
    r["formula_pass"] = 2 * phi(lim / sd_u) - 1; rob.append(r)
    # ③ 幅9〜11%
    S9 = 0.09 + 0.02 * u
    r = describe(S9, mold, "一様9〜11%、平均で決めた型"); r["formula_pass"] = min(1.0, 2 * lim / 0.02); rob.append(r)
    out["robust"] = rob
    out["robust_sd_uniform_8_12_pt"] = 100 * sd_u

    # 幅を並べる（図2）：一様 10%±h
    widths = []
    for h in np.round(np.arange(0.002, 0.0301, 0.001), 4):
        S = (S_MEAN - h) + 2 * h * u
        f = mold * (1 - S)
        widths.append({"half_width_pt": round(100 * float(h), 1), "range": f"{100 * (S_MEAN - h):.1f}〜{100 * (S_MEAN + h):.1f}%",
                       "pass": pass_rate(f), "formula_pass": min(1.0, lim / h), "fin_mean": float(f.mean())})
    out["by_width"] = widths
    out["by_width_max_abs_diff_formula_pt"] = max(100 * abs(r["pass"] - r["formula_pass"]) for r in widths)

    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as fh:
        keys = ["label", "mold", "S_mean_pct", "S_sd_pt", "fin_mean", "fin_mean_minus_target", "fin_sd", "pass", "formula_pass"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        w.writerow({**main_, "formula_pass": main_["formula_pass"]}); w.writerows(rob)
    with open(RES / "by_width.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(widths[0].keys())); w.writeheader(); w.writerows(widths)
    edges = np.round(np.arange(95.0, 105.21, 0.2), 1)
    hist_u, _ = np.histogram(fin, bins=edges)
    hist_n, _ = np.histogram(mold * (1 - Sn), bins=edges)
    with open(DATA / "fin_hist.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["bin_from_mm", "bin_to_mm", "count_uniform_8_12", "count_hill_same_sd"])
        for a, b, c1, c2 in zip(edges[:-1], edges[1:], hist_u, hist_n):
            w.writerow([f"{a:.1f}", f"{b:.1f}", int(c1), int(c2)])

    # 図1：仕上がりの分布
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(fin, bins=edges, color=BLUE, alpha=0.75, label="縮む割合が一様8〜12%")
    ax.hist(mold * (1 - Sn), bins=edges, histtype="step", color=ORANGE, lw=1.6, label="同じ標準偏差の山の形")
    top = 690
    ax.vlines([TARGET - 1, TARGET + 1], 0, top, color=INK, lw=1, ls="--")
    ax.vlines([fin.mean()], 0, top, color=GREEN, lw=1.6)
    ax.text(fin.mean(), top + 10, f"平均 {fin.mean():.3f}mm", color=GREEN, fontsize=9, va="bottom", ha="center")
    ax.text(TARGET + 1.08, top, "許容差\n±1mm", fontsize=9, color=INK, va="top")
    ax.set_ylim(0, 820)
    ax.set_xlabel("仕上がり（mm）")
    ax.set_ylabel("物の数（10,000個のうち）")
    ax.set_title("型111.1111mm：平均は100mm近くでも、端は許容差の外")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_fin_hist.png", SRC)

    # 図2：ばらつきの幅と入る割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    hw = [r["half_width_pt"] for r in widths]
    ax.plot(hw, [100 * r["formula_pass"] for r in widths], color=GRAY, lw=2.5, label="式（0.9÷半分の幅、100%まで）")
    ax.plot(hw, [100 * r["pass"] for r in widths], "o", ms=4, color=BLUE, label="場の10,000個")
    ax.plot([2.0], [100 * main_["pass"]], "o", ms=9, mfc="none", mec=ORANGE, mew=2)
    ax.annotate(f"8〜12%：{100 * main_['pass']:.2f}%", (2.0, 100 * main_["pass"]), xytext=(2.3, 60), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=ORANGE), color=ORANGE)
    ax.set_ylim(0, 105)
    ax.set_xlabel("縮む割合の半分の幅（ポイント、一様に10%±この幅）")
    ax.set_ylabel("許容差±1%に入る割合（%）")
    ax.set_title("ばらつきの幅が0.9ポイントを超えると、入る割合が下がる")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, f"a{NO}_pass_by_width.png", SRC)

    # 図3：置き方ごとの入る割合と仕上がりの平均のずれ
    rowsplot = [main_] + rob
    labels = ["一様8〜12%\n平均で決めた型", "一様8〜12%\n1個ずつの型の平均", "山の形\n（同じ標準偏差）", "一様9〜11%\n平均で決めた型"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    y = np.arange(len(rowsplot))[::-1]
    axes[0].barh(y, [100 * r["pass"] for r in rowsplot], color=[BLUE, LIGHT, ORANGE, GREEN])
    for yy, r in zip(y, rowsplot):
        axes[0].text(100 * r["pass"] + 1, yy, f"{100 * r['pass']:.2f}%", va="center", fontsize=9)
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].set_xlim(0, 110); axes[0].set_xlabel("許容差に入る割合（%）"); axes[0].set_title("入る割合", fontsize=11)
    axes[1].barh(y, [r["fin_mean_minus_target"] for r in rowsplot], color=[BLUE, LIGHT, ORANGE, GREEN])
    for yy, r in zip(y, rowsplot):
        v = r["fin_mean_minus_target"]
        axes[1].text(v + (0.002 if v >= 0 else -0.002), yy, f"{v:+.3f}mm", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    axes[1].axvline(0, color=INK, lw=0.8)
    axes[1].set_yticks(y); axes[1].set_yticklabels([])
    axes[1].set_xlim(-0.05, 0.05); axes[1].set_xlabel("仕上がりの平均−100mm（mm）"); axes[1].set_title("仕上がりの平均のずれ", fontsize=11)
    fig.suptitle("平均のずれは小さく、入る割合はばらつきの形と幅で決まる", fontsize=13)
    fig.tight_layout()
    save(fig, f"a{NO}_compare.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
