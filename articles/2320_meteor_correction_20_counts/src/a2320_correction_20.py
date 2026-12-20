"""2320 数えた数を高さ・明るさ・雲で割り戻すと、20個しか数えていない時間の割り戻した数はどれだけ振れるのか？（流れ星の数）

企画127の共通の場（場の種2313、1,000組×10夜）をそのまま使う。夜ごとの見える限界の明るさ・雲もそのまま。群れの星だけを数える。
観察会の記録（10人の誰か1人でも）の1時間ごとの数 N を、
  割り戻した数＝N÷(sin h（その時間の中ほど）×2.5^(LM−6.5)×(1−雲の割合)×coverage_group())
とする。本当の数＝その時間の60分の A_k(t)（分の中ほど）の平均。N＝20 の時間を集め、割り戻した数÷本当の数の分布を出す。
確かめ：N＝5、N＝18〜22、N＝40〜50、雲のない夜（1・5・10）だけ、割り戻しの見込み（本当の数×割る数）が18〜22の時間で選ぶ。
この場面は場面の乱数を使わない（記事の種2320は使わない）。
"""
import json
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, seen_matrix, sin_alt, activity, hours_from_midnight, coverage_group, field_check, q_inv,
                    FIELD_EXPECTED, PEAK_PER_NIGHT, LM_PER_NIGHT, CLOUD_PER_NIGHT, NIGHTS, MINUTES, R_POP, LM_REF, T0_H,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2320
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の流れ星の観察会、共通の場（1,000組×10夜、乱数 seed 2313）"
TM = hours_from_midnight(np.arange(MINUTES) + 0.5)


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"n_hours": int(len(x)), "mean": float(x.mean()), "sd": float(x.std()), "q10": float(q_inv(x, 0.1)),
            "q50": float(q_inv(x, 0.5)), "q90": float(q_inv(x, 0.9)), "min": float(x.min()), "max": float(x.max())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    F = coverage_group()
    mids = T0_H + np.arange(8) + 0.5
    fac = np.array([[sin_alt(m) * R_POP ** (LM_PER_NIGHT[k] - LM_REF) * (1 - CLOUD_PER_NIGHT[k]) * F for m in mids]
                    for k in range(NIGHTS)])                                     # 夜×時間の割る数
    true = np.array([activity(TM, PEAK_PER_NIGHT[k]).reshape(8, 60).mean(1) for k in range(NIGHTS)])   # 夜×時間の本当の数
    N = np.zeros((1000, NIGHTS, 8), dtype=int)
    for r, nights in enumerate(iter_field()):
        for k, nt in enumerate(nights):
            visible, seen = seen_matrix(nt, LM_PER_NIGHT[k], CLOUD_PER_NIGHT[k])
            m = seen.any(1) & nt["shower"]
            N[r, k] = np.bincount((nt["minute"][m] // 60).astype(int), minlength=8)[:8]
    print("field", round(time.time() - t0, 1))

    corr = N / fac[None]                     # 割り戻した数
    ratio = corr / true[None]                # 割り戻した数÷本当の数
    expN = (true * fac)[None].repeat(1000, 0)   # 割り戻しの式どおりなら数えるはずの数（本当の数×割る数）
    kk = np.broadcast_to(np.arange(NIGHTS)[None, :, None], N.shape)
    ii = np.broadcast_to(np.arange(8)[None, None, :], N.shape)

    sel = {}
    for nm, m in [("n20", N == 20), ("n5", N == 5), ("n18_22", (N >= 18) & (N <= 22)), ("n40_50", (N >= 40) & (N <= 50)),
                  ("exp18_22", (expN >= 18) & (expN <= 22))]:
        sel[nm] = summ(ratio[m])
        sel[nm]["corrected_q10"] = float(q_inv(corr[m], 0.1)); sel[nm]["corrected_q90"] = float(q_inv(corr[m], 0.9))
        sel[nm]["true_mean"] = float(true[None].repeat(1000, 0)[m].mean())
        sel[nm]["hours_by_night"] = np.bincount(kk[m], minlength=NIGHTS).tolist()
        sel[nm]["hours_by_hour"] = np.bincount(ii[m], minlength=8).tolist()
        sel[nm]["share_ratio_within_20pct"] = float(np.mean(np.abs(ratio[m] - 1) <= 0.2))
    # 雲のない夜（1・5・10）と、夜ごと・時間ごとの合計どうしの比（割り戻しそのものの片寄り）
    clear = [k for k in range(NIGHTS) if CLOUD_PER_NIGHT[k] == 0]
    tr = true[None].repeat(1000, 0)
    by_night = [{"night": k + 1, "peak": PEAK_PER_NIGHT[k], "lm": LM_PER_NIGHT[k], "cloud": CLOUD_PER_NIGHT[k],
                 "ratio_of_sums": float(corr[:, k].sum() / tr[:, k].sum()), "hours_n20": int((N[:, k] == 20).sum()),
                 "mean_n_per_hour": float(N[:, k].mean())} for k in range(NIGHTS)]
    by_hour = [{"hour_index": i, "hour": f"{(20 + i) % 24}時台", "sin_alt_mid": float(sin_alt(mids[i])),
                "ratio_of_sums": float(corr[:, :, i].sum() / tr[:, :, i].sum()),
                "ratio_of_sums_clear_nights": float(corr[:, clear, i].sum() / tr[:, clear, i].sum()),
                "hours_n20": int((N[:, :, i] == 20).sum())} for i in range(8)]
    # N ごとの割り戻した数÷本当の数（N＝1〜60）
    by_n = []
    for n in range(1, 61):
        m = N == n
        if m.sum() >= 20:
            x = ratio[m]
            by_n.append({"n": n, "n_hours": int(m.sum()), "mean": float(x.mean()), "q10": float(q_inv(x, 0.1)),
                         "q90": float(q_inv(x, 0.9)), "sd": float(x.std())})
    # 割り戻しの見込み（expN）で区切った場合
    by_exp = []
    for lo in range(0, 60, 4):
        m = (expN >= lo) & (expN < lo + 4)
        if m.sum() >= 20:
            x = ratio[m]
            by_exp.append({"exp_lo": lo, "exp_hi": lo + 4, "n_hours": int(m.sum()), "mean": float(x.mean()),
                           "q10": float(q_inv(x, 0.1)), "q90": float(q_inv(x, 0.9))})
    out["main"] = {"coverage_group_formula": F, "random_only_rel_sd_n20": 1 / math.sqrt(20), "random_only_rel_sd_n5": 1 / math.sqrt(5),
                   "selected": sel, "all_hours_ratio_of_sums": float(corr.sum() / tr.sum()),
                   "clear_nights_ratio_of_sums": float(corr[:, clear].sum() / tr[:, clear].sum()),
                   "cloudy_nights_ratio_of_sums": float(np.delete(corr, clear, 1).sum() / np.delete(tr, clear, 1).sum()),
                   "factor_by_night_hour": fac.tolist(), "true_by_night_hour": true.tolist()}
    out["by_night"] = by_night; out["by_hour"] = by_hour

    # ---- 書き出し ----
    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_n.csv", by_n)
    wcsv(RES / "by_expected.csv", by_exp)
    wcsv(RES / "by_night.csv", by_night)
    wcsv(RES / "by_hour.csv", by_hour)
    m20 = N == 20
    r20 = ratio[m20]
    bins = np.arange(0.3, 2.01, 0.05)
    h20 = np.histogram(np.clip(r20, 0.3, 1.999), bins)[0]
    wcsv(DATA / "ratio_hist_n20.csv", [{"bin_lo": float(round(bins[i], 2)), "bin_hi": float(round(bins[i + 1], 2)), "hours": int(h20[i])}
                                       for i in range(len(bins) - 1)])
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：N＝20 の時間の、割り戻した数÷本当の数 ----
    s = sel["n20"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ctr = (bins[:-1] + bins[1:]) / 2
    ax.bar(ctr, h20, width=0.05, color=BLUE, edgecolor="white", lw=0.4)
    for v, lab, col in [(s["q10"], f"10%点 {s['q10']:.3f}", GRAY), (s["q90"], f"90%点 {s['q90']:.3f}", GRAY), (1.0, "本当の数と同じ", INK)]:
        ax.axvline(v, color=col, ls="--", lw=1)
        ax.text(v + 0.01, h20.max() * (1.04 if v != 1.0 else 1.12), lab, fontsize=8.5, color=col)
    ax.set_ylim(0, h20.max() * 1.22); ax.set_xlim(0.3, 2.0)
    ax.set_xlabel("割り戻した数÷本当の数"); ax.set_ylabel("時間の数")
    ax.set_title(f"20個だった{s['n_hours']:,}時間の割り戻した数（平均{s['mean']:.3f}倍）")
    save(fig, f"a{NO}_ratio_n20.png", SRC + "。観察会の記録（10人の誰か1人でも）。2倍以上の時間は右端の幅に入れた")

    # ---- 図2：数えた数 N で選ぶか、見込みで選ぶか ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    nn = np.array([b["n"] for b in by_n])
    ax.fill_between(nn, [b["q10"] for b in by_n], [b["q90"] for b in by_n], color=LIGHT, alpha=0.7, label="数えた数で選んだ時間の10%点〜90%点")
    ax.plot(nn, [b["mean"] for b in by_n], "-", color=BLUE, lw=2, label="数えた数で選んだ時間の平均")
    ex = np.array([(b["exp_lo"] + b["exp_hi"]) / 2 for b in by_exp])
    ax.plot(ex, [b["mean"] for b in by_exp], "o--", color=ORANGE, ms=4, label="見込み（本当の数×割る数）で選んだ時間の平均")
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.axvline(20, color=GRAY, ls=":", lw=1)
    ax.set_xlabel("1時間に数えた数（橙は見込みの数、4個ずつの区切りの中ほど）"); ax.set_ylabel("割り戻した数÷本当の数")
    ax.set_xlim(0, 61); ax.set_ylim(0, 2.5)
    ax.set_title("数えた数で選ぶと平均が1から外れ、見込みで選ぶと1に近い")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    save(fig, f"a{NO}_by_count.png", SRC + "。N ごとに20時間以上ある所だけ")

    # ---- 図3：夜ごと・時間ごとの合計どうしの比 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [10, 8]})
    ax = axes[0]
    x = np.arange(NIGHTS)
    v = [b["ratio_of_sums"] for b in by_night]
    for xi, vv in zip(x, v):
        ax.plot([xi], [vv], "o", color=GREEN if CLOUD_PER_NIGHT[xi] == 0 else BLUE, ms=7)
        ax.text(xi, vv + 0.004, f"{vv:.3f}", ha="center", fontsize=7.5)
    ax.plot([], [], "o", color=GREEN, label="雲のない夜"); ax.plot([], [], "o", color=BLUE, label="雲のある夜")
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"夜{k + 1}\n雲{CLOUD_PER_NIGHT[k]:.1f}\n{LM_PER_NIGHT[k]:.1f}等" for k in range(NIGHTS)], fontsize=7.5)
    ax.set_ylim(0.96, 1.05); ax.set_ylabel("割り戻した数の合計÷本当の数の合計")
    ax.set_title("夜ごと", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    ax = axes[1]
    v = [b["ratio_of_sums"] for b in by_hour]; vc = [b["ratio_of_sums_clear_nights"] for b in by_hour]
    hx = np.arange(8)
    ax.plot(hx, v, "o-", color=BLUE, label="10夜すべて"); ax.plot(hx, vc, "s--", color=GREEN, label="雲のない夜だけ")
    ax.axhline(1.0, color=INK, lw=0.8)
    ax.set_xticks(hx); ax.set_xticklabels([f"{(20 + i) % 24}時台" for i in hx], fontsize=8, rotation=45)
    ax.set_ylim(0.96, 1.05); ax.set_title("時間ごと", fontsize=11.5)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    fig.suptitle("合計どうしで比べると、割り戻しと本当の数の違いは4%未満", y=1.02)
    save(fig, f"a{NO}_ratio_of_sums.png", SRC + "。8時間すべて（数が0の時間も入れる）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
