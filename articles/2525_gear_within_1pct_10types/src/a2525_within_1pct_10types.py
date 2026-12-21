"""2525 1:3.7から±1%以内に入る2段の組は20種で何通りあり、手持ちを10種に減らすと何通り残るのか？（歯車）

企画144の共通の場（場の種2517）。2段の組（回す側2枚の集まりと回される側2枚の集まり、全部で4枚が別の歯車）を
20種の手持ち（29,070通り）と、共通の場の10種に減らした手持ち（1,260通り）で全部数え上げ、
ずれ＝|r−3.7|÷3.7 が1%以内の組の数を数える。
比べる目安：組の数の割合（1,260÷29,070）を20種の数に掛けた値（推測の目安）。
確かめ：20種から10種をでたらめに選ぶ200通り（np.random.default_rng(2525)、rng.choice(hand, 10, replace=False) を200回）、
幅を±0.5%・±2% に変える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, make_field, trains, dev, field_check, q_inv, FIELD_EXPECTED, TARGET, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2525）。企画144の共通の場（乱数 seed 2517）の手持ち"
TOL = 0.01
TOLS = [0.005, 0.01, 0.02]
N_RANDOM = 200


def near_list(t, tol):
    d = dev(t["r"])
    k = np.where(d <= tol + 1e-15)[0]
    k = k[np.argsort(d[k], kind="stable")]
    return k, d


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    h, h10 = F["hand"], F["hand10"]
    t20, t10 = trains(h, 2), trains(h10, 2)
    k20, d20 = near_list(t20, TOL)
    k10, d10 = near_list(t10, TOL)
    share = len(t10["r"]) / len(t20["r"])
    main_ = {"hand20": [int(x) for x in h], "hand10": [int(x) for x in h10],
             "n_combos_20": int(len(t20["r"])), "n_combos_10": int(len(t10["r"])), "combo_share_10_over_20": share,
             "n_within_1pct_20": int(len(k20)), "n_within_1pct_10": int(len(k10)),
             "guide_expected_10": len(k20) * share,
             "best_dev_pct_20": 100 * float(d20.min()), "best_dev_pct_10": 100 * float(d10.min()),
             "within_10": [{"drv": [int(x) for x in t10["drv"][i]], "dvn": [int(x) for x in t10["dvn"][i]],
                            "r": float(t10["r"][i]), "dev_pct": 100 * float(d10[i])} for i in k10],
             "n_within_1pct_20_using_only_hand10": None}
    # 20種で ±1% に入る組のうち、4枚とも共通の場の10種に入っている組（10種で残る組と同じになるはず）
    in10 = np.isin(t20["drv"][k20], h10).all(axis=1) & np.isin(t20["dvn"][k20], h10).all(axis=1)
    main_["n_within_1pct_20_using_only_hand10"] = int(in10.sum())
    # 20種の ±1% の組で、各歯の数が何組に使われているか（10種に入る歯・入らない歯）
    use = {int(x): int(((t20["drv"][k20] == x).any(axis=1) | (t20["dvn"][k20] == x).any(axis=1)).sum()) for x in h}
    main_["use_count_by_teeth"] = use
    main_["use_mean_in_hand10"] = float(np.mean([use[int(x)] for x in h10]))
    main_["use_mean_not_in_hand10"] = float(np.mean([use[int(x)] for x in h if x not in h10]))
    out["main"] = main_
    print("main", len(k20), len(k10), round(time.time() - t0, 2))

    # ---- 確かめ：でたらめに選んだ10種 200通り ----
    rng = np.random.default_rng(2525)
    rows = []
    for i in range(N_RANDOM):
        sub = np.sort(rng.choice(h, 10, replace=False))
        tx = trains(sub, 2)
        dx = dev(tx["r"])
        rows.append({"i": i + 1, "hand": [int(x) for x in sub],
                     "n": {str(tol): int((dx <= tol + 1e-15).sum()) for tol in TOLS},
                     "best_dev_pct": 100 * float(dx.min())})
    cnt = np.array([r["n"][str(TOL)] for r in rows])
    best = np.array([r["best_dev_pct"] for r in rows])
    rand = {"n": N_RANDOM, "mean": float(cnt.mean()), "q10": float(q_inv(cnt, 0.1)), "q50": float(q_inv(cnt, 0.5)),
            "q90": float(q_inv(cnt, 0.9)), "min": int(cnt.min()), "max": int(cnt.max()),
            "n_zero": int((cnt == 0).sum()), "n_le_1": int((cnt <= 1).sum()),
            "share_le_1_pct": 100 * float(np.mean(cnt <= 1)),
            "share_lt_field_pct": 100 * float(np.mean(cnt < len(k10))),
            "best_dev_pct_mean": float(best.mean()), "best_dev_pct_q50": float(q_inv(best, 0.5)),
            "share_best_dev_gt_field_pct": 100 * float(np.mean(best > 100 * d10.min() + 1e-12)),
            "hist": {str(v): int((cnt == v).sum()) for v in range(int(cnt.max()) + 1)}}
    for tol in TOLS:
        c = np.array([r["n"][str(tol)] for r in rows])
        rand[f"mean_tol_{tol}"] = float(c.mean())
    out["random10"] = rand
    print("random", round(time.time() - t0, 2))

    # ---- 確かめ：幅を変える ----
    tolrows = []
    for tol in TOLS:
        n20 = int((d20 <= tol + 1e-15).sum()); n10 = int((d10 <= tol + 1e-15).sum())
        c = np.array([r["n"][str(tol)] for r in rows])
        tolrows.append({"tol_pct": 100 * tol, "n20": n20, "n10_field": n10, "guide_10": n20 * share,
                        "random10_mean": float(c.mean()), "random10_q10": float(q_inv(c, 0.1)),
                        "random10_q50": float(q_inv(c, 0.5)), "random10_q90": float(q_inv(c, 0.9)),
                        "random10_zero": int((c == 0).sum())})
    out["by_tol"] = tolrows

    # ---- 書き出し ----
    with open(RES / "a2525_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_tol.csv", "w", encoding="utf-8") as f:
        ks = list(tolrows[0].keys()); f.write(",".join(ks) + "\n")
        for x in tolrows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "within_1pct_20.csv", "w", encoding="utf-8") as f:
        f.write("rank,drv1,drv2,dvn1,dvn2,num,den,r,dev_pct,all_in_hand10\n")
        for j, i in enumerate(k20):
            a, b = t20["drv"][i], t20["dvn"][i]
            f.write(f"{j + 1},{a[0]},{a[1]},{b[0]},{b[1]},{t20['num'][i]},{t20['den'][i]},{t20['r'][i]:.6f},"
                    f"{100 * d20[i]:.6f},{int(in10[j])}\n")
    with open(DATA / "random10_counts.csv", "w", encoding="utf-8") as f:
        f.write("i,hand10," + ",".join(f"n_tol_{100 * t:g}pct" for t in TOLS) + ",best_dev_pct\n")
        for r in rows:
            f.write(f"{r['i']},{' '.join(map(str, r['hand']))}," + ",".join(str(r["n"][str(t)]) for t in TOLS)
                    + f",{r['best_dev_pct']:.6f}\n")

    # ---- 図1：でたらめな10種200通りの ±1% の組の数 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    vals = np.arange(int(cnt.max()) + 1)
    hv = np.array([(cnt == v).sum() for v in vals])
    cols = [ORANGE if v == len(k10) else LIGHT for v in vals]
    ax.bar(vals, hv, color=cols, edgecolor="white", width=0.8)
    ax.axvline(rand["mean"], color=BLUE, lw=1.5, ls="--")
    ax.text(rand["mean"] + 0.15, hv.max() * 1.18, f"200通りの平均 {round_half_up(rand['mean'], 2):.2f}", color=BLUE, fontsize=9, va="top",
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.axvline(main_["guide_expected_10"], color=GRAY, lw=1.2, ls=":")
    ax.text(main_["guide_expected_10"] + 0.15, hv.max() * 1.07, f"組の数の割合での目安 {round_half_up(main_['guide_expected_10'], 2):.2f}",
            color=GRAY, fontsize=9, va="top", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.annotate(f"共通の場の10種：{len(k10)}通り", xy=(len(k10), hv[len(k10)]), xytext=(len(k10) - 1.2, hv.max() * 0.62),
                color=ORANGE, fontsize=9, arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.set_xticks(vals)
    ax.set_ylim(0, hv.max() * 1.22)
    ax.set_xlabel("10種の手持ちで、1:3.7 から±1% 以内に入る2段の組の数")
    ax.set_ylabel("手持ちの数（200通りのうち）")
    ax.set_title("20種から10種をでたらめに選んだ200通りで、±1% に入る2段の組の数")
    save(fig, "a2525_random10_hist.png", SRC)

    # ---- 図2：3.7 の近くの比（20種と10種） ----
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    m20 = d20 <= 0.03; m10 = d10 <= 0.03
    jit = lambda n: (np.arange(n) % 7 - 3) / 6 * 0.5 + 0.5  # 図の点を上下に散らすだけ（乱数は使わない）
    ax.scatter(t20["r"][m20], 1 + 0.25 * (jit(m20.sum()) - 0.5), s=9, color=BLUE, alpha=0.6, label="20種（29,070通り）")
    ax.scatter(t10["r"][m10], 0 + 0.25 * (jit(m10.sum()) - 0.5), s=22, color=ORANGE, label="共通の場の10種（1,260通り）")
    ax.axvspan(TARGET * 0.99, TARGET * 1.01, color=GREEN, alpha=0.12, lw=0)
    ax.axvline(TARGET, color=GREEN, lw=1)
    ax.text(TARGET, 1.55, "±1%", color=GREEN, ha="center", fontsize=9,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"), zorder=4)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["10種", "20種"]); ax.set_ylim(-0.5, 2.0)
    ax.set_xlabel("2段の組の比 r（3.7 の±3% の範囲だけ）")
    ax.set_title(f"±1% に入る組：20種で{len(k20)}通り、10種で{len(k10)}通り")
    ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    save(fig, "a2525_near_target.png", SRC)

    # ---- 図3：幅ごとの組の数 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    x = np.arange(len(TOLS)); w = 0.26
    b1 = ax.bar(x - w, [r["n20"] for r in tolrows], w, color=BLUE, label="20種")
    b2 = ax.bar(x, [r["random10_mean"] for r in tolrows], w, color=LIGHT, label="でたらめな10種200通りの平均")
    b3 = ax.bar(x + w, [r["n10_field"] for r in tolrows], w, color=ORANGE, label="共通の場の10種")
    for bars, fmt in ((b1, "{:.0f}"), (b2, "{:.2f}"), (b3, "{:.0f}")):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3, fmt.format(round_half_up(b.get_height(), 2)), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"±{100 * t:g}%" for t in TOLS])
    ax.set_ylabel("1:3.7 の幅に入る2段の組の数")
    ax.set_title("幅を変えたときの組の数（20種と10種）")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_ylim(0, max(r["n20"] for r in tolrows) * 1.12)
    save(fig, "a2525_by_tol.png", SRC)

    out_sec = round(time.time() - t0, 1)
    print("done", out_sec)


if __name__ == "__main__":
    main()
