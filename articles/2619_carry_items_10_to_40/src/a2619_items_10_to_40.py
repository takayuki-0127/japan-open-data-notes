"""2619 物を10種から40種に増やすと、全部の組を調べる数は何倍になり、重さごとの表を作って調べるやり方の手間は何倍で済むのか？（持ち物の重さ）

企画152の共通の場の作り（make_field）で、物40種の組10,000通りを make_field(seed=2619, n=40) で作り、
先頭の10・20・30・40種を使う。上限50。
式どおりの値：全部の組を調べる数＝2^n、表の手間＝表のます目の数 n×(上限＋1)。
新しく数える量：上限に収まる選び方の数（重さちょうど c の選び方の数を表で数えて c＝0〜上限で足す。何も持たないも1通り）。
確かめ：途中の種類の数（1〜40種）、上限20・120、物10種は全部の組（2^10）を数えて一致、物20種は最初の5組で全部の組を数えて一致、
最良の働きの合計を表と全部の組（物20種、最初の3組）で照らす。かかった秒は毎回変わるので results に入れない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, dp_best, field_check, q_inv, round_half_up, brute_best,
                    FIELD_EXPECTED, W_CAP, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2619
NS = (10, 20, 30, 40)
CAPS = (20, 50, 120)
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画152の共通の場の作り、物40種の組は乱数 seed {NO}"


def count_ways(wu, cap):
    """重さちょうど c の選び方の数を、物を1つずつ足して数える（int64、2^40 までなら桁あふれしない）。
    物 i を足したあとの「上限に収まる選び方の数」を各組について返す（N×n）"""
    N, n = wu.shape
    ways = np.zeros((N, cap + 1), dtype=np.int64); ways[:, 0] = 1
    cs = np.arange(cap + 1)
    feas = np.zeros((N, n), dtype=np.int64)
    for i in range(n):
        idx = cs[None, :] - wu[:, i:i + 1]
        add = np.take_along_axis(ways, np.clip(idx, 0, None), axis=1) * (idx >= 0)
        ways = ways + add
        feas[:, i] = ways.sum(1)
    return feas


def brute_count(w, cap):
    """1つの組の、上限に収まる選び方の数を全部の組（2^n）で数える（確かめ用）"""
    n = len(w)
    m = np.arange(1 << n, dtype=np.int64)
    tot = np.zeros(1 << n, dtype=np.int64)
    for i in range(n):
        tot += ((m >> i) & 1) * int(w[i])
    return int((tot <= cap).sum())


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field(seed=NO, n=40)
    wu, v = F["wu"], F["v"]

    # ---- 式どおりの値 ----
    formula = {"all_subsets": {str(n): 2 ** n for n in NS},
               "table_cells_cap50": {str(n): n * (W_CAP + 1) for n in NS},
               "all_subsets_ratio_10_40": 2 ** 40 // 2 ** 10,
               "table_cells_ratio_10_40": (40 * (W_CAP + 1)) / (10 * (W_CAP + 1))}
    out["formula"] = formula

    # ---- 新しく数える：上限に収まる選び方の数 ----
    feas = {cap: count_ways(wu, cap) for cap in CAPS}
    main_ = {}
    for cap in CAPS:
        fc = feas[cap]
        r = fc[:, 39] / fc[:, 9]
        main_[f"cap{cap}"] = {
            "feasible_mean": {str(n): float(fc[:, n - 1].mean()) for n in NS},
            "feasible_median": {str(n): float(q_inv(fc[:, n - 1], 0.5)) for n in NS},
            "feasible_min": {str(n): int(fc[:, n - 1].min()) for n in NS},
            "feasible_max": {str(n): int(fc[:, n - 1].max()) for n in NS},
            "share_of_all_subsets_mean_pct": {str(n): float(fc[:, n - 1].mean() / 2 ** n * 100) for n in NS},
            "ratio_of_means_10_40": float(fc[:, 39].mean() / fc[:, 9].mean()),
            "ratio_per_set_median_10_40": float(q_inv(r, 0.5)),
            "ratio_per_set_q10_10_40": float(q_inv(r, 0.1)),
            "ratio_per_set_q90_10_40": float(q_inv(r, 0.9)),
            "ratio_of_means_steps": {f"{a}_{b}": float(fc[:, b - 1].mean() / fc[:, a - 1].mean())
                                     for a, b in ((10, 20), (20, 30), (30, 40))},
            "table_cells_10_40": [10 * (cap + 1), 40 * (cap + 1)],
        }
    out["main"] = main_
    print("count", round(time.time() - t0, 1))

    # ---- 確かめ：全部の組で数え直す ----
    chk10 = np.array([brute_count(F["w"][k, :10], W_CAP) for k in range(F["w"].shape[0])])
    chk = {"n10_all_sets_equal": bool(np.all(chk10 == feas[W_CAP][:, 9])), "n10_sets_checked": int(len(chk10)),
           "n20_first5": [{"set_no": k + 1, "table": int(feas[W_CAP][k, 19]), "brute": brute_count(F["w"][k, :20], W_CAP)}
                          for k in range(5)]}
    # 最良の働きの合計：表と全部の組（物20種、最初の3組）
    best20, _ = dp_best(wu[:, :20], v[:, :20], W_CAP, keep=False)
    chk["best_n20_first3"] = [{"set_no": k + 1, "table": float(best20[k, W_CAP]),
                               "brute": float(brute_best(F["w"][k, :20], v[k, :20], W_CAP))} for k in range(3)]
    best_by_n = {}
    for n in NS:
        bn, _ = dp_best(wu[:, :n], v[:, :n], W_CAP, keep=False)
        best_by_n[str(n)] = float(bn[:, W_CAP].mean())
    chk["best_mean_by_n_cap50"] = best_by_n
    out["check"] = chk
    print("check", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "by_items.csv", "w", encoding="utf-8") as f:
        f.write("n_items,all_subsets,table_cells_cap50," + ",".join(f"feasible_mean_cap{c}" for c in CAPS)
                + ",feasible_median_cap50\n")
        for n in range(1, 41):
            f.write(f"{n},{2 ** n},{n * (W_CAP + 1)}," + ",".join(f"{feas[c][:, n - 1].mean():.6f}" for c in CAPS)
                    + f",{float(q_inv(feas[W_CAP][:, n - 1], 0.5)):.6f}\n")
    r50 = feas[W_CAP][:, 39] / feas[W_CAP][:, 9]
    with open(DATA / "sets_feasible_cap50.csv", "w", encoding="utf-8") as f:
        f.write("set_no,feasible_n10,feasible_n20,feasible_n30,feasible_n40,ratio_40_over_10\n")
        for k in range(len(r50)):
            fc = feas[W_CAP][k]
            f.write(f"{k + 1},{fc[9]},{fc[19]},{fc[29]},{fc[39]},{r50[k]:.6f}\n")

    # ---- 図1：10種を1とした倍率 ----
    nn = np.arange(10, 41)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    a = 2.0 ** (nn - 10)
    b = feas[W_CAP][:, nn - 1].mean(0) / feas[W_CAP][:, 9].mean()
    c = nn / 10
    ax.plot(nn, a, color=GRAY, lw=2, label="全部の組の数 2^n（式）")
    ax.plot(nn, b, color=BLUE, lw=2, label="上限50に収まる選び方の数（平均どうし、数えた値）")
    ax.plot(nn, c, color=ORANGE, lw=2, label="表のます目の数 n×51（式）")
    ax.set_yscale("log"); ax.set_xlim(10, 40.5)
    for y, col, t in ((a[-1], GRAY, f"{2 ** 30:,}倍"), (b[-1], BLUE, f"{round_half_up(b[-1], 3):,.3f}倍"), (c[-1], ORANGE, "4倍")):
        ax.text(40.3, y, t, color=col, fontsize=9, va="center", ha="left")
    ax.set_xlabel("物の種類の数 n"); ax.set_ylabel("物10種のときの何倍か（対数の目盛り）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("物を10種から40種に増やしたときの増え方（上限50）")
    save(fig, f"a{NO}_growth.png", SRC + "。選び方の数は10,000組の平均")

    # ---- 図2：組ごとの倍率（40種÷10種） ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lr = np.log10(r50)
    ax.hist(lr, bins=np.arange(np.floor(lr.min() * 4) / 4, lr.max() + 0.1, 0.1), color=BLUE)
    med = q_inv(r50, 0.5)
    ax.axvline(np.log10(med), color=ORANGE, lw=1.5)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    ax.text(np.log10(med), ax.get_ylim()[1] * 0.97, f"中央値 {round_half_up(med, 3):,.3f}倍", color=ORANGE, fontsize=9,
            ha="center", va="top", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ticks = [10, 100, 1000, 10000, 100000]
    ax.set_xticks([np.log10(t) for t in ticks if lr.min() - 0.3 <= np.log10(t) <= lr.max() + 0.3])
    ax.set_xticklabels([f"{t:,}" for t in ticks if lr.min() - 0.3 <= np.log10(t) <= lr.max() + 0.3])
    ax.set_xlabel("上限50に収まる選び方の数：40種÷10種（倍、対数の目盛り）"); ax.set_ylabel("組の数（10,000組のうち）")
    ax.set_title("組ごとの倍率は大きく散らばる")
    save(fig, f"a{NO}_ratio_hist.png", SRC)

    # ---- 図3：上限ごと ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for cap, col in zip(CAPS, (LIGHT, BLUE, INK)):
        ax.plot(np.arange(1, 41), feas[cap].mean(0), color=col, lw=2, label=f"上限{cap}")
    ax.plot(np.arange(1, 41), 2.0 ** np.arange(1, 41), color=GRAY, lw=1.2, ls="--", label="全部の組の数 2^n")
    ax.set_yscale("log"); ax.set_xlim(1, 40)
    ax.set_xlabel("物の種類の数 n"); ax.set_ylabel("上限に収まる選び方の数（平均、対数の目盛り）")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("上限が大きいほど収まる選び方は多い（物が少ないうちは 2^n と重なる）", fontsize=12)
    save(fig, f"a{NO}_by_cap.png", SRC + "。何も持たない選び方も1通りに数える")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
