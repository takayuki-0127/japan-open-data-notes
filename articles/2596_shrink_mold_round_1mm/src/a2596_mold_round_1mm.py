"""2596 長さ200mmの物で許容差±1%は±2mmなのに、型の寸法を1mm単位で丸めると、許容差から外れる割合は何ポイント増えるのか？（縮みの見込み）

企画150の共通の場（場の種2589）の10,000個の縮み（縦）をそのまま使う。狙い200mm、許容差±2mm（±1%）。
型＝200÷0.846＝236.4066mm を四捨五入で236mm にし、外れる割合を比べる。
確かめ：狙い150〜250mm を1mm おきに並べる（許容差はそれぞれ±1%）、0.5mm 単位で丸める。
この場面は場面の乱数を使わない（場面の種2596は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, shrink, finish, mold_div, pass_rate, field_check, FIELD_EXPECTED, S_TOTAL,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2596
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画150の共通の場（乱数 seed 2589）"
TARGET8 = 200.0


def round_to(x, unit):
    return np.floor(x / unit + 0.5) * unit


def case(d, fx, target, unit):
    m = mold_div(target, S_TOTAL)
    mr = float(round_to(m, unit))
    f, fr = finish(m, d, fx), finish(mr, d, fx)
    o, orr = 1 - pass_rate(f, target), 1 - pass_rate(fr, target)
    lim = target * 0.01 + 1e-12
    return {"target": target, "unit_mm": unit, "mold": float(m), "mold_round": mr, "mold_diff": mr - float(m),
            "fin_shift_formula": mr * (1 - S_TOTAL) - target, "fin_mean_exact": float(f.mean()), "fin_mean_round": float(fr.mean()),
            "out_exact": o, "out_round": orr, "inc_pt": 100 * (orr - o),
            "out_short_round": float(np.mean(fr < target - lim)), "out_long_round": float(np.mean(fr > target + lim)),
            "out_short_exact": float(np.mean(f < target - lim)), "out_long_exact": float(np.mean(f > target + lim))}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    P = make_field()
    d, fx, _ = shrink(P)

    m1 = case(d, fx, TARGET8, 1.0)
    m05 = case(d, fx, TARGET8, 0.5)
    out["main"] = m1
    out["main_half_mm"] = m05

    rows = []
    for L in range(150, 251):
        a, b = case(d, fx, float(L), 1.0), case(d, fx, float(L), 0.5)
        rows.append({"target": L, "mold": a["mold"], "mold_round_1": a["mold_round"], "mold_round_05": b["mold_round"],
                     "fin_shift_1": a["fin_shift_formula"], "fin_shift_05": b["fin_shift_formula"],
                     "out_exact": a["out_exact"], "out_round_1": a["out_round"], "out_round_05": b["out_round"],
                     "inc_pt_1": a["inc_pt"], "inc_pt_05": b["inc_pt"],
                     "rel_shift_1": a["fin_shift_formula"] / (L * 0.01), "rel_shift_05": b["fin_shift_formula"] / (L * 0.01)})
    inc1 = np.array([r["inc_pt_1"] for r in rows]); inc05 = np.array([r["inc_pt_05"] for r in rows])
    sh1 = np.array([r["fin_shift_1"] for r in rows]); sh05 = np.array([r["fin_shift_05"] for r in rows])
    i1, i05 = int(np.argmax(inc1)), int(np.argmax(inc05))
    out["range_150_250"] = {
        "n_targets": len(rows),
        "inc_mean_pt_1": float(inc1.mean()), "inc_max_pt_1": float(inc1.max()), "inc_max_target_1": rows[i1]["target"],
        "inc_min_pt_1": float(inc1.min()),
        "inc_mean_pt_05": float(inc05.mean()), "inc_max_pt_05": float(inc05.max()), "inc_max_target_05": rows[i05]["target"],
        "inc_min_pt_05": float(inc05.min()),
        "shift_absmax_1": float(np.abs(sh1).max()), "shift_absmax_05": float(np.abs(sh05).max()),
        "shift_absmean_1": float(np.abs(sh1).mean()), "shift_absmean_05": float(np.abs(sh05).mean()),
        "out_exact_mean": float(np.mean([r["out_exact"] for r in rows])),
        "out_exact_min": float(np.min([r["out_exact"] for r in rows])), "out_exact_max": float(np.max([r["out_exact"] for r in rows])),
        "share_inc_over_1pt_1": float(np.mean(inc1 > 1.0)), "share_inc_over_1pt_05": float(np.mean(inc05 > 1.0)),
    }
    neg, pos = sh1 < 0, sh1 > 0
    out["range_150_250"].update({"n_shift_neg_1": int(neg.sum()), "n_shift_pos_1": int(pos.sum()),
                                 "inc_mean_pt_1_shift_neg": float(inc1[neg].mean()), "inc_mean_pt_1_shift_pos": float(inc1[pos].mean()),
                                 "absshift_mean_1_neg": float(np.abs(sh1[neg]).mean()), "absshift_mean_1_pos": float(np.abs(sh1[pos]).mean())})
    out["max_case_1"] = rows[i1]

    # 確かめ：場を作り直す（make_field(seed=259601〜259605)）。短い側・長い側に動いた狙いの増えの平均
    rob = []
    for k in range(1, 6):
        Q = make_field(seed=NO * 100 + k)
        dq, fq, _ = shrink(Q)
        incq = np.array([case(dq, fq, float(L), 1.0)["inc_pt"] for L in range(150, 251)])
        rob.append({"field_seed": NO * 100 + k, "inc_mean_pt_1": float(incq.mean()),
                    "inc_mean_pt_1_shift_neg": float(incq[neg].mean()), "inc_mean_pt_1_shift_pos": float(incq[pos].mean()),
                    "inc_max_pt_1": float(incq.max())})
    out["robust_fields"] = rob

    with open(RES / "by_target_150_250.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(RES / "robust_fields.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rob[0].keys())); w.writeheader(); w.writerows(rob)
    with open(RES / "main_200.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(m1.keys())); w.writeheader(); w.writerows([m1, m05])
    f_ex, f_r = finish(m1["mold"], d, fx), finish(m1["mold_round"], d, fx)
    edges = np.round(np.arange(192.0, 208.01, 0.2), 1)
    h1, _ = np.histogram(f_ex, bins=edges); h2, _ = np.histogram(f_r, bins=edges)
    with open(DATA / "fin_hist_200.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["bin_from_mm", "bin_to_mm", "count_mold_236.4066", "count_mold_236"])
        for a, b, c1, c2 in zip(edges[:-1], edges[1:], h1, h2):
            w.writerow([f"{a:.1f}", f"{b:.1f}", int(c1), int(c2)])

    # 図1：仕上がりの分布（型を丸める前と後）
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(f_ex, bins=edges, color=LIGHT, label=f"型 {m1['mold']:.4f}mm（丸めない）")
    ax.hist(f_r, bins=edges, histtype="step", color=ORANGE, lw=1.6, label=f"型 {m1['mold_round']:.0f}mm（1mm 単位に丸めた）")
    top = ax.get_ylim()[1]
    ax.vlines([198, 202], 0, top * 0.92, color=INK, lw=1, ls="--")
    ax.text(202.1, top * 0.92, "許容差\n±2mm", fontsize=9, va="top")
    ax.set_ylim(0, top * 1.12)
    ax.set_xlabel("仕上がり（mm、狙い200mm）")
    ax.set_ylabel("物の数（10,000個のうち）")
    ax.set_title(f"型を236mm に丸めると、仕上がりの平均が{-m1['fin_shift_formula']:.3f}mm 短い側へずれる")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_fin_hist_200.png", SRC)

    # 図2：狙いごとの外れの増え
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    tg = [r["target"] for r in rows]
    ax.plot(tg, inc1, "-", color=ORANGE, lw=1.4, label="1mm 単位に丸める")
    ax.plot(tg, inc05, "-", color=BLUE, lw=1.4, label="0.5mm 単位に丸める")
    ax.plot([200], [m1["inc_pt"]], "o", ms=8, mfc="none", mec=INK, mew=1.6)
    ax.annotate(f"200mm：+{m1['inc_pt']:.2f}ポイント", (200, m1["inc_pt"]), xytext=(207, 2.3), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=INK))
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("仕上がりの狙い（mm、許容差は±1%）")
    ax.set_ylabel("外れる割合の増え（ポイント）")
    ax.set_title(f"1mm 単位の丸めの増えは、狙いの長さで{inc1.min():+.2f}〜{inc1.max():+.2f}ポイント")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_inc_by_target.png", SRC)

    # 図3：丸めで動いた仕上がりのずれ（許容差の片側の幅に対する割合）と外れの増え
    rel1 = np.abs([r["rel_shift_1"] for r in rows]); rel05 = np.abs([r["rel_shift_05"] for r in rows])
    out["range_150_250"]["rel_shift_absmax_1"] = float(rel1.max())
    out["range_150_250"]["rel_shift_absmax_05"] = float(rel05.max())
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.scatter(100 * rel1, inc1, s=16, color=ORANGE, label="1mm 単位")
    ax.scatter(100 * rel05, inc05, s=16, color=BLUE, marker="s", label="0.5mm 単位")
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlim(left=0)
    ax.set_xlabel("丸めで動いた仕上がりの平均の大きさ（許容差の片側の幅に対する%）")
    ax.set_ylabel("外れる割合の増え（ポイント）")
    ax.set_title("許容差に対して仕上がりが大きく動く狙いほど、外れが多く増える")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    save(fig, f"a{NO}_inc_vs_shift.png", SRC)

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
