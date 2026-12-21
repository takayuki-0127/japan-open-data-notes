"""2526 目標の比をぴったりの分数（37:10）で作れる組はいくつあり、段ごとの比を小数2桁に丸めて近い値を探した組は、
分数のまま探した組とくらべて、ずれは何倍違うのか？（歯車）

企画144の共通の場（場の種2517）。
①ぴったり：回される側の積×10＝回す側の積×37 を整数で確かめる（1段・2段・3段）。37 を1枚足した21種でも数える。
②丸めて探す：2段の組を、どれとどれを組むかまで区別して数える（58,140通り）。段ごとの比 b/a を小数 nd 桁に四捨五入
  （round half up。整数の計算 floor((2·10^nd·b + a)/(2a)) で行う）してから掛け、3.7 にいちばん近い組を選ぶ。
  同点はすべて選び、本当の比（分数のまま）のずれの平均と最大を書く。
③分数のまま探した組：2段の組（回す側2枚・回される側2枚の集まり、29,070通り）で本当の比のずれがいちばん小さい組（2519 と同じ）。
何倍＝丸めて選んだ組の本当のずれ÷分数のまま探した組のずれ。確かめ：小数1桁・3桁に丸める。場面の乱数は使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (round_half_up, make_field, trains, paired_trains, dev, field_check, FIELD_EXPECTED, TARGET,
                    TARGET_NUM, TARGET_DEN, RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2526）。企画144の共通の場（乱数 seed 2517）の手持ち"
NDS = [1, 2, 3]


def exact_count(t):
    return int((t["num"] * TARGET_DEN == t["den"] * TARGET_NUM).sum())


def round_stage(a, b, nd):
    """段の比 b/a を小数 nd 桁に四捨五入した値の 10^nd 倍（整数）"""
    s = 10 ** nd
    return (2 * s * b + a) // (2 * a)


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    h = F["hand"]
    h37 = np.sort(np.concatenate([h, [37]]))

    # ---- ①ぴったりの組 ----
    exact = []
    for st in (1, 2, 3):
        t = trains(h, st); tx = trains(h37, st)
        ex = (tx["num"] * TARGET_DEN == tx["den"] * TARGET_NUM)
        lst = [{"drv": [int(x) for x in tx["drv"][i]], "dvn": [int(x) for x in tx["dvn"][i]]} for i in np.where(ex)[0]]
        exact.append({"stages": st, "n_combos_hand20": int(len(t["r"])), "n_exact_hand20": exact_count(t),
                      "n_combos_hand21_with37": int(len(tx["r"])), "n_exact_hand21_with37": int(ex.sum()),
                      "exact_list_with37": lst})
    out["exact"] = exact
    print("exact", [e["n_exact_hand20"] for e in exact], [e["n_exact_hand21_with37"] for e in exact], round(time.time() - t0, 2))

    # ---- ③分数のまま探した2段のいちばん近い組 ----
    t2 = trains(h, 2)
    d2 = dev(t2["r"]); i2 = int(np.argmin(d2))
    frac_best = {"drv": [int(x) for x in t2["drv"][i2]], "dvn": [int(x) for x in t2["dvn"][i2]],
                 "num": int(t2["num"][i2]), "den": int(t2["den"][i2]), "r": float(t2["r"][i2]), "dev_pct": 100 * float(d2[i2])}
    out["fraction_best_2stage"] = frac_best

    # ---- ②段ごとに丸めて探す（2段、組み方まで区別） ----
    P = paired_trains(h, 2)
    a, b = P["a"], P["b"]
    r_true = P["r"]; d_true = dev(r_true)
    out["n_paired_2stage"] = int(len(r_true))
    out["paired_best_dev_pct"] = 100 * float(d_true.min())
    rounding = []
    sel_rows = {}
    for nd in NDS:
        s = 10 ** nd
        q1, q2 = round_stage(a[:, 0], b[:, 0], nd), round_stage(a[:, 1], b[:, 1], nd)
        prod = q1 * q2                       # 丸めた比の積 ×10^(2nd)（整数）
        tgt = TARGET_NUM * s * s // TARGET_DEN  # 3.7 ×10^(2nd)
        gap = np.abs(prod - tgt)
        sel = gap == gap.min()
        ds = d_true[sel]
        row = {"nd": nd, "n_selected": int(sel.sum()), "rounded_gap_from_target": float(gap.min() / (s * s)),
               "rounded_product_hits_target": bool(gap.min() == 0),
               "true_dev_pct_mean": 100 * float(ds.mean()), "true_dev_pct_max": 100 * float(ds.max()),
               "true_dev_pct_min": 100 * float(ds.min()),
               "times_mean": float(ds.mean() / d2[i2]), "times_max": float(ds.max() / d2[i2]),
               "times_min": float(ds.min() / d2[i2])}
        idx = np.where(sel)[0]
        row["selected"] = [{"a": [int(x) for x in a[k]], "b": [int(x) for x in b[k]],
                            "rounded": [float(q1[k] / s), float(q2[k] / s)], "rounded_product": float(prod[k] / (s * s)),
                            "true_rs": [float(x) for x in P["rs"][k]], "true_r": float(r_true[k]),
                            "true_dev_pct": 100 * float(d_true[k])} for k in idx]
        rounding.append(row)
        sel_rows[nd] = (idx, q1, q2, prod, s)
    out["rounding"] = rounding
    out["main"] = {"n_exact_hand20_1_2_3": [e["n_exact_hand20"] for e in exact],
                   "n_exact_with37_1_2_3": [e["n_exact_hand21_with37"] for e in exact],
                   "nd2_selected": rounding[1]["selected"], "nd2_true_dev_pct": rounding[1]["true_dev_pct_mean"],
                   "fraction_best_dev_pct": frac_best["dev_pct"], "times_nd2": rounding[1]["times_mean"]}
    print("rounding", [(r["nd"], r["n_selected"], round(r["true_dev_pct_mean"], 4), round(r["times_mean"], 3)) for r in rounding],
          round(time.time() - t0, 2))

    # 小数2桁に丸めた積が 3.7 からどれだけ離れた組まで見るか（図2用）：丸めた積が3.69〜3.71 の組
    idx2, q1, q2, prod, s = sel_rows[2]
    win = np.where(np.abs(prod - 37000) <= 100)[0]

    # ---- 書き出し ----
    with open(RES / "a2526_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "rounding.csv", "w", encoding="utf-8") as f:
        ks = [k for k in rounding[0].keys() if k != "selected"]; f.write(",".join(ks) + "\n")
        for x in rounding:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(RES / "exact.csv", "w", encoding="utf-8") as f:
        f.write("stages,n_combos_hand20,n_exact_hand20,n_combos_hand21_with37,n_exact_hand21_with37\n")
        for e in exact:
            f.write(f"{e['stages']},{e['n_combos_hand20']},{e['n_exact_hand20']},{e['n_combos_hand21_with37']},{e['n_exact_hand21_with37']}\n")
    with open(DATA / "rounded2_near_target.csv", "w", encoding="utf-8") as f:
        f.write("a1,b1,a2,b2,rounded1,rounded2,rounded_product,true_r,true_dev_pct\n")
        o = win[np.argsort(prod[win] - 37000, kind="stable")]
        for k in o:
            f.write(f"{a[k, 0]},{b[k, 0]},{a[k, 1]},{b[k, 1]},{q1[k] / s:.2f},{q2[k] / s:.2f},{prod[k] / (s * s):.4f},"
                    f"{r_true[k]:.6f},{100 * d_true[k]:.6f}\n")
    with open(DATA / "selected_by_digits.csv", "w", encoding="utf-8") as f:
        f.write("nd,a1,b1,a2,b2,rounded1,rounded2,rounded_product,true_r,true_dev_pct\n")
        for row in rounding:
            for x in row["selected"]:
                f.write(f"{row['nd']},{x['a'][0]},{x['b'][0]},{x['a'][1]},{x['b'][1]},{x['rounded'][0]},{x['rounded'][1]},"
                        f"{x['rounded_product']},{x['true_r']:.6f},{x['true_dev_pct']:.6f}\n")

    # ---- 図1：本当のずれ（分数のまま・丸めて探した組） ----
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    labels = ["分数のまま\n探した組"] + [f"小数{r['nd']}桁に丸めて\n探した組" + ("（平均）" if r["n_selected"] > 1 else "") for r in rounding]
    vals = [frac_best["dev_pct"]] + [r["true_dev_pct_mean"] for r in rounding]
    cols = [GREEN, LIGHT, ORANGE, BLUE]
    order = [0, 3, 2, 1]
    bars = ax.bar(range(4), [vals[i] for i in order], color=[cols[i] for i in order])
    for j, i in enumerate(order):
        txt = f"{round_half_up(vals[i], 4):.4f}%"
        if i > 0:
            txt += f"\n{round_half_up(rounding[i - 1]['times_mean'], 2):.2f}倍"
        ax.text(j, vals[i] * 1.15, txt, ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log"); ax.set_ylim(0.008, 20)
    ax.set_xticks(range(4)); ax.set_xticklabels([labels[i] for i in order], fontsize=9)
    ax.set_ylabel("1:3.7 からの本当のずれ（%、対数の目盛り）")
    ax.set_title("2段の組：丸めて探すと、本当のずれは分数のまま探した組の何倍か")
    save(fig, "a2526_dev_by_digits.png", SRC)

    # ---- 図2：小数2桁に丸めた積が3.69〜3.71 の組の、本当の比 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    rp = prod[win] / (s * s); rt = r_true[win]
    ax.scatter(rp, rt, s=14, color=LIGHT, edgecolor=BLUE, lw=0.4, label="丸めた積が3.69〜3.71 の組")
    k = idx2[0]
    ax.scatter([prod[k] / (s * s)], [r_true[k]], s=60, color=ORANGE, zorder=3, label="丸めて選んだ組（丸めた積3.70）")
    ax.axhline(frac_best["r"], color=GREEN, lw=1.2, ls="--", label=f"分数のまま探した組の r＝{round_half_up(frac_best['r'], 6):.6f}")
    ax.annotate(f"{a[k, 0]}→{b[k, 0]}（{q1[k] / s:.2f}）と{a[k, 1]}→{b[k, 1]}（{q2[k] / s:.2f}）\n本当の r＝{round_half_up(r_true[k], 6):.6f}",
                xy=(prod[k] / (s * s), r_true[k]), xytext=(3.7015, 3.682), fontsize=8.5, color=ORANGE,
                arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.plot([3.688, 3.712], [3.688, 3.712], color=GRAY, lw=0.8, ls=":", label="丸めた積＝本当の比 の線")
    ax.set_xlim(3.688, 3.712)
    ax.set_xlabel("段ごとの比を小数2桁に丸めて掛けた値")
    ax.set_ylabel("本当の比 r（分数のまま）")
    ax.set_title("丸めた積と本当の比（2段、組み方まで区別した58,140通りから）")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a2526_rounded_vs_true.png", SRC)

    # ---- 図3：ぴったり作れる組の数（手持ち20種・37 を足した21種） ----
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    x = np.arange(3); w = 0.36
    b1 = ax.bar(x - w / 2, [e["n_exact_hand20"] for e in exact], w, color=BLUE, label="手持ち20種（37 なし）")
    b2 = ax.bar(x + w / 2, [e["n_exact_hand21_with37"] for e in exact], w, color=ORANGE, label="37 を1枚足した21種")
    for bb in (b1, b2):
        for bar in bb:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{int(bar.get_height())}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["1段", "2段", "3段"])
    ax.set_ylabel("ちょうど37:10 になる組の数")
    ax.set_ylim(0, max(e["n_exact_hand21_with37"] for e in exact) + 2)
    ax.set_title("ぴったり37:10 で作れる組の数")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    save(fig, "a2526_exact_counts.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
