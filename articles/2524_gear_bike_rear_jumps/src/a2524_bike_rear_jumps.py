"""2524 後ろ10枚の隣どうしの比の飛びは軽い側と重い側でそれぞれ何%で、歯の数を2枚ずつ等しく変えた並びでは飛びはそろうのか？（歯車）

企画144の共通の場の自転車（後ろ 11・12・13・14・16・18・20・22・25・28。作成者が置いた値で乱数なし）。
比＝前の歯の数÷後ろの歯の数。飛び＝隣どうしの 大÷小−1（%）。重い側＝後ろの小さい歯（11→12 など）、
軽い側＝後ろの大きい歯（25→28 など）。端の1つと端から3つの平均を書く。
比べる並び：2枚ずつ等しく変えた 11・13・…・29（10枚）、等しい割合の並び 11×(28/11)^(k/9)（整数にしない／四捨五入して整数）。
確かめ：前の歯（28・38・48）は比に掛かるだけで飛びは変えない（作りどおり）。乱数は使わない（場面の種2524は使わない）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (field_check, jumps, bike_ratios, FIELD_EXPECTED, FRONT, REAR, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2524）。企画144の共通の場の自転車（後ろ10枚、乱数なし）"


def summary(seq):
    s = np.sort(np.asarray(seq, float))
    j = jumps(s)                       # 小さい歯から順（重い側→軽い側）
    return {"teeth": [float(x) if not float(x).is_integer() else int(x) for x in s],
            "jumps_pct": [float(x) for x in j],
            "heavy_end_pct": float(j[0]), "light_end_pct": float(j[-1]),
            "heavy3_mean_pct": float(j[:3].mean()), "light3_mean_pct": float(j[-3:].mean()),
            "max_pct": float(j.max()), "min_pct": float(j.min()), "max_over_min": float(j.max() / j.min()),
            "end_ratio_heavy_over_light": float(j[0] / j[-1]),
            "teeth_diff": [float(x) for x in np.diff(s)],
            "total_range_x": float(s[-1] / s[0])}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rear = np.array(REAR, float)
    even2 = np.arange(11, 30, 2, dtype=float)
    q = (28 / 11) ** (1 / 9)
    geo = 11 * q ** np.arange(10)
    geo_int = np.array([round_half_up(x, 0) for x in geo])
    seqs = {"common": rear, "even2": even2, "equal_ratio": geo, "equal_ratio_int": geo_int}
    out["main"] = {k: summary(v) for k, v in seqs.items()}
    out["main"]["equal_ratio_step_pct"] = float((q - 1) * 100)
    c = out["main"]["common"]
    i_max = int(np.argmax(c["jumps_pct"])); i_min = int(np.argmin(c["jumps_pct"]))
    out["main"]["common_max_pair"] = [int(rear[i_max]), int(rear[i_max + 1])]
    out["main"]["common_min_pair"] = [int(rear[i_min]), int(rear[i_min + 1])]
    # 式：飛び＝歯の数の差÷小さい方の歯の数
    formula = np.diff(rear) / rear[:-1] * 100
    out["main"]["common_formula_max_abs_diff"] = float(np.abs(formula - np.array(c["jumps_pct"])).max())

    # 確かめ：前の歯ごとの比の飛び
    r, f, b = bike_ratios()
    fr = []
    for ff in FRONT:
        rr = np.sort(r[f == ff])
        jj = (rr[1:] / rr[:-1] - 1) * 100
        # 比は後ろの歯が大きいほど小さいので、比の小さい順は後ろの歯の大きい順（飛びの並びは逆になる）
        fr.append({"front": ff, "max_abs_diff_from_rear_pct": float(np.abs(jj[::-1] - np.array(c["jumps_pct"])).max()),
                   "ratio_min": float(rr.min()), "ratio_max": float(rr.max())})
    out["front_check"] = fr

    # results csv：並びごとの飛び
    names = {"common": "共通の場", "even2": "2枚ずつ", "equal_ratio": "等しい割合", "equal_ratio_int": "等しい割合（整数）"}
    with open(RES / "jumps_by_sequence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "k", "teeth_small", "teeth_large", "jump_pct"])
        for key, s in seqs.items():
            ss = np.sort(s); jj = jumps(ss)
            for k in range(len(jj)):
                w.writerow([key, k + 1, f"{ss[k]:.4f}", f"{ss[k + 1]:.4f}", f"{jj[k]:.6f}"])
    with open(RES / "summary_by_sequence.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sequence", "heavy_end_pct", "light_end_pct", "heavy3_mean_pct", "light3_mean_pct", "max_pct", "min_pct",
                    "end_ratio_heavy_over_light"])
        for key in seqs:
            m = out["main"][key]
            w.writerow([key, m["heavy_end_pct"], m["light_end_pct"], m["heavy3_mean_pct"], m["light3_mean_pct"], m["max_pct"],
                        m["min_pct"], m["end_ratio_heavy_over_light"]])
    with open(DATA / "sequences.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["position"] + list(seqs.keys()))
        for k in range(10):
            w.writerow([k + 1] + [f"{np.sort(seqs[key])[k]:.4f}" for key in seqs])

    # ---- 図1：共通の場の飛び ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    labs = [f"{int(rear[k])}→{int(rear[k + 1])}" for k in range(9)]
    vals = c["jumps_pct"]
    cols = [ORANGE if k < 3 else (GREEN if k >= 6 else BLUE) for k in range(9)]
    bars = ax.bar(labs, vals, color=cols)
    for bb, v in zip(bars, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.hlines(c["heavy3_mean_pct"], -0.4, 2.4, color=ORANGE, lw=1.2, ls="--")
    ax.hlines(c["light3_mean_pct"], 5.6, 8.4, color=GREEN, lw=1.2, ls="--")
    ax.text(1.0, 12.4, f"重い側3つの平均 {c['heavy3_mean_pct']:.2f}%", color=ORANGE, fontsize=9, ha="center")
    ax.text(7.0, 15.4, f"軽い側3つの平均 {c['light3_mean_pct']:.2f}%", color=GREEN, fontsize=9, ha="center")
    ax.set_ylim(0, 17); ax.set_ylabel("隣どうしの比の飛び（%）")
    ax.set_xlabel("後ろの歯の数（小さい歯＝重い側 → 大きい歯＝軽い側）")
    ax.set_title("共通の場の後ろ10枚：飛びは7.69〜14.29% にばらつく")
    save(fig, "a2524_common_jumps.png", SRC + "。飛び＝大÷小−1（＝歯の数の差÷小さい方の歯の数）", y=-0.04)

    # ---- 図2：並びごとの飛び ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(1, 10)
    for key, col, mk in [("common", BLUE, "o"), ("even2", ORANGE, "s"), ("equal_ratio", GRAY, None), ("equal_ratio_int", GREEN, "^")]:
        m = out["main"][key]
        ls = "--" if key == "equal_ratio" else "-"
        ax.plot(x, m["jumps_pct"], color=col, marker=mk, lw=1.6, ls=ls, ms=5,
                label=f"{names[key]}（重い側の端 {m['heavy_end_pct']:.2f}%・軽い側の端 {m['light_end_pct']:.2f}%）")
    ax.set_xticks(x); ax.set_xticklabels([f"{k}→{k + 1}" for k in x])
    ax.set_xlabel("隣どうしの何番目（1→2 が重い側の端、9→10 が軽い側の端）"); ax.set_ylabel("隣どうしの比の飛び（%）")
    ax.set_ylim(0, 27)
    ax.set_title("2枚ずつ等しく変えると飛びはそろわず、重い側ほど大きい")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a2524_jumps_by_sequence.png", SRC + "。等しい割合＝11×(28/11)^(k/9)、整数は四捨五入", y=-0.04)

    # ---- 図3：並びそのもの ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    for key, col, mk in [("common", BLUE, "o"), ("even2", ORANGE, "s"), ("equal_ratio_int", GREEN, "^")]:
        ss = np.sort(seqs[key])
        ax.plot(np.arange(1, 11), ss, color=col, marker=mk, lw=1.4, label=names[key])
        ax.text(10.15, ss[-1], f"{int(ss[-1])}", color=col, fontsize=9, va="center")
    ax.set_xticks(range(1, 11)); ax.set_xlabel("後ろの歯車の並び（小さい順）"); ax.set_ylabel("歯の数")
    ax.set_ylim(0, 32); ax.set_xlim(0.6, 10.8)
    ax.set_title("3つの並び：2枚ずつは端が29、等しい割合（整数）は28")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a2524_sequences.png", SRC + "。どの並びも最小の歯は11", y=-0.04)

    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "teeth_diff"} if isinstance(v, dict) else v
                      for k, v in out["main"].items()}, ensure_ascii=False))
    print(json.dumps(fr, ensure_ascii=False))
    with open(RES / "a2524_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
